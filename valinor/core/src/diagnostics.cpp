#include "valinor/core/diagnostics.hpp"

#include <cstdio>
#include <mutex>
#include <utility>

namespace valinor::core {

namespace {

std::mutex     g_diag_mu;
DiagnosticSink g_diag_sink;

std::string sanitize_single_line(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        if (c == '\r' || c == '\n') {
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string normalize_component(std::string_view component) {
    constexpr std::string_view kPrefix = "valinor-";
    if (component.starts_with(kPrefix)) {
        component.remove_prefix(kPrefix.size());
    }
    if (component.empty()) {
        return "native";
    }
    return sanitize_single_line(component);
}

std::string normalize_subsystem(std::string_view subsystem) {
    if (subsystem.empty()) {
        return "general";
    }
    return sanitize_single_line(subsystem);
}

DiagnosticSink swap_diagnostic_sink(DiagnosticSink next_sink) {
    std::lock_guard<std::mutex> lock(g_diag_mu);
    DiagnosticSink prev = std::move(g_diag_sink);
    g_diag_sink         = std::move(next_sink);
    return prev;
}

void write_stderr_flushed(std::string_view line) {
    std::lock_guard<std::mutex> lock(g_diag_mu);
    std::fprintf(stderr, "%.*s\n", static_cast<int>(line.size()), line.data());
    std::fflush(stderr);
}

std::string default_hip_remediation(std::string_view err_name) {
    if (err_name.find("MemoryAllocation") != std::string_view::npos ||
        err_name.find("OutOfMemory") != std::string_view::npos) {
        return "Reduce VRAM usage (--ctx-size, -ctk q8 -ctv q4, --dense-host-stream, or smaller quant) and retry.";
    }
    if (err_name.find("Launch") != std::string_view::npos ||
        err_name.find("IllegalAddress") != std::string_view::npos ||
        err_name.find("Hardware") != std::string_view::npos ||
        err_name.find("Device") != std::string_view::npos ||
        err_name.find("Context") != std::string_view::npos) {
        return "GPU timeout/TDR or device-lost error; retry with --no-graphs, verify GPU stability/thermals and ROCm driver, or restart the server.";
    }
    return "Verify ROCm/HIP driver health, device visibility (HIP_VISIBLE_DEVICES), and retry with --no-graphs if persistent.";
}

} // namespace

struct ScopedDiagnosticCapture::State {
    mutable std::mutex            mu;
    std::vector<std::string>      lines;
    std::vector<DiagnosticRecord> records;
    bool                          tee_to_stderr = false;
};

std::string format_diagnostic(const DiagnosticRecord& record) {
    const std::string comp  = normalize_component(record.component);
    const std::string sub   = normalize_subsystem(record.subsystem);
    const std::string what  = record.what.empty() ? std::string("unspecified event") : sanitize_single_line(record.what);
    const std::string ctx   = sanitize_single_line(record.context);
    std::string       fix   = sanitize_single_line(record.remediation);
    const bool        is_err = (record.level == LogLevel::Error || record.level == LogLevel::Fatal);

    if (is_err && fix.empty()) {
        fix = "Inspect the error context above and verify Valinor configuration.";
    }

    std::string out;
    out.reserve(comp.size() + sub.size() + what.size() + ctx.size() + fix.size() + 48u);
    out += "[valinor-";
    out += comp;
    out += "] ";
    out += log_level_name(record.level);
    out += " [";
    out += sub;
    out += "] ";
    out += what;
    if (!ctx.empty()) {
        out += " | ";
        out += ctx;
    } else if (is_err) {
        out += " | context=unavailable";
    }
    if (!fix.empty()) {
        out += " | Fix: ";
        out += fix;
    }
    return out;
}

std::string emit_diagnostic(const DiagnosticRecord& record) {
    std::string line = format_diagnostic(record);

    DiagnosticSink sink_copy;
    {
        std::lock_guard<std::mutex> lock(g_diag_mu);
        sink_copy = g_diag_sink;
    }
    if (sink_copy) {
        sink_copy(record, line);
    } else {
        write_stderr_flushed(line);
    }
    return line;
}

std::string log_diag_error(
    std::string_view component,
    std::string_view subsystem,
    std::string_view what,
    std::string_view context,
    std::string_view remediation) {
    DiagnosticRecord rec{};
    rec.component   = std::string(component);
    rec.level       = LogLevel::Error;
    rec.subsystem   = std::string(subsystem);
    rec.what        = std::string(what);
    rec.context     = std::string(context);
    rec.remediation = std::string(remediation);
    return emit_diagnostic(rec);
}

std::string log_diag_warn(
    std::string_view component,
    std::string_view subsystem,
    std::string_view what,
    std::string_view context,
    std::string_view remediation) {
    DiagnosticRecord rec{};
    rec.component   = std::string(component);
    rec.level       = LogLevel::Warn;
    rec.subsystem   = std::string(subsystem);
    rec.what        = std::string(what);
    rec.context     = std::string(context);
    rec.remediation = std::string(remediation);
    return emit_diagnostic(rec);
}

std::string log_diag_info(
    std::string_view component,
    std::string_view subsystem,
    std::string_view what,
    std::string_view context,
    std::string_view remediation) {
    DiagnosticRecord rec{};
    rec.component   = std::string(component);
    rec.level       = LogLevel::Info;
    rec.subsystem   = std::string(subsystem);
    rec.what        = std::string(what);
    rec.context     = std::string(context);
    rec.remediation = std::string(remediation);
    return emit_diagnostic(rec);
}

void set_diagnostic_sink(DiagnosticSink sink) {
    (void)swap_diagnostic_sink(std::move(sink));
}

ScopedDiagnosticCapture::ScopedDiagnosticCapture(bool tee_to_stderr)
    : state_(std::make_shared<State>()),
      active_(true) {
    state_->tee_to_stderr = tee_to_stderr;
    auto st = state_;
    prev_sink_ = swap_diagnostic_sink([st](const DiagnosticRecord& rec, std::string_view line) {
        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->lines.emplace_back(line);
            st->records.push_back(rec);
        }
        if (st->tee_to_stderr) {
            write_stderr_flushed(line);
        }
    });
}

ScopedDiagnosticCapture::~ScopedDiagnosticCapture() {
    if (active_) {
        (void)swap_diagnostic_sink(std::move(prev_sink_));
        active_ = false;
    }
}

ScopedDiagnosticCapture::ScopedDiagnosticCapture(ScopedDiagnosticCapture&& other) noexcept
    : state_(std::move(other.state_)),
      prev_sink_(std::move(other.prev_sink_)),
      active_(std::exchange(other.active_, false)) {}

ScopedDiagnosticCapture& ScopedDiagnosticCapture::operator=(ScopedDiagnosticCapture&& other) noexcept {
    if (this != &other) {
        if (active_) {
            (void)swap_diagnostic_sink(std::move(prev_sink_));
        }
        state_     = std::move(other.state_);
        prev_sink_ = std::move(other.prev_sink_);
        active_    = std::exchange(other.active_, false);
    }
    return *this;
}

std::vector<std::string> ScopedDiagnosticCapture::lines() const {
    if (!state_) {
        return {};
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    return state_->lines;
}

std::vector<DiagnosticRecord> ScopedDiagnosticCapture::records() const {
    if (!state_) {
        return {};
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    return state_->records;
}

size_t ScopedDiagnosticCapture::count() const noexcept {
    if (!state_) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    return state_->lines.size();
}

void ScopedDiagnosticCapture::clear() {
    if (!state_) {
        return;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    state_->lines.clear();
    state_->records.clear();
}

std::string redact_secret(std::string_view secret) {
    if (secret.empty()) {
        return "[NONE]";
    }
    if (secret.size() <= 8u) {
        return "[REDACTED]";
    }
    std::string out;
    out.reserve(16u);
    out.append(secret.data(), 3u);
    out += "...[REDACTED]";
    return out;
}

DiagnosticRecord format_auth_failure(
    std::string_view component,
    std::string_view reason,
    std::string_view key_name,
    std::string_view presented_token,
    std::string_view target,
    std::string_view remediation) {
    std::string ctx;
    if (!key_name.empty()) {
        ctx += "key_name=";
        ctx += key_name;
    }
    if (!target.empty()) {
        if (!ctx.empty()) ctx += " ";
        ctx += "target=";
        ctx += target;
    }
    if (!ctx.empty()) ctx += " ";
    ctx += "token=";
    ctx += redact_secret(presented_token);

    DiagnosticRecord rec{};
    rec.component   = std::string(component);
    rec.level       = LogLevel::Warn;
    rec.subsystem   = "auth";
    rec.what        = reason.empty() ? std::string("Authentication rejected") : std::string(reason);
    rec.context     = std::move(ctx);
    rec.remediation = remediation.empty()
                          ? std::string("Supply a valid API key via 'Authorization: Bearer <key>' or 'x-api-key' header (or update --api-key / --api-key-file).")
                          : std::string(remediation);
    return rec;
}

std::string format_hip_error_message(
    std::string_view op,
    int device_id,
    const char* err_name,
    const char* err_str) {
    const std::string_view op_sv   = op.empty() ? std::string_view("hip_op") : op;
    const std::string_view name_sv = (err_name != nullptr && err_name[0] != '\0')
                                         ? std::string_view(err_name)
                                         : std::string_view("hipErrorUnknown");
    const std::string_view desc_sv = (err_str != nullptr && err_str[0] != '\0')
                                         ? std::string_view(err_str)
                                         : std::string_view("no driver description");

    std::string msg;
    msg.reserve(op_sv.size() + name_sv.size() + desc_sv.size() + 32u);
    msg += op_sv;
    msg += " on GPU ";
    if (device_id >= 0) {
        msg += std::to_string(device_id);
    } else {
        msg += "unknown";
    }
    msg += ": ";
    msg += name_sv;
    msg += " (";
    msg += desc_sv;
    msg += ")";
    return msg;
}

DiagnosticRecord format_hip_diagnostic(
    std::string_view component,
    std::string_view op,
    int device_id,
    const char* err_name,
    const char* err_str,
    std::string_view remediation) {
    const std::string_view op_sv   = op.empty() ? std::string_view("hip_op") : op;
    const std::string_view name_sv = (err_name != nullptr && err_name[0] != '\0')
                                         ? std::string_view(err_name)
                                         : std::string_view("hipErrorUnknown");
    const std::string_view desc_sv = (err_str != nullptr && err_str[0] != '\0')
                                         ? std::string_view(err_str)
                                         : std::string_view("no driver description");

    DiagnosticRecord rec{};
    rec.component   = std::string(component);
    rec.level       = LogLevel::Error;
    rec.subsystem   = "hip";
    rec.what        = "HIP runtime error in " + std::string(op_sv);
    rec.context     = "device=GPU " + (device_id >= 0 ? std::to_string(device_id) : std::string("unknown")) +
                      " hip_error=" + std::string(name_sv) + " (" + std::string(desc_sv) + ")";
    rec.remediation = remediation.empty() ? default_hip_remediation(name_sv) : std::string(remediation);
    return rec;
}

std::string_view format_win32_exception_name(uint32_t exception_code) noexcept {
    switch (exception_code) {
        case 0xC0000005u: return "STATUS_ACCESS_VIOLATION";
        case 0xC00000FDu: return "STATUS_STACK_OVERFLOW";
        case 0xC000001Du: return "STATUS_ILLEGAL_INSTRUCTION";
        case 0xC0000094u: return "STATUS_INTEGER_DIVIDE_BY_ZERO";
        case 0xC0000006u: return "STATUS_IN_PAGE_ERROR";
        case 0xC0000374u: return "STATUS_HEAP_CORRUPTION";
        case 0xC0000409u: return "STATUS_STACK_BUFFER_OVERRUN";
        default:          return "UNKNOWN_EXCEPTION";
    }
}

} // namespace valinor::core
