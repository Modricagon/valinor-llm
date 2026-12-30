#pragma once

#include "valinor/core/log.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::core {

// Structured failure/event diagnostic record (Mandate #6 / WP-H5).
// Rendered as a single immediately-flushed line:
//   [valinor-<component>] <LEVEL> [<subsystem>] <what> | <context> | Fix: <remediation>
struct DiagnosticRecord {
    std::string component;   // e.g. "server", "engine", "core"
    LogLevel    level = LogLevel::Error;
    std::string subsystem;   // e.g. "cli", "gguf", "vram", "kv-pool", "auth", "hip", "disk-cache", "hot-swap", "slot"
    std::string what;        // concise description of what happened
    std::string context;     // exact numbers, paths, device ordinals, slot/request IDs
    std::string remediation; // concrete actionable guidance ("Fix: ...")
};

using DiagnosticSink = std::function<void(const DiagnosticRecord& record, std::string_view formatted_line)>;

// Formats a DiagnosticRecord into a single-line structured log string.
// - Strips CR/LF to guarantee single-line log atomicity.
// - Omits empty context/remediation cleanly for Info/Debug/Trace.
// - Always emits a non-empty `Fix:` clause for Error/Fatal (and for Warn when provided).
[[nodiscard]] std::string format_diagnostic(const DiagnosticRecord& record);

// Formats and emits a diagnostic to the active sink (if installed) or directly to stderr
// with an immediate fflush(stderr). Thread-safe. Returns the formatted line.
std::string emit_diagnostic(const DiagnosticRecord& record);

// Convenience helpers for structured ERROR / WARN / INFO diagnostics.
std::string log_diag_error(
    std::string_view component,
    std::string_view subsystem,
    std::string_view what,
    std::string_view context,
    std::string_view remediation);

std::string log_diag_warn(
    std::string_view component,
    std::string_view subsystem,
    std::string_view what,
    std::string_view context,
    std::string_view remediation);

std::string log_diag_info(
    std::string_view component,
    std::string_view subsystem,
    std::string_view what,
    std::string_view context = {},
    std::string_view remediation = {});

// Installs a thread-safe diagnostic sink callback. Pass empty DiagnosticSink{} to restore stderr.
void set_diagnostic_sink(DiagnosticSink sink);

// Move-only RAII scope that captures all emitted diagnostics deterministically without pipe races.
class ScopedDiagnosticCapture {
public:
    explicit ScopedDiagnosticCapture(bool tee_to_stderr = false);
    ~ScopedDiagnosticCapture();

    ScopedDiagnosticCapture(const ScopedDiagnosticCapture&) = delete;
    ScopedDiagnosticCapture& operator=(const ScopedDiagnosticCapture&) = delete;
    ScopedDiagnosticCapture(ScopedDiagnosticCapture&& other) noexcept;
    ScopedDiagnosticCapture& operator=(ScopedDiagnosticCapture&& other) noexcept;

    [[nodiscard]] std::vector<std::string>      lines() const;
    [[nodiscard]] std::vector<DiagnosticRecord> records() const;
    [[nodiscard]] size_t                        count() const noexcept;
    void                                        clear();

private:
    struct State;
    std::shared_ptr<State> state_;
    DiagnosticSink         prev_sink_;
    bool                   active_ = false;
};

// Secret redaction helper: NEVER reveals raw API keys / Bearer tokens.
//   empty      -> "[NONE]"
//   len <= 8   -> "[REDACTED]"
//   len > 8    -> "<3-char prefix>...[REDACTED]"
[[nodiscard]] std::string redact_secret(std::string_view secret);

// Builds a structured auth-failure DiagnosticRecord using redacted token metadata only.
[[nodiscard]] DiagnosticRecord format_auth_failure(
    std::string_view component,
    std::string_view reason,
    std::string_view key_name,
    std::string_view presented_token,
    std::string_view target,
    std::string_view remediation = {});

// Formats a human-readable HIP error message with symbolic hipGetErrorName + hipGetErrorString,
// operation name, and device ordinal (NEVER a bare numeric hipError_t code).
[[nodiscard]] std::string format_hip_error_message(
    std::string_view op,
    int device_id,
    const char* err_name,
    const char* err_str);

// Builds a structured ERROR DiagnosticRecord for a HIP runtime / GPU TDR / device-lost failure.
[[nodiscard]] DiagnosticRecord format_hip_diagnostic(
    std::string_view component,
    std::string_view op,
    int device_id,
    const char* err_name,
    const char* err_str,
    std::string_view remediation = {});

// Pure Zone-1 symbolic name lookup for Windows SEH exception codes (0 heap allocations).
[[nodiscard]] std::string_view format_win32_exception_name(uint32_t exception_code) noexcept;

} // namespace valinor::core
