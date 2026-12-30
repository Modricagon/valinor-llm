#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "server/mock_runner.hpp"

#include "valinor/core/autopilot.hpp"
#include "valinor/core/diagnostics.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/engine/kv/kv_snapshot.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/conversation_cache.hpp"
#include "valinor/server/http_server.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <sys/wait.h>
#endif

namespace {

using namespace valinor;
using namespace valinor::server;
using namespace valinor::test_server;

std::filesystem::path make_temp_dir(const std::string& tag) {
    const auto base = std::filesystem::temp_directory_path() / ("valinor_diag_test_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    std::filesystem::create_directories(base, ec);
    return base;
}

void write_bytes_file(const std::filesystem::path& p, const std::vector<uint8_t>& data) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.good());
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    ofs.flush();
    REQUIRE(ofs.good());
}

void write_text_file(const std::filesystem::path& p, const std::string& text) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.good());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.flush();
    REQUIRE(ofs.good());
}

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        return {};
    }
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (const auto& l : lines) {
        out += l;
        out += '\n';
    }
    return out;
}

void assert_actionable_diagnostic_line(
    std::string_view line,
    std::string_view expected_prefix = "[valinor-") {
    CHECK(line.find(expected_prefix) != std::string_view::npos);
    CHECK(line.find("Fix:") != std::string_view::npos);
}

#if defined(VALINOR_SERVER_BIN_PATH)
struct SubprocessResult {
    int         exit_code = -1;
    std::string stderr_text;
};

SubprocessResult run_cli_binary(
    const std::string& bin_path,
    const std::filesystem::path& tmp_dir,
    const std::string& tag,
    const std::string& quoted_args) {
    const std::filesystem::path out_file = tmp_dir / (tag + ".stdout.txt");
    const std::filesystem::path err_file = tmp_dir / (tag + ".stderr.txt");

    std::string cmd;
#if defined(_WIN32)
    cmd = "cmd /c \"\"" + bin_path + "\" " + quoted_args +
          " > \"" + out_file.string() + "\" 2> \"" + err_file.string() + "\"\"";
#else
    cmd = "\"" + bin_path + "\" " + quoted_args +
          " > \"" + out_file.string() + "\" 2> \"" + err_file.string() + "\"";
#endif
    const int raw_rc = std::system(cmd.c_str());
    SubprocessResult res{};
#if defined(_WIN32)
    res.exit_code = raw_rc;
#else
    res.exit_code = WIFEXITED(raw_rc) ? WEXITSTATUS(raw_rc) : raw_rc;
#endif
    res.stderr_text = read_text_file(err_file);
    return res;
}

SubprocessResult run_server_cli(
    const std::filesystem::path& tmp_dir,
    const std::string& tag,
    const std::string& quoted_args) {
    return run_cli_binary(std::string(VALINOR_SERVER_BIN_PATH), tmp_dir, tag, quoted_args);
}
#endif

struct DiagTestServer {
    std::filesystem::path                     temp_dir;
    std::filesystem::path                     key_file;
    RuntimeConfigStore                        runtime_store;
    std::unique_ptr<ApiKeyStore>              api_keys;
    std::shared_ptr<ConversationCacheManager> conversation_cache;
    std::unique_ptr<MonitorStore>             monitor_store;
    MockModelRunner*                          runner_raw = nullptr;
    std::unique_ptr<ServerScheduler>          scheduler;
    std::unique_ptr<ValinorHttpServer>        http;
    int                                       port = -1;

    ~DiagTestServer() {
        if (http) http->stop();
        if (scheduler) scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
    }
};

struct DiagServerOpts {
    uint32_t                                  max_ctx              = 2048u;
    uint32_t                                  num_slots            = 2u;
    bool                                      start_unloaded       = false;
    std::string                               custom_chat_template;
    std::string                               key_file_content =
        "# Valinor Managed API Keys (open access)\n";
    ModelLoaderFn                             model_loader;
    std::shared_ptr<ConversationCacheManager> conversation_cache;
};

std::unique_ptr<DiagTestServer> start_diag_server(const std::string& tag, const DiagServerOpts& opts = {}) {
    auto srv      = std::make_unique<DiagTestServer>();
    srv->temp_dir = make_temp_dir(tag);
    srv->key_file = srv->temp_dir / "api-keys.txt";
    write_text_file(srv->key_file, opts.key_file_content);

    srv->api_keys = std::make_unique<ApiKeyStore>();
    REQUIRE(srv->api_keys->configure_key_file(srv->key_file, 0).ok());

    srv->conversation_cache = opts.conversation_cache;
    srv->monitor_store      = std::make_unique<MonitorStore>(MonitorStoreConfig{});

    engine::vocab::Tokenizer         tok;
    ChatTemplateEngine               tmpl;
    std::unique_ptr<MockModelRunner> runner;

    if (!opts.start_unloaded) {
        tok = make_cpu_server_tokenizer();
        runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), opts.max_ctx, tok.eos_token_id());
        srv->runner_raw = runner.get();

        auto tmpl_res = ChatTemplateEngine::create(
            opts.custom_chat_template, "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl_res.ok());
        tmpl = std::move(tmpl_res.value());
    }

    RuntimeConfigSnapshot rc{};
    rc.default_temp = 0.0f;
    srv->runtime_store.reset(rc);

    SchedulerConfig scfg{};
    scfg.model_id            = opts.start_unloaded ? "" : "Mock-Muse-Diag";
    scfg.num_slots           = opts.num_slots;
    scfg.enable_grammar_cache = true;
    scfg.auto_detect_parser  = false;
    scfg.forced_parser_format = ParserFormat::Plain;

    srv->scheduler = std::make_unique<ServerScheduler>(
        scfg,
        std::move(runner),
        nullptr,
        std::move(tok),
        std::move(tmpl),
        &srv->runtime_store,
        nullptr,
        nullptr,
        srv->api_keys.get(),
        srv->conversation_cache,
        opts.model_loader,
        nullptr,
        nullptr,
        srv->monitor_store.get());
    srv->scheduler->start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0;
    hcfg.enable_webui = false;
    srv->http = std::make_unique<ValinorHttpServer>(
        hcfg, srv->scheduler.get(), &srv->runtime_store, srv->api_keys.get(), nullptr, srv->monitor_store.get());
    auto port_res = srv->http->start_async();
    REQUIRE(port_res.ok());
    srv->port = port_res.value();
    return srv;
}

core::HardwareSnapshot make_gpu_hw(
    const std::string& name,
    core::GpuArch arch,
    uint32_t gfx_ver,
    uint64_t total_mib,
    uint64_t free_mib,
    uint64_t budget_mib,
    bool render_ok = true,
    int render_minor = 128,
    bool is_discrete = true,
    bool is_windows = false) {
    core::HardwareSnapshot hw{};
    hw.probed        = true;
    hw.is_windows    = is_windows;
    hw.cpu_cores     = 16u;
    hw.ram_total_mib = 65536u;
    hw.ram_avail_mib = 49152u;

    core::GpuDeviceInfo g{};
    g.device_index       = 0;
    g.rocm_ordinal       = 0;
    g.drm_render_minor   = render_minor;
    g.name               = name;
    g.arch               = arch;
    g.gfx_target_version = gfx_ver;
    g.vram_total_mib     = total_mib;
    g.vram_free_mib      = free_mib;
    g.vram_used_mib      = (total_mib >= free_mib) ? (total_mib - free_mib) : 0u;
    g.vram_budget_mib    = budget_mib;
    g.render_accessible  = render_ok;
    g.is_discrete        = is_discrete;
    g.is_unified         = false;
    g.is_free            = (free_mib * 2u >= total_mib);
    hw.gpus.push_back(std::move(g));
    return hw;
}

core::GgufModelSummary make_muse_summary(uint64_t dense_bytes = 18ull * 1024ull * 1024ull * 1024ull) {
    core::GgufModelSummary m{};
    m.architecture       = "muse-glimmer";
    m.model_name         = "Muse-Glimmer-30B-Test";
    m.block_count        = 52u;
    m.embedding_length   = 6656u;
    m.head_count         = 52u;
    m.head_count_kv      = 8u;
    m.key_length         = 128u;
    m.value_length       = 128u;
    m.sliding_window     = 4096u;
    m.context_length     = 131072u;
    m.total_tensor_bytes = dense_bytes;
    m.dense_bytes        = dense_bytes;
    m.embed_bytes        = 768ull * 1024ull * 1024ull;
    m.ffn_dense_bytes    = (dense_bytes * 70u) / 100u;
    return m;
}

// Dummy failing IModalityEncoder to exercise ScopedVisionLeaseGuard CPU-ViT fallback warning (Row 6).
class FailingVisionLeaseEncoder final : public engine::IModalityEncoder {
public:
    [[nodiscard]] core::Status acquire_gpu_lease(engine::runtime::VramArena&) override {
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "mock vision DynamicPool OOM (need 512 MiB, free 64 MiB)");
    }
    void release_gpu_lease() noexcept override {}
    [[nodiscard]] bool is_gpu_resident() const noexcept override { return false; }
    [[nodiscard]] uint64_t required_vram_bytes() const noexcept override { return 512ull << 20u; }
};

} // namespace

// ===========================================================================
// 0. Core Diagnostics Helper Full Unit & Branch Coverage (Zone 1)
// ===========================================================================
TEST_CASE("WP-H5 Core Diagnostics Helper: Format, Sink, RAII Capture, Redaction & HIP") {
    // 1. format_diagnostic normalization & newline stripping
    {
        core::DiagnosticRecord empty_err{};
        empty_err.level = core::LogLevel::Error;
        const std::string line = core::format_diagnostic(empty_err);
        CHECK(line.find("[valinor-native] ERROR [general] unspecified event") != std::string::npos);
        CHECK(line.find("context=unavailable") != std::string::npos);
        CHECK(line.find("| Fix:") != std::string::npos);

        core::DiagnosticRecord fatal_rec{};
        fatal_rec.component = "engine";
        fatal_rec.level     = core::LogLevel::Fatal;
        fatal_rec.subsystem = "runtime";
        fatal_rec.what      = "fatal abort";
        const std::string fatal_line = core::format_diagnostic(fatal_rec);
        CHECK(fatal_line.find("[valinor-engine] FATAL [runtime] fatal abort") != std::string::npos);
        CHECK(fatal_line.find("| Fix:") != std::string::npos);

        core::DiagnosticRecord prefixed{};
        prefixed.component   = "valinor-server";
        prefixed.level       = core::LogLevel::Info;
        prefixed.subsystem   = "slot\ninfo";
        prefixed.what        = "line1\r\nline2";
        const std::string info_line = core::format_diagnostic(prefixed);
        CHECK(info_line.find("[valinor-server] INFO [slot info] line1  line2") != std::string::npos);
        CHECK(info_line.find("| Fix:") == std::string::npos);
        CHECK(info_line.find('\n') == std::string::npos);
        CHECK(info_line.find('\r') == std::string::npos);
    }

    // 2. ScopedDiagnosticCapture move semantics, nesting, tee, and default stderr path
    {
        // Exercise direct stderr flush path (when no sink is installed)
        core::set_diagnostic_sink({});
        const std::string direct = core::log_diag_info("server", "selftest", "direct stderr flush check");
        CHECK(direct.find("[valinor-server] INFO [selftest]") != std::string::npos);

        core::ScopedDiagnosticCapture outer(false);
        (void)core::log_diag_warn("server", "outer", "outer warn", "k=1", "Check outer.");
        CHECK(outer.count() == 1u);

        {
            core::ScopedDiagnosticCapture inner_a(true);
            core::ScopedDiagnosticCapture inner_b = std::move(inner_a);
            CHECK(inner_a.count() == 0u);
            CHECK(inner_a.lines().empty());
            CHECK(inner_a.records().empty());
            inner_a.clear(); // safe no-op on moved-from

            (void)core::log_diag_error("engine", "vram", "inner err", "mib=123", "Reduce ctx.");
            CHECK(inner_b.count() == 1u);
            REQUIRE(inner_b.records().size() == 1u);
            CHECK(inner_b.records()[0].subsystem == "vram");

            // Move-assign over an active capture, move-assign into inactive capture, and self-move
            core::ScopedDiagnosticCapture inner_c(false);
            inner_c = std::move(inner_b);
            CHECK(inner_c.count() == 1u);
            inner_a = std::move(inner_c); // inner_a was inactive (!active_)
            CHECK(inner_a.count() == 1u);
            auto& self_ref = inner_a;
            inner_a = std::move(self_ref); // self-move no-op
            CHECK(inner_a.count() == 1u);
            inner_a.clear();
            CHECK(inner_a.count() == 0u);
        }

        // Outer capture restored cleanly after inner scopes exit
        (void)core::log_diag_info("server", "outer", "after inner");
        CHECK(outer.count() == 2u);
    }

    // 3. Secret redaction & auth failure formatter (NEVER leak raw secret!)
    {
        constexpr std::string_view kSecret = "sk-secret-do-not-leak-99999";
        CHECK(core::redact_secret("") == "[NONE]");
        CHECK(core::redact_secret("shortkey") == "[REDACTED]");
        const std::string red = core::redact_secret(kSecret);
        CHECK(red == "sk-...[REDACTED]");
        CHECK(red.find(kSecret) == std::string::npos);
        CHECK(red.find("99999") == std::string::npos);

        const auto rec1 = core::format_auth_failure("server", "", "alice", kSecret, "/v1/chat/completions", "");
        const std::string l1 = core::format_diagnostic(rec1);
        CHECK(l1.find("key_name=alice") != std::string::npos);
        CHECK(l1.find("target=/v1/chat/completions") != std::string::npos);
        CHECK(l1.find("[REDACTED]") != std::string::npos);
        CHECK(l1.find(kSecret) == std::string::npos);
        CHECK(l1.find("Fix:") != std::string::npos);

        const auto rec2 = core::format_auth_failure("server", "Bad token", "", "", "", "Use valid key.");
        const std::string l2 = core::format_diagnostic(rec2);
        CHECK(l2.find("token=[NONE]") != std::string::npos);
        CHECK(l2.find("Fix: Use valid key.") != std::string::npos);
    }

    // 4. HIP error message & diagnostic formatting (ALL remediation branches + null/empty fallbacks)
    {
        const std::string m1 = core::format_hip_error_message("hipMalloc", 0, "hipErrorMemoryAllocation", "out of memory");
        CHECK(m1.find("hipMalloc on GPU 0: hipErrorMemoryAllocation (out of memory)") != std::string::npos);

        const std::string m2 = core::format_hip_error_message("", -1, nullptr, "");
        CHECK(m2.find("hip_op on GPU unknown: hipErrorUnknown (no driver description)") != std::string::npos);

        const std::string m3 = core::format_hip_error_message("hipFree", 2, "", nullptr);
        CHECK(m3.find("hipFree on GPU 2: hipErrorUnknown (no driver description)") != std::string::npos);

        const auto d_oom1 = core::format_hip_diagnostic("engine", "hipMalloc", 0, "hipErrorMemoryAllocation", "out of memory");
        CHECK(core::format_diagnostic(d_oom1).find("--dense-host-stream") != std::string::npos);

        const auto d_oom2 = core::format_hip_diagnostic("engine", "hipMalloc", 0, "hipErrorOutOfMemory", "OOM");
        CHECK(core::format_diagnostic(d_oom2).find("--dense-host-stream") != std::string::npos);

        for (const char* tdr_name : {
                 "hipErrorLaunchFailure",
                 "hipErrorIllegalAddress",
                 "hipErrorHardwareStackError",
                 "hipErrorNoDevice",
                 "hipErrorInvalidContext"}) {
            const auto d_tdr = core::format_hip_diagnostic("engine", "paged_attn", 1, tdr_name, "gpu fault");
            const std::string s_tdr = core::format_diagnostic(d_tdr);
            CHECK(s_tdr.find("GPU 1") != std::string::npos);
            CHECK(s_tdr.find(tdr_name) != std::string::npos);
            CHECK(s_tdr.find("--no-graphs") != std::string::npos);
        }

        const auto d_gen = core::format_hip_diagnostic("engine", "", -1, "hipErrorInvalidValue", "invalid argument");
        CHECK(core::format_diagnostic(d_gen).find("HIP_VISIBLE_DEVICES") != std::string::npos);

        const auto d_empty = core::format_hip_diagnostic("engine", "op", 0, "", "");
        CHECK(core::format_diagnostic(d_empty).find("hipErrorUnknown (no driver description)") != std::string::npos);

        const auto d_custom = core::format_hip_diagnostic("engine", "op", 0, nullptr, nullptr, "Custom fix.");
        CHECK(core::format_diagnostic(d_custom).find("Fix: Custom fix.") != std::string::npos);
    }
}

// ===========================================================================
// Matrix Row 1: Invalid CLI Flag / Missing -m (Exit 2 + Flushed Stderr)
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 1: Invalid CLI Flag & Missing -m Exit 2") {
#if defined(VALINOR_SERVER_BIN_PATH)
    const auto tmp = make_temp_dir("row1_cli");

    // 1a. Unknown CLI flag -> Exit 2 + offending flag + Fix / --help
    {
        const auto r = run_server_cli(tmp, "bad_flag", "--totally-bogus-flag");
        CHECK(r.exit_code == 2);
        assert_actionable_diagnostic_line(r.stderr_text, "[valinor-server] ERROR [cli]");
        CHECK(r.stderr_text.find("--totally-bogus-flag") != std::string::npos);
        CHECK(r.stderr_text.find("--help") != std::string::npos);
    }

    // 1b. Non-numeric --port -> Exit 2 (no uncaught exception crash!) + offending flag + Fix
    {
        const auto r = run_server_cli(tmp, "bad_port", "--port not_a_port");
        CHECK(r.exit_code == 2);
        assert_actionable_diagnostic_line(r.stderr_text, "[valinor-server] ERROR [cli]");
        CHECK(r.stderr_text.find("--port") != std::string::npos);
        CHECK(r.stderr_text.find("not_a_port") != std::string::npos);
    }

    // 1c. Missing -m without standby -> Exit 2 + usage hint
    {
        const auto r = run_server_cli(tmp, "missing_m", "--port 9931");
        CHECK(r.exit_code == 2);
        assert_actionable_diagnostic_line(r.stderr_text, "[valinor-server] ERROR [cli]");
        CHECK(r.stderr_text.find("-m") != std::string::npos);
        CHECK(r.stderr_text.find("--no-initial-model") != std::string::npos);
    }

    // 1d. --valinor-auto-dry-run without -m -> Exit 2 + usage hint
    {
        const auto r = run_server_cli(tmp, "dryrun_missing_m", "--valinor-auto-dry-run");
        CHECK(r.exit_code == 2);
        assert_actionable_diagnostic_line(r.stderr_text, "[valinor-server] ERROR [cli]");
        CHECK(r.stderr_text.find("-m") != std::string::npos);
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
#else
    FAIL("VALINOR_SERVER_BIN_PATH must be defined for WP-H5 Row 1 CLI verification");
#endif
}

// ===========================================================================
// Matrix Row 2: Missing / Unreadable / Corrupt / Truncated GGUF
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 2: Missing, Corrupt & Truncated GGUF Diagnostics") {
    const auto tmp = make_temp_dir("row2_gguf");
    const auto missing_path  = tmp / "does_not_exist_model.gguf";
    const auto bad_magic     = tmp / "bad_magic_model.gguf";
    const auto truncated_pth = tmp / "truncated_tensors.gguf";

    // Corrupt magic (32 bytes, wrong 4-byte magic)
    std::vector<uint8_t> magic_bytes(32u, 0u);
    magic_bytes[0] = 'B';
    magic_bytes[1] = 'A';
    magic_bytes[2] = 'D';
    magic_bytes[3] = '!';
    write_bytes_file(bad_magic, magic_bytes);

    // Truncated GGUF (valid 24-byte v3 header claiming 5 tensors, 0 KVs, truncated at byte offset 24)
    std::vector<uint8_t> trunc_bytes(24u, 0u);
    trunc_bytes[0] = 'G';
    trunc_bytes[1] = 'G';
    trunc_bytes[2] = 'U';
    trunc_bytes[3] = 'F';
    trunc_bytes[4] = 3u; // version = 3
    trunc_bytes[8] = 5u; // n_tensors = 5
    write_bytes_file(truncated_pth, trunc_bytes);

    // Direct GGUF parser asserts full path + exact byte offset on corrupt/truncated files
    {
        auto r_miss = core::read_gguf_summary(missing_path);
        REQUIRE_FALSE(r_miss.ok());
        CHECK(r_miss.error_code() == core::ErrorCode::NotFound);
        CHECK(r_miss.status().message.find(missing_path.filename().string()) != std::string::npos);

        auto r_magic = core::read_gguf_summary(bad_magic);
        REQUIRE_FALSE(r_magic.ok());
        CHECK(r_magic.error_code() == core::ErrorCode::CorruptFormat);
        CHECK(r_magic.status().message.find("byte offset 0") != std::string::npos);
        CHECK(r_magic.status().message.find(bad_magic.filename().string()) != std::string::npos);

        auto r_trunc = core::read_gguf_summary(truncated_pth);
        REQUIRE_FALSE(r_trunc.ok());
        CHECK(r_trunc.error_code() == core::ErrorCode::CorruptFormat);
        CHECK(r_trunc.status().message.find("byte offset 24") != std::string::npos);
        CHECK(r_trunc.status().message.find(truncated_pth.filename().string()) != std::string::npos);
    }

#if defined(VALINOR_SERVER_BIN_PATH)
    // Startup CLI exit 1 + flushed stderr diagnostic with path & byte offset
    {
        const auto r1 = run_server_cli(tmp, "miss_gguf", "--valinor-auto-dry-run -m \"" + missing_path.string() + "\"");
        CHECK(r1.exit_code == 1);
        assert_actionable_diagnostic_line(r1.stderr_text, "[valinor-server] ERROR [gguf]");
        CHECK(r1.stderr_text.find("does_not_exist_model.gguf") != std::string::npos);

        const auto r2 = run_server_cli(tmp, "trunc_gguf", "--valinor-auto-dry-run -m \"" + truncated_pth.string() + "\"");
        CHECK(r2.exit_code == 1);
        assert_actionable_diagnostic_line(r2.stderr_text, "[valinor-server] ERROR [gguf]");
        CHECK(r2.stderr_text.find("truncated_tensors.gguf") != std::string::npos);
        CHECK(r2.stderr_text.find("byte offset 24") != std::string::npos);
    }
#endif

    // Hot-swap HTTP 404 (missing) & HTTP 400 (corrupt/truncated) with flushed diagnostics
    {
        core::ScopedDiagnosticCapture cap;
        DiagServerOpts sopts{};
        sopts.start_unloaded = true;
        sopts.model_loader = [](const ModelLoadSpec& spec) -> core::Result<LoadedModelBundle> {
            auto r = core::read_gguf_summary(std::filesystem::path(spec.model_path));
            if (!r.ok()) {
                return r.status();
            }
            return core::Status::Error(core::ErrorCode::InternalError, "unexpected");
        };
        auto srv = start_diag_server("row2_hotswap", sopts);
        httplib::Client cli("127.0.0.1", srv->port);

        auto r_404 = cli.Post("/api/models/load", nlohmann::json{{"model", missing_path.string()}}.dump(), "application/json");
        REQUIRE(r_404 != nullptr);
        CHECK(r_404->status == 404);

        auto r_400 = cli.Post("/api/models/load", nlohmann::json{{"model", truncated_pth.string()}}.dump(), "application/json");
        REQUIRE(r_400 != nullptr);
        CHECK(r_400->status == 400);

        const std::string logs = join_lines(cap.lines());
        assert_actionable_diagnostic_line(logs, "[valinor-server] ERROR [hot-swap]");
        CHECK(logs.find("does_not_exist_model.gguf") != std::string::npos);
        CHECK(logs.find("truncated_tensors.gguf") != std::string::npos);
        CHECK(logs.find("byte offset 24") != std::string::npos);
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}

// ===========================================================================
// Matrix Row 3: Unsupported Architecture or Dropped Legacy Quant
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 3: Unsupported Arch & Dropped Legacy Quant") {
    const auto hw = make_gpu_hw("AMD Radeon RX 7900 XT", core::GpuArch::Gfx11, 110000u, 20480u, 19800u, 0u);

    // 3a. Unsupported architecture -> exact arch + supported alternatives + Classic hint + Fix:
    {
        core::AutopilotInput inp{};
        inp.hw                 = hw;
        inp.model              = make_muse_summary();
        inp.model.architecture = "exotic_arch_v9";
        const auto plan = core::plan_autopilot(inp);
        CHECK_FALSE(plan.supported);
        CHECK(plan.reject_reason.find("exotic_arch_v9") != std::string::npos);
        CHECK(plan.reject_reason.find("muse-glimmer") != std::string::npos);
        CHECK(plan.reject_reason.find("Valinor Classic") != std::string::npos);
        CHECK(plan.reject_reason.find("Fix:") != std::string::npos);

        // Also check ModelRegistry direct error (used when --valinor-auto off)
        auto reg_res = engine::ModelRegistry::global().create_for_architecture("exotic_arch_v9");
        REQUIRE_FALSE(reg_res.ok());
        CHECK(reg_res.error_code() == core::ErrorCode::UnsupportedFormat);
        CHECK(reg_res.status().message.find("exotic_arch_v9") != std::string::npos);
        CHECK(reg_res.status().message.find("Valinor Classic") != std::string::npos);
    }

    // 3b. Dropped legacy quant -> exact quant name + Tier-A alternatives + Classic hint + Fix:
    {
        core::AutopilotInput inp{};
        inp.hw                          = hw;
        inp.model                       = make_muse_summary();
        inp.model.dropped_legacy_quants = {core::GgufQuantType::TQ1_0, core::GgufQuantType::F64};
        const auto plan = core::plan_autopilot(inp);
        CHECK_FALSE(plan.supported);
        CHECK(plan.reject_reason.find("TQ1_0") != std::string::npos);
        CHECK(plan.reject_reason.find("F64") != std::string::npos);
        CHECK(plan.reject_reason.find("Q4_K_M") != std::string::npos);
        CHECK(plan.reject_reason.find("Valinor Classic") != std::string::npos);
        CHECK(plan.reject_reason.find("Fix:") != std::string::npos);
    }

    // 3c. Hot-swap returns HTTP 400 + flushed diagnostic
    {
        core::ScopedDiagnosticCapture cap;
        DiagServerOpts sopts{};
        sopts.start_unloaded = true;
        sopts.model_loader = [](const ModelLoadSpec&) -> core::Result<LoadedModelBundle> {
            return engine::ModelRegistry::global().create_for_architecture("exotic_arch_v9").status();
        };
        auto srv = start_diag_server("row3_hotswap", sopts);
        httplib::Client cli("127.0.0.1", srv->port);
        auto res = cli.Post("/api/models/load", R"({"model":"/models/exotic.gguf"})", "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 400);
        const std::string logs = join_lines(cap.lines());
        assert_actionable_diagnostic_line(logs, "[valinor-server] ERROR [hot-swap]");
        CHECK(logs.find("exotic_arch_v9") != std::string::npos);
        CHECK(logs.find("Valinor Classic") != std::string::npos);
    }
}

// ===========================================================================
// Matrix Row 4: GPU Probe Failure / /dev/dri Permission / Busy GPU / RDNA 2
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 4: GPU Probe, /dev/dri Permission, Busy GPU & RDNA 2") {
    const auto model = make_muse_summary();

    // 4a. /dev/dri/renderD128 permission denied
    {
        core::AutopilotInput inp{};
        inp.hw    = make_gpu_hw("AMD Radeon RX 7900 XTX", core::GpuArch::Gfx11, 110000u, 24576u, 24000u, 0u, false, 128);
        inp.model = model;
        const auto plan = core::plan_autopilot(inp);
        CHECK_FALSE(plan.supported);
        CHECK(plan.reject_reason.find("/dev/dri/renderD128") != std::string::npos);
        CHECK(plan.reject_reason.find("RX 7900 XTX") != std::string::npos);
        CHECK(plan.reject_reason.find("chmod") != std::string::npos);
        CHECK(plan.reject_reason.find("LXC") != std::string::npos);
        CHECK(plan.reject_reason.find("Fix:") != std::string::npos);
    }

    // 4b. Busy GPU (free vs total VRAM + actionable fix)
    {
        core::AutopilotInput inp{};
        inp.hw    = make_gpu_hw("AMD Radeon RX 7900 XT", core::GpuArch::Gfx11, 110000u, 20480u, 512u, 0u, true, 128);
        inp.model = model;
        const auto plan = core::plan_autopilot(inp);
        CHECK_FALSE(plan.supported);
        CHECK(plan.reject_reason.find("RX 7900 XT") != std::string::npos);
        CHECK(plan.reject_reason.find("512/20480 MiB") != std::string::npos);
        CHECK(plan.reject_reason.find("--ignore-busy") != std::string::npos);
        CHECK(plan.reject_reason.find("Fix:") != std::string::npos);
    }

    // 4c. RDNA 2 only -> device name + RDNA 2 + Valinor Classic fix
    {
        core::AutopilotInput inp{};
        inp.hw    = make_gpu_hw("AMD Radeon RX 6900 XT", core::GpuArch::Gfx103, 100300u, 16384u, 16000u, 0u, true, 128);
        inp.model = model;
        const auto plan = core::plan_autopilot(inp);
        CHECK_FALSE(plan.supported);
        CHECK(plan.reject_reason.find("RX 6900 XT") != std::string::npos);
        CHECK(plan.reject_reason.find("RDNA 2") != std::string::npos);
        CHECK(plan.reject_reason.find("Valinor Classic") != std::string::npos);
        CHECK(plan.reject_reason.find("Fix:") != std::string::npos);
    }

    // 4d. FaultInjector kFaultHwProbeFail triggers RealHwProbe failure cleanly
    {
        core::ScopedFault sf(
            core::kFaultHwProbeFail,
            core::Status::Error(core::ErrorCode::PermissionDenied, "/dev/kfd permission denied (EACCES)"));
        core::RealEnvProvider env;
        core::RealHwProbe     probe;
        auto res = probe.probe(env);
        REQUIRE_FALSE(res.ok());
        CHECK(res.status().message.find("/dev/kfd") != std::string::npos);
    }
}

// ===========================================================================
// Matrix Row 5: VRAM OOM / Local VRAM Guard / WDDM Spill Block
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 5: VRAM OOM, Local VRAM Guard & HTTP 507 Hot-Swap") {
    // 5a. Autopilot OOM guard on 8 GiB RX 7600 -> GPU N (Name) + required vs budget + zone breakdown + CLI knobs
    {
        core::AutopilotInput inp{};
        inp.hw    = make_gpu_hw("AMD Radeon RX 7600", core::GpuArch::Gfx11, 110200u, 8192u, 7680u, 7400u, true, 128, true, true);
        inp.model = make_muse_summary(18ull * 1024ull * 1024ull * 1024ull);
        const auto plan = core::plan_autopilot(inp);
        CHECK_FALSE(plan.supported);
        CHECK(plan.reject_reason.find("GPU 0 (AMD Radeon RX 7600)") != std::string::npos);
        CHECK(plan.reject_reason.find("MiB vs") != std::string::npos);
        CHECK(plan.reject_reason.find("Weights=") != std::string::npos);
        CHECK(plan.reject_reason.find("KV=") != std::string::npos);
        CHECK(plan.reject_reason.find("Scratch=") != std::string::npos);
        CHECK(plan.reject_reason.find("Draft=") != std::string::npos);
        CHECK(plan.reject_reason.find("Vision=") != std::string::npos);
        CHECK(plan.reject_reason.find("--dense-host-stream") != std::string::npos);
        CHECK(plan.reject_reason.find("Fix:") != std::string::npos);
    }

    // 5b. Hot-swap Local VRAM guard WDDM spill block -> HTTP 507 + flushed diagnostic
    {
        core::ScopedDiagnosticCapture cap;
        DiagServerOpts sopts{};
        sopts.start_unloaded = true;
        sopts.model_loader = [](const ModelLoadSpec&) -> core::Result<LoadedModelBundle> {
            return core::Status::Error(
                core::ErrorCode::OutOfMemory,
                "Local VRAM guard: GPU 0 (AMD Radeon RX 9070 XT) required=17840 MiB budget=15360 MiB "
                "(Weights=14900 + KV=1640 + Scratch=512 + Draft+Vision=788 MiB); "
                "refusing to spill into WDDM Shared system memory; Fix: enable --dense-host-stream or lower --ctx-size");
        };
        auto srv = start_diag_server("row5_vram_507", sopts);
        httplib::Client cli("127.0.0.1", srv->port);
        auto res = cli.Post("/api/models/load", R"({"model":"/models/huge-30b.gguf"})", "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 507);

        const std::string logs = join_lines(cap.lines());
        assert_actionable_diagnostic_line(logs, "[valinor-server] ERROR [hot-swap]");
        CHECK(logs.find("17840 MiB") != std::string::npos);
        CHECK(logs.find("15360 MiB") != std::string::npos);
        CHECK(logs.find("RX 9070 XT") != std::string::npos);
        CHECK(logs.find("Weights=14900") != std::string::npos);
        CHECK(logs.find("--dense-host-stream") != std::string::npos);
    }
}

// ===========================================================================
// Matrix Row 6: Vision / Drafter Fallback or Load Failure
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 6: Vision & Drafter Fallback Warnings and Load Errors") {
    // 6a. ScopedVisionLeaseGuard falls back to CPU ViT when GPU DynamicPool lease OOMs -> flushed WARN
    {
        core::ScopedDiagnosticCapture cap;
        FailingVisionLeaseEncoder enc;
        engine::runtime::VramArena dummy_arena;
        ScopedVisionLeaseGuard guard(&enc, nullptr, &dummy_arena, nullptr, {});
        CHECK_FALSE(guard.acquired_gpu_lease());
        const std::string logs = join_lines(cap.lines());
        assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [vision]");
        CHECK(logs.find("512 MiB") != std::string::npos);
        CHECK(logs.find("64 MiB") != std::string::npos);
        CHECK(logs.find("cpu_vit") != std::string::npos);
    }

    // 6b. Autopilot disables drafter on tight VRAM -> actionable warning with MiB numbers
    {
        core::AutopilotInput inp{};
        inp.hw = make_gpu_hw("AMD Radeon RX 9070 XT", core::GpuArch::Gfx12, 120100u, 16384u, 15200u, 15000u, true, 128, true, true);
        inp.model = make_muse_summary(14ull * 1024ull * 1024ull * 1024ull);
        core::GgufModelSummary dr{};
        dr.architecture       = "dflash2";
        dr.draft_kind         = core::DraftKind::DFlash2;
        dr.block_count        = 5u;
        dr.total_tensor_bytes = 2200ull * 1024ull * 1024ull;
        inp.drafter           = dr;
        inp.overrides.dense_host_stream = false;
        const auto plan = core::plan_autopilot(inp);
        REQUIRE(plan.supported);
        CHECK(plan.draft_kind == core::DraftKind::None);
        bool saw_draft_warn = false;
        for (const auto& w : plan.warnings) {
            if (w.find("Drafter disabled") != std::string::npos && w.find("MiB") != std::string::npos) {
                saw_draft_warn = true;
            }
        }
        CHECK(saw_draft_warn);
    }

    // 6c. Image request when no --mmproj loaded -> HTTP 400 + flushed ERROR [vision]
    {
        core::ScopedDiagnosticCapture cap;
        auto srv = start_diag_server("row6_no_mmproj");
        httplib::Client cli("127.0.0.1", srv->port);
        // Tiny valid 1x1 PNG base64
        const std::string body = nlohmann::json{
            {"model", "Mock-Muse-Diag"},
            {"messages", nlohmann::json::array({
                {
                    {"role", "user"},
                    {"content", nlohmann::json::array({
                        {{"type", "text"}, {"text", "describe"}},
                        {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}}}},
                    })},
                },
            })},
        }.dump();
        auto res = cli.Post("/v1/chat/completions", body, "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 400);
        const std::string logs = join_lines(cap.lines());
        assert_actionable_diagnostic_line(logs, "[valinor-server] ERROR [vision]");
        CHECK(logs.find("--mmproj") != std::string::npos);
    }
}

// ===========================================================================
// Matrix Row 7: KV / SWA Physical Block Pool Exhaustion (HTTP 503 Retryable)
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 7: KV / SWA Block Pool Exhaustion -> Retryable HTTP 503") {
    // 7a. PagedKvManager reports exact blocks_used/blocks_total, swa_window, and CLI remediation
    {
        engine::kv::PagedKvConfig kcfg{};
        kcfg.n_layers          = 4u;
        kcfg.n_head_kv         = 2u;
        kcfg.head_dim          = 64u;
        kcfg.swa_window        = 32u;
        kcfg.layer_is_swa      = {true, true, true, false};
        kcfg.total_full_blocks = 2u;
        kcfg.total_swa_blocks  = kcfg.swa_ring_blocks();
        auto mgr_res = engine::kv::PagedKvManager::create(kcfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();
        REQUIRE(mgr.acquire_block().ok());
        REQUIRE(mgr.acquire_block().ok());
        auto ex = mgr.acquire_block();
        REQUIRE_FALSE(ex.ok());
        CHECK(ex.error_code() == core::ErrorCode::OutOfMemory);
        CHECK(ex.status().message.find("blocks_used=2/2") != std::string::npos);
        CHECK(ex.status().message.find("swa_window=32") != std::string::npos);
        CHECK(ex.status().message.find("--ctx-size") != std::string::npos);
        CHECK(ex.status().message.find("--parallel") != std::string::npos);
    }

    // 7b. Loopback HTTP 503 with retryable JSON + Retry-After + flushed ERROR [kv-pool]
    {
        core::ScopedDiagnosticCapture cap;
        auto srv = start_diag_server("row7_kv_exhaust");
        srv->runner_raw->set_swa_window(4096u);
        srv->runner_raw->set_kv_block_override(256u, 256u, 0u);
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::OutOfMemory);

        httplib::Client cli("127.0.0.1", srv->port);
        auto res = cli.Post(
            "/v1/completions",
            R"({"model":"Mock-Muse-Diag","prompt":"hello world","max_tokens":8})",
            "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 503);
        CHECK(res->has_header("Retry-After"));
        const auto j = nlohmann::json::parse(res->body);
        CHECK(j["error"]["retryable"] == true);

        const std::string logs = join_lines(cap.lines());
        assert_actionable_diagnostic_line(logs, "[valinor-server] ERROR [kv-pool]");
        CHECK(logs.find("active_slots=") != std::string::npos);
        CHECK(logs.find("n_kv=") != std::string::npos);
        CHECK(logs.find("blocks_used=256/256") != std::string::npos);
        CHECK(logs.find("swa_window=4096") != std::string::npos);
        CHECK(logs.find("--ctx-size") != std::string::npos);
        CHECK(logs.find("--parallel") != std::string::npos);
    }
}

// ===========================================================================
// Matrix Row 8: Prompt Exceeds n_ctx (HTTP 400 context_length_exceeded)
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 8: Prompt Exceeds n_ctx -> HTTP 400 context_length_exceeded") {
    core::ScopedDiagnosticCapture cap;
    DiagServerOpts sopts{};
    sopts.max_ctx = 32u;
    auto srv = start_diag_server("row8_ctx_overflow", sopts);

    std::string long_prompt;
    for (int i = 0; i < 80; ++i) {
        long_prompt += "token ";
    }
    httplib::Client cli("127.0.0.1", srv->port);
    auto res = cli.Post(
        "/v1/completions",
        nlohmann::json{{"model", "Mock-Muse-Diag"}, {"prompt", long_prompt}, {"max_tokens", 4}}.dump(),
        "application/json");
    REQUIRE(res != nullptr);
    CHECK(res->status == 400);
    const auto j = nlohmann::json::parse(res->body);
    CHECK(j["error"]["type"] == "context_length_exceeded");
    CHECK(j["error"]["code"] == "context_length_exceeded");

    const std::string logs = join_lines(cap.lines());
    assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [context]");
    CHECK(logs.find("prompt_tokens=") != std::string::npos);
    CHECK(logs.find("max_ctx=32") != std::string::npos);
    CHECK(logs.find("-c") != std::string::npos);
}

// ===========================================================================
// Matrix Row 9: Auth Failure / API Key File Error / Quota Exceeded (0 Leaked Secrets!)
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 9: Auth, Key File Error & Quota (Zero Leaked Secrets)") {
    constexpr std::string_view kRealSecret  = "sk-secret-do-not-leak-99999";
    constexpr std::string_view kWrongSecret = "sk-secret-do-not-leak-99999-bad";

    core::ScopedDiagnosticCapture cap;
    DiagServerOpts sopts{};
    sopts.key_file_content =
        "alice:" + std::string(kRealSecret) + " # rpm=1 max_concurrent=1\n";
    auto srv = start_diag_server("row9_auth_quota", sopts);
    srv->runner_raw->set_scripted_tokens({65, 66, srv->runner_raw->spec().eos_token_id});

    httplib::Client cli("127.0.0.1", srv->port);

    // 9a. Wrong Bearer token -> HTTP 401 + flushed WARN [auth] + ZERO secret leakage!
    {
        httplib::Headers hdrs = {{"Authorization", "Bearer " + std::string(kWrongSecret)}};
        auto res = cli.Post(
            "/v1/completions", hdrs,
            R"({"model":"Mock-Muse-Diag","prompt":"hi","max_tokens":4})",
            "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 401);
        CHECK(res->body.find(kWrongSecret) == std::string::npos);
        CHECK(res->body.find(kRealSecret) == std::string::npos);
    }

    // 9b. Valid key succeeds once, then 2nd call hits rpm=1 quota -> HTTP 429 + flushed WARN [auth-quota]!
    {
        httplib::Headers hdrs = {{"Authorization", "Bearer " + std::string(kRealSecret)}};
        auto ok_res = cli.Post(
            "/v1/completions", hdrs,
            R"({"model":"Mock-Muse-Diag","prompt":"hi","max_tokens":4})",
            "application/json");
        REQUIRE(ok_res != nullptr);
        CHECK(ok_res->status == 200);

        auto lim_res = cli.Post(
            "/v1/completions", hdrs,
            R"({"model":"Mock-Muse-Diag","prompt":"hi again","max_tokens":4})",
            "application/json");
        REQUIRE(lim_res != nullptr);
        CHECK(lim_res->status == 429);
        CHECK(lim_res->has_header("Retry-After"));
        CHECK(lim_res->body.find(kRealSecret) == std::string::npos);
    }

    // 9c. Delete key file to trigger hot-reload error -> flushed WARN [auth] with file path + retains keys!
    {
        std::error_code ec;
        std::filesystem::remove(srv->key_file, ec);
        httplib::Headers hdrs = {{"x-api-key", std::string(kWrongSecret)}};
        auto res = cli.Get("/v1/models", hdrs);
        REQUIRE(res != nullptr);
        CHECK(res->status == 401);
    }

    const std::string logs = join_lines(cap.lines());
    assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [auth]");
    assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [auth-quota]");
    CHECK(logs.find("[REDACTED]") != std::string::npos);
    CHECK(logs.find("key_name=alice") != std::string::npos);
    CHECK(logs.find("1 req/min") != std::string::npos);
    CHECK(logs.find("api-keys.txt") != std::string::npos);
    // CRITICAL SECURITY ASSERTION: zero raw secrets anywhere in logs!
    CHECK(logs.find(kRealSecret) == std::string::npos);
    CHECK(logs.find(kWrongSecret) == std::string::npos);
}

// ===========================================================================
// Matrix Row 10: Malformed JSON / Bad Chat Template / XGrammar Failure
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 10: Malformed JSON, Bad Chat Template & XGrammar Failure") {
    core::ScopedDiagnosticCapture cap;

    // 10a. Malformed JSON & invalid query params + invalid XGrammar schema
    {
        auto srv = start_diag_server("row10_json_xgrammar");
        httplib::Client cli("127.0.0.1", srv->port);

        auto r_json = cli.Post("/v1/chat/completions", "{not valid json!!", "application/json");
        REQUIRE(r_json != nullptr);
        CHECK(r_json->status == 400);

        auto r_q = cli.Get("/api/requests?limit=abc&before=nan_val");
        REQUIRE(r_q != nullptr);
        CHECK(r_q->status == 200);

        // Invalid JSON schema triggers XGrammar compile failure (type=invalid_type_xyz)
        const std::string bad_schema = nlohmann::json{
            {"model", "Mock-Muse-Diag"},
            {"prompt", "hi"},
            {"max_tokens", 8},
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "broken"},
                    {"schema", {{"type", "not_a_real_json_schema_type_xyz"}}},
                }},
            }},
        }.dump();
        auto r_xg = cli.Post("/v1/completions", bad_schema, "application/json");
        REQUIRE(r_xg != nullptr);
        CHECK(r_xg->status == 400);
    }

    // 10b. Runtime chat template render failure (template explicitly calls raise_exception)
    {
        DiagServerOpts sopts{};
        sopts.custom_chat_template = "{{ raise_exception('invalid role sequence in test template') }}";
        auto srv = start_diag_server("row10_bad_tmpl", sopts);
        httplib::Client cli("127.0.0.1", srv->port);
        auto r_tmpl = cli.Post(
            "/v1/chat/completions",
            R"({"model":"Mock-Muse-Diag","messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        REQUIRE(r_tmpl != nullptr);
        CHECK(r_tmpl->status == 400);
    }

    const std::string logs = join_lines(cap.lines());
    assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [http-json]");
    assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [http]");
    assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [xgrammar]");
    assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [chat-template]");
    CHECK(logs.find("fallback=none") != std::string::npos);
    CHECK(logs.find("request_id=") != std::string::npos);
    CHECK(logs.find("slot=") != std::string::npos);
}

// ===========================================================================
// Matrix Row 11: HIP Runtime Error / GPU TDR / Device Lost (Symbolic Name + String!)
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 11: HIP Runtime Error / TDR -> Symbolic Error + HTTP 500") {
    core::ScopedDiagnosticCapture cap;

    // 11a. Direct HIP diagnostic emission
    const auto rec = core::format_hip_diagnostic(
        "engine",
        "paged_attention_decode_kernel",
        0,
        "hipErrorLaunchFailure",
        "unspecified launch failure");
    const std::string hip_line = core::emit_diagnostic(rec);
    assert_actionable_diagnostic_line(hip_line, "[valinor-engine] ERROR [hip]");
    CHECK(hip_line.find("hipErrorLaunchFailure") != std::string::npos);
    CHECK(hip_line.find("unspecified launch failure") != std::string::npos);
    CHECK(hip_line.find("paged_attention_decode_kernel") != std::string::npos);
    CHECK(hip_line.find("GPU 0") != std::string::npos);

    // 11b. HTTP 500 server error when inference fails with GPU/HIP runtime error
    auto srv = start_diag_server("row11_hip_500");
    srv->runner_raw->set_fail_prefill(true, core::ErrorCode::InternalError);

    httplib::Client cli("127.0.0.1", srv->port);
    auto res = cli.Post(
        "/v1/completions",
        R"({"model":"Mock-Muse-Diag","prompt":"trigger runtime error","max_tokens":4})",
        "application/json");
    REQUIRE(res != nullptr);
    CHECK(res->status == 500);

    const std::string logs = join_lines(cap.lines());
    assert_actionable_diagnostic_line(logs, "[valinor-server] ERROR [inference]");
    assert_actionable_diagnostic_line(logs, "[valinor-server] ERROR [http]");
    CHECK(logs.find("http_status=500") != std::string::npos);
}

// ===========================================================================
// Matrix Row 12: Disk KV Cache I/O Error / Disk Full / Corrupt .valkv (Non-Fatal WARN!)
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 12: Disk KV Cache Corrupt .valkv & Disk-Full WARN (Non-Fatal)") {
    const auto tmp = make_temp_dir("row12_disk_cache");
    const auto disk_dir = tmp / "kv-cache";
    const auto learned_file = tmp / "learned-prefixes.json";
    std::filesystem::create_directories(disk_dir);

    // Plant corrupt .valkv file + malformed learned-prefixes.json
    const auto corrupt_valkv = disk_dir / "deadbeef_corrupt.valkv";
    write_bytes_file(corrupt_valkv, std::vector<uint8_t>{'V', 'A', 'L', 'K', 0xFF, 0x00, 0x01, 0x02});
    write_text_file(learned_file, "{corrupt json!!!");

    core::ScopedDiagnosticCapture cap;

    ConversationCacheConfig ccfg{};
    ccfg.ram_budget_bytes        = 4ull << 20u;
    ccfg.disk_enabled            = true;
    ccfg.disk_budget_bytes       = 16ull << 20u;
    ccfg.disk_dir                = disk_dir;
    ccfg.prompt_learn_enabled    = true;
    ccfg.learned_prefixes_path   = learned_file;
    auto cache_mgr = std::make_shared<ConversationCacheManager>(ccfg);

    DiagServerOpts sopts{};
    sopts.conversation_cache = cache_mgr;
    auto srv = start_diag_server("row12_server", sopts);
    srv->runner_raw->set_scripted_tokens({65, 66, srv->runner_raw->spec().eos_token_id});

    // Startup scan skips corrupt .valkv & malformed learned-prefixes.json with WARN (non-fatal!)
    const auto fp = srv->runner_raw->kv_cache_fingerprint();
    REQUIRE(cache_mgr->initialize(fp).ok());
    CHECK(cache_mgr->stats().disk_corrupt_skipped_total >= 1u);

    // Inject disk-full write failure during snapshot parking -> WARN (non-fatal!)
    {
        engine::kv::KvPrefixSnapshot snap{};
        snap.fingerprint     = fp;
        snap.tokens          = std::vector<int32_t>(16u, 42);
        snap.num_full_blocks = 1u;
        snap.rank_payloads.push_back(std::vector<uint8_t>(64u, 0x5Au));

        core::ScopedFault sf(
            core::kFaultIoWriteFail,
            core::Status::Error(core::ErrorCode::IoError, "ENOSPC: No space left on device"),
            /*always=*/true);
        cache_mgr->park_snapshot(std::move(snap), /*pinned=*/true);
        (void)cache_mgr->flush_disk(1000u);
    }

    // Server MUST keep serving HTTP 200 after all disk cache warnings!
    httplib::Client cli("127.0.0.1", srv->port);
    auto res = cli.Post(
        "/v1/completions",
        R"({"model":"Mock-Muse-Diag","prompt":"still serving","max_tokens":4})",
        "application/json");
    REQUIRE(res != nullptr);
    CHECK(res->status == 200);

    const std::string logs = join_lines(cap.lines());
    assert_actionable_diagnostic_line(logs, "[valinor-server] WARN [disk-cache]");
    CHECK(logs.find("deadbeef_corrupt.valkv") != std::string::npos);
    CHECK(logs.find("learned-prefixes.json") != std::string::npos);
    CHECK(logs.find("ENOSPC") != std::string::npos);
    CHECK(logs.find("free_disk=") != std::string::npos);
    CHECK(logs.find("server continues serving") != std::string::npos);

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}

// ===========================================================================
// Matrix Row 13: Hot-Swap Load Failure (/api/models/load) -> Prior State Confirmed
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 13: Hot-Swap Failure Confirms Prior Model State") {
    core::ScopedDiagnosticCapture cap;

    DiagServerOpts sopts{};
    sopts.model_loader = [](const ModelLoadSpec& spec) -> core::Result<LoadedModelBundle> {
        if (spec.model_path.find("oom") != std::string::npos) {
            return core::Status::Error(core::ErrorCode::OutOfMemory, "mock hot-swap OOM (19000 MiB > 15360 MiB)");
        }
        return core::Status::Error(core::ErrorCode::InternalError, "mock hot-swap internal failure");
    };
    auto srv = start_diag_server("row13_hotswap", sopts);
    httplib::Client cli("127.0.0.1", srv->port);

    // 13a. Invalid payload -> HTTP 400 + confirms prior model RETAINED!
    {
        auto res = cli.Post("/api/models/load", R"({"ctx":4096})", "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 400);
        CHECK(srv->scheduler->is_model_loaded());
        CHECK(res->body.find("prior_model_state=retained") != std::string::npos);
    }

    // 13b. Loader failure after unloading prior model -> HTTP 500 + confirms prior model UNLOADED!
    {
        auto res = cli.Post("/api/models/load", R"({"model":"/models/broken.gguf"})", "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 500);
        CHECK_FALSE(srv->scheduler->is_model_loaded());
        CHECK(res->body.find("prior_model_state=unloaded") != std::string::npos);
    }

    const std::string logs = join_lines(cap.lines());
    assert_actionable_diagnostic_line(logs, "[valinor-server] ERROR [hot-swap]");
    CHECK(logs.find("prior_model_state=retained") != std::string::npos);
    CHECK(logs.find("prior_model_state=unloaded") != std::string::npos);
}

// ===========================================================================
// Matrix Row 14: Client Disconnect / Request Cancellation -> Clean Slot Release
// ===========================================================================
TEST_CASE("WP-H5 Matrix Row 14: Client Cancellation -> Concise Log & Zero Leaked KV Blocks") {
    core::ScopedDiagnosticCapture cap;
    auto srv = start_diag_server("row14_cancel");
    srv->runner_raw->set_step_delay_ms(20u);
    srv->runner_raw->set_scripted_tokens({65, 66, 67, 68, 69, 70, 71, 72, 73, 74});

    // Submit a streaming job directly to scheduler and cancel after first token arrives
    InferenceRequest ireq{};
    ireq.protocol   = ApiProtocol::OpenAiCompletions;
    ireq.model      = "Mock-Muse-Diag";
    ireq.raw_prompt = "count slowly";
    ireq.max_tokens = 32u;
    ireq.stream     = true;

    auto handle = srv->scheduler->submit(std::move(ireq));
    StreamEvent ev{};
    REQUIRE(handle.pop_event(ev));
    CHECK(ev.kind == StreamEvent::Kind::Delta);
    handle.cancel();

    // Wait briefly for scheduler worker to reap cancelled slot and release KV sequence
    for (int i = 0; i < 100 && srv->scheduler->metrics_snapshot().active_slots > 0u; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv->scheduler->metrics_snapshot().active_slots == 0u);
    CHECK(srv->runner_raw->free_seq_calls.load() >= 1u);

    // Verify server stays healthy and serves the next request cleanly
    srv->runner_raw->set_step_delay_ms(0u);
    srv->runner_raw->set_scripted_tokens({65, srv->runner_raw->spec().eos_token_id});
    httplib::Client cli("127.0.0.1", srv->port);
    auto ok_res = cli.Post(
        "/v1/completions",
        R"({"model":"Mock-Muse-Diag","prompt":"after cancel","max_tokens":4})",
        "application/json");
    REQUIRE(ok_res != nullptr);
    CHECK(ok_res->status == 200);

    const std::string logs = join_lines(cap.lines());
    CHECK(logs.find("[valinor-server] INFO [slot]") != std::string::npos);
    CHECK(logs.find("slot=") != std::string::npos);
    CHECK(logs.find("phase=") != std::string::npos);
    CHECK(logs.find("prompt_processed=") != std::string::npos);
    CHECK(logs.find("generated_tokens=") != std::string::npos);
}

TEST_CASE("SEH Win32 Exception Name Lookup Helper") {
    CHECK(core::format_win32_exception_name(0xC0000005u) == "STATUS_ACCESS_VIOLATION");
    CHECK(core::format_win32_exception_name(0xC00000FDu) == "STATUS_STACK_OVERFLOW");
    CHECK(core::format_win32_exception_name(0xC000001Du) == "STATUS_ILLEGAL_INSTRUCTION");
    CHECK(core::format_win32_exception_name(0xC0000094u) == "STATUS_INTEGER_DIVIDE_BY_ZERO");
    CHECK(core::format_win32_exception_name(0xC0000006u) == "STATUS_IN_PAGE_ERROR");
    CHECK(core::format_win32_exception_name(0xC0000374u) == "STATUS_HEAP_CORRUPTION");
    CHECK(core::format_win32_exception_name(0xC0000409u) == "STATUS_STACK_BUFFER_OVERRUN");
    CHECK(core::format_win32_exception_name(0xDEADBEEFu) == "UNKNOWN_EXCEPTION");
}

#if defined(VALINOR_ENGINE_BIN_PATH)
TEST_CASE("Round 1 F-DIAG-02: valinor-engine invalid numeric CLI flags exit cleanly with code 2 (never terminate)") {
    const auto tmp = make_temp_dir("f_diag_02_engine_cli");
    const std::string bin(VALINOR_ENGINE_BIN_PATH);
    for (const auto& [tag, args] : std::vector<std::pair<std::string, std::string>>{
             {"bad_ctx", "--ctx-size abc"},
             {"overflow_tp", "--tp 99999999999999999999"},
             {"bad_temp", "--temp notanumber"},
         }) {
        const auto r = run_cli_binary(bin, tmp, tag, args);
        CHECK_MESSAGE(r.exit_code == 2, "tag=" << tag << " stderr=" << r.stderr_text);
        assert_actionable_diagnostic_line(r.stderr_text, "[valinor-engine] ERROR [cli]");
    }
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}
#endif
