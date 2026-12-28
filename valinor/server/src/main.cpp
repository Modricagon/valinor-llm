#include "valinor/core/autopilot.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/health_guard.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/log.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/conversation_cache.hpp"
#include "valinor/server/http_server.hpp"
#include "valinor/server/memd_client.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace valinor;

volatile std::sig_atomic_t g_stop_requested = 0;

void signal_handler(int) {
    g_stop_requested = 1;
}

struct ServerCliOptions {
    bool                  show_help             = false;
    bool                  auto_dry_run          = false;
    bool                  dry_run_json          = false;
    bool                  valinor_auto          = true;
    std::filesystem::path model_path;
    std::filesystem::path draft_path;
    std::string           host                  = "127.0.0.1";
    int                   port                  = 9931;
    std::optional<uint32_t> n_ctx;
    std::optional<uint32_t> n_ubatch;
    std::optional<engine::kernels::KvDtype> kv_k;
    std::optional<engine::kernels::KvDtype> kv_v;
    bool                  no_graphs             = false;
    std::optional<uint32_t> tp_world_size;
    uint32_t              tp_same_gpu           = 0u;
    std::string           api_key;
    std::filesystem::path api_key_file;
    bool                  enable_dev_reconfigure = false;
    std::optional<bool>   suffix_draft_override;
    std::optional<uint32_t> suffix_depth_override;
    uint32_t              spec_draft_n_max      = 15u;
    std::optional<bool>   ubatch_fit_nkv;
    std::optional<bool>   spec_skip_prefill_taps;
    std::optional<uint32_t> spec_prefill_evict;
    std::optional<bool>   dense_host_stream;
    std::optional<bool>   host_embed;
    std::optional<uint32_t> overflow_ffn_layers;
    engine::DenseStreamDecodeMode dense_stream_decode = engine::DenseStreamDecodeMode::Auto;
    uint32_t              loop_count            = 1u;
    bool                  no_webui              = true;
    std::optional<uint32_t> parallel_slots;
    std::optional<uint32_t> decode_deadline_ms;
    double                thermal_soft_c        = 88.0;
    double                thermal_hard_c        = 95.0;
    uint32_t              thermal_cooldown_ms   = 25u;
    bool                  no_health_guard       = false;
    bool                  profile_roofline      = false;
    std::filesystem::path config_dir;
    std::optional<int64_t> cache_ram_mib;
    std::optional<int64_t> cache_disk_mib;
    std::filesystem::path cache_disk_dir;
    bool                  prompt_learn          = true;
    uint32_t              prompt_learn_min_tokens = 256u;
    uint32_t              prompt_learn_min_hits   = 2u;
    uint32_t              prompt_learn_max_pinned = 8u;
};

void print_usage() {
    std::cout
        << "Valinor Native Multi-Protocol Inference Server (valinor-server)\n"
        << "Usage:\n"
        << "  valinor-server --valinor-auto-dry-run [--json] -m <model.gguf> [-md <draft.gguf>]\n"
        << "  valinor-server -m <model.gguf> [options]\n\n"
        << "Options:\n"
        << "  -m, --model <path>         Path to GGUF model file\n"
        << "  -md, --draft-model <path>  Optional DFlash2 drafter GGUF\n"
        << "  --host <addr>              Bind address (default: 127.0.0.1)\n"
        << "  --port <port>              Listen port (default: 9931)\n"
        << "  -c, --ctx-size <N>         Context window size\n"
        << "  --kv-k, -ctk <dtype>       K cache dtype: f16|fp8|q8|q6|q5|q4\n"
        << "  --kv-v, -ctv <dtype>       V cache dtype: f16|fp8|q8|q6|q5|q4\n"
        << "  --valinor-auto <on|off>    Enable or disable Autopilot (default: on)\n"
        << "  --valinor-auto-dry-run     Print Autopilot hardware/memory plan and exit\n"
        << "  --no-graphs                Disable static HIP Graph capture\n"
        << "  --tp <N>                   Physical N-GPU tensor parallel (1..N, overrides Autopilot)\n"
        << "  --tp-same-gpu [N]          Virtual N-rank TP on 1 GPU (default N=2)\n"
        << "  --api-key <key>            Require API key (Bearer or x-api-key)\n"
        << "  --api-key-file <path>      Live-watched file of named API keys\n"
        << "  --enable-dev-reconfigure   Enable GET/POST /dev/reconfigure control endpoint\n"
        << "  --suffix-draft             Enable always-on zero-VRAM suffix/n-gram drafter (default: on)\n"
        << "  --no-suffix-draft          Disable zero-VRAM suffix/n-gram drafter\n"
        << "  --suffix-depth <N>         Max suffix draft continuation tokens (0 = off, default: 8)\n"
        << "  --spec-draft-n-max <N>     Max speculative draft tree nodes (1..15, default: 15)\n"
        << "  --spec-skip-prefill-taps   Skip non-tail prefill drafter taps\n"
        << "  --no-spec-skip-prefill-taps Disable skipping non-tail prefill drafter taps\n"
        << "  --spec-prefill-evict <N>   Evict drafter lease during prefills >= N tokens\n"
        << "  --ubatch-fit-nkv           Fit prefill ubatch dynamically to live n_kv bucket\n"
        << "  --no-ubatch-fit-nkv        Disable dynamic n_kv-bucketed ubatch fitting\n"
        << "  --dense-host-stream        Enable DENSE_HOST_STREAM (0 MiB WDDM Shared spill)\n"
        << "  --no-dense-host-stream     Disable DENSE_HOST_STREAM (force ALL_VRAM)\n"
        << "  --host-embed               Place repacked token_embd.weight in GPU-mapped pinned host RAM\n"
        << "  --no-host-embed            Keep token_embd.weight in VRAM\n"
        << "  --overflow-ffn-layers <N>  Stream N interleaved overflow FFN layers from pinned host RAM\n"
        << "  --dense-stream-decode <m>  Decode streaming mode: auto | mapped | staged (default: auto)\n"
        << "  -b, --batch-size <N>       Max prefill chunk / batch size\n"
        << "  -ub, --ubatch-size <N>     Max prefill micro-batch size\n"
        << "  --loop-count <N>           Layer loop repetitions (default: 1)\n"
        << "  --no-webui                 Disable built-in web UI\n"
        << "  -np, --parallel <N>        Number of concurrent decode slots (1..32, default: 1)\n"
        << "  --decode-deadline-ms <ms>  Prefill/decode interleaving deadline budget (default: 50 when -np > 1)\n"
        << "  --thermal-soft-c <degC>    Thermal soft-throttle threshold in Celsius (default: 88)\n"
        << "  --thermal-hard-c <degC>    Thermal critical-throttle threshold in Celsius (default: 95)\n"
        << "  --thermal-cooldown-ms <ms> Cooldown pacing in Critical thermal/VRAM state (default: 25)\n"
        << "  --no-health-guard          Disable thermal/VRAM self-protection guardrails\n"
        << "  --profile-roofline         Enable live per-phase Roofline Profiler\n"
        << "  --config-dir <dir>         Override tuned-profiles config directory\n"
        << "  --cache-ram <MiB>          Host RAM KV cache budget in MiB (0 disables, auto-sized by Autopilot)\n"
        << "  --no-cache-ram             Disable Host RAM KV cache pool\n"
        << "  --cache-disk <MiB>         Persistent .valkv disk cache cap in MiB (default: 16384, <= 15% free disk)\n"
        << "  --no-cache-disk            Disable persistent .valkv disk conversation parking\n"
        << "  --cache-disk-dir <path>    Override .valkv disk cache directory (default: <data_dir>/kv-cache)\n"
        << "  --prompt-learn             Enable automatic shared system-prompt learning & pre-warm (default: on)\n"
        << "  --no-prompt-learn          Disable automatic system-prompt learning\n"
        << "  --prompt-learn-min-tokens <N> Minimum shared prefix tokens to learn (default: 256)\n"
        << "  --prompt-learn-min-hits <N>   Minimum shared prefix hits before pinning (default: 2)\n"
        << "  --prompt-learn-max-pinned <N> Maximum pinned learned prefixes per model (default: 8)\n";
}

bool parse_args(int argc, char** argv, ServerCliOptions& opts, std::vector<std::string>& raw_args, std::string& err) {
    raw_args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        raw_args.emplace_back(argv[i]);
    }

    auto require_next = [&](int& i, std::string_view flag) -> std::optional<std::string_view> {
        if (i + 1 >= argc) {
            err = "missing value for " + std::string(flag);
            return std::nullopt;
        }
        return std::string_view(argv[++i]);
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return true;
        } else if (arg == "-m" || arg == "--model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.model_path = std::filesystem::path(*v);
        } else if (arg == "-md" || arg == "--draft-model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.draft_path = std::filesystem::path(*v);
        } else if (arg == "--host") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.host = std::string(*v);
        } else if (arg == "--port") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.port = std::stoi(std::string(*v));
        } else if (arg == "-c" || arg == "--ctx-size" || arg == "--ctx") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.n_ctx = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "-b" || arg == "--batch-size" || arg == "-ub" || arg == "--ubatch-size") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.n_ubatch = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--kv-k" || arg == "-ctk" || arg == "--cache-type-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            const auto dt = engine::kernels::parse_kv_dtype(*v);
            if (!engine::kernels::is_valid_kv_dtype(dt)) {
                err = "invalid --kv-k dtype: " + std::string(*v);
                return false;
            }
            opts.kv_k = dt;
        } else if (arg == "--kv-v" || arg == "-ctv" || arg == "--cache-type-v") {
            auto v = require_next(i, arg);
            if (!v) return false;
            const auto dt = engine::kernels::parse_kv_dtype(*v);
            if (!engine::kernels::is_valid_kv_dtype(dt)) {
                err = "invalid --kv-v dtype: " + std::string(*v);
                return false;
            }
            opts.kv_v = dt;
        } else if (arg == "--valinor-auto") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.valinor_auto = (*v != "off" && *v != "0" && *v != "false");
        } else if (arg == "--no-valinor-auto") {
            opts.valinor_auto = false;
        } else if (arg == "--valinor-auto-dry-run") {
            opts.auto_dry_run = true;
        } else if (arg == "--json" || arg == "--valinor-auto-dry-run-json") {
            opts.dry_run_json = true;
        } else if (arg == "--no-graphs") {
            opts.no_graphs = true;
        } else if (arg == "--tp") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.tp_world_size = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--tp-same-gpu") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                opts.tp_same_gpu = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else {
                opts.tp_same_gpu = 2u;
            }
        } else if (arg == "--api-key") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.api_key = std::string(*v);
        } else if (arg == "--api-key-file") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.api_key_file = std::filesystem::path(*v);
        } else if (arg == "--enable-dev-reconfigure") {
            opts.enable_dev_reconfigure = true;
        } else if (arg == "--suffix-draft") {
            opts.suffix_draft_override = true;
        } else if (arg == "--no-suffix-draft") {
            opts.suffix_draft_override = false;
        } else if (arg == "--suffix-depth") {
            auto v = require_next(i, arg);
            if (!v) return false;
            const uint32_t d = static_cast<uint32_t>(std::stoul(std::string(*v)));
            opts.suffix_depth_override = d;
            opts.suffix_draft_override = (d > 0u);
        } else if (arg == "--spec-draft-n-max") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.spec_draft_n_max = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--spec-skip-prefill-taps") {
            opts.spec_skip_prefill_taps = true;
        } else if (arg == "--no-spec-skip-prefill-taps") {
            opts.spec_skip_prefill_taps = false;
        } else if (arg == "--spec-prefill-evict") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.spec_prefill_evict = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--ubatch-fit-nkv") {
            opts.ubatch_fit_nkv = true;
        } else if (arg == "--no-ubatch-fit-nkv") {
            opts.ubatch_fit_nkv = false;
        } else if (arg == "--dense-host-stream") {
            opts.dense_host_stream = true;
        } else if (arg == "--no-dense-host-stream") {
            opts.dense_host_stream = false;
        } else if (arg == "--host-embed") {
            opts.host_embed = true;
        } else if (arg == "--no-host-embed") {
            opts.host_embed = false;
        } else if (arg == "--overflow-ffn-layers") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.overflow_ffn_layers = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--dense-stream-decode") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto dm = engine::parse_dense_stream_decode_mode(*v);
            if (!dm.has_value()) {
                err = "invalid --dense-stream-decode mode: " + std::string(*v) + " (expected auto|mapped|staged)";
                return false;
            }
            opts.dense_stream_decode = *dm;
        } else if (arg == "--loop-count") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_count = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--no-webui") {
            opts.no_webui = true;
        } else if (arg == "-np" || arg == "--parallel") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.parallel_slots = std::clamp<uint32_t>(
                static_cast<uint32_t>(std::stoul(std::string(*v))),
                1u,
                engine::runtime::kMaxParallelSlots);
        } else if (arg == "--decode-deadline-ms") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.decode_deadline_ms = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--thermal-soft-c") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.thermal_soft_c = std::stod(std::string(*v));
        } else if (arg == "--thermal-hard-c") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.thermal_hard_c = std::stod(std::string(*v));
        } else if (arg == "--thermal-cooldown-ms") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.thermal_cooldown_ms = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--no-health-guard") {
            opts.no_health_guard = true;
        } else if (arg == "--profile-roofline") {
            opts.profile_roofline = true;
        } else if (arg == "--config-dir") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.config_dir = std::filesystem::path(*v);
        } else if (arg == "--cache-ram") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.cache_ram_mib = std::max<int64_t>(0, std::stoll(std::string(*v)));
        } else if (arg == "--no-cache-ram") {
            opts.cache_ram_mib = 0;
        } else if (arg == "--cache-disk") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.cache_disk_mib = std::max<int64_t>(0, std::stoll(std::string(*v)));
        } else if (arg == "--no-cache-disk") {
            opts.cache_disk_mib = 0;
        } else if (arg == "--cache-disk-dir") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.cache_disk_dir = std::filesystem::path(*v);
        } else if (arg == "--prompt-learn") {
            opts.prompt_learn = true;
        } else if (arg == "--no-prompt-learn") {
            opts.prompt_learn = false;
        } else if (arg == "--prompt-learn-min-tokens") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.prompt_learn_min_tokens = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--prompt-learn-min-hits") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.prompt_learn_min_hits = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--prompt-learn-max-pinned") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.prompt_learn_max_pinned = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else {
            err = "unrecognized option: " + std::string(arg);
            return false;
        }
    }
    return true;
}

engine::kernels::KvDtype map_core_kv_dtype(core::KvDtype dt) noexcept {
    switch (dt) {
        case core::KvDtype::F16: return engine::kernels::KvDtype::F16;
        case core::KvDtype::Fp8: return engine::kernels::KvDtype::Fp8;
        case core::KvDtype::Q8:  return engine::kernels::KvDtype::Q8;
        case core::KvDtype::Q6:  return engine::kernels::KvDtype::Q6;
        case core::KvDtype::Q5:  return engine::kernels::KvDtype::Q5;
        case core::KvDtype::Q4:  return engine::kernels::KvDtype::Q4;
    }
    return engine::kernels::KvDtype::F16;
}

int run_autopilot_dry_run(const ServerCliOptions& opts, const std::vector<std::string>& raw_args) {
    if (opts.model_path.empty()) {
        std::cerr << "[valinor-server] error: -m <model.gguf> is required for --valinor-auto-dry-run\n";
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    core::RealEnvProvider env;
    core::RealHwProbe     probe;
    auto hw_res = probe.probe(env);
    if (!hw_res.ok()) {
        std::cerr << "[valinor-server] hardware probe failed: " << hw_res.status().to_string() << "\n";
        return 1;
    }
    auto model_res = core::read_gguf_summary(opts.model_path);
    if (!model_res.ok()) {
        std::cerr << "[valinor-server] failed reading model GGUF: " << model_res.status().to_string() << "\n";
        return 1;
    }

    core::AutopilotInput inp{};
    inp.hw         = std::move(hw_res.value());
    inp.model      = std::move(model_res.value());
    inp.overrides  = core::parse_user_overrides(raw_args, env);
    inp.config_dir = opts.config_dir.empty() ? core::default_config_dir(env) : opts.config_dir;

    if (!opts.draft_path.empty()) {
        auto dr = core::read_gguf_summary(opts.draft_path);
        if (!dr.ok()) {
            std::cerr << "[valinor-server] failed reading draft GGUF: " << dr.status().to_string() << "\n";
            return 1;
        }
        inp.drafter = std::move(dr.value());
    }

    const auto plan = core::plan_autopilot(inp);
    const auto t1   = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (opts.dry_run_json || inp.overrides.dry_run_json) {
        std::cout << core::format_autopilot_plan_json(plan) << "\n";
    } else {
        std::cout << core::format_autopilot_plan_text(plan);
        std::cout << "  dry_run_elapsed_ms : " << ms << "\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    ServerCliOptions         opts{};
    std::vector<std::string> raw_args;
    std::string              parse_err;
    if (!parse_args(argc, argv, opts, raw_args, parse_err)) {
        std::cerr << "[valinor-server] argument error: " << parse_err << "\n";
        return 2;
    }
    if (opts.show_help || argc == 1) {
        print_usage();
        return 0;
    }
    if (opts.auto_dry_run) {
        return run_autopilot_dry_run(opts, raw_args);
    }
    if (opts.model_path.empty()) {
        std::cerr << "[valinor-server] error: -m <model.gguf> is required\n";
        return 2;
    }

    core::RealEnvProvider env;
    if (!opts.enable_dev_reconfigure && env.get_bool("VALINOR_DEV_RECONFIGURE", false)) {
        opts.enable_dev_reconfigure = true;
    }

    // Optional Linux valinor-memd status check for Autopilot resident-RAM awareness
    if (auto memd_sock = env.get("VALINOR_MEMD_SOCK"); memd_sock.has_value() && !memd_sock->empty()) {
        auto st = server::MemdClient::query_status(*memd_sock);
        if (st.ok()) {
            std::cout << "[valinor-server] valinor-memd active (" << st.value().files.size()
                      << " file(s), " << (st.value().total_resident_bytes / (1024ull * 1024ull))
                      << " MiB resident)\n";
        }
    }

    // 1. Load clean-room DFA UTF-8 BPE tokenizer & Jinja chat template directly from GGUF
    auto tok_res = engine::vocab::Tokenizer::load_from_gguf_path(opts.model_path);
    if (!tok_res.ok()) {
        std::cerr << "[valinor-server] failed loading tokenizer from GGUF: " << tok_res.status().to_string() << "\n";
        return 1;
    }
    auto tokenizer = std::move(tok_res.value());

    const std::string bos_str =
        (tokenizer.bos_token_id() >= 0) ? std::string(tokenizer.token_text(tokenizer.bos_token_id())) : std::string{};
    const std::string eos_str =
        (tokenizer.eos_token_id() >= 0) ? std::string(tokenizer.token_text(tokenizer.eos_token_id())) : std::string{};
    auto tmpl_res = server::ChatTemplateEngine::create(tokenizer.chat_template(), bos_str, eos_str);
    if (!tmpl_res.ok()) {
        std::cerr << "[valinor-server] warning: chat_template parse failed (" << tmpl_res.status().to_string()
                  << "); falling back to ChatML\n";
        tmpl_res = server::ChatTemplateEngine::create("", bos_str, eos_str);
    }

    // 2. Discover HIP GPU(s) & optionally consult Autopilot
    auto devs = engine::runtime::query_hip_device_info();
    if (!devs.ok()) {
        std::cerr << "[valinor-server] HIP device query failed: " << devs.status().to_string() << "\n";
        return 1;
    }
    auto pref = engine::runtime::select_preferred_hip_device(devs.value());
    if (!pref.ok()) {
        std::cerr << "[valinor-server] no supported Wave32 GPU found: " << pref.status().to_string() << "\n";
        return 1;
    }
    const int device_id = pref.value();
    core::GpuArch gpu_arch = core::GpuArch::Unknown;
    for (const auto& d : devs.value()) {
        if (d.device_id == device_id) {
            gpu_arch = d.arch;
            break;
        }
    }

    uint32_t                 resolved_ctx                = opts.n_ctx.value_or(4096u);
    uint32_t                 resolved_ubatch             = opts.n_ubatch.value_or(512u);
    engine::kernels::KvDtype resolved_kv_k               = opts.kv_k.value_or(engine::kernels::KvDtype::F16);
    engine::kernels::KvDtype resolved_kv_v               = opts.kv_v.value_or(engine::kernels::KvDtype::F16);
    uint32_t                 resolved_split_k            = 0u;
    float                    resolved_tree_alpha         = 0.7f;
    float                    resolved_tree_min_p         = 0.02f;
    uint32_t                 resolved_draft_n_max        = opts.spec_draft_n_max;
    uint32_t                 resolved_tp                 = opts.tp_world_size.value_or(0u);
    bool                     resolved_suffix_draft       = opts.suffix_draft_override.value_or(true);
    uint32_t                 resolved_suffix_depth       = opts.suffix_depth_override.value_or(8u);
    bool                     resolved_ubatch_fit_nkv     = opts.ubatch_fit_nkv.value_or(false);
    bool                     resolved_skip_prefill_taps  = opts.spec_skip_prefill_taps.value_or(false);
    uint32_t                 resolved_spec_prefill_evict = opts.spec_prefill_evict.value_or(0u);
    bool                     resolved_host_embed         = opts.host_embed.value_or(false);
    uint32_t                 resolved_overflow_ffn       = opts.overflow_ffn_layers.value_or(0u);
    uint32_t                 resolved_parallel           = opts.parallel_slots.value_or(1u);
    int64_t                  resolved_cache_ram_mib      = opts.cache_ram_mib.value_or(
        env.is_set("VALINOR_CACHE_RAM") ? std::max<int64_t>(0, env.get_int("VALINOR_CACHE_RAM", 0)) : 0);
    int64_t                  resolved_cache_disk_mib     = opts.cache_disk_mib.value_or(
        env.is_set("VALINOR_CACHE_DISK") ? std::max<int64_t>(0, env.get_int("VALINOR_CACHE_DISK", 16384)) : 16384);
    std::optional<core::AutopilotPlan> active_plan;
    std::vector<core::GpuDeviceInfo>   probed_gpus;
    auto model_summary_res = core::read_gguf_summary(opts.model_path);

    bool env_tp_auto = false;
    if (!opts.tp_world_size.has_value()) {
        if (auto vtp = env.get("VALINOR_TP"); vtp.has_value()) {
            if (auto parsed = core::parse_valinor_tp_env(*vtp); parsed.has_value()) {
                if (parsed->explicit_world_size.has_value()) {
                    resolved_tp = static_cast<uint32_t>(*parsed->explicit_world_size);
                } else if (parsed->enabled) {
                    env_tp_auto = true;
                }
            }
        }
    }

    if (opts.valinor_auto) {
        core::RealHwProbe probe;
        auto hw_res    = probe.probe(env);
        if (hw_res.ok() && model_summary_res.ok()) {
            probed_gpus = hw_res.value().gpus;
            core::AutopilotInput inp{};
            inp.hw         = std::move(hw_res.value());
            inp.model      = model_summary_res.value();
            inp.overrides  = core::parse_user_overrides(raw_args, env);
            inp.config_dir = opts.config_dir.empty() ? core::default_config_dir(env) : opts.config_dir;
            if (!opts.draft_path.empty()) {
                if (auto dr = core::read_gguf_summary(opts.draft_path); dr.ok()) {
                    inp.drafter = std::move(dr.value());
                }
            }
            const auto plan = core::plan_autopilot(inp);
            for (const auto& w : plan.warnings) {
                std::cerr << "[valinor-server] warning: " << w << "\n";
            }
            if (!plan.supported && !plan.reject_reason.empty()) {
                std::cerr << "[valinor-server] Autopilot rejected configuration: " << plan.reject_reason << "\n";
                return 1;
            }
            if (plan.active && plan.supported) {
                active_plan = plan;
                if (!opts.n_ctx.has_value() && plan.n_ctx > 0) {
                    resolved_ctx = static_cast<uint32_t>(plan.n_ctx);
                }
                if (!opts.n_ubatch.has_value() && plan.n_ubatch > 0) {
                    resolved_ubatch = static_cast<uint32_t>(plan.n_ubatch);
                }
                if (!opts.kv_k.has_value()) {
                    resolved_kv_k = map_core_kv_dtype(plan.kv_k_dtype);
                }
                if (!opts.kv_v.has_value()) {
                    resolved_kv_v = map_core_kv_dtype(plan.kv_v_dtype);
                }
                if (plan.gemm_split_k > 0) {
                    resolved_split_k = static_cast<uint32_t>(plan.gemm_split_k);
                }
                if (resolved_tp == 0u && !plan.is_same_gpu_tp && plan.world_size >= 2) {
                    resolved_tp = static_cast<uint32_t>(plan.world_size);
                }
                resolved_tree_alpha = static_cast<float>(plan.tree_alpha);
                resolved_tree_min_p = static_cast<float>(plan.tree_min_p);
                if (plan.draft_n_max > 0) {
                    resolved_draft_n_max = static_cast<uint32_t>(plan.draft_n_max);
                }
                if (!opts.suffix_draft_override.has_value()) {
                    resolved_suffix_draft = (plan.suffix_lookup_depth > 0);
                }
                if (!opts.suffix_depth_override.has_value() && plan.suffix_lookup_depth > 0) {
                    resolved_suffix_depth = static_cast<uint32_t>(plan.suffix_lookup_depth);
                }
                if (!opts.ubatch_fit_nkv.has_value()) {
                    resolved_ubatch_fit_nkv = plan.ubatch_fit_nkv;
                }
                if (!opts.spec_skip_prefill_taps.has_value()) {
                    resolved_skip_prefill_taps = plan.spec_skip_prefill_taps;
                }
                if (!opts.spec_prefill_evict.has_value() && plan.spec_prefill_evict_tokens > 0) {
                    resolved_spec_prefill_evict = static_cast<uint32_t>(plan.spec_prefill_evict_tokens);
                }
                if (!opts.host_embed.has_value()) {
                    resolved_host_embed = plan.host_embed;
                }
                if (!opts.overflow_ffn_layers.has_value()) {
                    resolved_overflow_ffn = plan.host_stream_ffn_layers;
                }
                if (!opts.parallel_slots.has_value() && plan.parallel_slots > 0) {
                    resolved_parallel = std::clamp<uint32_t>(
                        static_cast<uint32_t>(plan.parallel_slots), 1u, engine::runtime::kMaxParallelSlots);
                }
                if (!opts.cache_ram_mib.has_value()) {
                    resolved_cache_ram_mib = std::max<int64_t>(0, plan.cache_ram_mib);
                }
                if (!opts.cache_disk_mib.has_value()) {
                    resolved_cache_disk_mib = std::max<int64_t>(0, plan.cache_disk_mib);
                }
                if (const auto orig_draft = opts.draft_path;
                    core::apply_autopilot_draft_decision(plan, opts.draft_path)) {
                    std::cerr << "[valinor-server] Autopilot disabled drafter for local-VRAM fit; ignoring -md "
                              << orig_draft.string() << "\n";
                }
            }
        }
    }
    if (opts.dense_host_stream.has_value()) {
        if (!*opts.dense_host_stream) {
            if (!opts.host_embed.has_value())          resolved_host_embed   = false;
            if (!opts.overflow_ffn_layers.has_value()) resolved_overflow_ffn = 0u;
        } else if (!opts.valinor_auto && !opts.host_embed.has_value()) {
            resolved_host_embed = true;
        }
    }
    if (resolved_tp == 0u && env_tp_auto) {
        const bool preserve_order =
            env.is_set("HIP_VISIBLE_DEVICES") || env.is_set("ROCR_VISIBLE_DEVICES");
        const auto tp_devs = engine::runtime::filter_tp_hip_devices(devs.value(), preserve_order);
        resolved_tp = (tp_devs.size() >= 2u) ? static_cast<uint32_t>(tp_devs.size()) : 1u;
    }

    // 3. Create & load model runner
    auto runner_res = engine::ModelRegistry::global().create_for_gguf(opts.model_path);
    if (!runner_res.ok()) {
        std::cerr << "[valinor-server] model runner creation failed: " << runner_res.status().to_string() << "\n";
        return 1;
    }
    auto runner = std::move(runner_res.value());

    engine::EngineLoadConfig lcfg{};
    lcfg.model_path                = opts.model_path;
    lcfg.max_ctx                   = resolved_ctx;
    lcfg.max_prefill_chunk         = resolved_ubatch;
    lcfg.max_parallel_slots        = resolved_parallel;
    lcfg.kv_k_dtype                = resolved_kv_k;
    lcfg.kv_v_dtype                = resolved_kv_v;
    lcfg.enable_graphs             = !opts.no_graphs;
    lcfg.host_embed                = resolved_host_embed;
    lcfg.overflow_ffn_layers       = resolved_overflow_ffn;
    lcfg.dense_stream_decode_mode  = opts.dense_stream_decode;
    lcfg.ubatch_fit_nkv            = resolved_ubatch_fit_nkv;
    lcfg.spec_skip_prefill_taps    = resolved_skip_prefill_taps;
    lcfg.spec_prefill_evict_tokens = resolved_spec_prefill_evict;
    int rank0_device_id = device_id;
    if (opts.tp_same_gpu >= 2u) {
        lcfg.world = engine::runtime::WorldConfig::same_gpu_virtual_world(device_id, opts.tp_same_gpu, gpu_arch);
    } else if (active_plan.has_value() &&
               !active_plan->is_same_gpu_tp &&
               (resolved_tp == 0u || static_cast<uint32_t>(active_plan->world_size) == resolved_tp)) {
        // H2: Honor Autopilot GPU ordering (plan.ranks[r].rocm_ordinal + PCI BDF) and
        // discrete-GPU filtering so sorted shard_weights bind to the exact physical GPUs!
        auto mapped = engine::runtime::build_world_config_from_plan_and_hip_devices(
            *active_plan, probed_gpus, devs.value());
        if (mapped.ok()) {
            lcfg.world      = std::move(mapped.value());
            rank0_device_id = lcfg.world.ranks[0].device_id;
        } else {
            lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
        }
    } else if (resolved_tp >= 2u) {
        const bool preserve_order =
            env.is_set("HIP_VISIBLE_DEVICES") || env.is_set("ROCR_VISIBLE_DEVICES");
        const auto tp_devs = engine::runtime::filter_tp_hip_devices(devs.value(), preserve_order);
        if (tp_devs.size() >= resolved_tp) {
            engine::runtime::WorldConfig wcfg{};
            wcfg.rank             = 0u;
            wcfg.world_size       = resolved_tp;
            wcfg.same_gpu_virtual = false;
            wcfg.ranks.reserve(resolved_tp);
            for (uint32_t r = 0u; r < resolved_tp; ++r) {
                const auto& d = tp_devs[r];
                engine::runtime::RankDeviceInfo rinfo{};
                rinfo.rank               = r;
                rinfo.device_id          = d.device_id;
                rinfo.arch               = d.arch;
                rinfo.gfx_target_version = d.gfx_target_version;
                rinfo.vram_total_bytes   = d.vram_total_bytes;
                rinfo.vram_free_bytes    = d.vram_free_bytes;
                rinfo.bandwidth_gbps     = core::estimate_gpu_bandwidth_gbps(
                    d.gfx_target_version, d.vram_total_bytes / (1024ull * 1024ull), d.is_unified);
                rinfo.shard_weight       = 1.0 / static_cast<double>(resolved_tp);
                rinfo.is_unified         = d.is_unified;
                rinfo.name               = d.name;
                rinfo.pci_bus_id         = d.pci_bus_id;
                wcfg.ranks.push_back(std::move(rinfo));
            }
            lcfg.world      = std::move(wcfg);
            rank0_device_id = lcfg.world.ranks[0].device_id;
        } else {
            lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
        }
    } else {
        lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
    }
    if (opts.loop_count > 1u) {
        lcfg.use_loop_override        = true;
        lcfg.loop_override.loop_count = opts.loop_count;
    }
    uint64_t drafter_dyn_bytes = 0u;
    if (!opts.draft_path.empty()) {
        auto dspec = engine::spec::read_dflash2_spec(opts.draft_path);
        if (!dspec.ok()) {
            std::cerr << "[valinor-server] failed reading draft GGUF: " << dspec.status().to_string() << "\n";
            return 1;
        }
        lcfg.tap_layers = dspec.value().resolved_tap_layers();
        auto dyn_est = engine::spec::DFlash2Drafter::estimate_required_dynamic_pool_bytes(opts.draft_path);
        if (!dyn_est.ok()) {
            std::cerr << "[valinor-server] failed sizing drafter DynamicPool: " << dyn_est.status().to_string() << "\n";
            return 1;
        }
        drafter_dyn_bytes = dyn_est.value();
    }
    uint64_t staging_2slot_bytes = 0u;
    if (lcfg.overflow_ffn_layers > 0u) {
        const uint64_t raw_layer_b =
            (model_summary_res.ok() && model_summary_res.value().ffn_dense_bytes > 0u &&
             model_summary_res.value().block_count > 0u)
                ? (model_summary_res.value().ffn_dense_bytes / model_summary_res.value().block_count)
                : (216ull << 20u);
        const uint64_t pad_b = std::min<uint64_t>(4ull << 20u, std::max<uint64_t>(65536ull, raw_layer_b / 16ull));
        const uint64_t per_rank_b =
            (raw_layer_b + pad_b + lcfg.world.world_size - 1u) / std::max<uint32_t>(1u, lcfg.world.world_size);
        staging_2slot_bytes = 2ull * ((per_rank_b + 255ull) & ~255ull) + (2ull << 20u);
    }
    lcfg.dynamic_pool_bytes = std::max<uint64_t>(lcfg.dynamic_pool_bytes, drafter_dyn_bytes + staging_2slot_bytes);

    if (auto st = runner->load(lcfg); !st.ok()) {
        std::cerr << "[valinor-server] model load failed: " << st.to_string() << "\n";
        return 1;
    }

    // 4. Optional DFlash2 / Suffix drafter attachment
    std::unique_ptr<engine::IDrafter>            active_drafter;
    std::unique_ptr<engine::spec::DFlash2Drafter> dflash_owner;
    std::unique_ptr<engine::spec::SuffixDrafter>  suffix_owner;

    if (auto* muse = dynamic_cast<engine::models::MuseGlimmerRunner*>(runner.get())) {
        if (resolved_split_k > 0u) {
            muse->set_gemm_split_k_override(resolved_split_k);
        }
        if (opts.profile_roofline) {
            muse->set_profile_roofline(true);
        }
        if (!opts.draft_path.empty()) {
            auto df = std::make_unique<engine::spec::DFlash2Drafter>();
            engine::spec::DFlash2LoadConfig dcfg{};
            dcfg.draft_path                = opts.draft_path;
            dcfg.device_id                 = rank0_device_id;
            dcfg.vram_arena                = &muse->rank_arena(0u);
            dcfg.shared_token_embd         = muse->shared_token_embd(0u);
            dcfg.shared_lm_head            = muse->shared_lm_head(0u);
            if (muse->world_size() >= 2u) {
                dcfg.tp_lm_head_ranks.reserve(muse->world_size());
                for (uint32_t r = 0u; r < muse->world_size(); ++r) {
                    engine::spec::DFlash2TpLmHeadRank tr{};
                    tr.device_id    = muse->rank_device_id(r);
                    tr.W_lm_head    = muse->shared_lm_head(r);
                    tr.vocab_offset = muse->shared_lm_head_vocab_offset(r);
                    tr.stream       = &muse->rank_stream(r);
                    dcfg.tp_lm_head_ranks.push_back(tr);
                }
            }
            // DFlash2 applies the raw shared lm_head projection without target logit_scale/softcap,
            // keeping unary logits on the exact same scale as the bilinear selector codebooks!
            dcfg.lm_logit_scale            = 1.0f;
            dcfg.lm_logit_softcap          = 0.0f;
            dcfg.evict_for_prefill_enabled = true;
            dcfg.enable_graphs             = !opts.no_graphs;
            if (auto st = df->load(dcfg); !st.ok()) {
                std::cerr << "[valinor-server] DFlash2 load failed: " << st.to_string() << "\n";
                return 1;
            }
            dflash_owner = std::move(df);
        }
        if (resolved_suffix_draft && resolved_suffix_depth > 0u) {
            engine::spec::SuffixDrafterConfig sdcfg{};
            sdcfg.max_draft_len = std::min<uint32_t>(resolved_suffix_depth, engine::DraftTree::kMaxNodes - 1u);
            auto sr = engine::spec::SuffixDrafter::create(sdcfg);
            if (!sr.ok()) {
                std::cerr << "[valinor-server] SuffixDrafter init failed: " << sr.status().to_string() << "\n";
                return 1;
            }
            suffix_owner = std::make_unique<engine::spec::SuffixDrafter>(std::move(sr.value()));
        }
        if (dflash_owner && suffix_owner) {
            active_drafter = std::make_unique<engine::spec::CompositeDrafter>(suffix_owner.get(), dflash_owner.get());
        } else if (dflash_owner) {
            active_drafter = std::move(dflash_owner);
        } else if (suffix_owner) {
            active_drafter = std::move(suffix_owner);
        }
    }

    const uint32_t resolved_decode_deadline_ms =
        opts.decode_deadline_ms.value_or(resolved_parallel > 1u ? 50u : 0u);

    // 5. Configure RuntimeConfigStore, ApiKeyStore, SystemHealthGuard, ServerScheduler & ValinorHttpServer
    server::RuntimeConfigSnapshot rcfg{};
    rcfg.dev_reconfigure_enabled = opts.enable_dev_reconfigure;
    rcfg.no_graphs               = opts.no_graphs;
    rcfg.draft_n_max             = std::clamp<uint32_t>(resolved_draft_n_max, 1u, 15u);
    rcfg.tree_alpha              = resolved_tree_alpha;
    rcfg.tree_min_p              = resolved_tree_min_p;
    rcfg.decode_deadline_ms      = resolved_decode_deadline_ms;
    rcfg.loop_count              = std::max<uint32_t>(1u, opts.loop_count);
    rcfg.profile_roofline        = opts.profile_roofline;
    server::RuntimeConfigStore runtime_store(rcfg);

    server::ApiKeyStore api_keys;
    if (!opts.api_key.empty()) {
        api_keys.set_inline_key(opts.api_key, "cli");
    }
    if (!opts.api_key_file.empty()) {
        if (auto st = api_keys.configure_key_file(opts.api_key_file); !st.ok()) {
            std::cerr << "[valinor-server] failed loading --api-key-file: " << st.to_string() << "\n";
            return 1;
        }
    }

    core::HealthGuardConfig hg_cfg{};
    hg_cfg.enabled              = !opts.no_health_guard;
    hg_cfg.thermal_soft_c       = opts.thermal_soft_c;
    hg_cfg.thermal_hard_c       = opts.thermal_hard_c;
    hg_cfg.critical_cooldown_ms = opts.thermal_cooldown_ms;
    auto health_guard = std::make_shared<core::SystemHealthGuard>(hg_cfg);

    // Tiered RAM/Disk KV Conversation Cache + System Prompt Learning (WP 1B.4 / ADR-0009)
    std::shared_ptr<server::ConversationCacheManager> conv_cache;
    {
        const auto data_dir = core::default_data_dir(env);
        std::filesystem::path disk_dir = opts.cache_disk_dir;
        if (disk_dir.empty()) {
            if (auto env_dir = env.get("VALINOR_CACHE_DISK_DIR"); env_dir.has_value() && !env_dir->empty()) {
                disk_dir = std::filesystem::path(*env_dir);
            } else {
                disk_dir = data_dir / "kv-cache";
            }
        }
        const std::filesystem::path learned_path =
            !opts.cache_disk_dir.empty()
                ? (opts.cache_disk_dir / "learned-prefixes.json")
                : (data_dir / "learned-prefixes.json");

        server::ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes        = static_cast<uint64_t>(std::max<int64_t>(0, resolved_cache_ram_mib)) * 1024ull * 1024ull;
        ccfg.disk_enabled            = (resolved_cache_disk_mib > 0);
        ccfg.disk_budget_bytes       = static_cast<uint64_t>(std::max<int64_t>(0, resolved_cache_disk_mib)) * 1024ull * 1024ull;
        ccfg.disk_dir                = disk_dir;
        ccfg.prompt_learn_enabled    = opts.prompt_learn && (ccfg.ram_budget_bytes > 0u || ccfg.disk_enabled);
        ccfg.learned_prefixes_path   = learned_path;
        ccfg.prompt_learn_min_tokens = opts.prompt_learn_min_tokens;
        ccfg.prompt_learn_min_hits   = opts.prompt_learn_min_hits;
        ccfg.prompt_learn_max_pinned = opts.prompt_learn_max_pinned;

        auto cm = std::make_shared<server::ConversationCacheManager>(ccfg);
        if (auto cst = cm->initialize(runner->kv_cache_fingerprint()); !cst.ok()) {
            std::cerr << "[valinor-server] warning: conversation cache init failed ("
                      << cst.to_string() << "); continuing without RAM/disk KV cache\n";
        } else {
            conv_cache = std::move(cm);
        }
    }

    server::SchedulerConfig scfg{};
    scfg.model_id  = runner->spec().model_name.empty() ? opts.model_path.stem().string() : runner->spec().model_name;
    scfg.num_slots = resolved_parallel;

    server::ServerScheduler scheduler(
        scfg,
        std::move(runner),
        std::move(active_drafter),
        std::move(tokenizer),
        std::move(tmpl_res.value()),
        &runtime_store,
        nullptr,
        health_guard,
        &api_keys,
        conv_cache);
    scheduler.start();

    server::HttpServerConfig hcfg{};
    hcfg.host         = opts.host;
    hcfg.port         = opts.port;
    hcfg.http_threads = std::max<uint32_t>(32u, resolved_parallel * 4u);
    hcfg.enable_webui = !opts.no_webui;

    server::ValinorHttpServer http_srv(hcfg, &scheduler, &runtime_store, &api_keys);
    auto bind_res = http_srv.bind();
    if (!bind_res.ok()) {
        std::cerr << "[valinor-server] bind failed: " << bind_res.status().to_string() << "\n";
        scheduler.stop();
        return 1;
    }

    g_stop_requested = 0;
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    std::atomic<bool> sig_monitor_done{false};
    std::thread sig_monitor([&]() {
        while (!sig_monitor_done.load(std::memory_order_acquire)) {
            if (g_stop_requested != 0) {
                http_srv.stop();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    });

    const auto init_snap = scheduler.metrics_snapshot();
    std::cout << "[valinor-server] engine=valinor-native model=" << scfg.model_id
              << " arch=" << scheduler.architecture()
              << " world_size=" << scheduler.world_size()
              << " parallel=" << scfg.num_slots
              << " decode_deadline_ms=" << resolved_decode_deadline_ms
              << " suffix_draft=" << (resolved_suffix_draft ? "on" : "off")
              << " cache_ram_mib=" << (init_snap.cache_ram_budget_bytes / (1024ull * 1024ull))
              << " cache_disk_mib=" << (init_snap.cache_disk_budget_bytes / (1024ull * 1024ull))
              << " prewarmed=" << init_snap.learned_prefixes_prewarmed
              << " listening=http://" << hcfg.host << ":" << bind_res.value() << "\n";

    auto run_st = http_srv.run_blocking();
    sig_monitor_done.store(true, std::memory_order_release);
    if (sig_monitor.joinable()) {
        sig_monitor.join();
    }
    scheduler.stop();

    if (!run_st.ok()) {
        std::cerr << "[valinor-server] stopped with error: " << run_st.to_string() << "\n";
        return 1;
    }
    return 0;
}
