#include "valinor/core/autopilot.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/log.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/parity.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace valinor;

struct CliOptions {
    bool                  show_help         = false;
    bool                  auto_dry_run      = false;
    bool                  dry_run_json      = false;
    std::filesystem::path model_path;
    std::filesystem::path draft_path;
    uint32_t              n_ctx             = 4096u;
    engine::kernels::KvDtype kv_k           = engine::kernels::KvDtype::F16;
    engine::kernels::KvDtype kv_v           = engine::kernels::KvDtype::F16;
    bool                  no_graphs         = false;
    uint32_t              tp_same_gpu       = 0u;
    std::vector<double>   shard_weights;
    std::vector<int32_t>  prompt_ids;
    uint32_t              max_tokens        = 16u;
    float                 temperature       = 0.0f;
    int32_t               top_k             = 0;
    float                 top_p             = 1.0f;
    float                 min_p             = 0.0f;
    uint64_t              seed              = 42u;
    uint32_t              loop_count        = 1u;
    std::optional<uint32_t> loop_start;
    std::optional<uint32_t> loop_end;
    engine::LoopKvMode    loop_kv_mode      = engine::LoopKvMode::Shared;

    // Parity verification flags
    bool                  parity_check      = false;
    std::filesystem::path ref_file;
    std::string           ref_server_url;
    std::filesystem::path dump_ref_file;
    engine::ParityThresholds thresholds{};
};

void print_usage() {
    std::cout
        << "Valinor Native Engine CLI (valinor-engine)\n"
        << "Usage:\n"
        << "  valinor-engine --valinor-auto-dry-run [--json] -m <model.gguf> [-md <draft.gguf>]\n"
        << "  valinor-engine -m <model.gguf> [options]\n\n"
        << "Options:\n"
        << "  -m, --model <path>         Path to GGUF model file\n"
        << "  -md, --draft-model <path>  Optional drafter GGUF (for Autopilot dry-run)\n"
        << "  --valinor-auto-dry-run     Run pre-HIP hardware probe + Autopilot (~20 ms) and exit\n"
        << "  --json                     Emit Autopilot dry-run output as JSON\n"
        << "  --ctx <N>                  Context length (default: 4096)\n"
        << "  --kv-k <dtype>             K cache dtype: f16|fp8|q8|q6|q5|q4 (default: f16)\n"
        << "  --kv-v <dtype>             V cache dtype: f16|fp8|q8|q6|q5|q4 (default: f16)\n"
        << "  --no-graphs                Disable static HIP Graph capture\n"
        << "  --tp-same-gpu <N>          Virtual N-rank TP on 1 GPU (N >= 2)\n"
        << "  --shard-weights <csv>      Calibrated asymmetric TP weights (e.g. 0.6,0.4)\n"
        << "  --prompt-ids <csv>         Comma-separated prompt token IDs (e.g. 1,2,3,4)\n"
        << "  --max-tokens <N>           Tokens to generate (default: 16)\n"
        << "  --temp <f>                 Sampling temperature (0.0 = deterministic greedy)\n"
        << "  --top-k <N>                Top-K sampling filter\n"
        << "  --top-p <f>                Top-P nucleus filter\n"
        << "  --min-p <f>                Min-P filter\n"
        << "  --seed <u64>               Deterministic Philox RNG seed\n"
        << "  --loop-count <N>           Layer loop repetitions (default: 1)\n"
        << "  --loop-start <L>           Loop start layer index\n"
        << "  --loop-end <L>             Loop end layer index (exclusive)\n"
        << "  --loop-kv-mode <mode>      shared | per_iter (default: shared)\n"
        << "  --dump-ref <path>          Run greedy decode and save golden parity dump (.json/.bin)\n"
        << "  --parity-check             Run greedy temp=0 parity verifier (exits 0=PASS, 1=FAIL)\n"
        << "  --ref-file <path>          Golden parity dump file (.json or .bin)\n"
        << "  --ref-server <url>         External OpenAI/completion reference server URL\n"
        << "  --max-logit-diff <f>       Max allowed absolute logit difference (default: 0.05)\n"
        << "  --min-cosine <f>           Min allowed logit cosine similarity (default: 0.999)\n";
}

bool parse_args(int argc, char** argv, CliOptions& opts, std::vector<std::string>& raw_args, std::string& err) {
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
        } else if (arg == "--valinor-auto-dry-run") {
            opts.auto_dry_run = true;
        } else if (arg == "--json" || arg == "--valinor-auto-dry-run-json") {
            opts.dry_run_json = true;
        } else if (arg == "-m" || arg == "--model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.model_path = std::filesystem::path(*v);
        } else if (arg == "-md" || arg == "--draft-model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.draft_path = std::filesystem::path(*v);
        } else if (arg == "--ctx" || arg == "-c") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.n_ctx = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--kv-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.kv_k = engine::kernels::parse_kv_dtype(*v);
            if (!engine::kernels::is_valid_kv_dtype(opts.kv_k)) {
                err = "invalid --kv-k dtype: " + std::string(*v);
                return false;
            }
        } else if (arg == "--kv-v") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.kv_v = engine::kernels::parse_kv_dtype(*v);
            if (!engine::kernels::is_valid_kv_dtype(opts.kv_v)) {
                err = "invalid --kv-v dtype: " + std::string(*v);
                return false;
            }
        } else if (arg == "--no-graphs") {
            opts.no_graphs = true;
        } else if (arg == "--tp-same-gpu") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.tp_same_gpu = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--shard-weights") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto w = engine::parse_double_csv(*v);
            if (!w.ok()) {
                err = w.status().to_string();
                return false;
            }
            opts.shard_weights = std::move(w.value());
        } else if (arg == "--prompt-ids") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto ids = engine::parse_token_id_csv(*v);
            if (!ids.ok()) {
                err = ids.status().to_string();
                return false;
            }
            opts.prompt_ids = std::move(ids.value());
        } else if (arg == "--max-tokens" || arg == "-n") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.max_tokens = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--temp") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.temperature = std::stof(std::string(*v));
        } else if (arg == "--top-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.top_k = std::stoi(std::string(*v));
        } else if (arg == "--top-p") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.top_p = std::stof(std::string(*v));
        } else if (arg == "--min-p") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.min_p = std::stof(std::string(*v));
        } else if (arg == "--seed") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.seed = std::stoull(std::string(*v));
        } else if (arg == "--loop-count") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_count = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--loop-start") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_start = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--loop-end") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_end = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--loop-kv-mode") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = engine::parse_loop_kv_mode(*v);
            if (!m.has_value()) {
                err = "invalid --loop-kv-mode: " + std::string(*v);
                return false;
            }
            opts.loop_kv_mode = *m;
        } else if (arg == "--dump-ref") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.dump_ref_file = std::filesystem::path(*v);
        } else if (arg == "--parity-check") {
            opts.parity_check = true;
        } else if (arg == "--ref-file") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.ref_file = std::filesystem::path(*v);
        } else if (arg == "--ref-server") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.ref_server_url = std::string(*v);
        } else if (arg == "--max-logit-diff") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.thresholds.max_logit_diff = std::stof(std::string(*v));
        } else if (arg == "--min-cosine") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.thresholds.min_cosine = std::stod(std::string(*v));
        } else if (arg == "--allow-token-mismatch") {
            opts.thresholds.require_exact_tokens = false;
        }
    }
    return true;
}

int run_autopilot_dry_run(const CliOptions& opts, const std::vector<std::string>& raw_args) {
    if (opts.model_path.empty()) {
        std::cerr << "[valinor-engine] error: -m <model.gguf> is required for --valinor-auto-dry-run\n";
        return 2;
    }

    const auto t0 = std::chrono::steady_clock::now();
    core::RealEnvProvider env;
    core::RealHwProbe     probe;
    auto hw_res = probe.probe(env);
    if (!hw_res.ok()) {
        std::cerr << "[valinor-engine] hardware probe failed: " << hw_res.status().to_string() << "\n";
        return 1;
    }

    auto model_res = core::read_gguf_summary(opts.model_path);
    if (!model_res.ok()) {
        std::cerr << "[valinor-engine] failed to read model GGUF: " << model_res.status().to_string() << "\n";
        return 1;
    }

    core::AutopilotInput inp{};
    inp.hw        = std::move(hw_res.value());
    inp.model     = std::move(model_res.value());
    inp.overrides = core::parse_user_overrides(raw_args, env);

    if (!opts.draft_path.empty()) {
        auto dr = core::read_gguf_summary(opts.draft_path);
        if (!dr.ok()) {
            std::cerr << "[valinor-engine] failed to read draft GGUF: " << dr.status().to_string() << "\n";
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

core::Result<engine::ParitySample> fetch_ref_from_server(
    const std::string& server_url,
    std::span<const int32_t> prompt_ids,
    uint32_t max_tokens) {
    // Parse scheme://host:port
    std::string url = server_url;
    if (url.rfind("http://", 0) == 0) {
        url = url.substr(7);
    }
    std::string host = url;
    int         port = 80;
    if (const size_t slash = host.find('/'); slash != std::string::npos) {
        host = host.substr(0, slash);
    }
    if (const size_t colon = host.rfind(':'); colon != std::string::npos) {
        port = std::stoi(host.substr(colon + 1));
        host = host.substr(0, colon);
    }

    httplib::Client cli(host, port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(60);

    nlohmann::json body;
    body["prompt"]      = std::vector<int32_t>(prompt_ids.begin(), prompt_ids.end());
    body["n_predict"]   = max_tokens;
    body["temperature"] = 0.0;
    body["top_k"]       = 1;
    body["return_tokens"] = true;

    auto res = cli.Post("/completion", body.dump(), "application/json");
    if (!res) {
        return core::Status::Error(
            core::ErrorCode::IoError,
            "failed to connect to reference server at " + server_url);
    }
    if (res->status != 200) {
        return core::Status::Error(
            core::ErrorCode::IoError,
            "reference server returned HTTP " + std::to_string(res->status));
    }
    auto j = nlohmann::json::parse(res->body, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "invalid JSON from reference server");
    }

    engine::ParitySample ref{};
    ref.prompt_tokens.assign(prompt_ids.begin(), prompt_ids.end());
    if (j.contains("tokens") && j["tokens"].is_array()) {
        ref.generated_tokens = j["tokens"].get<std::vector<int32_t>>();
    } else if (j.contains("generated_tokens") && j["generated_tokens"].is_array()) {
        ref.generated_tokens = j["generated_tokens"].get<std::vector<int32_t>>();
    } else {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "reference server response missing 'tokens' array");
    }
    if (j.contains("first_step_logits") && j["first_step_logits"].is_array()) {
        ref.first_step_logits = j["first_step_logits"].get<std::vector<float>>();
    }
    return ref;
}

core::Result<engine::ParitySample> run_generation(
    engine::IModelRunner& runner,
    std::span<const int32_t> prompt_ids,
    uint32_t max_tokens,
    const engine::SamplingConfig& sampling,
    bool capture_logits) {
    engine::ParitySample out{};
    out.model_name = runner.spec().model_name;
    out.prompt_tokens.assign(prompt_ids.begin(), prompt_ids.end());

    engine::ForwardRequest pre_req{};
    pre_req.seq_id           = 0u;
    pre_req.tokens           = prompt_ids;
    pre_req.sampling         = sampling;
    pre_req.use_prefix_cache = true;

    auto pre_res = runner.prefill(pre_req);
    if (!pre_res.ok()) {
        return pre_res.status();
    }

    if (capture_logits) {
        auto lg = runner.get_last_logits_f32();
        if (!lg.ok()) {
            return lg.status();
        }
        out.first_step_logits = std::move(lg.value());
    }

    if (max_tokens == 0u) {
        return out;
    }

    int32_t cur_tok = pre_res.value().next_token;
    out.generated_tokens.push_back(cur_tok);

    engine::SamplingConfig dec_sampling = sampling;
    for (uint32_t step = 1u; step < max_tokens; ++step) {
        dec_sampling.rng_counter = sampling.rng_counter + step;
        engine::ForwardRequest dec_req{};
        dec_req.seq_id           = 0u;
        dec_req.tokens           = std::span<const int32_t>(&cur_tok, 1u);
        dec_req.sampling         = dec_sampling;
        dec_req.use_prefix_cache = true;

        auto dec_res = runner.decode_step(dec_req);
        if (!dec_res.ok()) {
            return dec_res.status();
        }
        cur_tok = dec_res.value().next_token;
        out.generated_tokens.push_back(cur_tok);
    }

    return out;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions               opts{};
    std::vector<std::string> raw_args;
    std::string              parse_err;
    if (!parse_args(argc, argv, opts, raw_args, parse_err)) {
        std::cerr << "[valinor-engine] argument error: " << parse_err << "\n";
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
        std::cerr << "[valinor-engine] error: -m <model.gguf> is required\n";
        return 2;
    }

    // Select preferred GPU device
    int device_id = 0;
    core::GpuArch gpu_arch = core::GpuArch::Unknown;
    auto devs = engine::runtime::query_hip_device_info();
    if (!devs.ok()) {
        std::cerr << "[valinor-engine] HIP device query failed: " << devs.status().to_string() << "\n";
        return 1;
    }
    auto pref = engine::runtime::select_preferred_hip_device(devs.value());
    if (!pref.ok()) {
        std::cerr << "[valinor-engine] no supported Wave32 GPU found: " << pref.status().to_string() << "\n";
        return 1;
    }
    device_id = pref.value();
    for (const auto& d : devs.value()) {
        if (d.device_id == device_id) {
            gpu_arch = d.arch;
            break;
        }
    }

    // Load optional reference dump first so we can inherit its prompt_tokens if --prompt-ids omitted
    std::optional<engine::ParitySample> ref_sample;
    if (opts.parity_check && !opts.ref_file.empty()) {
        auto r = engine::load_parity_dump(opts.ref_file);
        if (!r.ok()) {
            std::cerr << "[valinor-engine] failed to load --ref-file: " << r.status().to_string() << "\n";
            return 1;
        }
        ref_sample = std::move(r.value());
        if (opts.prompt_ids.empty() && !ref_sample->prompt_tokens.empty()) {
            opts.prompt_ids = ref_sample->prompt_tokens;
        }
        if (!ref_sample->generated_tokens.empty()) {
            opts.max_tokens = static_cast<uint32_t>(ref_sample->generated_tokens.size());
        }
    }

    if (opts.prompt_ids.empty()) {
        opts.prompt_ids = {1, 2, 3, 4};
    }

    auto runner_res = engine::ModelRegistry::global().create_for_gguf(opts.model_path);
    if (!runner_res.ok()) {
        std::cerr << "[valinor-engine] runner lookup failed: " << runner_res.status().to_string() << "\n";
        return 1;
    }
    auto runner = std::move(runner_res.value());

    engine::EngineLoadConfig lcfg{};
    lcfg.model_path          = opts.model_path;
    lcfg.max_ctx             = opts.n_ctx;
    lcfg.kv_k_dtype          = opts.kv_k;
    lcfg.kv_v_dtype          = opts.kv_v;
    lcfg.enable_graphs       = !opts.no_graphs;
    lcfg.capture_full_logits = opts.parity_check || !opts.dump_ref_file.empty();

    if (opts.tp_same_gpu >= 2u) {
        lcfg.world = engine::runtime::WorldConfig::same_gpu_virtual_world(
            device_id, opts.tp_same_gpu, gpu_arch, opts.shard_weights);
    } else {
        lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
    }

    if (opts.loop_count > 1u) {
        lcfg.use_loop_override         = true;
        lcfg.loop_override.loop_count  = opts.loop_count;
        lcfg.loop_override.loop_start  = opts.loop_start.value_or(0u);
        lcfg.loop_override.loop_end    = opts.loop_end.value_or(0u);
        lcfg.loop_override.kv_mode     = opts.loop_kv_mode;
    }

    if (auto st = runner->load(lcfg); !st.ok()) {
        std::cerr << "[valinor-engine] model load failed: " << st.to_string() << "\n";
        return 1;
    }

    engine::SamplingConfig sampling{};
    sampling.temperature = (opts.parity_check || !opts.dump_ref_file.empty()) ? 0.0f : opts.temperature;
    sampling.top_k       = opts.top_k;
    sampling.top_p       = opts.top_p;
    sampling.min_p       = opts.min_p;
    sampling.rng_seed    = opts.seed;

    auto gen_res = run_generation(
        *runner, opts.prompt_ids, opts.max_tokens, sampling, lcfg.capture_full_logits);
    if (!gen_res.ok()) {
        std::cerr << "[valinor-engine] generation failed: " << gen_res.status().to_string() << "\n";
        return 1;
    }
    const auto& actual = gen_res.value();

    if (!opts.dump_ref_file.empty()) {
        if (auto st = engine::save_parity_dump(opts.dump_ref_file, actual); !st.ok()) {
            std::cerr << "[valinor-engine] failed to save --dump-ref: " << st.to_string() << "\n";
            return 1;
        }
        std::cout << "[valinor-engine] wrote parity dump to " << opts.dump_ref_file.string()
                  << " (tokens=" << actual.generated_tokens.size()
                  << ", logits=" << actual.first_step_logits.size() << ")\n";
        if (!opts.parity_check) {
            return 0;
        }
    }

    if (opts.parity_check) {
        if (!ref_sample.has_value()) {
            if (!opts.ref_server_url.empty()) {
                auto srv_res = fetch_ref_from_server(opts.ref_server_url, opts.prompt_ids, opts.max_tokens);
                if (!srv_res.ok()) {
                    std::cerr << "[valinor-engine] --ref-server failed: " << srv_res.status().to_string() << "\n";
                    return 1;
                }
                ref_sample = std::move(srv_res.value());
            } else {
                std::cerr << "[valinor-engine] --parity-check requires --ref-file <path> or --ref-server <url>\n";
                return 2;
            }
        }

        auto cmp = engine::compare_parity(*ref_sample, actual, opts.thresholds);
        if (!cmp.ok()) {
            std::cerr << "[valinor-engine] parity comparison error: " << cmp.status().to_string() << "\n";
            return 1;
        }
        std::cout << "[parity-check] " << cmp.value().summary << "\n";
        return cmp.value().passed ? 0 : 1;
    }

    // Standard CLI generation output
    std::cout << "[valinor-engine] model=" << runner->spec().model_name
              << " arch=" << runner->spec().architecture
              << " tokens=";
    for (size_t i = 0; i < actual.generated_tokens.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << actual.generated_tokens[i];
    }
    const auto tel = runner->telemetry();
    std::cout << " | graphs(hits=" << tel.graph_hits
              << ",cap=" << tel.graph_captures
              << ",direct=" << tel.graph_direct_launches
              << ") hot_loop_violations=" << tel.hot_loop_violations << "\n";
    return 0;
}
