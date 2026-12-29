#include "valinor/core/autopilot.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/log.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/bench/auto_tuner.hpp"
#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/parity.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
    bool                  valinor_auto      = true;
    std::filesystem::path model_path;
    std::filesystem::path draft_path;
    std::filesystem::path loop_adapter_path;
    std::optional<uint32_t> n_ctx;
    std::optional<uint32_t> n_ubatch;
    std::optional<engine::kernels::KvDtype> kv_k;
    std::optional<engine::kernels::KvDtype> kv_v;
    bool                  no_graphs         = false;
    uint32_t              tp_world_size     = 0u; // 0 = default (1 GPU unless VALINOR_TP set), >=1 = explicit physical TP
    uint32_t              tp_same_gpu       = 0u;
    std::optional<uint32_t> tp_q8_prefill_threshold;
    std::optional<core::TpDraftShardMode> tp_draft_shard_mode;
    std::optional<core::Gfx12NativeWmmaMode> gfx12_native_wmma_mode;
    std::vector<double>   shard_weights;
    std::vector<int32_t>  prompt_ids;
    uint32_t              max_tokens        = 16u;
    float                 temperature       = 0.0f;
    int32_t               top_k             = 0;
    float                 top_p             = 1.0f;
    float                 min_p             = 0.0f;
    uint64_t              seed              = 42u;
    std::optional<uint32_t>            loop_count;
    std::optional<uint32_t>            loop_start;
    std::optional<uint32_t>            loop_end;
    std::optional<uint32_t>            loop_max_count;
    std::optional<engine::LoopKvMode>  loop_kv_mode;

    // DENSE_HOST_STREAM & dynamic prefill reclamation flags (WP 1B.2 / WP 1C.4)
    std::optional<bool>     dense_host_stream;
    std::optional<bool>     host_embed;
    std::optional<bool>     host_drafter_fc;
    std::optional<uint32_t> overflow_ffn_layers;
    engine::DenseStreamDecodeMode dense_stream_decode = engine::DenseStreamDecodeMode::Auto;
    std::optional<bool>     ubatch_fit_nkv;

    // Speculative decoding & XGrammar flags (WP 1.7)
    bool                  suffix_draft          = false;
    uint32_t              spec_draft_n_max      = 15u;
    float                 tree_alpha            = 0.7f;
    float                 tree_min_p            = 0.02f;
    uint32_t              suffix_depth          = 8u;
    uint32_t              gemm_split_k          = 0u;
    std::string           json_schema_arg;
    std::optional<uint32_t> spec_prefill_evict;
    std::optional<bool>     spec_skip_prefill_taps;

    // Built-in Benchmark, Roofline Profiler & Live Auto-Tuner flags (WP 1.9)
    bool                  run_hw_cal            = false;
    std::filesystem::path hw_cal_json_path;
    bool                  run_bench             = false;
    engine::bench::BenchScale bench_scale       = engine::bench::BenchScale::Standard;
    uint32_t              bench_decode_tokens   = 0u;
    std::vector<uint32_t> bench_prefill_lens;
    std::filesystem::path bench_json_path;
    bool                  profile_roofline      = false;
    bool                  run_auto_tune         = false;
    bool                  auto_tune_quick       = false;
    std::filesystem::path auto_tune_dir;
    std::filesystem::path auto_tune_json_path;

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
        << "  -md, --draft-model <path>  Optional DFlash2 drafter GGUF\n"
        << "  --suffix-draft             Enable always-on zero-VRAM suffix/n-gram drafter\n"
        << "  --spec-draft-n-max <N>     Max draft tree nodes (1..15, default: 15)\n"
        << "  --tree-alpha <f>           Speculative DFS tree depth discount alpha (default: 0.7)\n"
        << "  --tree-min-p <f>           Speculative DFS tree min-p pruning threshold (default: 0.02)\n"
        << "  --spec-prefill-evict <N>   Evict drafter DynamicPool lease during prefills >= N tokens\n"
        << "  --spec-skip-prefill-taps   Skip hidden-state taps on non-tail prefill chunks\n"
        << "  --no-spec-skip-prefill-taps Disable skipping non-tail prefill taps\n"
        << "  --ubatch-fit-nkv           Fit prefill ubatch dynamically to live n_kv bucket\n"
        << "  --no-ubatch-fit-nkv        Disable dynamic n_kv-bucketed ubatch fitting\n"
        << "  --dense-host-stream        Enable DENSE_HOST_STREAM (0 MiB WDDM Shared spill on 16 GiB)\n"
        << "  --no-dense-host-stream     Disable DENSE_HOST_STREAM (force ALL_VRAM)\n"
        << "  --host-embed               Place repacked token_embd.weight in GPU-mapped pinned host RAM\n"
        << "  --no-host-embed            Keep token_embd.weight in VRAM\n"
        << "  --host-drafter-fc          Place DFlash2 fc.weight in pinned host RAM (staged during decode tail)\n"
        << "  --no-host-drafter-fc       Keep DFlash2 fc.weight resident in VRAM\n"
        << "  --overflow-ffn-layers <N>  Stream N interleaved overflow FFN layers from pinned host RAM\n"
        << "  --dense-stream-decode <m>  Decode streaming mode: auto | mapped | staged (default: auto)\n"
        << "  -b, --batch-size <N>       Max prefill chunk / batch size\n"
        << "  -ub, --ubatch-size <N>     Max prefill micro-batch size\n"
        << "  --json-schema <file|str>   Constrain generation on GPU via XGrammar JSON Schema\n"
        << "  --valinor-auto <on|off>    Enable or disable Autopilot (default: on)\n"
        << "  --valinor-auto-dry-run     Run pre-HIP hardware probe + Autopilot (~20 ms) and exit\n"
        << "  --json                     Emit Autopilot dry-run output as JSON\n"
        << "  -c, --ctx, --ctx-size <N>  Context length (default: 4096)\n"
        << "  --kv-k, -ctk <dtype>       K cache dtype: f16|fp8|q8|q6|q5|q4 (default: f16)\n"
        << "  --kv-v, -ctv <dtype>       V cache dtype: f16|fp8|q8|q6|q5|q4 (default: f16)\n"
        << "  --no-graphs                Disable static HIP Graph capture\n"
        << "  --tp <N>                   Physical N-GPU tensor parallel (1..N, or env VALINOR_TP)\n"
        << "  --tp-same-gpu <N>          Virtual N-rank TP on 1 GPU (N >= 2)\n"
        << "  --tp-draft-shard <m>       TP-shard multi-layer drafters: auto | on | off (default: auto, n_layers>=3)\n"
        << "  --no-tp-draft-shard        Disable TP drafter sharding (Rank-0-only kill switch)\n"
        << "  --gfx12-native-wmma <m>    RDNA 4 (gfx12) native FP8 WMMA prefill: auto | on | off (default: auto)\n"
        << "  --no-gfx12-native-wmma     Disable gfx12 native WMMA prefill (FP16-unpack kill switch)\n"
        << "  --tp-q8-prefill-threshold <T> Token threshold for Q8 prefill AllReduce (default: 64, 0=off)\n"
        << "  --shard-weights <csv>      Calibrated asymmetric TP weights (e.g. 0.6,0.4)\n"
        << "  --prompt-ids <csv>         Comma-separated prompt token IDs (e.g. 1,2,3,4)\n"
        << "  --max-tokens <N>           Tokens to generate (default: 16)\n"
        << "  --temp <f>                 Sampling temperature (0.0 = deterministic greedy)\n"
        << "  --top-k <N>                Top-K sampling filter\n"
        << "  --top-p <f>                Top-P nucleus filter\n"
        << "  --min-p <f>                Min-P filter\n"
        << "  --seed <u64>               Deterministic Philox RNG seed\n"
        << "  --loop-adapter <path>      Optional standalone looping adapter GGUF\n"
        << "  --loop-count <N>           Layer loop repetitions (default: model/adapter or 1)\n"
        << "  --loop-max-count <N>       Max pre-allocated loop iterations (PerIter/Shared)\n"
        << "  --loop-start <L>           Loop start layer index\n"
        << "  --loop-end <L>             Loop end layer index (exclusive)\n"
        << "  --loop-kv-mode <mode>      shared | per_iter (default: shared)\n"
        << "  --dump-ref <path>          Run greedy decode and save golden parity dump (.json/.bin)\n"
        << "  --parity-check             Run greedy temp=0 parity verifier (exits 0=PASS, 1=FAIL)\n"
        << "  --ref-file <path>          Golden parity dump file (.json or .bin)\n"
        << "  --ref-server <url>         External OpenAI/completion reference server URL\n"
        << "  --max-logit-diff <f>       Max allowed absolute logit difference (default: 0.05)\n"
        << "  --min-cosine <f>           Min allowed logit cosine similarity (default: 0.999)\n"
        << "  --require-logits           Fail --parity-check if ref lacks logits/top_logprobs\n"
        << "  --max-top-logprob-diff <f> Max allowed |logprob| diff for top-K logprobs (default: 0.5)\n"
        << "  --hw-cal                   Run live 512 MiB Read-Only vs D2D Copy + 224 MB H2D GPU calibration\n"
        << "  --hw-cal-json <path>       Export GPU hardware calibration JSON\n"
        << "  --bench                    Run built-in 5-category decode + cold prefill benchmark\n"
        << "  --bench-quick              Run quick built-in benchmark\n"
        << "  --bench-scale <mode>       Benchmark scale: standard | quick | toy\n"
        << "  --bench-decode-tokens <N>  Override generated tokens per benchmark category\n"
        << "  --bench-prefill-lens <csv> Cold prefill lengths CSV (default: 2048,8192,16384,32768)\n"
        << "  --bench-json <path>        Export machine-readable benchmark report JSON\n"
        << "  --profile-roofline         Enable live per-phase GPU/host Roofline Profiler\n"
        << "  --auto-tune                Run live coordinate-descent auto-tuner (0 disk reloads)\n"
        << "  --auto-tune-quick          Use fast mini-probes during --auto-tune\n"
        << "  --auto-tune-dir <dir>      Config directory for tuned-profiles/<sig>.json\n"
        << "  --auto-tune-json <path>    Export machine-readable auto-tune report JSON\n"
        << "  --config-dir <dir>         Alias for --auto-tune-dir (honored by --valinor-auto-dry-run)\n"
        << "  --gemm-split-k <N>         Explicit GEMM split-K override (0 = auto, 1..4)\n";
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
        } else if (arg == "-m" || arg == "--model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.model_path = std::filesystem::path(*v);
        } else if (arg == "-md" || arg == "--draft-model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.draft_path = std::filesystem::path(*v);
        } else if (arg == "--ctx" || arg == "-c" || arg == "--ctx-size") {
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
        } else if (arg == "--no-graphs") {
            opts.no_graphs = true;
        } else if (arg == "--tp") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.tp_world_size = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--tp-same-gpu") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.tp_same_gpu = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--tp-q8-prefill-threshold") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.tp_q8_prefill_threshold = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--tp-draft-shard") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = core::parse_tp_draft_shard_mode(*v);
            if (!m.has_value()) {
                err = "invalid --tp-draft-shard mode: " + std::string(*v) + " (expected auto|on|off)";
                return false;
            }
            opts.tp_draft_shard_mode = *m;
        } else if (arg == "--no-tp-draft-shard") {
            opts.tp_draft_shard_mode = core::TpDraftShardMode::Off;
        } else if (arg == "--gfx12-native-wmma") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = core::parse_gfx12_native_wmma_mode(*v);
            if (!m.has_value()) {
                err = "invalid --gfx12-native-wmma mode: " + std::string(*v) + " (expected auto|on|off)";
                return false;
            }
            opts.gfx12_native_wmma_mode = *m;
        } else if (arg == "--no-gfx12-native-wmma") {
            opts.gfx12_native_wmma_mode = core::Gfx12NativeWmmaMode::Off;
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
        } else if (arg == "--loop-adapter") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_adapter_path = std::filesystem::path(*v);
        } else if (arg == "--loop-count") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_count = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--loop-max-count") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_max_count = static_cast<uint32_t>(std::stoul(std::string(*v)));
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
        } else if (arg == "--require-logits") {
            opts.thresholds.require_logits = true;
        } else if (arg == "--max-top-logprob-diff") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.thresholds.max_top_logprob_diff = std::stof(std::string(*v));
        } else if (arg == "--suffix-draft") {
            opts.suffix_draft = true;
        } else if (arg == "--spec-draft-n-max") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.spec_draft_n_max = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--tree-alpha") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.tree_alpha = std::stof(std::string(*v));
        } else if (arg == "--tree-min-p") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.tree_min_p = std::stof(std::string(*v));
        } else if (arg == "--json-schema") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.json_schema_arg = std::string(*v);
        } else if (arg == "--spec-prefill-evict") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.spec_prefill_evict = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--spec-skip-prefill-taps") {
            opts.spec_skip_prefill_taps = true;
        } else if (arg == "--no-spec-skip-prefill-taps") {
            opts.spec_skip_prefill_taps = false;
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
        } else if (arg == "--host-drafter-fc") {
            opts.host_drafter_fc = true;
        } else if (arg == "--no-host-drafter-fc") {
            opts.host_drafter_fc = false;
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
        } else if (arg == "--allow-token-mismatch") {
            opts.thresholds.require_exact_tokens = false;
        } else if (arg == "--hw-cal") {
            opts.run_hw_cal = true;
        } else if (arg == "--hw-cal-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.run_hw_cal       = true;
            opts.hw_cal_json_path = std::filesystem::path(*v);
        } else if (arg == "--bench") {
            opts.run_bench = true;
        } else if (arg == "--bench-quick") {
            opts.run_bench   = true;
            opts.bench_scale = engine::bench::BenchScale::Quick;
        } else if (arg == "--bench-scale") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto sc = engine::bench::parse_bench_scale(*v);
            if (!sc.has_value()) {
                err = "invalid --bench-scale: " + std::string(*v);
                return false;
            }
            opts.run_bench   = true;
            opts.bench_scale = *sc;
        } else if (arg == "--bench-decode-tokens") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.bench_decode_tokens = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--bench-prefill-lens") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto lens = engine::bench::parse_prefill_lengths_csv(*v);
            if (!lens.ok()) {
                err = lens.status().to_string();
                return false;
            }
            opts.bench_prefill_lens = std::move(lens.value());
        } else if (arg == "--bench-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.bench_json_path = std::filesystem::path(*v);
        } else if (arg == "--profile-roofline") {
            opts.profile_roofline = true;
        } else if (arg == "--auto-tune") {
            opts.run_auto_tune = true;
        } else if (arg == "--auto-tune-quick") {
            opts.run_auto_tune   = true;
            opts.auto_tune_quick = true;
        } else if (arg == "--auto-tune-dir" || arg == "--config-dir") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.auto_tune_dir = std::filesystem::path(*v);
        } else if (arg == "--auto-tune-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.auto_tune_json_path = std::filesystem::path(*v);
        } else if (arg == "--suffix-depth") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.suffix_depth = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--gemm-split-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.gemm_split_k = static_cast<uint32_t>(std::stoul(std::string(*v)));
        } else if (arg == "--no-suffix-draft") {
            opts.suffix_draft = false;
        } else {
            err = "unrecognized option: " + std::string(arg);
            return false;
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
    inp.hw         = std::move(hw_res.value());
    inp.model      = std::move(model_res.value());
    inp.overrides  = core::parse_user_overrides(raw_args, env);
    inp.config_dir = opts.auto_tune_dir.empty() ? core::default_config_dir(env) : opts.auto_tune_dir;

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
    body["prompt"]        = std::vector<int32_t>(prompt_ids.begin(), prompt_ids.end());
    body["n_predict"]     = max_tokens;
    body["temperature"]   = 0.0;
    body["top_k"]         = 1;
    body["return_tokens"] = true;
    body["n_probs"]       = 16;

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
    if (j.contains("completion_probabilities") &&
        j["completion_probabilities"].is_array() &&
        !j["completion_probabilities"].empty() &&
        j["completion_probabilities"][0].is_object() &&
        j["completion_probabilities"][0].contains("top_logprobs") &&
        j["completion_probabilities"][0]["top_logprobs"].is_array()) {
        for (const auto& item : j["completion_probabilities"][0]["top_logprobs"]) {
            if (item.is_object() &&
                item.contains("id") && item["id"].is_number_integer() &&
                item.contains("logprob") && item["logprob"].is_number()) {
                ref.first_step_top_logprobs.push_back(engine::TopLogprobEntry{
                    item["id"].get<int32_t>(),
                    item["logprob"].get<float>(),
                });
            }
        }
    }
    return ref;
}

core::Result<std::vector<std::string>> load_vocab_tokens_from_gguf(const std::filesystem::path& model_path) {
    core::RealFileSystem io;
    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = false;
    opts.validate_tensor_bounds = false;
    auto gguf_res = core::read_gguf_sharded(model_path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf = gguf_res.value();
    if (!gguf.shards.empty()) {
        for (const auto& [k, v] : gguf.shards[0].kv) {
            if (k.size() >= 7u && k.compare(k.size() - 7u, 7u, ".tokens") == 0) {
                if (const auto* arr = v.as_array(); arr != nullptr && !arr->elements.empty()) {
                    std::vector<std::string> vocab;
                    vocab.reserve(arr->elements.size());
                    for (const auto& elem : arr->elements) {
                        if (auto sv = elem.as_string(); sv.has_value()) {
                            vocab.emplace_back(*sv);
                        } else {
                            vocab.emplace_back();
                        }
                    }
                    return vocab;
                }
            }
        }
    }
    return core::Status::Error(core::ErrorCode::NotFound, "GGUF missing tokenizer .tokens array");
}

std::string resolve_json_schema_text(const std::string& arg) {
    std::error_code ec;
    const std::filesystem::path p(arg);
    if (std::filesystem::exists(p, ec) && std::filesystem::is_regular_file(p, ec)) {
        std::ifstream ifs(p, std::ios::binary);
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    return arg;
}

core::Result<engine::ParitySample> run_generation(
    engine::IModelRunner& runner,
    std::span<const int32_t> prompt_ids,
    uint32_t max_tokens,
    const engine::SamplingConfig& sampling,
    bool capture_logits,
    bool use_muse_high_level) {
    engine::ParitySample out{};
    out.model_name = runner.spec().model_name;
    out.prompt_tokens.assign(prompt_ids.begin(), prompt_ids.end());

    if (use_muse_high_level) {
        auto* muse = dynamic_cast<engine::models::MuseGlimmerRunner*>(&runner);
        if (muse != nullptr) {
            engine::models::MuseGlimmerRunner::GenerateOptions gopts{};
            gopts.seq_id           = 0u;
            gopts.prompt_tokens    = prompt_ids;
            gopts.max_tokens       = max_tokens;
            gopts.sampling.base    = sampling;
            gopts.use_prefix_cache = true;
            gopts.stop_on_eos      = (muse->grammar_matcher() != nullptr);
            if (capture_logits) {
                // Capture step-0 (prefill) logits on the very first emitted token before any
                // speculative verify_tree / decode_step overwrites last_logits_f32_!
                gopts.on_token = [&](int32_t, const engine::spec::CpuSampleResult*) -> bool {
                    if (out.first_step_logits.empty()) {
                        auto lg = runner.get_last_logits_f32();
                        if (lg.ok()) {
                            out.first_step_logits = std::move(lg.value());
                        }
                    }
                    return true;
                };
            }
            auto gr = muse->generate(gopts);
            if (!gr.ok()) {
                return gr.status();
            }
            out.generated_tokens = std::move(gr.value().tokens);
            if (capture_logits && out.first_step_logits.empty()) {
                auto lg = runner.get_last_logits_f32();
                if (lg.ok()) {
                    out.first_step_logits = std::move(lg.value());
                }
            }
            return out;
        }
    }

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

    if (opts.run_hw_cal) {
        auto cal_devs = engine::runtime::query_hip_device_info();
        if (!cal_devs.ok()) {
            std::cerr << "[valinor-engine] --hw-cal HIP device query failed: "
                      << cal_devs.status().to_string() << "\n";
            return 1;
        }
        std::vector<int> target_ids;
        for (const auto& d : cal_devs.value()) {
            if (d.wave32_valid && core::is_m1_supported_gpu_arch(d.arch) && !d.is_integrated) {
                target_ids.push_back(d.device_id);
            }
        }
        if (target_ids.empty()) {
            auto pref_res = engine::runtime::select_preferred_hip_device(cal_devs.value());
            if (!pref_res.ok()) {
                std::cerr << "[valinor-engine] --hw-cal no supported Wave32 GPU found: "
                          << pref_res.status().to_string() << "\n";
                return 1;
            }
            target_ids.push_back(pref_res.value());
        }

        nlohmann::json root = nlohmann::json::object();
        nlohmann::json gpus_json = nlohmann::json::array();
        for (int dev_id : target_ids) {
            auto bw_res = engine::runtime::measure_gpu_bandwidth_512_mib(dev_id, 2u, 7u);
            if (!bw_res.ok()) {
                std::cerr << "[valinor-engine] --hw-cal GPU " << dev_id << " failed: "
                          << bw_res.status().to_string() << "\n";
                return 1;
            }
            const auto& bw = bw_res.value();
            std::cout << "[hw-cal] GPU " << bw.device_id << ": " << bw.name
                      << " (" << bw.gcn_arch_name << ")\n"
                      << "  read_only_512_mib_gbps : " << bw.read_only_512_mib_gbps
                      << " GB/s (median " << bw.read_median_ms << " ms for "
                      << (bw.read_buffer_bytes >> 20u) << " MiB)\n"
                      << "  d2d_copy_512_mib_gbps  : " << bw.d2d_copy_512_mib_gbps
                      << " GB/s (median " << bw.copy_median_ms << " ms for 2x"
                      << (bw.copy_buffer_bytes >> 20u) << " MiB)\n"
                      << "  pcie_h2d_224_mib_gbps  : " << bw.pcie_h2d_224_mib_gbps
                      << " GB/s (median " << bw.h2d_median_ms << " ms for "
                      << (static_cast<double>(bw.h2d_buffer_bytes) / (1024.0 * 1024.0)) << " MiB)\n";
            gpus_json.push_back({
                {"device_id", bw.device_id},
                {"name", bw.name},
                {"gcn_arch_name", bw.gcn_arch_name},
                {"read_buffer_bytes", bw.read_buffer_bytes},
                {"copy_buffer_bytes", bw.copy_buffer_bytes},
                {"h2d_buffer_bytes", bw.h2d_buffer_bytes},
                {"read_only_512_mib_gbps", bw.read_only_512_mib_gbps},
                {"calibrated_sustained_read_gbps", bw.read_only_512_mib_gbps},
                {"d2d_copy_512_mib_gbps", bw.d2d_copy_512_mib_gbps},
                {"pcie_h2d_224_mib_gbps", bw.pcie_h2d_224_mib_gbps},
                {"read_median_ms", bw.read_median_ms},
                {"copy_median_ms", bw.copy_median_ms},
                {"h2d_median_ms", bw.h2d_median_ms},
            });
        }
        if (!gpus_json.empty()) {
            root["read_only_512_mib_gbps"]         = gpus_json[0]["read_only_512_mib_gbps"];
            root["calibrated_sustained_read_gbps"] = gpus_json[0]["read_only_512_mib_gbps"];
            root["d2d_copy_512_mib_gbps"]          = gpus_json[0]["d2d_copy_512_mib_gbps"];
            root["pcie_h2d_224_mib_gbps"]          = gpus_json[0]["pcie_h2d_224_mib_gbps"];
        }
        root["gpus"] = std::move(gpus_json);

        if (!opts.hw_cal_json_path.empty()) {
            core::RealFileSystem io;
            const std::string jtext = root.dump(2) + "\n";
            if (auto st = io.write_all(
                    opts.hw_cal_json_path,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(jtext.data()), jtext.size())); !st.ok()) {
                std::cerr << "[valinor-engine] failed writing --hw-cal-json: " << st.to_string() << "\n";
                return 1;
            }
        } else if (opts.dry_run_json) {
            std::cout << root.dump(2) << "\n";
        }
        if (opts.model_path.empty()) {
            return 0;
        }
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
    lcfg.model_path               = opts.model_path;
    lcfg.max_ctx                  = opts.n_ctx.value_or(4096u);
    lcfg.max_prefill_chunk        = opts.n_ubatch.value_or(512u);
    lcfg.kv_k_dtype               = opts.kv_k.value_or(engine::kernels::KvDtype::F16);
    lcfg.kv_v_dtype               = opts.kv_v.value_or(engine::kernels::KvDtype::F16);
    lcfg.enable_graphs            = !opts.no_graphs;
    lcfg.capture_full_logits      = opts.parity_check || !opts.dump_ref_file.empty();
    lcfg.host_embed               = opts.host_embed.value_or(false);
    lcfg.overflow_ffn_layers      = opts.overflow_ffn_layers.value_or(0u);
    lcfg.dense_stream_decode_mode = opts.dense_stream_decode;
    lcfg.ubatch_fit_nkv           = opts.ubatch_fit_nkv.value_or(false);
    lcfg.spec_skip_prefill_taps   = opts.spec_skip_prefill_taps.value_or(false);
    lcfg.spec_prefill_evict_tokens = opts.spec_prefill_evict.value_or(0u);
    {
        core::RealEnvProvider env_q8;
        if (opts.tp_q8_prefill_threshold.has_value()) {
            lcfg.tp_q8_prefill_threshold = *opts.tp_q8_prefill_threshold;
        } else if (env_q8.is_set("VALINOR_TP_Q8_PREFILL_THRESHOLD")) {
            const int64_t ev = env_q8.get_int("VALINOR_TP_Q8_PREFILL_THRESHOLD", 64);
            lcfg.tp_q8_prefill_threshold = static_cast<uint32_t>(std::max<int64_t>(0, ev));
        }
        // Resolve RDNA 4 (gfx12) native FP8 WMMA prefill (CLI > Env > Autopilot > GPU arch auto)
        const bool default_g12 = (gpu_arch == core::GpuArch::Gfx12);
        lcfg.gfx12_native_wmma = default_g12;
        if (auto vgw = env_q8.get("VALINOR_GFX12_NATIVE_WMMA"); vgw.has_value()) {
            if (auto m = core::parse_gfx12_native_wmma_mode(*vgw); m.has_value()) {
                lcfg.gfx12_native_wmma = (*m == core::Gfx12NativeWmmaMode::Auto)
                                             ? default_g12
                                             : (*m == core::Gfx12NativeWmmaMode::On);
            }
        }
        if (opts.gfx12_native_wmma_mode.has_value()) {
            lcfg.gfx12_native_wmma = (*opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::Auto)
                                         ? default_g12
                                         : (*opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::On);
        }
    }

    auto model_sum = core::read_gguf_summary(opts.model_path);
    std::optional<core::AutopilotPlan> active_plan;
    bool resolved_host_drafter_fc = false;
    {
        core::RealEnvProvider env_fc;
        if (auto vfc = env_fc.get("VALINOR_HOST_DRAFTER_FC"); vfc.has_value()) {
            resolved_host_drafter_fc = (*vfc != "0" && *vfc != "false" && *vfc != "off");
        }
    }
    if (opts.host_drafter_fc.has_value()) {
        resolved_host_drafter_fc = *opts.host_drafter_fc;
    }

    if (opts.valinor_auto) {
        core::RealEnvProvider env;
        core::RealHwProbe     probe;
        auto hw_res = probe.probe(env);
        if (hw_res.ok() && model_sum.ok()) {
            core::AutopilotInput inp{};
            inp.hw         = std::move(hw_res.value());
            inp.model      = model_sum.value();
            inp.overrides  = core::parse_user_overrides(raw_args, env);
            inp.config_dir = opts.auto_tune_dir.empty() ? core::default_config_dir(env) : opts.auto_tune_dir;
            if (!opts.draft_path.empty()) {
                if (auto draft_sum = core::read_gguf_summary(opts.draft_path); draft_sum.ok()) {
                    inp.drafter = std::move(draft_sum.value());
                }
            }
            const auto plan = core::plan_autopilot(inp);
            for (const auto& w : plan.warnings) {
                std::cerr << "[valinor-engine] warning: " << w << "\n";
            }
            if (plan.active && plan.supported) {
                active_plan = plan;
                if (!opts.n_ctx.has_value() && plan.n_ctx > 0) {
                    lcfg.max_ctx = static_cast<uint32_t>(plan.n_ctx);
                }
                if (!opts.n_ubatch.has_value() && plan.n_ubatch > 0) {
                    lcfg.max_prefill_chunk = static_cast<uint32_t>(plan.n_ubatch);
                }
                if (!opts.kv_k.has_value()) {
                    lcfg.kv_k_dtype = map_core_kv_dtype(plan.kv_k_dtype);
                }
                if (!opts.kv_v.has_value()) {
                    lcfg.kv_v_dtype = map_core_kv_dtype(plan.kv_v_dtype);
                }
                if (!opts.host_embed.has_value()) {
                    lcfg.host_embed = plan.host_embed;
                }
                if (!opts.host_drafter_fc.has_value()) {
                    core::RealEnvProvider env_fc;
                    if (!env_fc.is_set("VALINOR_HOST_DRAFTER_FC")) {
                        resolved_host_drafter_fc = plan.host_drafter_fc;
                    }
                }
                if (!opts.overflow_ffn_layers.has_value()) {
                    lcfg.overflow_ffn_layers = plan.host_stream_ffn_layers;
                }
                if (!opts.ubatch_fit_nkv.has_value()) {
                    lcfg.ubatch_fit_nkv = plan.ubatch_fit_nkv;
                }
                if (!opts.spec_skip_prefill_taps.has_value()) {
                    lcfg.spec_skip_prefill_taps = plan.spec_skip_prefill_taps;
                }
                if (!opts.spec_prefill_evict.has_value() && plan.spec_prefill_evict_tokens > 0) {
                    lcfg.spec_prefill_evict_tokens = static_cast<uint32_t>(plan.spec_prefill_evict_tokens);
                }
                if (!opts.tp_q8_prefill_threshold.has_value()) {
                    lcfg.tp_q8_prefill_threshold = static_cast<uint32_t>(std::max<int32_t>(0, plan.tp_q8_prefill_threshold));
                }
                if (!opts.gfx12_native_wmma_mode.has_value() ||
                    *opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::Auto) {
                    lcfg.gfx12_native_wmma = plan.gfx12_native_wmma;
                }
                if (const auto orig_draft = opts.draft_path;
                    core::apply_autopilot_draft_decision(plan, opts.draft_path)) {
                    std::cerr << "[valinor-engine] Autopilot disabled drafter for local-VRAM fit; ignoring -md "
                              << orig_draft.string() << "\n";
                }
            }
        }
    }

    // If user explicitly passed --dense-host-stream with --valinor-auto off, enable host_embed if unset
    if (opts.dense_host_stream.has_value()) {
        if (!*opts.dense_host_stream) {
            if (!opts.host_embed.has_value())          lcfg.host_embed          = false;
            if (!opts.host_drafter_fc.has_value())     resolved_host_drafter_fc = false;
            if (!opts.overflow_ffn_layers.has_value()) lcfg.overflow_ffn_layers = 0u;
        } else if (!opts.valinor_auto && !opts.host_embed.has_value()) {
            lcfg.host_embed = true;
        }
    }

    // Ensure non-explicit context covers prompt + generation tokens (e.g. compact toy models)
    if (!opts.n_ctx.has_value()) {
        const uint32_t min_needed = static_cast<uint32_t>(opts.prompt_ids.size()) + opts.max_tokens + 64u;
        if (lcfg.max_ctx < min_needed) {
            lcfg.max_ctx = min_needed;
        }
    }

    uint32_t drafter_n_layers = 0u;
    if (!opts.draft_path.empty()) {
        auto dspec = engine::spec::read_dflash2_spec(opts.draft_path);
        if (!dspec.ok()) {
            std::cerr << "[valinor-engine] failed reading draft GGUF spec: " << dspec.status().to_string() << "\n";
            return 1;
        }
        drafter_n_layers = dspec.value().n_layers;
        lcfg.tap_layers  = dspec.value().resolved_tap_layers();
    }

    if (opts.tp_same_gpu >= 2u) {
        lcfg.world = engine::runtime::WorldConfig::same_gpu_virtual_world(
            device_id, opts.tp_same_gpu, gpu_arch, opts.shard_weights);
    } else {
        core::RealEnvProvider env;
        const bool preserve_order =
            env.is_set("HIP_VISIBLE_DEVICES") || env.is_set("ROCR_VISIBLE_DEVICES");
        const auto tp_devs = engine::runtime::filter_tp_hip_devices(devs.value(), preserve_order);

        uint32_t req_tp = opts.tp_world_size;
        if (req_tp == 0u) {
            if (auto vtp = env.get("VALINOR_TP"); vtp.has_value()) {
                if (auto parsed = core::parse_valinor_tp_env(*vtp); parsed.has_value()) {
                    if (parsed->explicit_world_size.has_value()) {
                        req_tp = static_cast<uint32_t>(*parsed->explicit_world_size);
                    } else if (parsed->enabled) {
                        req_tp = (tp_devs.size() >= 2u) ? static_cast<uint32_t>(tp_devs.size()) : 1u;
                    }
                }
            }
        }
        if (req_tp >= 2u) {
            if (tp_devs.size() < req_tp) {
                std::cerr << "[valinor-engine] requested --tp " << req_tp
                          << " but only " << tp_devs.size() << " supported discrete Wave32 GPU(s) visible\n";
                return 1;
            }
            engine::runtime::WorldConfig wcfg{};
            wcfg.rank             = 0u;
            wcfg.world_size       = req_tp;
            wcfg.same_gpu_virtual = false;
            wcfg.ranks.reserve(req_tp);
            const bool use_custom_w = (opts.shard_weights.size() == req_tp);
            for (uint32_t r = 0u; r < req_tp; ++r) {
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
                rinfo.shard_weight       = use_custom_w ? opts.shard_weights[r] : (1.0 / static_cast<double>(req_tp));
                rinfo.is_unified         = d.is_unified;
                rinfo.name               = d.name;
                rinfo.pci_bus_id         = d.pci_bus_id;
                wcfg.ranks.push_back(std::move(rinfo));
            }
            lcfg.world = std::move(wcfg);
            device_id  = lcfg.world.ranks[0].device_id;
            gpu_arch   = lcfg.world.ranks[0].arch;
        } else {
            lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
        }
    }

    lcfg.loop_adapter_path       = opts.loop_adapter_path;
    lcfg.loop_start_override     = opts.loop_start;
    lcfg.loop_end_override       = opts.loop_end;
    lcfg.loop_count_override     = opts.loop_count;
    lcfg.loop_max_count_override = opts.loop_max_count;
    lcfg.loop_kv_mode_override   = opts.loop_kv_mode;

    // Resolve optional TP-sharded multi-layer drafter policy (CLI > Env > Autopilot/TunedProfile > Auto n_layers>=3)
    bool use_tp_draft_shard = false;
    if (!opts.draft_path.empty() && lcfg.world.world_size >= 2u) {
        core::RealEnvProvider env_ds;
        core::TpDraftShardMode mode = core::TpDraftShardMode::Auto;
        if (opts.tp_draft_shard_mode.has_value()) {
            mode = *opts.tp_draft_shard_mode;
        } else if (auto v = env_ds.get("VALINOR_TP_DRAFT_SHARD"); v.has_value()) {
            if (auto pm = core::parse_tp_draft_shard_mode(*v); pm.has_value()) {
                mode = *pm;
            }
        }
        if (mode == core::TpDraftShardMode::On) {
            use_tp_draft_shard = true;
        } else if (mode == core::TpDraftShardMode::Off) {
            use_tp_draft_shard = false;
        } else if (active_plan.has_value() &&
                   static_cast<uint32_t>(active_plan->world_size) == lcfg.world.world_size) {
            use_tp_draft_shard = active_plan->tp_draft_shard;
        } else {
            use_tp_draft_shard = core::should_auto_tp_shard_drafter(lcfg.world.world_size, drafter_n_layers);
        }
    }

    const bool use_compact_drafter =
        (lcfg.world.world_size == 1u) && (lcfg.host_embed || lcfg.overflow_ffn_layers > 0u);
    const bool eff_host_drafter_fc =
        (lcfg.world.world_size == 1u) && resolved_host_drafter_fc;
    const uint32_t draft_max_ingest = use_compact_drafter ? 128u : 512u;

    uint64_t drafter_dyn_bytes = 0u;
    if (!opts.draft_path.empty()) {
        auto dyn_est = engine::spec::DFlash2Drafter::estimate_required_dynamic_pool_bytes(
            opts.draft_path, lcfg.world.world_size, use_tp_draft_shard,
            eff_host_drafter_fc, draft_max_ingest);
        if (!dyn_est.ok()) {
            std::cerr << "[valinor-engine] failed sizing drafter DynamicPool: " << dyn_est.status().to_string() << "\n";
            return 1;
        }
        drafter_dyn_bytes = dyn_est.value();
    }

    // Size DynamicPool accurately for DFlash2 + staging when DENSE_HOST_STREAM is active.
    // On tight-VRAM single-GPU with --spec-prefill-evict active (WP 1C.4), DFlash2 evicts during
    // prefill (giving DynamicPool to 2-slot staging) and decode reuses idle prefill_slab as Slot 0
    // -> DynamicPool needs only max(drafter, staging_2slot) instead of their sum (-435 MiB VRAM!).
    uint64_t staging_2slot_bytes = 0u;
    if (lcfg.overflow_ffn_layers > 0u) {
        const uint64_t raw_layer_b =
            (model_sum.ok() && model_sum.value().ffn_dense_bytes > 0u && model_sum.value().block_count > 0u)
                ? (model_sum.value().ffn_dense_bytes / model_sum.value().block_count)
                : (216ull << 20u);
        const uint64_t pad_b = std::min<uint64_t>(4ull << 20u, std::max<uint64_t>(65536ull, raw_layer_b / 16ull));
        const uint64_t per_rank_b =
            (raw_layer_b + pad_b + lcfg.world.world_size - 1u) / std::max<uint32_t>(1u, lcfg.world.world_size);
        staging_2slot_bytes = 2ull * ((per_rank_b + 255ull) & ~255ull) + (2ull << 20u);
    }
    const bool use_prefill_slab_staging =
        use_compact_drafter &&
        (lcfg.overflow_ffn_layers > 0u) &&
        (lcfg.spec_prefill_evict_tokens > 0u) &&
        (lcfg.max_parallel_slots == 1u) &&
        (drafter_dyn_bytes > 0u) &&
        ((active_plan.has_value() && active_plan->prefill_slab_decode_staging) ||
         (lcfg.max_prefill_chunk > 16u));
    if (!use_tp_draft_shard && lcfg.world.world_size >= 2u && drafter_dyn_bytes > 0u) {
        lcfg.dynamic_pool_bytes             = std::max<uint64_t>(lcfg.dynamic_pool_bytes, staging_2slot_bytes);
        lcfg.rank0_dynamic_pool_extra_bytes += drafter_dyn_bytes;
    } else if (use_prefill_slab_staging) {
        lcfg.dynamic_pool_bytes = std::max<uint64_t>(
            lcfg.dynamic_pool_bytes, std::max<uint64_t>(drafter_dyn_bytes, staging_2slot_bytes));
    } else {
        lcfg.dynamic_pool_bytes = std::max<uint64_t>(lcfg.dynamic_pool_bytes, drafter_dyn_bytes + staging_2slot_bytes);
    }

    if (lcfg.host_embed || lcfg.overflow_ffn_layers > 0u) {
        std::cerr << "[valinor-engine] DENSE_HOST_STREAM: host_embed=" << (lcfg.host_embed ? "on" : "off")
                  << " host_drafter_fc=" << (eff_host_drafter_fc ? "on" : "off")
                  << " prefill_slab_staging=" << (use_prefill_slab_staging ? "on" : "off")
                  << " overflow_ffn_layers=" << lcfg.overflow_ffn_layers
                  << " decode_mode=" << engine::dense_stream_decode_mode_name(lcfg.dense_stream_decode_mode)
                  << " ctx=" << lcfg.max_ctx
                  << " ubatch=" << lcfg.max_prefill_chunk
                  << " kv=" << engine::kernels::kv_dtype_name(lcfg.kv_k_dtype) << "/"
                  << engine::kernels::kv_dtype_name(lcfg.kv_v_dtype)
                  << " dyn_pool_mib=" << (lcfg.dynamic_pool_bytes >> 20u)
                  << " ubatch_fit_nkv=" << (lcfg.ubatch_fit_nkv ? "on" : "off")
                  << " skip_taps=" << (lcfg.spec_skip_prefill_taps ? "on" : "off")
                  << " spec_evict=" << lcfg.spec_prefill_evict_tokens << "\n";
    }

    if (auto st = runner->load(lcfg); !st.ok()) {
        std::cerr << "[valinor-engine] model load failed: " << st.to_string() << "\n";
        return 1;
    }

    // Optional DFlash2 / Suffix / Composite drafter & XGrammar JSON Schema setup
    std::unique_ptr<engine::spec::DFlash2Drafter>   dflash_drafter;
    std::unique_ptr<engine::spec::SuffixDrafter>    suffix_drafter;
    std::unique_ptr<engine::spec::CompositeDrafter> composite_drafter;
    std::unique_ptr<engine::spec::GrammarCompilerCache> grammar_cache;
    std::unique_ptr<engine::spec::GrammarMatcher>       grammar_matcher;

    auto* muse = dynamic_cast<engine::models::MuseGlimmerRunner*>(runner.get());
    const bool want_high_level = (!opts.draft_path.empty() || opts.suffix_draft || !opts.json_schema_arg.empty());

    if (muse != nullptr) {
        if (!opts.draft_path.empty()) {
            dflash_drafter = std::make_unique<engine::spec::DFlash2Drafter>();
            engine::spec::DFlash2LoadConfig dcfg{};
            dcfg.draft_path                = opts.draft_path;
            dcfg.device_id                 = device_id;
            dcfg.vram_arena                = &muse->rank_arena(0u);
            dcfg.shared_token_embd         = muse->shared_token_embd(0u);
            dcfg.shared_lm_head            = muse->shared_lm_head(0u);
            if (muse->world_size() >= 2u) {
                dcfg.tp_lm_head_ranks.reserve(muse->world_size());
                dcfg.tp_ranks.reserve(muse->world_size());
                for (uint32_t r = 0u; r < muse->world_size(); ++r) {
                    engine::spec::DFlash2TpLmHeadRank tr{};
                    tr.device_id    = muse->rank_device_id(r);
                    tr.W_lm_head    = muse->shared_lm_head(r);
                    tr.vocab_offset = muse->shared_lm_head_vocab_offset(r);
                    tr.stream       = &muse->rank_stream(r);
                    dcfg.tp_lm_head_ranks.push_back(tr);

                    engine::spec::DFlash2TpRankConfig rk{};
                    rk.rank                = r;
                    rk.device_id           = muse->rank_device_id(r);
                    rk.vram_arena          = &muse->rank_arena(r);
                    rk.shared_token_embd   = muse->shared_token_embd(r);
                    rk.shared_lm_head      = muse->shared_lm_head(r);
                    rk.vocab_offset        = muse->shared_lm_head_vocab_offset(r);
                    rk.stream              = &muse->rank_stream(r);
                    rk.tap_bufs_dev        = muse->tap_buffers_dev(r);
                    rk.header_tap_bufs_dev = muse->header_tap_buffers_dev(r);
                    dcfg.tp_ranks.push_back(std::move(rk));
                }
                dcfg.tp_world      = &muse->tp_world();
                dcfg.tp_shard_body = use_tp_draft_shard;
            }
            // DFlash2 applies the raw shared lm_head projection without target logit_scale/softcap,
            // keeping unary logits on the exact same scale as the bilinear selector codebooks!
            dcfg.lm_logit_scale            = 1.0f;
            dcfg.lm_logit_softcap          = 0.0f;
            dcfg.evict_for_prefill_enabled = true;
            dcfg.enable_graphs             = !opts.no_graphs;
            dcfg.host_fc_weight            = eff_host_drafter_fc;
            dcfg.max_ingest_tokens         = draft_max_ingest;
            if (eff_host_drafter_fc && muse->decode_staging_slab_dev(0u) != nullptr) {
                dcfg.fc_stage_vram_ptr   = muse->decode_staging_slab_dev(0u);
                dcfg.fc_stage_vram_bytes = muse->decode_staging_slab_bytes(0u);
            }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP && !defined(_WIN32)
            // Promote selector codebooks (~395 MiB) into VRAM ONLY when the target fits natively
            // (zero DENSE_HOST_STREAM overflow) and >= 576 MiB free VRAM remains on rank 0.
            if (lcfg.overflow_ffn_layers == 0u && !lcfg.host_embed && !lcfg.world.same_gpu_virtual) {
                auto dg = engine::runtime::HipDeviceGuard::make(device_id);
                if (dg.ok()) {
                    size_t free_b = 0u, total_b = 0u;
                    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                        free_b >= 576ull * 1024ull * 1024ull) {
                        dcfg.selector_codebooks_in_vram = true;
                    }
                }
            }
#endif
            if (auto st = dflash_drafter->load(dcfg); !st.ok()) {
                std::cerr << "[valinor-engine] DFlash2 load failed: " << st.to_string() << "\n";
                return 1;
            }
            if (lcfg.host_embed || lcfg.overflow_ffn_layers > 0u) {
                const auto& vt = muse->rank_arena(0u).telemetry();
                const auto  ds = dflash_drafter->stats();
                const double m = 1.0 / (1024.0 * 1024.0);
                std::cerr << "[valinor-engine] VRAM Zones (rank 0): Static="
                          << (static_cast<double>(vt.static_weights.capacity_bytes) * m) << " MiB"
                          << " StateAndKv=" << (static_cast<double>(vt.state_and_kv.capacity_bytes) * m) << " MiB"
                          << " Scratch=" << (static_cast<double>(vt.activation_scratch.capacity_bytes) * m) << " MiB"
                          << " (prefill_slab=" << (static_cast<double>(muse->decode_staging_slab_bytes(0u)) * m) << " MiB"
                          << ", host_taps=" << (static_cast<double>(muse->prefill_tap_pinned_bytes(0u)) * m) << " MiB)"
                          << " DynamicPool=" << (static_cast<double>(vt.dynamic_pool.capacity_bytes) * m) << " MiB"
                          << " (dflash_vram=" << (static_cast<double>(dflash_drafter->resident_vram_bytes()) * m) << " MiB"
                          << ", dflash_host_fc=" << (static_cast<double>(ds.host_fc_bytes) * m) << " MiB)"
                          << " | ArenaTotal=" << (static_cast<double>(vt.total_vram_capacity_bytes) * m) << " MiB\n";
            }
        }
        if (opts.suffix_draft || opts.run_auto_tune) {
            engine::spec::SuffixDrafterConfig scfg{};
            scfg.max_draft_len = std::clamp<uint32_t>(opts.suffix_depth, 1u, engine::DraftTree::kMaxNodes - 1u);
            auto sdr = engine::spec::SuffixDrafter::create(scfg);
            if (!sdr.ok()) {
                std::cerr << "[valinor-engine] SuffixDrafter init failed: " << sdr.status().to_string() << "\n";
                return 1;
            }
            suffix_drafter = std::make_unique<engine::spec::SuffixDrafter>(std::move(sdr.value()));
        }

        if (dflash_drafter && suffix_drafter) {
            composite_drafter = std::make_unique<engine::spec::CompositeDrafter>(
                suffix_drafter.get(), dflash_drafter.get());
            muse->set_drafter(composite_drafter.get());
        } else if (dflash_drafter) {
            muse->set_drafter(dflash_drafter.get());
        } else if (suffix_drafter && opts.suffix_draft) {
            muse->set_drafter(suffix_drafter.get());
        }

        if (opts.gemm_split_k > 0u) {
            muse->set_gemm_split_k_override(opts.gemm_split_k);
        }
        if (opts.profile_roofline) {
            muse->set_profile_roofline(true);
        }

        engine::TreeConfig tcfg{};
        tcfg.alpha     = opts.tree_alpha;
        tcfg.min_p     = opts.tree_min_p;
        tcfg.max_nodes = std::clamp<uint32_t>(opts.spec_draft_n_max, 1u, engine::DraftTree::kMaxNodes);
        tcfg.pad_to    = engine::DraftTree::kMaxNodes;
        muse->set_tree_config(tcfg);

        if (!opts.json_schema_arg.empty()) {
            auto vocab_res = load_vocab_tokens_from_gguf(opts.model_path);
            if (!vocab_res.ok()) {
                std::cerr << "[valinor-engine] --json-schema failed reading vocab: "
                          << vocab_res.status().to_string() << "\n";
                return 1;
            }
            auto cache_res = engine::spec::GrammarCompilerCache::create(
                vocab_res.value(),
                engine::spec::GrammarVocabKind::Raw,
                {muse->spec().eos_token_id});
            if (!cache_res.ok()) {
                std::cerr << "[valinor-engine] XGrammar init failed: " << cache_res.status().to_string() << "\n";
                return 1;
            }
            grammar_cache = std::make_unique<engine::spec::GrammarCompilerCache>(std::move(cache_res.value()));
            const std::string schema_str = resolve_json_schema_text(opts.json_schema_arg);
            auto m_res = grammar_cache->create_matcher(engine::spec::GrammarSpec::json_schema(schema_str));
            if (!m_res.ok()) {
                std::cerr << "[valinor-engine] XGrammar schema compile failed: " << m_res.status().to_string() << "\n";
                return 1;
            }
            grammar_matcher = std::make_unique<engine::spec::GrammarMatcher>(std::move(m_res.value()));
            muse->set_grammar_matcher(grammar_matcher.get());
        }
    }

    if (opts.run_auto_tune) {
        if (muse == nullptr) {
            std::cerr << "[valinor-engine] --auto-tune currently requires MuseGlimmerRunner\n";
            return 1;
        }
        core::RealEnvProvider env;
        core::RealHwProbe     probe;
        std::string hw_sig = "unknown_hw";
        if (auto hw_res = probe.probe(env); hw_res.ok()) {
            hw_sig = core::compute_hardware_signature(hw_res.value());
        }
        uint64_t model_hash   = 0u;
        uint64_t drafter_hash = 0u;
        if (auto ms = core::read_gguf_summary(opts.model_path); ms.ok()) {
            model_hash = ms.value().header_hash;
        }
        if (!opts.draft_path.empty()) {
            if (auto ds = core::read_gguf_summary(opts.draft_path); ds.ok()) {
                drafter_hash = ds.value().header_hash;
            }
        }

        std::optional<engine::vocab::Tokenizer> tok_opt;
        if (auto tr = engine::vocab::Tokenizer::load_from_gguf_path(opts.model_path); tr.ok()) {
            tok_opt.emplace(std::move(tr.value()));
        }

        engine::bench::AutoTuneConfig acfg{};
        acfg.hardware_signature     = hw_sig;
        acfg.model_header_hash      = model_hash;
        acfg.drafter_header_hash    = drafter_hash;
        acfg.model_name             = muse->spec().model_name;
        acfg.world_size             = muse->world_size();
        acfg.has_drafter            = (muse->drafter() != nullptr);
        acfg.drafter_n_layers       = dflash_drafter ? dflash_drafter->spec().n_layers : 0u;
        acfg.has_suffix_drafter     = (suffix_drafter != nullptr && (composite_drafter != nullptr || opts.suffix_draft));
        acfg.quick_mode             = opts.auto_tune_quick;
        acfg.probe_decode_tokens    = opts.auto_tune_quick ? 12u : 24u;
        acfg.probe_prompt_tokens    = opts.auto_tune_quick ? 12u : 16u;
        acfg.config_dir             = opts.auto_tune_dir.empty() ? core::default_config_dir(env) : opts.auto_tune_dir;
        acfg.baseline.draft_n_max   = static_cast<int32_t>(opts.spec_draft_n_max);
        acfg.baseline.tree_alpha    = static_cast<double>(opts.tree_alpha);
        acfg.baseline.tree_min_p    = static_cast<double>(opts.tree_min_p);
        acfg.baseline.suffix_lookup_depth = static_cast<int32_t>(opts.suffix_depth);
        acfg.baseline.gemm_split_k            = static_cast<int32_t>(opts.gemm_split_k);
        acfg.baseline.tp_q8_prefill_threshold = static_cast<int32_t>(muse->tp_q8_prefill_threshold());
        acfg.baseline.tp_draft_shard          = dflash_drafter ? dflash_drafter->is_tp_sharded() : false;
        acfg.baseline.shard_weights           = lcfg.world.shard_weights();

        auto eval_fn = engine::bench::make_live_runner_evaluator(
            *muse, tok_opt ? &(*tok_opt) : nullptr, suffix_drafter.get(), composite_drafter.get(), acfg);
        auto at_res = engine::bench::run_auto_tune(acfg, eval_fn);
        if (!at_res.ok()) {
            std::cerr << "[valinor-engine] --auto-tune failed: " << at_res.status().to_string() << "\n";
            return 1;
        }
        engine::bench::apply_candidate_live(
            *muse, suffix_drafter.get(), composite_drafter.get(), at_res.value().winner.candidate);
        std::cout << engine::bench::format_auto_tune_report_text(at_res.value());
        if (!opts.auto_tune_json_path.empty()) {
            core::RealFileSystem io;
            const std::string jtext = engine::bench::auto_tune_report_to_json(at_res.value());
            if (auto st = io.write_all(
                    opts.auto_tune_json_path,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(jtext.data()), jtext.size())); !st.ok()) {
                std::cerr << "[valinor-engine] failed writing --auto-tune-json: " << st.to_string() << "\n";
                return 1;
            }
        }
        if (!opts.run_bench) {
            return 0;
        }
    }

    if (opts.run_bench) {
        if (muse == nullptr) {
            std::cerr << "[valinor-engine] --bench currently requires MuseGlimmerRunner\n";
            return 1;
        }
        std::optional<engine::vocab::Tokenizer> tok_opt;
        if (auto tr = engine::vocab::Tokenizer::load_from_gguf_path(opts.model_path); tr.ok()) {
            tok_opt.emplace(std::move(tr.value()));
        }

        std::string gpu_label;
        for (const auto& d : devs.value()) {
            if (d.device_id == device_id) {
                gpu_label = std::to_string(muse->world_size()) + "x " + d.name + " (" + d.gcn_arch_name + ")";
                break;
            }
        }
        std::string quant_label = "Native";
        if (auto ms = core::read_gguf_summary(opts.model_path); ms.ok()) {
            quant_label = std::string(core::get_quant_type_info(ms.value().dominant_weight_quant).name);
        }
        std::string drafter_label;
        if (dflash_drafter && suffix_drafter) {
            drafter_label = "DFlash2+Suffix";
        } else if (dflash_drafter) {
            drafter_label = "DFlash2";
        } else if (suffix_drafter && opts.suffix_draft) {
            drafter_label = "Suffix";
        }

        engine::bench::BenchConfig bcfg{};
        bcfg.scale                  = opts.bench_scale;
        bcfg.decode_tokens_override = opts.bench_decode_tokens;
        bcfg.prefill_lengths        = opts.bench_prefill_lens;
        bcfg.profile_roofline       = opts.profile_roofline;
        bcfg.hardware_label         = gpu_label;
        bcfg.quant_label            = quant_label;
        bcfg.drafter_label          = drafter_label;

        auto bres = engine::bench::run_benchmark(*muse, tok_opt ? &(*tok_opt) : nullptr, bcfg);
        if (!bres.ok()) {
            std::cerr << "[valinor-engine] --bench failed: " << bres.status().to_string() << "\n";
            return 1;
        }
        std::cout << engine::bench::format_bench_report_text(bres.value()) << "\n";
        std::cout << engine::bench::format_bench_report_markdown(bres.value()) << "\n";
        if (!opts.bench_json_path.empty()) {
            if (auto st = engine::bench::save_bench_report_json(opts.bench_json_path, bres.value()); !st.ok()) {
                std::cerr << "[valinor-engine] failed saving --bench-json: " << st.to_string() << "\n";
                return 1;
            }
        }
        return 0;
    }

    engine::SamplingConfig sampling{};
    sampling.temperature = (opts.parity_check || !opts.dump_ref_file.empty()) ? 0.0f : opts.temperature;
    sampling.top_k       = opts.top_k;
    sampling.top_p       = opts.top_p;
    sampling.min_p       = opts.min_p;
    sampling.rng_seed    = opts.seed;

    auto gen_res = run_generation(
        *runner, opts.prompt_ids, opts.max_tokens, sampling, lcfg.capture_full_logits, want_high_level);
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
              << ") hot_loop_violations=" << tel.hot_loop_violations;
    if (tel.spec_steps > 0u) {
        std::cout << " | spec(steps=" << tel.spec_steps
                  << ",acc=" << tel.spec_accepted_tokens
                  << ",tok_per_upd=" << tel.spec_tok_per_update()
                  << ",spine=" << tel.spec_spine_accepts
                  << ",side=" << tel.spec_side_branch_accepts
                  << ",compacts=" << tel.kv_compact_launches << ")";
    }
    std::cout << "\n";
    return 0;
}
