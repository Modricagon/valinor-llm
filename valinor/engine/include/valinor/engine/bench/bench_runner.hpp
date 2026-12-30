#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::engine::bench {

// ---------------------------------------------------------------------------
// Built-In Zero-Python Fast Benchmark (`valinor-engine --bench`) — ADR-0009 / ADR-0012 / Tier 1
//   - Default (`agentic_v1`, 8 categories, sum = 1.00):
//     chat (0.25), thinking (0.20), code (0.15), prose (0.10),
//     file_edit (0.10), summarization (0.10), math (0.05), json (0.05)
//   - Legacy (`--legacy` / `--bench-legacy`, `legacy_bb6`, exact 6 categories):
//     code (0.30), reasoning (0.20), prose (0.15), json (0.15), file_edit (0.10), summarization (0.10)
//   - Optional chat-template prompt wrapping (with --bench-raw-prompts escape hatch)
//   - Cold prefill sweep (default realistic depths: 1656, 6024, 11984, 23648 clamped to max_ctx)
//     with capture_taps = (drafter != nullptr) && !pure_prefill + commit/deferred-restore timing
//   - True TTFT + optional deterministic sampling (--bench-temp / --bench-seed)
//   - Optional batched concurrency bench (--bench-concurrency [N]: N slots x 32 decode_batch steps)
//   - Auto-calibrated hardware ceilings (--hw-cal) + built-in A/B regression comparator (--bench-compare)
//   - Architecture-agnostic IModelRunner& entrypoint + Markdown & JSON export
// ---------------------------------------------------------------------------

inline constexpr std::string_view kWeightProfileAgenticV1 = "agentic_v1";
inline constexpr std::string_view kWeightProfileLegacyBb6 = "legacy_bb6";
inline constexpr uint32_t         kDefaultAgenticMaxTokens = 2048u;

[[nodiscard]] std::string_view bench_weight_profile_name(bool legacy) noexcept;

enum class BenchScale : uint8_t {
    Standard = 0, // 2048 max tokens (EOS-stopped) in agentic_v1 / 128 in legacy_bb6; prefill {1656, 6024, 11984, 23648}; default concurrency 8
    Quick    = 1, // 2048 max tokens (EOS-stopped) in agentic_v1 / 64 in legacy_bb6 (16 on <=512 ctx); prefill {1656, 6024, 11984, 23648}
    Toy      = 2, // 16 decode tokens/category, prefill {32, 64} (<1s E2E!)
};

[[nodiscard]] std::string_view bench_scale_name(BenchScale scale) noexcept;
[[nodiscard]] std::optional<BenchScale> parse_bench_scale(std::string_view text) noexcept;

struct BenchPromptSpec {
    std::string_view         category;
    std::string_view         prompt_text;
    double                   weight = 1.0;
    std::vector<std::string> turns = {}; // Optional: empty = single-turn prompt_text; non-empty = sequential multi-turn user messages
};
using BenchPrompt = BenchPromptSpec;

struct BenchChatMessage {
    std::string role;    // "user" or "assistant"
    std::string content;
};

// Returns deterministic benchmark prompt corpus & category weights (ADR-0012 Rev 2):
//   legacy == false (`agentic_v1`, 8 categories, sum = 1.00):
//     chat (0.25, 4-turn dialogue), thinking (0.20), code (0.15), prose (0.10),
//     file_edit (0.10), summarization (0.10), math (0.05), json (0.05).
//   legacy == true (`legacy_bb6`, exact prior 6 categories, sum = 1.00):
//     code (0.30), reasoning (0.20), prose (0.15), json (0.15), file_edit (0.10), summarization (0.10).
[[nodiscard]] std::vector<BenchPromptSpec> builtin_bench_prompts(bool legacy = false);
[[nodiscard]] std::map<std::string, double> builtin_bench_weights(bool legacy = false);

// Optional callback wrapping raw category prompts with the model's real chat template.
// Returning an empty string falls back to raw prompt text.
using PromptFormatFn = std::function<std::string(std::string_view /*category*/, std::string_view /*raw_prompt*/)>;

// Optional callback wrapping a multi-turn conversation with the model's real chat template.
// Returning an empty string falls back to PromptFormatFn or raw dialogue formatting.
using ConversationFormatFn = std::function<std::string(
    std::string_view /*category*/,
    const std::vector<BenchChatMessage>& /*messages*/)>;

struct BenchConfig {
    BenchScale            scale                   = BenchScale::Standard;
    uint32_t              decode_tokens_override  = 0u;    // 0 = auto from weight_profile + scale
    bool                  decode_tokens_explicit  = false; // true when CLI/caller explicitly passed --bench-max-tokens / --bench-decode-tokens / --max-tokens
    std::vector<uint32_t> prefill_lengths;                 // empty = default for scale
    bool                  profile_roofline        = false;
    bool                  skip_prefill_sweep      = false;
    bool                  raw_prompts             = false; // --bench-raw-prompts escape hatch
    bool                  pure_prefill            = false; // --bench-pure-prefill kernel-only isolation
    bool                  legacy_weights          = false; // --legacy / --bench-legacy (legacy_bb6 6-cat mode)
    float                 temperature             = 0.0f;  // 0.0 = deterministic greedy
    uint64_t              seed                    = 42u;   // Deterministic Philox RNG seed
    uint32_t              concurrency             = 0u;    // 0 = disabled; >0 runs N slots x concurrency_steps decode_batch
    uint32_t              concurrency_steps       = 32u;   // Batched decode steps per concurrency run
    bool                  auto_hw_cal             = true;  // Startup 512 MiB read-only + 224 MiB H2D calibration
    double                calibrated_read_gbps    = 0.0;   // Pre-measured calibrated read-only ceiling (if >0)
    double                calibrated_pcie_h2d_gbps = 0.0;  // Pre-measured calibrated 224 MiB PCIe H2D ceiling (if >0)
    uint32_t              warmup_tokens           = 2u;
    PromptFormatFn        prompt_formatter;
    ConversationFormatFn  conversation_formatter;
    std::string           hardware_label;
    std::string           quant_label;
    std::string           drafter_label;
    std::string           date_label;
};

struct CategoryBenchResult {
    std::string category;
    double      weight              = 1.0;
    uint32_t    prompt_tokens       = 0u;
    uint32_t    generated_tokens    = 0u;
    uint32_t    updates             = 0u;
    uint32_t    turns               = 1u;  // 1 = single-turn; >1 = sequential multi-turn dialogue
    double      ttft_ms             = 0.0; // Cold Turn 1 TTFT only
    double      warm_ttft_ms        = 0.0; // Median warm TTFT for Turns 2..N (0.0 for single-turn)
    double      decode_ms           = 0.0;
    double      decode_tok_s        = 0.0;
    double      tok_per_update      = 1.0;
    double      update_p50_ms       = 0.0;
    double      update_p99_ms       = 0.0;
    double      achieved_gbps       = 0.0;
    double      roofline_pct        = 0.0;
    std::vector<double> update_latencies_ms;
};

struct PrefillBenchResult {
    uint32_t prompt_tokens = 0u;
    double   elapsed_ms    = 0.0;
    double   prefill_tok_s = 0.0;
};

struct ConcurrencyBenchResult {
    uint32_t n_slots          = 0u;
    uint32_t steps            = 0u;
    uint32_t generated_tokens = 0u;
    double   elapsed_ms       = 0.0;
    double   aggregate_tok_s  = 0.0;
    double   step_p50_ms      = 0.0;
    double   step_p99_ms      = 0.0;
};

struct BenchSummary {
    uint32_t    total_generated_tokens = 0u;
    uint32_t    total_updates          = 0u;
    double      total_decode_ms        = 0.0;
    double      weighted_decode_tok_s  = 0.0;
    double      peak_decode_tok_s      = 0.0;
    std::string peak_category;
    double      weighted_tok_per_upd   = 1.0;
    double      update_p50_ms          = 0.0;
    double      update_p99_ms          = 0.0;
    double      mean_ttft_ms           = 0.0;
    double      achieved_gbps          = 0.0;
    double      roofline_pct           = 0.0;
};

struct InEngineH2dSummary {
    uint64_t transfers                   = 0u;
    uint64_t total_bytes                 = 0u;
    double   total_ms                    = 0.0;
    double   in_engine_h2d_transfer_gbps = 0.0;
    uint64_t ffn_transfers               = 0u;
    uint64_t ffn_bytes                   = 0u;
    double   ffn_total_ms                = 0.0;
    double   ffn_gbps                    = 0.0;
    uint64_t fc_transfers                = 0u;
    uint64_t fc_bytes                    = 0u;
    double   fc_total_ms                 = 0.0;
    double   fc_gbps                     = 0.0;
};

struct BenchReport {
    std::string                           engine                   = "valinor-native";
    std::string                           model_name;
    std::string                           architecture;
    std::string                           hardware_label;
    std::string                           quant_label;
    std::string                           drafter_label;
    std::string                           date_label;
    std::string                           weight_profile           = std::string(kWeightProfileAgenticV1);
    std::map<std::string, double>         weights;
    BenchScale                            scale                    = BenchScale::Standard;
    uint32_t                              world_size               = 1u;
    uint32_t                              max_ctx                  = 0u;
    uint32_t                              max_tokens               = 0u;
    bool                                  speculative_active       = false;
    bool                                  chat_template_applied    = false;
    bool                                  pure_prefill             = false;
    float                                 temperature              = 0.0f;
    uint64_t                              seed                     = 42u;
    uint64_t                              active_weight_bytes      = 0u;
    double                                peak_gddr_gbps           = 0.0;
    double                                calibrated_read_gbps     = 0.0;
    double                                calibrated_pcie_h2d_gbps = 0.0;
    double                                bench_wall_ms            = 0.0;
    std::vector<CategoryBenchResult>      categories;
    std::vector<PrefillBenchResult>       prefill;
    BenchSummary                          summary{};
    std::optional<ConcurrencyBenchResult> concurrency;
    std::optional<RooflineSnapshot>       roofline;
    std::optional<InEngineH2dSummary>     in_engine_h2d;
};

struct BenchMetricDelta {
    std::string metric_name;
    std::string unit;
    double      baseline_value   = 0.0;
    double      current_value    = 0.0;
    double      delta_pct        = 0.0; // Signed % change: ((current - baseline) / baseline) * 100
    double      regression_pct   = 0.0; // Positive = slower/worse; negative = faster/better
    bool        higher_is_better = true;
    bool        regressed        = false;
};

struct BenchComparisonResult {
    double                        max_regress_pct = 2.0;
    bool                          passed          = true;
    bool                          profile_mismatch = false;
    std::string                   baseline_weight_profile;
    std::string                   current_weight_profile;
    std::vector<BenchMetricDelta> deltas;
    std::vector<std::string>      regressions;
};

// Resolves effective weight_profile from report metadata (or infers from weights/categories for pre-ADR-0012 JSONs).
[[nodiscard]] std::string resolve_bench_weight_profile(const BenchReport& report);

// Pure-C++ Zone 1 helpers
[[nodiscard]] core::Result<std::vector<uint32_t>> parse_prefill_lengths_csv(std::string_view csv);

[[nodiscard]] std::vector<uint32_t> resolve_prefill_lengths(
    const BenchConfig& cfg,
    uint32_t max_ctx);

[[nodiscard]] uint32_t resolve_decode_tokens(
    const BenchConfig& cfg,
    uint32_t max_ctx) noexcept;

[[nodiscard]] uint32_t resolve_default_concurrency(BenchScale scale) noexcept;

[[nodiscard]] uint32_t resolve_concurrency_steps(
    const BenchConfig& cfg,
    uint32_t max_ctx,
    uint32_t prompt_len) noexcept;

[[nodiscard]] std::vector<int32_t> encode_bench_prompt(
    const vocab::Tokenizer* tokenizer,
    std::string_view prompt_text,
    uint32_t vocab_size,
    uint32_t target_min_tokens,
    uint32_t max_prompt_tokens,
    uint32_t seed_offset,
    bool parse_special = false);

[[nodiscard]] std::vector<int32_t> build_cold_prefill_tokens(
    uint32_t length,
    uint32_t vocab_size,
    uint32_t seed = 0x56414C31u);

// Extracts clean user-facing assistant reply text from raw decoded model output
// (strips Muse ATEM `to=self` headers or `<think>...</think>` blocks and trailing EOG tags).
[[nodiscard]] std::string extract_bench_assistant_reply(std::string_view raw_text);

// Formats a multi-turn conversation into a plain fallback dialogue transcript when
// no Jinja chat template callback is active.
[[nodiscard]] std::string format_bench_raw_dialogue(const std::vector<BenchChatMessage>& messages);

[[nodiscard]] BenchSummary compute_weighted_bench_summary(
    const std::vector<CategoryBenchResult>& categories,
    uint64_t active_weight_bytes,
    double peak_gddr_gbps);

void apply_calibrated_bandwidth(
    BenchReport& report,
    double calibrated_read_gbps,
    double calibrated_pcie_h2d_gbps = 0.0) noexcept;

[[nodiscard]] std::string format_bench_report_text(const BenchReport& report);
[[nodiscard]] std::string format_bench_report_markdown(const BenchReport& report);
[[nodiscard]] std::string bench_report_to_json(const BenchReport& report);

[[nodiscard]] core::Result<BenchReport> parse_bench_report_json(std::string_view json_text);

[[nodiscard]] core::Status save_bench_report_json(
    const std::filesystem::path& path,
    const BenchReport& report,
    const core::IFileSystem* fs = nullptr);

[[nodiscard]] core::Result<BenchReport> load_bench_report_json(
    const std::filesystem::path& path,
    const core::IFileSystem* fs = nullptr);

[[nodiscard]] BenchComparisonResult compare_bench_reports(
    const BenchReport& baseline,
    const BenchReport& current,
    double max_regress_pct = 2.0);

[[nodiscard]] std::string format_bench_comparison_table(const BenchComparisonResult& cmp);

// Live GPU benchmark execution against any loaded IModelRunner (zero disk reloads!).
[[nodiscard]] core::Result<BenchReport> run_benchmark(
    IModelRunner& runner,
    const vocab::Tokenizer* tokenizer,
    const BenchConfig& cfg = {});

// ---------------------------------------------------------------------------
// WP-H3 All-33-Quant + Mixed-Quant GPU Micro-Roofline Sweep (--bench-quants)
// ---------------------------------------------------------------------------
struct QuantBenchConfig {
    int      device_id      = -1;     // < 0 => preferred discrete Wave32 GPU
    uint32_t square_n       = 6656u;  // Square GEMM rows (N)
    uint32_t square_k       = 6656u;  // Square GEMM cols (K)
    uint32_t ffn_n          = 19968u; // SwiGLU FFN intermediate rows (N)
    uint32_t ffn_k          = 6656u;  // SwiGLU FFN hidden cols (K)
    uint32_t prefill_t      = 512u;   // Prefill token count (T)
    uint32_t decode_warmup  = 3u;
    uint32_t decode_iters   = 8u;
    uint32_t prefill_warmup = 2u;
    uint32_t prefill_iters  = 5u;
    uint32_t l2_flush_mb    = 128u;   // 0 => skip MALL/L2 flush between decode iters
    bool     gfx12_wmma_on  = true;
    bool     gfx12_tiled_act_on = true;
};

struct QuantShapeTiming {
    uint64_t weight_bytes    = 0u;
    double   t1_ms           = 0.0;
    double   t1_gbps         = 0.0;
    double   t1_bw_pct       = 0.0;
    double   t16_ms          = 0.0;
    double   t16_gbps        = 0.0;
    double   t16_bw_pct      = 0.0;
    double   t512_ms         = 0.0;
    double   t512_tflops     = 0.0;
    double   t512_pct_of_q4k = 0.0;
};

struct QuantBenchRow {
    std::string      quant_name;
    double           bpw            = 0.0;
    bool             is_native_float = false;
    bool             compiled       = false;
    QuantShapeTiming square{};
    QuantShapeTiming swiglu{};
};

struct MixedQuantBenchRow {
    std::string name;
    std::string quant_a;
    std::string quant_b;
    double      swiglu_t16_ms           = 0.0;
    double      swiglu_ref_t16_ms       = 0.0;
    double      swiglu_t16_overhead_pct = 0.0;
    double      swiglu_t512_ms          = 0.0;
    double      swiglu_ref_t512_ms      = 0.0;
    double      swiglu_t512_overhead_pct = 0.0;
    double      qkvg_t16_ms             = 0.0;
    double      qkvg_ref_t16_ms         = 0.0;
    double      qkvg_t16_overhead_pct   = 0.0;
    double      qkvg_t512_ms            = 0.0;
    double      qkvg_ref_t512_ms        = 0.0;
    double      qkvg_t512_overhead_pct  = 0.0;
};

struct QuantBenchGates {
    bool                     gate_a_passed = true; // Lower-BPW T=16 ms <= 1.10 * Q4_K ms
    bool                     gate_b_passed = true; // Mixed SwiGLU & QKVG <= +12% overhead
    bool                     gate_c_passed = true; // Every block quant >= 75% Q4_K prefill TFLOPS
    bool                     all_passed    = true;
    std::vector<std::string> gate_a_failures;
    std::vector<std::string> gate_b_failures;
    std::vector<std::string> gate_c_failures;
};

struct QuantBenchReport {
    std::string                     gpu_name;
    std::string                     gcn_arch_name;
    bool                            gfx12_native_wmma    = false;
    double                          calibrated_read_gbps = 0.0;
    uint32_t                        l2_flush_mb          = 0u;
    uint32_t                        square_n             = 6656u;
    uint32_t                        square_k             = 6656u;
    uint32_t                        ffn_n                = 19968u;
    uint32_t                        ffn_k                = 6656u;
    uint32_t                        prefill_t            = 512u;
    double                          wall_ms              = 0.0;
    std::vector<QuantBenchRow>      quants;
    std::vector<MixedQuantBenchRow> mixed_pairs;
    QuantBenchGates                 gates{};
};

void evaluate_quant_bench_gates(QuantBenchReport& report);
[[nodiscard]] std::string format_quant_bench_text(const QuantBenchReport& report);
[[nodiscard]] std::string quant_bench_report_to_json(const QuantBenchReport& report);
[[nodiscard]] core::Result<QuantBenchReport> run_quant_micro_roofline_bench(
    const QuantBenchConfig& cfg = {});

// ---------------------------------------------------------------------------
// WP-H4 Tier-1 Long-Context Decode Scaling Probe (--bench-long-ctx)
// ---------------------------------------------------------------------------
struct LongCtxBenchConfig {
    std::vector<uint32_t> depths               = {512u, 8192u, 16384u, 32768u};
    uint32_t              warmup_updates       = 2u;
    uint32_t              decode_updates       = 16u;
    uint32_t              l2_flush_mb          = 0u;
    double                calibrated_read_gbps = 0.0;
    std::string           hardware_label;
    std::string           gcn_arch_name;
};

struct LongCtxPointResult {
    uint32_t kv_tokens            = 0u;
    uint32_t decode_tokens_step   = 1u;
    uint32_t updates              = 0u;
    uint32_t generated_tokens     = 0u;
    double   update_p50_ms        = 0.0;
    double   update_p99_ms        = 0.0;
    double   tok_per_update       = 1.0;
    double   decode_tok_s         = 0.0;
    uint64_t kv_bytes_read        = 0u;
    uint64_t graph_captures_delta = 0u;
    uint64_t attn_flops           = 0u;
};

struct LongCtxBenchReport {
    std::string                     model_name;
    std::string                     architecture;
    std::string                     hardware_label;
    std::string                     gcn_arch_name;
    uint32_t                        world_size               = 1u;
    uint32_t                        max_ctx                  = 0u;
    bool                            speculative_active       = false;
    double                          calibrated_read_gbps     = 0.0;
    std::vector<LongCtxPointResult> points;
    uint32_t                        baseline_kv_tokens       = 0u;
    uint32_t                        max_kv_tokens            = 0u;
    double                          delta_ms                 = 0.0;
    uint64_t                        delta_kv_bytes           = 0u;
    double                          physical_kv_read_ms      = 0.0;
    double                          gate_limit_ms            = 1.5;
    uint64_t                        graph_thrash_captures    = 0u;
    bool                            passed                   = true;
    double                          wall_ms                  = 0.0;
    uint32_t                        n_full_attn_layers       = 0u;
    uint32_t                        n_swa_attn_layers        = 0u;
    uint32_t                        swa_window               = 0u;
    uint32_t                        n_head_q                 = 0u;
    uint32_t                        head_dim                 = 0u;
    uint64_t                        delta_attn_flops         = 0u;
    double                          peak_fp16_wmma_tflops    = 0.0;
    double                          physical_attn_compute_ms = 0.0;
    double                          physical_total_ms        = 0.0;
};

[[nodiscard]] uint64_t compute_kv_bytes_read_per_step(
    const ModelSpec& spec,
    kernels::KvDtype k_dtype,
    kernels::KvDtype v_dtype,
    uint32_t kv_len) noexcept;
[[nodiscard]] uint64_t compute_attn_flops_per_step(
    const ModelSpec& spec,
    uint32_t step_t,
    uint32_t kv_len) noexcept;
[[nodiscard]] double estimate_fp16_operating_wmma_peak_tflops(
    std::string_view gcn_arch_name,
    uint32_t world_size = 1u) noexcept;
void finalize_long_ctx_report(LongCtxBenchReport& report, double calibrated_read_gbps) noexcept;
[[nodiscard]] std::string format_long_ctx_report_text(const LongCtxBenchReport& report);
[[nodiscard]] std::string long_ctx_report_to_json(const LongCtxBenchReport& report);
[[nodiscard]] core::Result<LongCtxBenchReport> run_long_ctx_benchmark(
    IModelRunner& runner,
    const LongCtxBenchConfig& cfg = {});

// ---------------------------------------------------------------------------
// 2-Layer Quant-Slice Roofline Profiler (--bench-slice, Rules A/B/C)
// ---------------------------------------------------------------------------
struct SliceBenchConfig {
    uint32_t    warmup_steps         = 5u;
    uint32_t    decode_steps         = 40u;
    uint32_t    profile_decode_steps = 10u;
    uint32_t    prefill_tokens       = 512u;
    uint32_t    prefill_iters        = 6u;
    uint32_t    l2_flush_mb          = 0u;
    double      calibrated_read_gbps = 0.0;
    double      load_ms              = 0.0;
    std::string hardware_label;
    std::string quant_label;
};

struct SliceDecodeMetrics {
    uint32_t T                     = 1u;
    uint32_t steps                 = 0u;
    double   step_p50_ms           = 0.0;
    double   step_p99_ms           = 0.0;
    double   layer_gemm_ms         = 0.0;
    double   attention_ms          = 0.0;
    double   norm_ms               = 0.0;
    double   tp_p2p_ms             = 0.0;
    double   lm_head_ms            = 0.0;
    double   embed_ms              = 0.0;
    double   sample_ms             = 0.0;
    double   layer_total_ms        = 0.0;
    double   outer_ms              = 0.0;
    double   eff_read_gbps         = 0.0;
    double   bw_pct                = 0.0;
    double   projected_52l_step_ms = 0.0;
    bool     mall_artifact_flag    = false;
};

struct SlicePrefillMetrics {
    uint32_t T              = 512u;
    uint32_t iters          = 0u;
    double   elapsed_p50_ms = 0.0;
    double   prefill_tok_s  = 0.0;
    double   layer_gemm_ms  = 0.0;
    double   attention_ms   = 0.0;
    double   norm_ms        = 0.0;
    double   tp_p2p_ms      = 0.0;
    double   lm_head_ms     = 0.0;
    double   embed_ms       = 0.0;
    double   sample_ms      = 0.0;
    double   layer_total_ms = 0.0;
    double   outer_ms       = 0.0;
    double   eff_tflops     = 0.0;
};

struct SliceBenchReport {
    std::string         model_name;
    std::string         architecture;
    std::string         quant_label;
    std::string         hardware_label;
    uint32_t            world_size              = 1u;
    uint32_t            n_layers                = 0u;
    uint32_t            max_ctx                 = 0u;
    double              load_ms                 = 0.0;
    bool                all_fp8_w_scales_finite = true;
    uint64_t            active_weight_bytes     = 0u;
    uint64_t            layer_weight_bytes      = 0u;
    uint64_t            layer_params            = 0u;
    double              calibrated_read_gbps    = 0.0;
    uint32_t            l2_flush_mb             = 0u;
    SliceDecodeMetrics  decode_t1{};
    SliceDecodeMetrics  decode_t16{};
    SlicePrefillMetrics prefill_t512{};
    double              wall_ms                 = 0.0;
};

void apply_slice_calibrated_bw(SliceBenchReport& report, double calibrated_read_gbps) noexcept;
[[nodiscard]] std::string format_slice_bench_text(const SliceBenchReport& report);
[[nodiscard]] std::string slice_bench_report_to_json(const SliceBenchReport& report);
[[nodiscard]] core::Result<SliceBenchReport> run_slice_benchmark(
    IModelRunner& runner,
    const SliceBenchConfig& cfg = {});

// ---------------------------------------------------------------------------
// WP 1D.1 RDNA 4 Stride-Aliasing Microbenchmark & Roofline Diagnostic (--bench-shapes)
// ---------------------------------------------------------------------------
enum class ShapeBenchOp : uint8_t {
    Gemm   = 0, // Y[T, N] = X[T, K] * W[N, K]^T       (FLOPs = 2 * T * N * K)
    SwiGlu = 1, // Y[T, N] = SwiGLU(X[T, K], Wg, Wu)   (FLOPs = 4 * T * N * K)
    Qkvg   = 2, // Q/K/V/G = X[T, K] * [Wq,Wk,Wv,Wg]^T (FLOPs = 2 * T * sum(rows) * K)
};

[[nodiscard]] std::string_view shape_bench_op_name(ShapeBenchOp op) noexcept;

struct ShapeBenchSpec {
    std::string  name;
    ShapeBenchOp op           = ShapeBenchOp::Gemm;
    uint32_t     n            = 4096u;
    uint32_t     k            = 4096u;
    uint32_t     qkvg_rows[4] = {0u, 0u, 0u, 0u};
};

struct ShapeBenchConfig {
    int                         device_id          = -1; // < 0 => preferred discrete Wave32 GPU
    uint32_t                    prefill_t          = 2048u;
    uint32_t                    warmup_iters       = 3u;
    uint32_t                    measure_iters      = 7u;
    bool                        gfx12_wmma_on      = true;
    bool                        gfx12_tiled_act_on = true;
    std::vector<ShapeBenchSpec> shapes; // empty => default_shape_aliasing_specs()
};

struct ShapeBenchCell {
    std::string shape_name;
    std::string op_name;
    std::string quant_name;
    uint32_t    t            = 2048u;
    uint32_t    n            = 0u;
    uint32_t    k            = 0u;
    uint32_t    tile_bytes   = 0u;
    bool        tile_pow2    = false;
    bool        k_pow2       = false;
    uint64_t    weight_bytes = 0u;
    double      elapsed_ms    = 0.0;
    double      tflops        = 0.0;
    double      peak_pct      = 0.0;
    double      fp16_peak_pct = 0.0;
};

struct ShapeBenchReport {
    std::string                 gpu_name;
    std::string                 gcn_arch_name;
    uint32_t                    wgp_count                  = 0u; // hipDeviceProp_t::multiProcessorCount on RDNA (1 WGP = 2 CUs)
    uint32_t                    cu_count                   = 0u; // Physical CUs (2 * wgp_count on RDNA)
    double                      clock_mhz                  = 0.0;
    double                      wmma_peak_tflops           = 0.0;
    double                      fp16_operating_peak_tflops = 0.0;
    bool                        gfx12_native_wmma          = false;
    bool                        gfx12_tiled_act   = false;
    uint32_t                    prefill_t         = 2048u;
    double                      wall_ms           = 0.0;
    std::vector<ShapeBenchCell> cells;
};

[[nodiscard]] std::vector<ShapeBenchSpec> default_shape_aliasing_specs();
[[nodiscard]] double compute_wmma_peak_tflops(
    uint32_t wgp_count,
    double clock_mhz,
    bool is_gfx12,
    bool fp8_wmma_active) noexcept;
[[nodiscard]] std::string format_shape_bench_text(const ShapeBenchReport& report);
[[nodiscard]] std::string shape_bench_report_to_json(const ShapeBenchReport& report);
[[nodiscard]] core::Result<ShapeBenchReport> run_shape_aliasing_bench(
    const ShapeBenchConfig& cfg = {});

} // namespace valinor::engine::bench
