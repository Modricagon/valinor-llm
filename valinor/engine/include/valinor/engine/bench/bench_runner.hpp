#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::engine::bench {

// ---------------------------------------------------------------------------
// Built-In Zero-Python Fast Benchmark (`valinor-engine --bench`) — ADR-0009 / Tier 1
//   - 6 BetterBench-weighted decode categories:
//     code (0.30), reasoning (0.20), prose (0.15), json (0.15), file_edit (0.10), summarization (0.10)
//   - Optional chat-template prompt wrapping (with --bench-raw-prompts escape hatch)
//   - Cold prefill sweep (default realistic depths: 1656, 6024, 11984, 23648 clamped to max_ctx)
//     with capture_taps = (drafter != nullptr) && !pure_prefill + commit/deferred-restore timing
//   - True TTFT + optional deterministic sampling (--bench-temp / --bench-seed)
//   - Optional batched concurrency bench (--bench-concurrency [N]: N slots x 32 decode_batch steps)
//   - Auto-calibrated hardware ceilings (--hw-cal) + built-in A/B regression comparator (--bench-compare)
//   - Architecture-agnostic IModelRunner& entrypoint + Markdown & JSON export
// ---------------------------------------------------------------------------

enum class BenchScale : uint8_t {
    Standard = 0, // 128 decode tokens/category, prefill {1656, 6024, 11984, 23648}, default concurrency 8
    Quick    = 1, // 64 decode tokens/category (auto-clamped on tiny models), prefill {1656, 6024, 11984, 23648}
    Toy      = 2, // 16 decode tokens/category, prefill {32, 64} (<1s E2E!)
};

[[nodiscard]] std::string_view bench_scale_name(BenchScale scale) noexcept;
[[nodiscard]] std::optional<BenchScale> parse_bench_scale(std::string_view text) noexcept;

struct BenchPromptSpec {
    std::string_view category;
    std::string_view prompt_text;
    double           weight = 1.0;
};

// Returns the 6 BetterBench-weighted deterministic benchmark categories:
//   code (0.30), reasoning (0.20), prose (0.15), json (0.15), file_edit (0.10), summarization (0.10).
[[nodiscard]] std::vector<BenchPromptSpec> builtin_bench_prompts();

// Optional callback wrapping raw category prompts with the model's real chat template.
// Returning an empty string falls back to raw prompt text.
using PromptFormatFn = std::function<std::string(std::string_view /*category*/, std::string_view /*raw_prompt*/)>;

struct BenchConfig {
    BenchScale            scale                   = BenchScale::Standard;
    uint32_t              decode_tokens_override  = 0u; // 0 = auto from scale
    std::vector<uint32_t> prefill_lengths;              // empty = default for scale
    bool                  profile_roofline        = false;
    bool                  skip_prefill_sweep      = false;
    bool                  raw_prompts             = false; // --bench-raw-prompts escape hatch
    bool                  pure_prefill            = false; // --bench-pure-prefill kernel-only isolation
    float                 temperature             = 0.0f;  // 0.0 = deterministic greedy
    uint64_t              seed                    = 42u;   // Deterministic Philox RNG seed
    uint32_t              concurrency             = 0u;    // 0 = disabled; >0 runs N slots x concurrency_steps decode_batch
    uint32_t              concurrency_steps       = 32u;   // Batched decode steps per concurrency run
    bool                  auto_hw_cal             = true;  // Startup 512 MiB read-only + 224 MiB H2D calibration
    double                calibrated_read_gbps    = 0.0;   // Pre-measured calibrated read-only ceiling (if >0)
    double                calibrated_pcie_h2d_gbps = 0.0;  // Pre-measured calibrated 224 MiB PCIe H2D ceiling (if >0)
    uint32_t              warmup_tokens           = 2u;
    PromptFormatFn        prompt_formatter;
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
    double      ttft_ms             = 0.0;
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
    BenchScale                            scale                    = BenchScale::Standard;
    uint32_t                              world_size               = 1u;
    uint32_t                              max_ctx                  = 0u;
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
    std::vector<BenchMetricDelta> deltas;
    std::vector<std::string>      regressions;
};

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

} // namespace valinor::engine::bench
