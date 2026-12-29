#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::engine::bench {

// ---------------------------------------------------------------------------
// Built-In Zero-Python Fast Benchmark (`valinor-engine --bench`) — ADR-0009
//   - 5 representative decode categories: code, math, json, file_edit, chat
//   - Cold prefill sweep (default: 2048, 8192, 16384, 32768 clamped to max_ctx)
//   - Per-category & weighted summary: tok/s, tok/upd, p50/p99 ms, TTFT,
//     achieved GB/s, roofline %, optional per-phase RooflineProfiler breakdown
//   - Ready-to-paste Markdown table for docs/HARDWARE-REPORTS.md + JSON export
// ---------------------------------------------------------------------------

enum class BenchScale : uint8_t {
    Standard = 0, // 128 decode tokens/category, prefill {2048, 8192, 16384, 32768}
    Quick    = 1, // 64 decode tokens/category (auto-clamped on tiny models), prefill {2048, 8192, 16384, 32768}
    Toy      = 2, // 16 decode tokens/category, prefill {32, 64} (<1s E2E!)
};

[[nodiscard]] std::string_view bench_scale_name(BenchScale scale) noexcept;
[[nodiscard]] std::optional<BenchScale> parse_bench_scale(std::string_view text) noexcept;

struct BenchPromptSpec {
    std::string_view category;
    std::string_view prompt_text;
    double           weight = 1.0;
};

// Returns the 5 canonical deterministic benchmark categories: code, math, json, file_edit, chat.
[[nodiscard]] std::vector<BenchPromptSpec> builtin_bench_prompts();

struct BenchConfig {
    BenchScale            scale                   = BenchScale::Standard;
    uint32_t              decode_tokens_override  = 0u; // 0 = auto from scale
    std::vector<uint32_t> prefill_lengths;              // empty = default for scale
    bool                  profile_roofline        = false;
    bool                  skip_prefill_sweep      = false;
    uint32_t              warmup_tokens           = 2u;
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
    uint64_t transfers               = 0u;
    uint64_t total_bytes             = 0u;
    double   total_ms                = 0.0;
    double   in_engine_h2d_transfer_gbps = 0.0;
    uint64_t ffn_transfers           = 0u;
    uint64_t ffn_bytes               = 0u;
    double   ffn_total_ms            = 0.0;
    double   ffn_gbps                = 0.0;
    uint64_t fc_transfers            = 0u;
    uint64_t fc_bytes                = 0u;
    double   fc_total_ms             = 0.0;
    double   fc_gbps                 = 0.0;
};

struct BenchReport {
    std::string                     engine              = "valinor-native";
    std::string                     model_name;
    std::string                     architecture;
    std::string                     hardware_label;
    std::string                     quant_label;
    std::string                     drafter_label;
    std::string                     date_label;
    BenchScale                      scale               = BenchScale::Standard;
    uint32_t                        world_size          = 1u;
    uint32_t                        max_ctx             = 0u;
    bool                            speculative_active  = false;
    uint64_t                        active_weight_bytes = 0u;
    double                          peak_gddr_gbps      = 0.0;
    std::vector<CategoryBenchResult> categories;
    std::vector<PrefillBenchResult>  prefill;
    BenchSummary                    summary{};
    std::optional<RooflineSnapshot> roofline;
    std::optional<InEngineH2dSummary> in_engine_h2d;
};

// Pure-C++ Zone 1 helpers
[[nodiscard]] core::Result<std::vector<uint32_t>> parse_prefill_lengths_csv(std::string_view csv);

[[nodiscard]] std::vector<uint32_t> resolve_prefill_lengths(
    const BenchConfig& cfg,
    uint32_t max_ctx);

[[nodiscard]] uint32_t resolve_decode_tokens(
    const BenchConfig& cfg,
    uint32_t max_ctx) noexcept;

[[nodiscard]] std::vector<int32_t> encode_bench_prompt(
    const vocab::Tokenizer* tokenizer,
    std::string_view prompt_text,
    uint32_t vocab_size,
    uint32_t target_min_tokens,
    uint32_t max_prompt_tokens,
    uint32_t seed_offset);

[[nodiscard]] std::vector<int32_t> build_cold_prefill_tokens(
    uint32_t length,
    uint32_t vocab_size,
    uint32_t seed = 0x56414C31u);

[[nodiscard]] BenchSummary compute_weighted_bench_summary(
    const std::vector<CategoryBenchResult>& categories,
    uint64_t active_weight_bytes,
    double peak_gddr_gbps);

[[nodiscard]] std::string format_bench_report_text(const BenchReport& report);
[[nodiscard]] std::string format_bench_report_markdown(const BenchReport& report);
[[nodiscard]] std::string bench_report_to_json(const BenchReport& report);

[[nodiscard]] core::Status save_bench_report_json(
    const std::filesystem::path& path,
    const BenchReport& report,
    const core::IFileSystem* fs = nullptr);

// Live GPU benchmark execution against an already-loaded MuseGlimmerRunner (zero disk reloads!).
[[nodiscard]] core::Result<BenchReport> run_benchmark(
    models::MuseGlimmerRunner& runner,
    const vocab::Tokenizer* tokenizer,
    const BenchConfig& cfg = {});

} // namespace valinor::engine::bench
