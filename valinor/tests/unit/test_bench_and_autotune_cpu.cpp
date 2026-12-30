#include <doctest.h>

#include "valinor/core/autopilot.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/bench/auto_tuner.hpp"
#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::core;
using namespace valinor::engine::bench;

class InMemoryEnv final : public IEnvProvider {
public:
    void set(std::string k, std::string v) { vars_[std::move(k)] = std::move(v); }
    std::optional<std::string> get(std::string_view name) const override {
        auto it = vars_.find(std::string(name));
        return it == vars_.end() ? std::nullopt : std::optional<std::string>(it->second);
    }
private:
    std::unordered_map<std::string, std::string> vars_;
};

class InMemoryFs final : public IFileSystem {
public:
    bool exists(const std::filesystem::path& p) const override {
        return files_.find(p.generic_string()) != files_.end();
    }
    bool is_regular_file(const std::filesystem::path& p) const override {
        return exists(p);
    }
    Result<uint64_t> file_size(const std::filesystem::path& p) const override {
        auto it = files_.find(p.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        return static_cast<uint64_t>(it->second.size());
    }
    Result<int64_t> mtime_ns(const std::filesystem::path& p) const override {
        if (!exists(p)) return Status::Error(ErrorCode::NotFound, "not found");
        return int64_t{1000};
    }
    Result<std::vector<uint8_t>> read_all(const std::filesystem::path& p) const override {
        auto it = files_.find(p.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        return it->second;
    }
    Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& p, uint64_t offset, size_t size) const override {
        auto it = files_.find(p.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        if (offset >= it->second.size()) return std::vector<uint8_t>{};
        const size_t n = std::min(size, it->second.size() - static_cast<size_t>(offset));
        return std::vector<uint8_t>(
            it->second.begin() + static_cast<std::ptrdiff_t>(offset),
            it->second.begin() + static_cast<std::ptrdiff_t>(offset + n));
    }
    Status write_all(const std::filesystem::path& p, std::span<const uint8_t> data) const override {
        files_[p.generic_string()].assign(data.begin(), data.end());
        return Status::Ok();
    }
    Status create_directories(const std::filesystem::path&) const override {
        if (fail_writes) return Status::Error(ErrorCode::IoError, "simulated mkdir fail");
        return Status::Ok();
    }
    bool remove_file(const std::filesystem::path& p) const override {
        return files_.erase(p.generic_string()) > 0u;
    }

    bool fail_writes = false;

    std::string read_text(const std::filesystem::path& p) const {
        auto r = read_all(p);
        if (!r.ok()) return {};
        return std::string(reinterpret_cast<const char*>(r.value().data()), r.value().size());
    }

private:
    mutable std::map<std::string, std::vector<uint8_t>> files_;
};

HardwareSnapshot make_rdna4_single_gpu_hw() {
    HardwareSnapshot hw{};
    hw.probed        = true;
    hw.is_windows    = true;
    hw.cpu_cores     = 16u;
    hw.ram_total_mib = 65536u;
    hw.ram_avail_mib = 48000u;
    GpuDeviceInfo g{};
    g.device_index       = 0;
    g.rocm_ordinal       = 0;
    g.gfx_target_version = 120001u;
    g.arch               = classify_gfx_version(120001u);
    g.name               = "Radeon RX 9070 XT";
    g.is_discrete        = true;
    g.render_accessible  = true;
    g.vram_total_mib     = 16384u;
    g.vram_used_mib      = 1024u;
    g.vram_free_mib      = 15360u;
    g.vram_budget_mib    = 15360u;
    g.is_free            = is_gpu_free_for_plan(g);
    hw.gpus.push_back(g);
    return hw;
}

GgufModelSummary make_muse_summary(uint64_t header_hash = 0x1122334455667788ULL) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    GgufModelSummary m{};
    m.architecture          = "muse-glimmer";
    m.model_name            = "Muse-Glimmer-1.5-30B-Q4_K_M";
    m.header_hash           = header_hash;
    m.block_count           = 52u;
    m.embedding_length      = 4096u;
    m.head_count            = 32u;
    m.head_count_kv         = 2u;
    m.context_length        = 131072u;
    m.vocab_size            = 131072u;
    m.dense_bytes           = 14900ULL * kMiB;
    m.q4k_dense_bytes       = 13800ULL * kMiB;
    m.total_tensor_bytes    = m.dense_bytes;
    m.dominant_weight_quant = GgufQuantType::Q4_K;
    return m;
}

GgufModelSummary make_dflash2_summary(uint64_t header_hash = 0xAABBCCDDEEFF0011ULL) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    GgufModelSummary d{};
    d.architecture          = "dflash2";
    d.model_name            = "Muse-Glimmer-1.5-DFlash2-Q4_K_M";
    d.header_hash           = header_hash;
    d.draft_kind            = DraftKind::DFlash2;
    d.block_count           = 5u;
    d.embedding_length      = 4096u;
    d.head_count            = 32u;
    d.head_count_kv         = 2u;
    d.vocab_size            = 131072u;
    d.dense_bytes           = 1200ULL * kMiB;
    d.total_tensor_bytes    = d.dense_bytes;
    d.dominant_weight_quant = GgufQuantType::Q4_K;
    return d;
}

} // namespace

// ===========================================================================
// 1. RooflineProfiler — Pure CPU Aggregation, Ring Wrap, Zero-Overhead & JSON
// ===========================================================================
TEST_CASE("WP1.9 CPU: RooflineProfiler Phase Names, Disabled Zero-Overhead & Stats") {
    CHECK(phase_name(Phase::Gemm)      == "GEMM");
    CHECK(phase_name(Phase::Attention) == "Attention");
    CHECK(phase_name(Phase::Norm)      == "Norm");
    CHECK(phase_name(Phase::TpP2p)     == "TP_P2P");
    CHECK(phase_name(Phase::Draft)     == "Draft");
    CHECK(phase_name(Phase::Sample)    == "Sample");
    CHECK(phase_name(Phase::Other)     == "Other");
    CHECK(phase_name(Phase::LmHead)    == "LM_Head");
    CHECK(phase_name(Phase::Count)     == "Other");

    RooflineProfiler prof;
    CHECK_FALSE(prof.is_enabled());
    CHECK(prof.peak_gddr_gbps() == doctest::Approx(0.0));
    CHECK(prof.gpu_event_capacity() == 0u);
    CHECK(prof.pending_gpu_events() == 0u);

    // Negative/zero peak bandwidth clamped to 0.
    prof.set_peak_gddr_gbps(-100.0);
    CHECK(prof.peak_gddr_gbps() == doctest::Approx(0.0));

    // Disabled ScopedHostPhase & nullptr ScopedHostPhase record zero samples.
    {
        RooflineProfiler::ScopedHostPhase s_null(nullptr, Phase::Other, 1024u);
        RooflineProfiler::ScopedHostPhase s_off(&prof, Phase::Gemm, 4096u);
    }

    // Disabled GPU phase helpers are safe zero-overhead no-ops.
    engine::runtime::HipStream empty_stream;
    CHECK(prof.begin_gpu_phase(empty_stream, Phase::Gemm, 1024u) == -1);
    prof.end_gpu_phase(empty_stream, -1);
    prof.flush_gpu_events();

    auto snap_empty = prof.snapshot();
    CHECK_FALSE(snap_empty.enabled);
    CHECK(snap_empty.total_ms == doctest::Approx(0.0));
    CHECK(snap_empty.phases[0].calls == 0u);

    // Empty percentile helper edge cases.
    std::vector<double> vals;
    CHECK(compute_percentile_ms(vals, 50.0) == doctest::Approx(0.0));
    vals = {3.5};
    CHECK(compute_percentile_ms(vals, 50.0) == doctest::Approx(3.5));
    vals = {1.0, 2.0, 3.0, 4.0, 5.0};
    CHECK(compute_percentile_ms(vals, -5.0) == doctest::Approx(1.0));
    CHECK(compute_percentile_ms(vals, 120.0) == doctest::Approx(5.0));
    CHECK(compute_percentile_ms(vals, 50.0) == doctest::Approx(3.0));

    // Enable profiler with 640 GB/s peak GDDR bandwidth.
    prof.set_enabled(true);
    prof.set_peak_gddr_gbps(640.0);
    CHECK(prof.is_enabled());
    CHECK(prof.peak_gddr_gbps() == doctest::Approx(640.0));

    // Non-finite & negative durations ignored cleanly; Phase::Count clamps safely to Other.
    prof.record_sample(Phase::Gemm, -1.0, 100u);
    prof.record_sample(Phase::Gemm, std::numeric_limits<double>::quiet_NaN(), 100u);
    prof.record_sample(Phase::Gemm, std::numeric_limits<double>::infinity(), 100u);
    CHECK(prof.snapshot().total_ms == doctest::Approx(0.0));

    // Out-of-range Phase::Count maps safely into Phase::Other bucket without UB.
    prof.record_sample(Phase::Count, 0.25, 250u);
    CHECK(prof.snapshot().phases[static_cast<size_t>(Phase::Other)].calls == 1u);
    prof.reset();
    CHECK(prof.snapshot().total_ms == doctest::Approx(0.0));

    // Record known samples across multiple phases.
    // 1.0 GB in 2.0 ms = 500 GB/s => 500/640 = 78.125% roofline.
    constexpr uint64_t kOneGb = 1000000000ULL;
    prof.record_sample(Phase::Gemm, 1.0, kOneGb / 2u);
    prof.record_sample(Phase::Gemm, 3.0, kOneGb + kOneGb / 2u);
    prof.record_sample(Phase::Attention, 0.5, 100000000ULL);
    prof.record_sample(Phase::Norm, 0.25, 25000000ULL);
    prof.record_sample(Phase::TpP2p, 0.15, 0u);
    prof.record_sample(Phase::Draft, 0.80, 160000000ULL);
    prof.record_sample(Phase::Sample, 0.30, 0u);

    {
        RooflineProfiler::ScopedHostPhase s_other(&prof, Phase::Other, 1000u);
    }

    const auto snap = prof.snapshot();
    CHECK(snap.enabled);
    CHECK(snap.peak_gddr_gbps == doctest::Approx(640.0));
    CHECK(snap.total_ms >= 6.0);

    const auto& gemm = snap.phases[static_cast<size_t>(Phase::Gemm)];
    CHECK(gemm.calls == 2u);
    CHECK(gemm.total_ms == doctest::Approx(4.0));
    CHECK(gemm.min_ms == doctest::Approx(1.0));
    CHECK(gemm.max_ms == doctest::Approx(3.0));
    CHECK(gemm.p50_ms == doctest::Approx(2.0));
    CHECK(gemm.theoretical_bytes == 2u * kOneGb);
    CHECK(gemm.achieved_gbps == doctest::Approx(500.0).epsilon(0.001));
    CHECK(gemm.roofline_pct == doctest::Approx(78.125).epsilon(0.001));
    CHECK(gemm.share_pct > 50.0);

    const auto& other = snap.phases[static_cast<size_t>(Phase::Other)];
    CHECK(other.calls == 1u);
    CHECK(other.theoretical_bytes == 1000u);

    // Format text & JSON outputs and verify round-trip fields.
    const std::string txt = prof.format_summary_text();
    CHECK(txt.find("Valinor Live Roofline Profile") != std::string::npos);
    CHECK(txt.find("GEMM") != std::string::npos);
    CHECK(txt.find("Attention") != std::string::npos);
    CHECK(txt.find("640.00 GB/s") != std::string::npos);

    const auto j = nlohmann::json::parse(prof.to_json());
    CHECK(j.at("enabled").get<bool>());
    CHECK(j.at("peak_gddr_gbps").get<double>() == doctest::Approx(640.0));
    CHECK(j.at("phases").at("GEMM").at("calls").get<uint64_t>() == 2u);
    CHECK(j.at("phases").at("GEMM").at("achieved_gbps").get<double>() == doctest::Approx(500.0).epsilon(0.01));
    CHECK(j.at("phases").at("GEMM").at("roofline_pct").get<double>() == doctest::Approx(78.125).epsilon(0.01));
    CHECK(j.at("phases").at("Attention").at("calls").get<uint64_t>() == 1u);
    CHECK(j.at("phases").at("Draft").at("calls").get<uint64_t>() == 1u);

    // Ring buffer wrap (> kMaxStoredSamplesPerPhase) preserves exact call count & min/max.
    prof.reset();
    CHECK(prof.is_enabled());
    CHECK(prof.peak_gddr_gbps() == doctest::Approx(640.0));
    CHECK(prof.snapshot().total_ms == doctest::Approx(0.0));

    for (uint32_t i = 0u; i < 4200u; ++i) {
        const double ms = 0.5 + static_cast<double>(i % 100u) * 0.01;
        prof.record_sample(Phase::Gemm, ms, 1000u);
    }
    const auto wrap_snap = prof.snapshot();
    const auto& g2 = wrap_snap.phases[static_cast<size_t>(Phase::Gemm)];
    CHECK(g2.calls == 4200u);
    CHECK(g2.min_ms == doctest::Approx(0.5));
    CHECK(g2.max_ms == doctest::Approx(1.49));
    CHECK(g2.p50_ms >= 0.95);
    CHECK(g2.p99_ms >= 1.45);
}

// ===========================================================================
// 2. BenchRunner — Pure CPU Helpers, Clamping, Weighted Math & Markdown/JSON
// ===========================================================================
TEST_CASE("WP1.9 CPU: BenchRunner Prompts, Scales, Clamping & Weighted Summary") {
    CHECK(bench_scale_name(BenchScale::Standard) == "standard");
    CHECK(bench_scale_name(BenchScale::Quick)    == "quick");
    CHECK(bench_scale_name(BenchScale::Toy)      == "toy");

    CHECK(parse_bench_scale("standard") == BenchScale::Standard);
    CHECK(parse_bench_scale("QUICK")    == BenchScale::Quick);
    CHECK(parse_bench_scale("Toy")      == BenchScale::Toy);
    CHECK_FALSE(parse_bench_scale("invalid").has_value());

    CHECK(bench_weight_profile_name(false) == "agentic_v1");
    CHECK(bench_weight_profile_name(true)  == "legacy_bb6");

    auto count_words = [](std::string_view sv) -> size_t {
        size_t n = 0u;
        bool in_word = false;
        for (unsigned char c : sv) {
            if (std::isspace(c)) {
                in_word = false;
            } else if (!in_word) {
                in_word = true;
                ++n;
            }
        }
        return n;
    };

    // ADR-0012 Rev 2 default internal profile: `agentic_v1` (8 categories, sum == 1.00)
    const auto prompts = builtin_bench_prompts();
    REQUIRE(prompts.size() == 8u);
    CHECK(prompts[0].category == "chat");
    CHECK(prompts[0].weight   == doctest::Approx(0.25));
    // Rev 2: `chat` is a 4-turn short conversational script (~10-25 words/turn)
    REQUIRE(prompts[0].turns.size() == 4u);
    CHECK(prompts[0].turns[0] == prompts[0].prompt_text);
    for (const auto& turn : prompts[0].turns) {
        const size_t wc = count_words(turn);
        CHECK(wc >= 10u);
        CHECK(wc <= 25u);
    }
    CHECK(prompts[1].category == "thinking");
    CHECK(prompts[1].weight   == doctest::Approx(0.20));
    CHECK(prompts[1].turns.empty());
    // Rev 2: `thinking` is concise & non-echoing (~40-65 words)
    {
        const size_t twc = count_words(prompts[1].prompt_text);
        CHECK(twc >= 40u);
        CHECK(twc <= 65u);
    }
    CHECK(prompts[2].category == "code");
    CHECK(prompts[2].weight   == doctest::Approx(0.15));
    CHECK(prompts[3].category == "prose");
    CHECK(prompts[3].weight   == doctest::Approx(0.10));
    CHECK(prompts[4].category == "file_edit");
    CHECK(prompts[4].weight   == doctest::Approx(0.10));
    CHECK(prompts[5].category == "summarization");
    CHECK(prompts[5].weight   == doctest::Approx(0.10));
    CHECK(prompts[6].category == "math");
    CHECK(prompts[6].weight   == doctest::Approx(0.05));
    CHECK(prompts[7].category == "json");
    CHECK(prompts[7].weight   == doctest::Approx(0.05));
    double wsum = 0.0;
    for (size_t pi = 0u; pi < prompts.size(); ++pi) {
        CHECK_FALSE(prompts[pi].prompt_text.empty());
        CHECK(prompts[pi].weight > 0.0);
        if (pi > 0u) {
            CHECK(prompts[pi].turns.empty());
        }
        wsum += prompts[pi].weight;
    }
    CHECK(wsum == doctest::Approx(1.0));

    const auto ag_weights = builtin_bench_weights(false);
    REQUIRE(ag_weights.size() == 8u);
    CHECK(ag_weights.at("chat")     == doctest::Approx(0.25));
    CHECK(ag_weights.at("thinking") == doctest::Approx(0.20));
    CHECK(ag_weights.at("math")     == doctest::Approx(0.05));

    // ADR-0012 `--legacy` profile: `legacy_bb6` (exact prior 6 categories, single-turn, sum == 1.00)
    const auto leg_prompts = builtin_bench_prompts(true);
    REQUIRE(leg_prompts.size() == 6u);
    CHECK(leg_prompts[0].category == "code");
    CHECK(leg_prompts[0].weight   == doctest::Approx(0.30));
    CHECK(leg_prompts[1].category == "reasoning");
    CHECK(leg_prompts[1].weight   == doctest::Approx(0.20));
    CHECK(leg_prompts[2].category == "prose");
    CHECK(leg_prompts[2].weight   == doctest::Approx(0.15));
    CHECK(leg_prompts[3].category == "json");
    CHECK(leg_prompts[3].weight   == doctest::Approx(0.15));
    CHECK(leg_prompts[4].category == "file_edit");
    CHECK(leg_prompts[4].weight   == doctest::Approx(0.10));
    CHECK(leg_prompts[5].category == "summarization");
    CHECK(leg_prompts[5].weight   == doctest::Approx(0.10));
    CHECK(leg_prompts[0].prompt_text == prompts[2].prompt_text);
    CHECK(leg_prompts[1].prompt_text == prompts[6].prompt_text);
    CHECK(leg_prompts[2].prompt_text == prompts[3].prompt_text);
    CHECK(leg_prompts[3].prompt_text == prompts[7].prompt_text);
    CHECK(leg_prompts[4].prompt_text == prompts[4].prompt_text);
    CHECK(leg_prompts[5].prompt_text == prompts[5].prompt_text);
    double leg_wsum = 0.0;
    for (const auto& p : leg_prompts) {
        CHECK_FALSE(p.prompt_text.empty());
        CHECK(p.turns.empty());
        CHECK(p.weight > 0.0);
        leg_wsum += p.weight;
    }
    CHECK(leg_wsum == doctest::Approx(1.0));
    const auto leg_weights = builtin_bench_weights(true);
    REQUIRE(leg_weights.size() == 6u);
    CHECK(leg_weights.at("code")      == doctest::Approx(0.30));
    CHECK(leg_weights.at("reasoning") == doctest::Approx(0.20));

    // CSV parsing (valid & invalid cases)
    auto ok_csv = parse_prefill_lengths_csv("1656, 6024, 11984, 23648");
    REQUIRE(ok_csv.ok());
    CHECK(ok_csv.value() == std::vector<uint32_t>{1656u, 6024u, 11984u, 23648u});

    CHECK_FALSE(parse_prefill_lengths_csv("").ok());
    CHECK_FALSE(parse_prefill_lengths_csv("0,128").ok());
    CHECK_FALSE(parse_prefill_lengths_csv("128,abc").ok());

    // Prefill length resolution & clamping (realistic non-power-of-two BetterBench depths)
    BenchConfig cfg{};
    cfg.scale = BenchScale::Standard;
    CHECK(resolve_prefill_lengths(cfg, 65536u) == std::vector<uint32_t>{1656u, 6024u, 11984u, 23648u});
    CHECK(resolve_prefill_lengths(cfg, 10000u) == std::vector<uint32_t>{1656u, 6024u});
    cfg.scale = BenchScale::Quick;
    CHECK(resolve_prefill_lengths(cfg, 32768u) == std::vector<uint32_t>{1656u, 6024u, 11984u, 23648u});

    // Small toy context clamps gracefully below max_ctx.
    auto small_lens = resolve_prefill_lengths(cfg, 256u);
    REQUIRE_FALSE(small_lens.empty());
    for (uint32_t l : small_lens) {
        CHECK(l < 256u);
    }

    // Toy scale default is {32, 64}.
    cfg.scale = BenchScale::Toy;
    CHECK(resolve_prefill_lengths(cfg, 256u) == std::vector<uint32_t>{32u, 64u});

    // Explicit lengths exceeding max_ctx are dropped, sorted, and deduplicated.
    cfg.prefill_lengths = {512u, 64u, 64u, 128u};
    auto clamped = resolve_prefill_lengths(cfg, 200u);
    CHECK(clamped == std::vector<uint32_t>{64u, 128u});

    // Skip prefill sweep
    cfg.skip_prefill_sweep = true;
    CHECK(resolve_prefill_lengths(cfg, 65536u).empty());

    // Decode token resolution (ADR-0012 Rev 2: 2048 default in agentic_v1; exact 128/64/16 in --legacy)
    BenchConfig dcfg{};
    dcfg.scale = BenchScale::Standard;
    CHECK(resolve_decode_tokens(dcfg, 4096u) == 2048u);
    dcfg.scale = BenchScale::Quick;
    CHECK(resolve_decode_tokens(dcfg, 4096u) == 2048u);
    CHECK(resolve_decode_tokens(dcfg, 512u)  == 16u);
    dcfg.scale = BenchScale::Toy;
    CHECK(resolve_decode_tokens(dcfg, 4096u) == 16u);

    // Legacy mode preserves exact prior token budgets bit-for-bit
    BenchConfig lcfg{};
    lcfg.legacy_weights = true;
    lcfg.scale          = BenchScale::Standard;
    CHECK(resolve_decode_tokens(lcfg, 4096u) == 128u);
    lcfg.scale          = BenchScale::Quick;
    CHECK(resolve_decode_tokens(lcfg, 4096u) == 64u);
    CHECK(resolve_decode_tokens(lcfg, 512u)  == 16u);
    lcfg.scale          = BenchScale::Toy;
    CHECK(resolve_decode_tokens(lcfg, 4096u) == 16u);

    // Explicit overrides win on both profiles and clamp to max_ctx - 32
    dcfg.scale                  = BenchScale::Standard;
    dcfg.decode_tokens_override = 200u;
    dcfg.decode_tokens_explicit = true;
    CHECK(resolve_decode_tokens(dcfg, 128u)  == 96u);
    CHECK(resolve_decode_tokens(dcfg, 4096u) == 200u);
    dcfg.decode_tokens_override = 0u;
    dcfg.decode_tokens_explicit = true;
    CHECK(resolve_decode_tokens(dcfg, 4096u) == 2048u);

    // Multi-turn reply extraction & fallback raw dialogue formatting (ADR-0012 Rev 2)
    CHECK(extract_bench_assistant_reply("to=self<|message|>plan<|eom|>to=user<|message|>  Buy a UPS first.  <|eom|>") ==
          "Buy a UPS first.");
    CHECK(extract_bench_assistant_reply("<think>step 1</think>\n  Use 600VA minimum.<|eot|>") ==
          "Use 600VA minimum.");
    CHECK(extract_bench_assistant_reply("  Plain answer.<|im_end|>") == "Plain answer.");
    CHECK(extract_bench_assistant_reply("   <|eot|>  ") == "Understood.");
    const std::string raw_dlg = format_bench_raw_dialogue({
        {"user", "Hi"},
        {"assistant", "Hello!"},
        {"user", "Next question?"},
    });
    CHECK(raw_dlg == "User: Hi\nAssistant: Hello!\nUser: Next question?\nAssistant: ");

    // Prompt encoding & cold prefill token builder
    auto enc = encode_bench_prompt(nullptr, "hello world", 512u, 12u, 32u, 3u);
    CHECK(enc.size() >= 12u);
    CHECK(enc.size() <= 32u);
    for (int32_t tid : enc) {
        CHECK(tid >= 1);
        CHECK(tid < 512);
    }

    auto pre1 = build_cold_prefill_tokens(64u, 512u);
    auto pre2 = build_cold_prefill_tokens(64u, 512u);
    CHECK(pre1 == pre2);
    CHECK(pre1.size() == 64u);
    CHECK(build_cold_prefill_tokens(0u, 512u).empty());

    // Weighted summary math
    CHECK(compute_weighted_bench_summary({}, 0u, 0.0).weighted_decode_tok_s == doctest::Approx(0.0));

    std::vector<CategoryBenchResult> cats;
    CategoryBenchResult c1{};
    c1.category            = "code";
    c1.weight              = 1.5;
    c1.prompt_tokens       = 40u;
    c1.generated_tokens    = 128u;
    c1.updates             = 32u;
    c1.ttft_ms             = 20.0;
    c1.decode_ms           = 1000.0;
    c1.decode_tok_s        = 128.0;
    c1.tok_per_update      = 4.0;
    c1.update_p50_ms       = 30.0;
    c1.update_p99_ms       = 35.0;
    c1.update_latencies_ms = {28.0, 30.0, 32.0, 35.0};
    cats.push_back(c1);

    CategoryBenchResult c2{};
    c2.category            = "chat";
    c2.weight              = 0.5;
    c2.prompt_tokens       = 30u;
    c2.generated_tokens    = 128u;
    c2.updates             = 64u;
    c2.ttft_ms             = 10.0;
    c2.decode_ms           = 2000.0;
    c2.decode_tok_s        = 64.0;
    c2.tok_per_update      = 2.0;
    c2.update_p50_ms       = 31.0;
    c2.update_p99_ms       = 34.0;
    c2.update_latencies_ms = {29.0, 31.0, 34.0};
    cats.push_back(c2);

    const uint64_t active_bytes = 16000000000ULL; // 16 GB per update
    const auto sum = compute_weighted_bench_summary(cats, active_bytes, 640.0);
    // Weighted tok/s = (128*1.5 + 64*0.5) / 2.0 = 112.0; overall tok/upd = 256 / 96 = 2.6667
    CHECK(sum.weighted_decode_tok_s == doctest::Approx(112.0));
    CHECK(sum.peak_decode_tok_s == doctest::Approx(128.0));
    CHECK(sum.peak_category == "code");
    CHECK(sum.weighted_tok_per_upd == doctest::Approx(256.0 / 96.0));
    CHECK(sum.mean_ttft_ms == doctest::Approx(15.0));
    CHECK(sum.total_generated_tokens == 256u);
    CHECK(sum.total_updates == 96u);
    // 96 updates * 16 GB / 3.0 s = 512 GB/s => 512 / 640 = 80.0%
    CHECK(sum.achieved_gbps == doctest::Approx(512.0).epsilon(0.001));
    CHECK(sum.roofline_pct == doctest::Approx(80.0).epsilon(0.001));

    // Report formatting (Text, HARDWARE-REPORTS.md Markdown & JSON persistence)
    BenchReport rep{};
    rep.model_name          = "Muse-Glimmer-1.5-30B-Q4_K_M";
    rep.architecture        = "muse-glimmer";
    rep.hardware_label      = "RX 9070 XT 16 GiB (gfx1201)";
    rep.quant_label         = "Q4_K_M";
    rep.drafter_label       = "DFlash2";
    rep.date_label          = "2026-12-27";
    rep.scale               = BenchScale::Quick;
    rep.world_size          = 1u;
    rep.max_ctx             = 32768u;
    rep.speculative_active  = true;
    rep.active_weight_bytes = active_bytes;
    rep.peak_gddr_gbps      = 640.0;
    rep.categories          = cats;
    rep.prefill             = {
        {2048u,  400.0,  5120.0},
        {8192u,  1700.0, 4818.8},
        {16384u, 3600.0, 4551.1},
        {32768u, 7800.0, 4201.0},
    };
    rep.summary = sum;

    RooflineProfiler prof;
    prof.set_enabled(true);
    prof.set_peak_gddr_gbps(640.0);
    prof.record_sample(Phase::Gemm, 10.0, 5000000000ULL);
    prof.record_sample(Phase::Attention, 2.0, 400000000ULL);
    rep.roofline = prof.snapshot();

    const std::string text = format_bench_report_text(rep);
    CHECK(text.find("Valinor Native Built-In Benchmark") != std::string::npos);
    CHECK(text.find("112.0 tok/s") != std::string::npos);
    CHECK(text.find("Valinor Live Roofline Profile") != std::string::npos);

    const std::string md = format_bench_report_markdown(rep);
    CHECK(md.find("| Hardware Config (GPU(s), RAM, PCIe Gen, CPU) | Quant(s) Tested | Decode (Weighted Avg / Peak) | Prefill (by Prompt Size) | Commit / Date |") != std::string::npos);
    CHECK(md.find("RX 9070 XT 16 GiB (gfx1201)") != std::string::npos);
    CHECK(md.find("`2k`: **5,120**") != std::string::npos);
    CHECK(md.find("#### Per-Phase Roofline Breakdown") != std::string::npos);
    CHECK(md.find("| GEMM |") != std::string::npos);

    const std::string js = bench_report_to_json(rep);
    const auto parsed = nlohmann::json::parse(js);
    CHECK(parsed.at("engine").get<std::string>() == "valinor-native");
    CHECK(parsed.at("categories").size() == 2u);
    CHECK(parsed.at("prefill").size() == 4u);
    CHECK(parsed.at("summary").at("weighted_decode_tok_s").get<double>() == doctest::Approx(112.0));
    CHECK(parsed.at("roofline_profile").at("phases").at("GEMM").at("calls").get<uint64_t>() == 1u);
    CHECK_FALSE(parsed.contains("in_engine_h2d"));
    CHECK_FALSE(parsed.contains("in_engine_h2d_transfer_gbps"));

    // Non-tautological in-engine H2D DMA telemetry formatting & JSON export (zero transfers omitted; active exported)
    rep.in_engine_h2d = InEngineH2dSummary{};
    CHECK_FALSE(nlohmann::json::parse(bench_report_to_json(rep)).contains("in_engine_h2d"));
    CHECK(format_bench_report_text(rep).find("In-Engine H2D DMA:") == std::string::npos);

    InEngineH2dSummary h2d{};
    h2d.transfers                   = 455u;
    h2d.total_bytes                 = 95568000000ULL;
    h2d.total_ms                    = 1901.5;
    h2d.in_engine_h2d_transfer_gbps = 50.26;
    h2d.ffn_transfers               = 390u;
    h2d.ffn_bytes                   = 87469000000ULL;
    h2d.ffn_total_ms                = 1735.5;
    h2d.ffn_gbps                    = 50.40;
    h2d.fc_transfers                = 65u;
    h2d.fc_bytes                    = 8099000000ULL;
    h2d.fc_total_ms                 = 166.0;
    h2d.fc_gbps                     = 48.81;
    rep.in_engine_h2d               = h2d;

    const std::string text_h2d = format_bench_report_text(rep);
    CHECK(text_h2d.find("In-Engine H2D DMA: 50.26 GB/s") != std::string::npos);
    CHECK(text_h2d.find("FFN=50.40 GB/s [390x]") != std::string::npos);
    CHECK(text_h2d.find("FC=48.81 GB/s [65x]") != std::string::npos);

    const auto parsed_h2d = nlohmann::json::parse(bench_report_to_json(rep));
    CHECK(parsed_h2d.at("in_engine_h2d_transfer_gbps").get<double>() == doctest::Approx(50.26));
    CHECK(parsed_h2d.at("in_engine_h2d").at("transfers").get<uint64_t>() == 455u);
    CHECK(parsed_h2d.at("in_engine_h2d").at("ffn_gbps").get<double>() == doctest::Approx(50.40));
    CHECK(parsed_h2d.at("in_engine_h2d").at("fc_gbps").get<double>() == doctest::Approx(48.81));

    // Also cover FFN-only / neither-subbucket branches in text formatter
    rep.in_engine_h2d->ffn_transfers = 0u;
    rep.in_engine_h2d->fc_transfers  = 0u;
    const std::string text_h2d_min = format_bench_report_text(rep);
    CHECK(text_h2d_min.find("In-Engine H2D DMA: 50.26 GB/s") != std::string::npos);
    CHECK(text_h2d_min.find("FFN=") == std::string::npos);
    CHECK(text_h2d_min.find("FC=") == std::string::npos);

    InMemoryFs mfs;
    const std::filesystem::path out_p = "/tmp/bench_out.json";
    CHECK(save_bench_report_json(out_p, rep, &mfs).ok());
    const std::string rb = mfs.read_text(out_p);
    REQUIRE_FALSE(rb.empty());
    CHECK(nlohmann::json::parse(rb).at("model_name").get<std::string>() == rep.model_name);
}

// ===========================================================================
// 3. AutoTuner — Coordinate Descent, Pruning, Sanity Guard, TP & Autopilot
// ===========================================================================
TEST_CASE("WP1.9 CPU: AutoTuner Coordinate Descent, Pruning, Sanity Guard & Autopilot Precedence") {
    const auto hw    = make_rdna4_single_gpu_hw();
    const auto model = make_muse_summary();
    const auto draft = make_dflash2_summary();

    // Compute exact hardware signature matching core::Autopilot.
    AutopilotInput init_in{};
    init_in.hw      = hw;
    init_in.model   = model;
    init_in.drafter = draft;
    const auto base_plan = plan_autopilot(init_in);
    REQUIRE(base_plan.supported);
    REQUIRE_FALSE(base_plan.hardware_signature.empty());

    AutoTuneConfig cfg{};
    cfg.hardware_signature   = base_plan.hardware_signature;
    cfg.model_header_hash    = model.header_hash;
    cfg.drafter_header_hash  = draft.header_hash;
    cfg.model_name           = model.model_name;
    cfg.world_size           = 1u;
    cfg.has_drafter          = true;
    cfg.has_suffix_drafter   = true;
    cfg.prune_drop_threshold = 0.25;
    cfg.max_vram_bytes       = 15ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.config_dir           = "/valinor_cfg";
    cfg.baseline.gemm_split_k        = 0;
    cfg.baseline.draft_n_max         = 7;
    cfg.baseline.tree_alpha          = 0.7;
    cfg.baseline.tree_min_p          = 0.02;
    cfg.baseline.suffix_lookup_depth = 4;

    const std::vector<int32_t> golden_tokens = {10, 20, 30, 40, 50, 60};

    // Synthetic objective peaking at (split_k=2, draft_n_max=11, alpha=0.5, min_p=0.05, suffix=12).
    // Also injects:
    //  - NaN/non-finite rejection on split_k==4
    //  - Greedy token mismatch rejection on draft_n_max==15
    //  - Severe throughput drop (>25%) on tree_min_p==0.0 to exercise smart axis-tail pruning
    //  - VRAM limit violation on suffix_lookup_depth==0
    AutoTuneEvalFn eval = [&](const AutoTuneCandidate& c) -> AutoTuneProbeMetrics {
        AutoTuneProbeMetrics m{};
        m.greedy_tokens    = golden_tokens;
        m.vram_used_bytes  = 12ULL * 1024ULL * 1024ULL * 1024ULL;
        m.vram_limit_bytes = cfg.max_vram_bytes;
        m.outputs_finite   = true;
        m.vram_safe        = true;
        m.ttft_ms          = 18.0;

        if (c.gemm_split_k == 4) {
            m.outputs_finite = false;
            m.decode_tok_s   = 250.0;
            return m;
        }
        if (c.draft_n_max == 15) {
            m.greedy_tokens[2] = 999; // Corrupt greedy output -> must be rejected!
            m.decode_tok_s     = 300.0;
            return m;
        }
        if (c.suffix_lookup_depth == 0) {
            m.vram_used_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL; // Exceeds max_vram_bytes!
            m.decode_tok_s    = 280.0;
            return m;
        }

        double score = 100.0;
        if (c.gemm_split_k == 2) score += 20.0;
        else if (c.gemm_split_k == 1) score -= 5.0;

        if (c.draft_n_max == 11) score += 25.0;
        else if (c.draft_n_max == 4) score -= 10.0;

        if (std::abs(c.tree_alpha - 0.5) < 1e-6) score += 10.0;
        else if (std::abs(c.tree_alpha - 1.0) < 1e-6) score -= 8.0;

        if (std::abs(c.tree_min_p - 0.0) < 1e-6) score *= 0.60; // >25% drop -> triggers prune on axis!
        else if (std::abs(c.tree_min_p - 0.05) < 1e-6) score += 8.0;

        if (c.suffix_lookup_depth == 12) score += 7.0;
        else if (c.suffix_lookup_depth == 8) score += 3.0;

        m.decode_tok_s   = score;
        m.tok_per_update = 1.0 + static_cast<double>(c.draft_n_max) * 0.25;
        m.p50_ms         = 1000.0 / score;
        m.p99_ms         = m.p50_ms * 1.2;
        return m;
    };

    // Custom grid order so 0.05 comes before 0.0 (avoiding pruning 0.05) and 0.01 comes after 0.0 (gets pruned!).
    cfg.grid_tree_min_p = {0.02, 0.05, 0.0, 0.01};

    InMemoryFs mfs;
    auto res = run_auto_tune(cfg, eval, &mfs);
    REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    const auto& rep = res.value();

    CHECK(rep.disk_reloads == 0u);
    CHECK(rep.trials_evaluated >= 8u);
    CHECK(rep.trials_rejected >= 3u); // split_k=4 (NaN), draft_n_max=15 (mismatch), suffix=0 (VRAM)
    CHECK(rep.trials_pruned >= 1u);   // tree_min_p=0.01 pruned after 0.0 dropped >25%
    CHECK(rep.winner.candidate.gemm_split_k == 2);
    CHECK(rep.winner.candidate.draft_n_max == 11);
    CHECK(rep.winner.candidate.tree_alpha == doctest::Approx(0.5));
    CHECK(rep.winner.candidate.tree_min_p == doctest::Approx(0.05));
    CHECK(rep.winner.candidate.suffix_lookup_depth == 12);
    CHECK(rep.speedup_pct == doctest::Approx(70.0).epsilon(0.01));

    const auto expected_path = tuned_profile_path(
        cfg.config_dir, cfg.hardware_signature, cfg.model_header_hash, cfg.drafter_header_hash);
    CHECK(rep.saved_profile_path == expected_path);
    CHECK(mfs.exists(expected_path));

    // Verify ranked report formatting & JSON serialization.
    const std::string txt = format_auto_tune_report_text(rep);
    CHECK(txt.find("Valinor Native Live Auto-Tuner") != std::string::npos);
    CHECK(txt.find("Disk Reloads: 0") != std::string::npos);
    CHECK(txt.find("Winner:") != std::string::npos);
    CHECK(txt.find("REJECT") != std::string::npos);

    const auto j = nlohmann::json::parse(auto_tune_report_to_json(rep));
    CHECK(j.at("disk_reloads").get<uint32_t>() == 0u);
    CHECK(j.at("winner").at("candidate").at("draft_n_max").get<int32_t>() == 11);
    CHECK(j.at("winner").at("candidate").at("gemm_split_k").get<int32_t>() == 2);
    CHECK(j.at("trials_rejected").get<uint32_t>() >= 3u);

    // -----------------------------------------------------------------------
    // Verify Autopilot auto-loads saved profile AND enforces strict precedence:
    //   CLI > Env > Tuned Profile > Autopilot > Default
    // -----------------------------------------------------------------------
    AutopilotInput ap_in{};
    ap_in.hw         = hw;
    ap_in.model      = model;
    ap_in.drafter    = draft;
    ap_in.config_dir = cfg.config_dir;

    // 1) Pure Tuned Profile load (no env, no CLI)
    const auto plan_tuned = plan_autopilot(ap_in, &mfs);
    CHECK(plan_tuned.tuned_profile_applied);
    CHECK(plan_tuned.tuned_profile_key == rep.profile_key);
    CHECK(plan_tuned.draft_n_max == 11);
    CHECK(plan_tuned.src_draft_n_max == SettingSource::TunedProfile);
    CHECK(plan_tuned.tree_alpha == doctest::Approx(0.5));
    CHECK(plan_tuned.src_tree_alpha == SettingSource::TunedProfile);
    CHECK(plan_tuned.tree_min_p == doctest::Approx(0.05));
    CHECK(plan_tuned.src_tree_min_p == SettingSource::TunedProfile);
    CHECK(plan_tuned.suffix_lookup_depth == 12);
    CHECK(plan_tuned.src_suffix_depth == SettingSource::TunedProfile);
    CHECK(plan_tuned.gemm_split_k == 2);
    CHECK(plan_tuned.src_gemm_split_k == SettingSource::TunedProfile);

    const std::string ap_txt = format_autopilot_plan_text(plan_tuned);
    CHECK(ap_txt.find("tuned_profile=" + rep.profile_key) != std::string::npos);
    CHECK(ap_txt.find("tuned-profile") != std::string::npos);
    const auto ap_json = nlohmann::json::parse(format_autopilot_plan_json(plan_tuned));
    CHECK(ap_json.at("tuned_profile_applied").get<bool>());
    CHECK(ap_json.at("gemm_split_k").get<int32_t>() == 2);
    CHECK(ap_json.at("gemm_split_k_source").get<std::string>() == "tuned-profile");
    CHECK(ap_json.at("suffix_lookup_depth").get<int32_t>() == 12);

    // 2) Env overrides Tuned Profile, while non-overridden fields stay TunedProfile.
    InMemoryEnv env;
    env.set("VALINOR_DRAFT_N_MAX", "5");
    env.set("VALINOR_GEMM_SPLIT_K", "1");
    env.set("VALINOR_SUFFIX_DEPTH", "6");
    env.set("VALINOR_TREE_ALPHA", "0.85");
    env.set("VALINOR_TREE_MIN_P", "0.03");

    ap_in.overrides = parse_user_overrides({"valinor-engine"}, env);
    const auto plan_env = plan_autopilot(ap_in, &mfs);
    CHECK(plan_env.tuned_profile_applied);
    CHECK(plan_env.draft_n_max == 5);
    CHECK(plan_env.src_draft_n_max == SettingSource::Env);
    CHECK(plan_env.gemm_split_k == 1);
    CHECK(plan_env.src_gemm_split_k == SettingSource::Env);
    CHECK(plan_env.suffix_lookup_depth == 6);
    CHECK(plan_env.src_suffix_depth == SettingSource::Env);
    CHECK(plan_env.tree_alpha == doctest::Approx(0.85));
    CHECK(plan_env.src_tree_alpha == SettingSource::Env);
    CHECK(plan_env.tree_min_p == doctest::Approx(0.03));
    CHECK(plan_env.src_tree_min_p == SettingSource::Env);

    // 3) CLI overrides Env AND Tuned Profile!
    ap_in.overrides = parse_user_overrides(
        {"valinor-engine",
         "--spec-draft-n-max", "9",
         "--gemm-split-k", "3",
         "--suffix-depth", "10",
         "--tree-alpha", "0.6",
         "--tree-min-p", "0.01"},
        env);
    const auto plan_cli = plan_autopilot(ap_in, &mfs);
    CHECK(plan_cli.draft_n_max == 9);
    CHECK(plan_cli.src_draft_n_max == SettingSource::Cli);
    CHECK(plan_cli.gemm_split_k == 3);
    CHECK(plan_cli.src_gemm_split_k == SettingSource::Cli);
    CHECK(plan_cli.suffix_lookup_depth == 10);
    CHECK(plan_cli.src_suffix_depth == SettingSource::Cli);
    CHECK(plan_cli.tree_alpha == doctest::Approx(0.6));
    CHECK(plan_cli.src_tree_alpha == SettingSource::Cli);
    CHECK(plan_cli.tree_min_p == doctest::Approx(0.01));
    CHECK(plan_cli.src_tree_min_p == SettingSource::Cli);
}

TEST_CASE("WP1.9 CPU: AutoTuner Multi-GPU TP Balance Sweep & Error Edge Cases") {
    // Missing evaluator error
    AutoTuneConfig cfg{};
    cfg.hardware_signature = "2x-rdna3";
    cfg.model_header_hash  = 0xCAFEBABEULL;
    cfg.world_size         = 2u;
    cfg.quick_mode         = true;
    cfg.baseline.shard_weights = {0.5, 0.5};

    CHECK_FALSE(run_auto_tune(cfg, AutoTuneEvalFn{}).ok());

    // Failing baseline error (eval_error, non-finite, zero tok/s)
    auto fail_err = run_auto_tune(cfg, [](const AutoTuneCandidate&) {
        AutoTuneProbeMetrics m{};
        m.eval_error = "simulated OOM";
        return m;
    });
    CHECK_FALSE(fail_err.ok());

    auto fail_nan = run_auto_tune(cfg, [](const AutoTuneCandidate&) {
        AutoTuneProbeMetrics m{};
        m.outputs_finite = false;
        m.decode_tok_s   = 50.0;
        return m;
    });
    CHECK_FALSE(fail_nan.ok());

    // Multi-GPU asymmetric shard balance perturbation finds better 0.55/0.45 split.
    AutoTuneEvalFn tp_eval = [](const AutoTuneCandidate& c) -> AutoTuneProbeMetrics {
        AutoTuneProbeMetrics m{};
        m.greedy_tokens = {1, 2, 3, 4};
        double w0 = c.shard_weights.empty() ? 0.5 : c.shard_weights[0];
        // Peak at w0 = 0.55
        const double dist = std::abs(w0 - 0.55);
        m.decode_tok_s    = 140.0 - dist * 200.0;
        m.p50_ms          = 1000.0 / m.decode_tok_s;
        m.p99_ms          = m.p50_ms * 1.1;
        m.ttft_ms         = 12.0;
        return m;
    };

    auto tp_res = run_auto_tune(cfg, tp_eval);
    REQUIRE_MESSAGE(tp_res.ok(), tp_res.status().to_string());
    REQUIRE(tp_res.value().winner.candidate.shard_weights.size() == 2u);
    CHECK(tp_res.value().winner.candidate.shard_weights[0] == doctest::Approx(0.55).epsilon(0.01));
    CHECK(tp_res.value().winner.candidate.shard_weights[1] == doctest::Approx(0.45).epsilon(0.01));
    CHECK(tp_res.value().winner.candidate.compact_label().find("tp=") != std::string::npos);

    // default_config_dir fallback hierarchy
    InMemoryEnv env;
    env.set("VALINOR_CONFIG_DIR", "/custom/valinor");
    CHECK(default_config_dir(env) == std::filesystem::path("/custom/valinor"));

    InMemoryEnv env_xdg;
    env_xdg.set("XDG_CONFIG_HOME", "/home/u/.cfg");
    CHECK(default_config_dir(env_xdg) == std::filesystem::path("/home/u/.cfg/valinor"));

    InMemoryEnv env_empty;
    CHECK(default_config_dir(env_empty) == std::filesystem::path(".valinor"));
}

// ===========================================================================
// 4. Server Reconfigure & Snapshot Roofline Profiler Toggle (Pure CPU)
// ===========================================================================
TEST_CASE("WP1.9 CPU: /dev/reconfigure profile_roofline & /api/snapshot Roofline Field") {
    server::RuntimeConfigStore store;
    server::RuntimeConfigSnapshot init{};
    init.dev_reconfigure_enabled = true;
    store.reset(init);
    CHECK_FALSE(store.snapshot().profile_roofline);

    auto r1 = store.apply_json(nlohmann::json::parse(R"({"profile_roofline": true})"));
    REQUIRE(r1.ok());
    CHECK(r1.value().profile_roofline_changed);
    CHECK(store.snapshot().profile_roofline);

    // Setting same value does not re-trigger change flag.
    auto r2 = store.apply_json(nlohmann::json::parse(R"({"profile_roofline": true})"));
    REQUIRE(r2.ok());
    CHECK_FALSE(r2.value().profile_roofline_changed);

    // Turning off triggers change flag.
    auto r3 = store.apply_json(nlohmann::json::parse(R"({"profile_roofline": false})"));
    REQUIRE(r3.ok());
    CHECK(r3.value().profile_roofline_changed);
    CHECK_FALSE(store.snapshot().profile_roofline);

    // Invalid type rejected cleanly.
    CHECK_FALSE(store.apply_json(nlohmann::json::parse(R"({"profile_roofline": "yes"})")).ok());

    // Snapshot JSON embeds roofline_profile object cleanly.
    RooflineProfiler prof;
    prof.set_enabled(true);
    prof.set_peak_gddr_gbps(640.0);
    prof.record_sample(Phase::Gemm, 4.5, 1000000000ULL);
    server::ServerMetricsSnapshot snap{};
    snap.model_id         = "toy-muse";
    snap.roofline_profile = prof.snapshot();
    const auto j = server::format_snapshot_json(snap);
    CHECK(j.at("engine").get<std::string>() == "valinor-native");
    CHECK(j.at("roofline_profile").at("enabled").get<bool>());
    CHECK(j.at("roofline_profile").at("phases").at("GEMM").at("calls").get<int>() == 1);
}

// ===========================================================================
// 5. Edge Cases & Branch Thoroughness (Roofline, Bench, AutoTuner, Autopilot)
// ===========================================================================
TEST_CASE("WP1.9 CPU: Edge Cases for Roofline, BenchRunner, AutoTuner & Autopilot") {
    // 1. RooflineProfiler CPU event stubs, ScopedGpuPhase, disabled formatting & 0ms sample
    RooflineProfiler prof;
    CHECK(prof.reserve_gpu_events(16u, 0).ok());
    CHECK(prof.format_summary_text().find("Enabled: no") != std::string::npos);

    engine::runtime::HipStream empty_stream;
    {
        RooflineProfiler::ScopedGpuPhase g_off(&prof, empty_stream, Phase::Gemm, 64u);
    }
    prof.set_enabled(true);
    {
        RooflineProfiler::ScopedGpuPhase g_on(&prof, empty_stream, Phase::Gemm, 64u);
    }
    prof.record_sample(Phase::Gemm, 0.0, 1000u);
    const auto s0 = prof.snapshot();
    CHECK(s0.phases[static_cast<size_t>(Phase::Gemm)].achieved_gbps == doctest::Approx(0.0));

    // 2. BenchRunner scale aliases, tiny max_ctx fallback, real tokenizer encoding, no-drafter Markdown & FS error
    CHECK(parse_bench_scale("std")  == BenchScale::Standard);
    CHECK(parse_bench_scale("fast") == BenchScale::Quick);
    CHECK(parse_bench_scale("tiny") == BenchScale::Toy);

    auto skip_empty = parse_prefill_lengths_csv("128,,256");
    REQUIRE(skip_empty.ok());
    CHECK(skip_empty.value() == std::vector<uint32_t>{128u, 256u});
    CHECK_FALSE(parse_prefill_lengths_csv("-4").ok());
    CHECK_FALSE(parse_prefill_lengths_csv("99999999999999999999999").ok());

    BenchConfig tiny_cfg{};
    tiny_cfg.prefill_lengths = {0u, 500u};
    auto tiny_res = resolve_prefill_lengths(tiny_cfg, 16u);
    CHECK_FALSE(tiny_res.empty());

    BenchConfig tiny_def{};
    tiny_def.scale = BenchScale::Standard;
    auto tiny_def_res = resolve_prefill_lengths(tiny_def, 12u);
    CHECK_FALSE(tiny_def_res.empty());

    // Build a real 300-token tokenizer and encode + clamp prompt tokens.
    engine::vocab::TokenizerSpec tspec{};
    tspec.model         = engine::vocab::TokenizerModel::ByteBpe;
    tspec.pre_tokenizer = engine::vocab::PreTokenizerKind::DefaultGpt2;
    tspec.tokens.resize(300u);
    for (uint32_t i = 0u; i < 300u; ++i) {
        if (i == 0u) tspec.tokens[i] = "<bos>";
        else if (i >= 32u && i < 127u) tspec.tokens[i] = std::string(1u, static_cast<char>(i));
        else tspec.tokens[i] = "tok_" + std::to_string(i);
    }
    tspec.bos_token_id = 0;
    auto tok_r = engine::vocab::Tokenizer::from_spec(std::move(tspec));
    REQUIRE(tok_r.ok());
    auto encoded = encode_bench_prompt(&tok_r.value(), "Write C++20 code for Valinor Native!", 100u, 8u, 10u, 1u);
    CHECK(encoded.size() == 10u);
    for (int32_t tid : encoded) {
        CHECK(tid >= 0);
        CHECK(tid < 100);
    }

    // No-drafter / empty-prefill / empty-labels report formatting + failing FS error propagation
    BenchReport bare{};
    bare.model_name         = "BareModel";
    bare.architecture       = "muse-glimmer";
    bare.max_ctx            = 1500u; // >=1024 and non-multiple of 1024 exercises format_ctx_label
    bare.speculative_active = false;
    CategoryBenchResult bc{};
    bc.category         = "code";
    bc.weight           = 0.0; // exercises non-positive weight fallback
    bc.generated_tokens = 0u;
    bc.updates          = 0u;  // exercises total_updates==0 & total_decode_ms==0
    bc.decode_ms        = 0.0;
    bc.decode_tok_s     = 50.0;
    bare.categories.push_back(bc);
    bare.summary = compute_weighted_bench_summary(bare.categories, 0u, 0.0);
    bare.summary.peak_category.clear();
    const std::string bare_md = format_bench_report_markdown(bare);
    CHECK(bare_md.find("no drafter") != std::string::npos);
    CHECK(bare_md.find("—") != std::string::npos);
    CHECK(format_bench_report_text(bare).find("BareModel") != std::string::npos);

    // Speculative active with empty drafter_label + tiny max_ctx decode clamping
    bare.speculative_active = true;
    bare.drafter_label.clear();
    CHECK(format_bench_report_markdown(bare).find("Speculative") != std::string::npos);
    CHECK(resolve_decode_tokens(tiny_def, 16u) >= 1u);

    // Tokenizer with < 256 tokens and empty prompt fallback
    engine::vocab::TokenizerSpec small_tspec{};
    small_tspec.model         = engine::vocab::TokenizerModel::ByteBpe;
    small_tspec.pre_tokenizer = engine::vocab::PreTokenizerKind::DefaultGpt2;
    small_tspec.tokens        = {"<bos>", "a", "b", "c"};
    auto small_tok = engine::vocab::Tokenizer::from_spec(std::move(small_tspec));
    REQUIRE(small_tok.ok());
    CHECK(encode_bench_prompt(&small_tok.value(), "abc", 64u, 8u, 16u, 0u).size() == 8u);
    CHECK(encode_bench_prompt(&tok_r.value(), "", 100u, 8u, 16u, 0u).size() == 8u);

    // Save with no parent path (relative filename) + failing FS error propagation
    InMemoryFs ok_fs;
    CHECK(save_bench_report_json("bare_out.json", bare, &ok_fs).ok());
    InMemoryFs fail_fs;
    fail_fs.fail_writes = true;
    CHECK_FALSE(save_bench_report_json("/fail/out.json", bare, &fail_fs).ok());

    // 3. AutoTuner edge cases: non-positive/NaN throughput/latency, vram_safe=false, custom grids, empty saved path
    AutoTuneCandidate ca{}, cb{};
    ca.shard_weights = {0.5, 0.5};
    cb.shard_weights = {1.0};
    CHECK_FALSE(ca == cb);

    AutoTuneConfig at_cfg{};
    at_cfg.hardware_signature = "2x-rdna4";
    at_cfg.model_header_hash  = 0x123456ULL;
    at_cfg.world_size         = 2u;
    at_cfg.has_drafter        = true;
    at_cfg.has_suffix_drafter = true;
    at_cfg.quick_mode         = true;
    at_cfg.max_vram_bytes     = 0u; // exercises vram_limit_bytes fallback
    at_cfg.config_dir         = "/fail_at";

    int call_idx = 0;
    AutoTuneEvalFn edge_eval = [&](const AutoTuneCandidate&) -> AutoTuneProbeMetrics {
        AutoTuneProbeMetrics m{};
        m.greedy_tokens    = {1, 2, 3};
        m.vram_used_bytes  = 1000u;
        m.vram_limit_bytes = 2000u;
        const int k = call_idx++;
        if (k == 1) { m.decode_tok_s = std::numeric_limits<double>::quiet_NaN(); return m; }
        if (k == 2) { m.decode_tok_s = 100.0; m.p50_ms = -1.0; return m; }
        if (k == 3) { m.decode_tok_s = 100.0; m.p50_ms = 5.0; m.p99_ms = std::numeric_limits<double>::infinity(); return m; }
        if (k == 4) { m.decode_tok_s = 100.0; m.vram_safe = false; return m; }
        if (k == 5) { m.eval_error = "transient error"; return m; }
        m.decode_tok_s = 100.0 + static_cast<double>(k);
        m.p50_ms       = 5.0;
        m.p99_ms       = 6.0;
        return m;
    };
    // FS error propagates cleanly when persisting profile
    CHECK_FALSE(run_auto_tune(at_cfg, edge_eval, &fail_fs).ok());

    // Custom grids (quick_mode = false, no config_dir -> empty saved_profile_path formatting)
    at_cfg.quick_mode        = false;
    at_cfg.config_dir.clear();
    at_cfg.world_size        = 1u;
    at_cfg.grid_gemm_split_k = {0, 2};
    at_cfg.grid_draft_n_max  = {7, 11};
    at_cfg.grid_tree_alpha   = {0.7, 0.5};
    at_cfg.grid_suffix_depth = {4, 8};
    auto ok_def = run_auto_tune(at_cfg, [&](const AutoTuneCandidate&) {
        AutoTuneProbeMetrics m{};
        m.greedy_tokens = {1, 2};
        m.decode_tok_s  = 100.0;
        m.p50_ms        = 10.0;
        m.p99_ms        = 11.0;
        return m;
    });
    REQUIRE(ok_def.ok());
    CHECK(ok_def.value().saved_profile_path.empty());
    CHECK(format_auto_tune_report_text(ok_def.value()).find("Saved Profile:") == std::string::npos);

    // 4. Autopilot default_config_dir LOCALAPPDATA/HOME + load_tuned_profile malformed JSON
    InMemoryEnv env_la;
    env_la.set("LOCALAPPDATA", "C:/Users/Test/AppData/Local");
    CHECK(default_config_dir(env_la) == std::filesystem::path("C:/Users/Test/AppData/Local/Valinor"));

    InMemoryEnv env_home;
    env_home.set("HOME", "/home/alice");
    CHECK(default_config_dir(env_home) == std::filesystem::path("/home/alice/.config/valinor"));

    InMemoryEnv env_blanks;
    env_blanks.set("VALINOR_CONFIG_DIR", "");
    env_blanks.set("XDG_CONFIG_HOME", "");
    env_blanks.set("LOCALAPPDATA", "");
    env_blanks.set("HOME", "");
    CHECK(default_config_dir(env_blanks) == std::filesystem::path(".valinor"));

    InMemoryFs bad_fs;
    const std::string bad_arr = "[]";
    const std::string bad_obj = R"({"n_batch":1024})";
    (void)bad_fs.write_all("/bad_arr.json", std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(bad_arr.data()), bad_arr.size()));
    (void)bad_fs.write_all("/bad_obj.json", std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(bad_obj.data()), bad_obj.size()));
    CHECK_FALSE(load_tuned_profile("/bad_arr.json", &bad_fs).ok());
    CHECK_FALSE(load_tuned_profile("/bad_obj.json", &bad_fs).ok());
}

TEST_CASE("WP1C.1 CPU: AutoTuner tp_q8_prefill_threshold sweep ({0,64,128,256}), TTFT tie-break & TunedProfile round-trip") {
    InMemoryFs fs;

    // 1. Full mode default sweep {0, 64, 128, 256}: decode_tok_s & p50_ms identical,
    //    TTFT lowest at tp_q8_prefill_threshold == 128 -> tie-breaker selects 128!
    AutoTuneConfig cfg{};
    cfg.hardware_signature = "2x-rx7900xt";
    cfg.model_header_hash  = 0x7900CAFEULL;
    cfg.world_size         = 2u;
    cfg.quick_mode         = false;
    cfg.config_dir         = "/q8_tune";
    cfg.baseline.shard_weights           = {0.5, 0.5};
    cfg.baseline.tp_q8_prefill_threshold = 64;

    std::vector<int32_t> seen_thresholds;
    AutoTuneEvalFn eval = [&](const AutoTuneCandidate& c) -> AutoTuneProbeMetrics {
        seen_thresholds.push_back(c.tp_q8_prefill_threshold);
        AutoTuneProbeMetrics m{};
        m.greedy_tokens  = {7, 8, 9};
        m.decode_tok_s   = 285.0;
        m.p50_ms         = 19.5;
        m.p99_ms         = 21.0;
        m.tok_per_update = 5.5;
        // Simulate lower prefill TTFT when Q8 threshold == 128
        if (c.tp_q8_prefill_threshold == 0)        m.ttft_ms = 1120.0;
        else if (c.tp_q8_prefill_threshold == 64)  m.ttft_ms = 860.0;
        else if (c.tp_q8_prefill_threshold == 128) m.ttft_ms = 810.0;
        else                                       m.ttft_ms = 890.0;
        return m;
    };

    auto res = run_auto_tune(cfg, eval, &fs);
    REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    const auto& rep = res.value();

    // Verify full default grid {0, 64, 128, 256} was swept
    for (int32_t expected_t : {0, 64, 128, 256}) {
        CHECK(std::find(seen_thresholds.begin(), seen_thresholds.end(), expected_t) != seen_thresholds.end());
    }
    CHECK(rep.winner.candidate.tp_q8_prefill_threshold == 128);
    CHECK(rep.winner.metrics.ttft_ms == doctest::Approx(810.0));
    CHECK(rep.winner.candidate.compact_label().find("q8tp=128") != std::string::npos);
    REQUIRE(rep.profile.tp_q8_prefill_threshold.has_value());
    CHECK(*rep.profile.tp_q8_prefill_threshold == 128);

    // JSON report includes tp_q8_prefill_threshold
    const auto j = nlohmann::json::parse(auto_tune_report_to_json(rep));
    CHECK(j.at("winner").at("candidate").at("tp_q8_prefill_threshold").get<int32_t>() == 128);

    // Persisted TunedProfile loads back with tp_q8_prefill_threshold == 128
    auto loaded = load_tuned_profile(rep.saved_profile_path, &fs);
    REQUIRE(loaded.ok());
    REQUIRE(loaded.value().tp_q8_prefill_threshold.has_value());
    CHECK(*loaded.value().tp_q8_prefill_threshold == 128);

    // 2. Custom grid override + quick mode
    AutoTuneConfig custom_cfg = cfg;
    custom_cfg.quick_mode                   = true;
    custom_cfg.config_dir.clear();
    custom_cfg.grid_tp_q8_prefill_threshold = {0, 32, 96};
    auto res2 = run_auto_tune(custom_cfg, [](const AutoTuneCandidate& c) {
        AutoTuneProbeMetrics m{};
        m.greedy_tokens = {1, 2};
        m.decode_tok_s  = 200.0;
        m.p50_ms        = 20.0;
        m.p99_ms        = 22.0;
        m.ttft_ms       = (c.tp_q8_prefill_threshold == 96) ? 750.0 : 900.0;
        return m;
    });
    REQUIRE(res2.ok());
    CHECK(res2.value().winner.candidate.tp_q8_prefill_threshold == 96);
}

TEST_CASE("WP1C.2 CPU: AutoTuner tp_draft_shard sweep ({false,true} when n_layers>=3 & world>=2) & TunedProfile") {
    InMemoryFs fs;

    // 1. Multi-layer drafter (5 layers) on TP=2 -> sweeps tp_draft_shard over {false, true}
    AutoTuneConfig cfg{};
    cfg.hardware_signature  = "2x-rx7900xt";
    cfg.model_header_hash   = 0x7900CAFEULL;
    cfg.drafter_header_hash = 0xDF1A5425ULL;
    cfg.world_size          = 2u;
    cfg.has_drafter         = true;
    cfg.drafter_n_layers    = 5u;
    cfg.quick_mode          = true;
    cfg.config_dir          = "/draft_shard_tune";
    cfg.baseline.shard_weights  = {0.5, 0.5};
    cfg.baseline.tp_draft_shard = false;

    bool saw_false = false;
    bool saw_true  = false;
    AutoTuneEvalFn eval = [&](const AutoTuneCandidate& c) -> AutoTuneProbeMetrics {
        if (c.tp_draft_shard) saw_true  = true;
        else                  saw_false = true;
        AutoTuneProbeMetrics m{};
        m.greedy_tokens  = {7, 8, 9};
        m.decode_tok_s   = c.tp_draft_shard ? 312.0 : 284.0;
        m.p50_ms         = c.tp_draft_shard ? 18.2 : 20.1;
        m.p99_ms         = m.p50_ms + 1.0;
        m.tok_per_update = 5.6;
        m.ttft_ms        = 820.0;
        return m;
    };

    auto res = run_auto_tune(cfg, eval, &fs);
    REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    const auto& rep = res.value();
    CHECK(saw_false);
    CHECK(saw_true);
    CHECK(rep.winner.candidate.tp_draft_shard);
    CHECK(rep.winner.candidate.compact_label().find("tdraft=on") != std::string::npos);
    REQUIRE(rep.profile.tp_draft_shard.has_value());
    CHECK(*rep.profile.tp_draft_shard);

    const auto j = nlohmann::json::parse(auto_tune_report_to_json(rep));
    CHECK(j.at("winner").at("candidate").at("tp_draft_shard").get<bool>());

    auto loaded = load_tuned_profile(rep.saved_profile_path, &fs);
    REQUIRE(loaded.ok());
    REQUIRE(loaded.value().tp_draft_shard.has_value());
    CHECK(*loaded.value().tp_draft_shard);

    // 2. 1-layer drafter on TP=2 -> MUST NOT sweep tp_draft_shard (stays false!)
    AutoTuneConfig cfg1 = cfg;
    cfg1.drafter_n_layers = 1u;
    cfg1.config_dir.clear();
    bool saw_true_1l = false;
    auto res1 = run_auto_tune(cfg1, [&](const AutoTuneCandidate& c) {
        if (c.tp_draft_shard) saw_true_1l = true;
        AutoTuneProbeMetrics m{};
        m.greedy_tokens = {1, 2};
        m.decode_tok_s  = 290.0;
        m.p50_ms        = 19.0;
        m.p99_ms        = 20.0;
        return m;
    });
    REQUIRE(res1.ok());
    CHECK_FALSE(saw_true_1l);
    CHECK_FALSE(res1.value().winner.candidate.tp_draft_shard);
    CHECK_FALSE(res1.value().profile.tp_draft_shard.has_value());

    // 3. Single-GPU (world_size == 1) with 5-layer drafter -> MUST NOT sweep tp_draft_shard
    AutoTuneConfig cfg_1gpu = cfg;
    cfg_1gpu.world_size = 1u;
    cfg_1gpu.config_dir.clear();
    cfg_1gpu.baseline.shard_weights.clear();
    bool saw_true_1g = false;
    auto res_1g = run_auto_tune(cfg_1gpu, [&](const AutoTuneCandidate& c) {
        if (c.tp_draft_shard) saw_true_1g = true;
        AutoTuneProbeMetrics m{};
        m.greedy_tokens = {1, 2};
        m.decode_tok_s  = 205.0;
        m.p50_ms        = 28.0;
        m.p99_ms        = 29.0;
        return m;
    });
    REQUIRE(res_1g.ok());
    CHECK_FALSE(saw_true_1g);
}

// ===========================================================================
// 6. WP-B1 Tier 1 Built-In Bench Upgrades — Concurrency, Calibrated Ceilings,
//    Chat-Template Special Token Encoding, JSON Round-Trip & A/B Compare
// ===========================================================================
TEST_CASE("WP-B1 CPU: Concurrency Helpers, Special-Token Prompt Encode, JSON Round-Trip & A/B Compare") {
    // 1. Default concurrency & step clamping
    CHECK(resolve_default_concurrency(BenchScale::Standard) == 8u);
    CHECK(resolve_default_concurrency(BenchScale::Quick)    == 0u);
    CHECK(resolve_default_concurrency(BenchScale::Toy)      == 0u);

    BenchConfig ccfg{};
    CHECK(resolve_concurrency_steps(ccfg, 4096u, 32u) == 32u);
    ccfg.concurrency_steps = 16u;
    CHECK(resolve_concurrency_steps(ccfg, 4096u, 32u) == 16u);
    ccfg.concurrency_steps = 0u;
    CHECK(resolve_concurrency_steps(ccfg, 4096u, 32u) == 32u);
    ccfg.concurrency_steps = 64u;
    CHECK(resolve_concurrency_steps(ccfg, 50u, 32u) == 14u);
    CHECK(resolve_concurrency_steps(ccfg, 36u, 32u) == 1u);

    // 2. encode_bench_prompt with parse_special=true (chat-templated control tokens)
    engine::vocab::TokenizerSpec tspec{};
    tspec.model         = engine::vocab::TokenizerModel::ByteBpe;
    tspec.pre_tokenizer = engine::vocab::PreTokenizerKind::DefaultGpt2;
    tspec.tokens.resize(260u);
    tspec.token_types.resize(260u, 1);
    for (uint32_t i = 0u; i < 260u; ++i) {
        if (i == 0u) {
            tspec.tokens[i]      = "<|bos|>";
            tspec.token_types[i] = 3;
        } else if (i == 1u) {
            tspec.tokens[i]      = "<|start|>";
            tspec.token_types[i] = 3;
        } else if (i >= 32u && i < 127u) {
            tspec.tokens[i] = std::string(1u, static_cast<char>(i));
        } else {
            tspec.tokens[i] = "t_" + std::to_string(i);
        }
    }
    tspec.bos_token_id  = 0;
    tspec.add_bos_token = true;
    auto tok_r = engine::vocab::Tokenizer::from_spec(std::move(tspec));
    REQUIRE(tok_r.ok());
    auto enc_sp = encode_bench_prompt(&tok_r.value(), "<|start|>hello world", 260u, 4u, 64u, 0u, true);
    REQUIRE(enc_sp.size() >= 4u);
    CHECK(std::find(enc_sp.begin(), enc_sp.end(), 1) != enc_sp.end());

    // 3. Full BenchReport formatting (calibrated BW, concurrency, pure_prefill, chat_template) + JSON round-trip
    BenchReport base{};
    base.model_name               = "Muse-Glimmer-1.5-30B-Q4_K";
    base.architecture             = "muse-glimmer";
    base.hardware_label           = "1x Radeon RX 9070 XT (gfx1201)";
    base.quant_label              = "Q4_K";
    base.drafter_label            = "DFlash2";
    base.date_label               = "2026-12-29";
    base.scale                    = BenchScale::Quick;
    base.world_size               = 1u;
    base.max_ctx                  = 32768u;
    base.speculative_active       = true;
    base.chat_template_applied    = true;
    base.pure_prefill             = false;
    base.temperature              = 0.0f;
    base.seed                     = 42u;
    base.active_weight_bytes      = 15000000000ULL;
    base.peak_gddr_gbps           = 562.5;
    base.calibrated_read_gbps     = 562.5;
    base.calibrated_pcie_h2d_gbps = 54.2;
    base.bench_wall_ms            = 21450.0;

    CategoryBenchResult cat{};
    cat.category         = "summarization";
    cat.weight           = 0.10;
    cat.prompt_tokens    = 128u;
    cat.generated_tokens = 64u;
    cat.updates          = 12u;
    cat.ttft_ms          = 95.0;
    cat.decode_ms        = 420.0;
    cat.decode_tok_s     = 152.4;
    cat.tok_per_update   = 5.33;
    cat.update_p50_ms    = 35.0;
    cat.update_p99_ms    = 37.5;
    cat.achieved_gbps    = 428.5;
    cat.roofline_pct     = 76.2;
    base.categories.push_back(cat);

    base.prefill = {
        {1656u,  610.0,  2714.8},
        {6024u,  2280.0, 2642.1},
        {11984u, 4590.0, 2610.9},
        {23648u, 9320.0, 2537.3},
    };
    base.summary.total_generated_tokens = 384u;
    base.summary.total_updates          = 72u;
    base.summary.total_decode_ms        = 2520.0;
    base.summary.weighted_decode_tok_s  = 155.0;
    base.summary.peak_decode_tok_s      = 188.0;
    base.summary.peak_category          = "code";
    base.summary.weighted_tok_per_upd   = 5.33;
    base.summary.update_p50_ms          = 35.0;
    base.summary.update_p99_ms          = 38.0;
    base.summary.mean_ttft_ms           = 95.0;
    base.summary.achieved_gbps          = 428.5;
    base.summary.roofline_pct           = 76.2;

    ConcurrencyBenchResult cc{};
    cc.n_slots          = 8u;
    cc.steps            = 32u;
    cc.generated_tokens = 256u;
    cc.elapsed_ms       = 1120.0;
    cc.aggregate_tok_s  = 228.57;
    cc.step_p50_ms      = 34.8;
    cc.step_p99_ms      = 38.2;
    base.concurrency    = cc;

    InEngineH2dSummary h2d{};
    h2d.transfers                   = 300u;
    h2d.total_bytes                 = 60000000000ULL;
    h2d.total_ms                    = 1200.0;
    h2d.in_engine_h2d_transfer_gbps = 50.0;
    h2d.ffn_transfers               = 250u;
    h2d.ffn_gbps                    = 50.4;
    h2d.fc_transfers                = 50u;
    h2d.fc_gbps                     = 48.0;
    base.in_engine_h2d              = h2d;

    const std::string txt = format_bench_report_text(base);
    CHECK(txt.find("prompts=chat_template") != std::string::npos);
    CHECK(txt.find("prefill=live_taps") != std::string::npos);
    CHECK(txt.find("wall=21.45s") != std::string::npos);
    CHECK(txt.find("[calibrated]") != std::string::npos);
    CHECK(txt.find("Calib H2D: 54.20 GB/s") != std::string::npos);
    CHECK(txt.find("Batched Concurrency Decode (8 slots x 32 steps)") != std::string::npos);

    BenchReport pure_rep = base;
    pure_rep.pure_prefill = true;
    pure_rep.chat_template_applied = false;
    const std::string pure_txt = format_bench_report_text(pure_rep);
    CHECK(pure_txt.find("prompts=raw") != std::string::npos);
    CHECK(pure_txt.find("prefill=pure_kernel") != std::string::npos);
    CHECK(pure_txt.find("Cold Prefill Sweep (pure kernel)") != std::string::npos);

    const std::string md = format_bench_report_markdown(base);
    CHECK(md.find("#### Batched Concurrency Decode") != std::string::npos);
    CHECK(md.find("| 8 | 32 | 256 |") != std::string::npos);

    // JSON serialize -> save -> load -> parse round-trip
    InMemoryFs fs;
    REQUIRE(save_bench_report_json("/bench/base.json", base, &fs).ok());
    auto loaded_res = load_bench_report_json("/bench/base.json", &fs);
    REQUIRE_MESSAGE(loaded_res.ok(), loaded_res.status().to_string());
    const auto& rt = loaded_res.value();
    CHECK(rt.model_name == base.model_name);
    CHECK(rt.scale == BenchScale::Quick);
    CHECK(rt.chat_template_applied);
    CHECK_FALSE(rt.pure_prefill);
    CHECK(rt.temperature == doctest::Approx(0.0f));
    CHECK(rt.seed == 42u);
    CHECK(rt.calibrated_read_gbps == doctest::Approx(562.5));
    CHECK(rt.calibrated_pcie_h2d_gbps == doctest::Approx(54.2));
    CHECK(rt.bench_wall_ms == doctest::Approx(21450.0));
    REQUIRE(rt.categories.size() == 1u);
    CHECK(rt.categories[0].category == "summarization");
    REQUIRE(rt.prefill.size() == 4u);
    CHECK(rt.prefill[0].prompt_tokens == 1656u);
    CHECK(rt.prefill[3].prefill_tok_s == doctest::Approx(2537.3));
    CHECK(rt.summary.update_p50_ms == doctest::Approx(35.0));
    CHECK(rt.summary.weighted_decode_tok_s == doctest::Approx(155.0));
    REQUIRE(rt.concurrency.has_value());
    CHECK(rt.concurrency->n_slots == 8u);
    CHECK(rt.concurrency->aggregate_tok_s == doctest::Approx(228.57));
    REQUIRE(rt.in_engine_h2d.has_value());
    CHECK(rt.in_engine_h2d->in_engine_h2d_transfer_gbps == doctest::Approx(50.0));

    // File-not-found & parse error edge cases (also covers all json_get_or missing/mismatch branches)
    CHECK_FALSE(load_bench_report_json("/bench/missing.json", &fs).ok());
    CHECK_FALSE(parse_bench_report_json("{not valid json").ok());
    CHECK_FALSE(parse_bench_report_json("[1,2,3]").ok());

    auto empty_ok = parse_bench_report_json("{}");
    REQUIRE(empty_ok.ok());
    CHECK(empty_ok.value().engine == "valinor-native");
    CHECK_FALSE(empty_ok.value().concurrency.has_value());
    CHECK_FALSE(empty_ok.value().in_engine_h2d.has_value());

    const std::string bad_types = R"({
        "engine": 123,
        "world_size": "two",
        "seed": "abc",
        "speculative_active": "yes",
        "temperature": "hot",
        "peak_gddr_gbps": "fast",
        "categories": [42],
        "prefill": ["bad"],
        "concurrency": {"n_slots": 0},
        "in_engine_h2d": {"transfers": 0, "in_engine_h2d_transfer_gbps": 0.0}
    })";
    auto bad_ok = parse_bench_report_json(bad_types);
    REQUIRE(bad_ok.ok());
    CHECK(bad_ok.value().engine == "valinor-native");
    CHECK(bad_ok.value().world_size == 1u);
    CHECK(bad_ok.value().seed == 42u);
    CHECK_FALSE(bad_ok.value().speculative_active);
    CHECK(bad_ok.value().temperature == doctest::Approx(0.0f));
    CHECK(bad_ok.value().peak_gddr_gbps == doctest::Approx(0.0));
    CHECK(bad_ok.value().categories.empty());
    CHECK(bad_ok.value().prefill.empty());
    CHECK_FALSE(bad_ok.value().concurrency.has_value());
    CHECK_FALSE(bad_ok.value().in_engine_h2d.has_value());

    // Top-level-only in_engine_h2d_transfer_gbps fallback
    auto top_h2d = parse_bench_report_json(R"({"in_engine_h2d_transfer_gbps": 49.5})");
    REQUIRE(top_h2d.ok());
    REQUIRE(top_h2d.value().in_engine_h2d.has_value());
    CHECK(top_h2d.value().in_engine_h2d->in_engine_h2d_transfer_gbps == doctest::Approx(49.5));

    // 4. compare_bench_reports & format_bench_comparison_table — PASS, IMPROVED & REGRESS cases
    const auto cmp_same = compare_bench_reports(base, base, 2.0);
    CHECK(cmp_same.passed);
    CHECK(cmp_same.regressions.empty());
    CHECK(cmp_same.deltas.size() == 8u); // p50, weighted_decode, 4 prefill depths, concurrency, h2d
    const std::string same_tbl = format_bench_comparison_table(cmp_same);
    CHECK(same_tbl.find("VERDICT: PASS") != std::string::npos);
    CHECK(same_tbl.find("PASS") != std::string::npos);

    BenchReport faster = base;
    faster.summary.update_p50_ms                  = 33.25; // -5% latency -> improved
    faster.summary.weighted_decode_tok_s          = 162.75; // +5% tok/s -> improved
    faster.prefill[0].prefill_tok_s              *= 1.04;
    faster.concurrency->aggregate_tok_s          *= 1.05;
    faster.in_engine_h2d->in_engine_h2d_transfer_gbps *= 1.03;
    const auto cmp_fast = compare_bench_reports(base, faster, 2.0);
    CHECK(cmp_fast.passed);
    const std::string fast_tbl = format_bench_comparison_table(cmp_fast);
    CHECK(fast_tbl.find("IMPROVED") != std::string::npos);
    CHECK(fast_tbl.find("VERDICT: PASS") != std::string::npos);

    // Regression beyond 2.0% threshold across latency, decode, prefill, concurrency & H2D
    BenchReport slower = base;
    slower.summary.update_p50_ms                      = 36.12;  // +3.2% slower
    slower.summary.weighted_decode_tok_s              = 149.5;  // -3.55% slower
    slower.prefill[1].prefill_tok_s                  *= 0.96;   // -4.0% slower
    slower.concurrency->aggregate_tok_s              *= 0.97;   // -3.0% slower
    slower.in_engine_h2d->in_engine_h2d_transfer_gbps = 47.0;   // -6.0% slower
    const auto cmp_slow = compare_bench_reports(base, slower, 2.0);
    CHECK_FALSE(cmp_slow.passed);
    CHECK(cmp_slow.regressions.size() == 5u);
    const std::string slow_tbl = format_bench_comparison_table(cmp_slow);
    CHECK(slow_tbl.find("REGRESS") != std::string::npos);
    CHECK(slow_tbl.find("VERDICT: FAIL") != std::string::npos);

    // Edge cases: null fields, wrong container types, zero-slot concurrency formatting, real FS load/save,
    // mismatched concurrency slots, non-finite values & non-default BenchScale enum fallback.
    CHECK(bench_scale_name(static_cast<BenchScale>(99)) == "standard");
    CHECK(resolve_prefill_lengths(BenchConfig{}, 4u).empty());

    const std::string null_and_wrong_containers = R"({
        "engine": null,
        "world_size": null,
        "seed": null,
        "speculative_active": null,
        "temperature": null,
        "peak_gddr_gbps": null,
        "categories": "not_an_array",
        "prefill": 123,
        "summary": [],
        "concurrency": "not_an_object",
        "in_engine_h2d": []
    })";
    auto null_ok = parse_bench_report_json(null_and_wrong_containers);
    REQUIRE(null_ok.ok());
    CHECK(null_ok.value().engine == "valinor-native");
    CHECK(null_ok.value().world_size == 1u);
    CHECK(null_ok.value().categories.empty());

    auto zero_xfer_h2d = parse_bench_report_json(
        R"({"in_engine_h2d": {"transfers": 0, "in_engine_h2d_transfer_gbps": 44.5}})");
    REQUIRE(zero_xfer_h2d.ok());
    REQUIRE(zero_xfer_h2d.value().in_engine_h2d.has_value());
    CHECK(zero_xfer_h2d.value().in_engine_h2d->in_engine_h2d_transfer_gbps == doctest::Approx(44.5));

    // Zero-slot concurrency omitted in text, markdown & JSON; negative prefill formatted cleanly
    BenchReport zero_cc = base;
    zero_cc.concurrency = ConcurrencyBenchResult{}; // n_slots == 0
    zero_cc.prefill     = {{1656u, 100.0, -50.0}};
    CHECK(format_bench_report_text(zero_cc).find("Batched Concurrency Decode") == std::string::npos);
    CHECK(format_bench_report_markdown(zero_cc).find("#### Batched Concurrency Decode") == std::string::npos);
    CHECK(format_bench_report_markdown(zero_cc).find("-50") != std::string::npos);
    CHECK_FALSE(nlohmann::json::parse(bench_report_to_json(zero_cc)).contains("concurrency"));

    // Real filesystem save/load round-trip (default fs_ptr == nullptr)
    const auto real_tmp = std::filesystem::temp_directory_path() / "valinor_wpb1_bench_rt.json";
    REQUIRE(save_bench_report_json(real_tmp, base).ok());
    auto real_loaded = load_bench_report_json(real_tmp);
    std::error_code rm_ec;
    std::filesystem::remove(real_tmp, rm_ec);
    REQUIRE(real_loaded.ok());
    CHECK(real_loaded.value().model_name == base.model_name);

    // Edge cases: negative/NaN threshold defaults to 2.0; zero/non-finite values & mismatched slots skipped cleanly
    BenchReport empty_cur{};
    const auto cmp_empty = compare_bench_reports(base, empty_cur, -1.0);
    CHECK(cmp_empty.max_regress_pct == doctest::Approx(2.0));
    CHECK(cmp_empty.passed);
    CHECK(cmp_empty.deltas.empty());

    BenchReport edge_cur = base;
    edge_cur.summary.update_p50_ms         = std::numeric_limits<double>::quiet_NaN();
    edge_cur.summary.weighted_decode_tok_s = std::numeric_limits<double>::infinity();
    edge_cur.prefill                       = {{9999u, 100.0, 5000.0}};
    edge_cur.concurrency->n_slots          = 4u; // differs from baseline's 8
    edge_cur.in_engine_h2d                 = std::nullopt;
    BenchReport edge_base = base;
    edge_base.summary.update_p50_ms        = std::numeric_limits<double>::quiet_NaN();
    const auto cmp_edge = compare_bench_reports(edge_base, edge_cur, std::numeric_limits<double>::quiet_NaN());
    CHECK(cmp_edge.max_regress_pct == doctest::Approx(2.0));
    CHECK(cmp_edge.passed);
    CHECK(cmp_edge.deltas.empty());

    BenchReport no_cc_cur = base;
    no_cc_cur.concurrency = std::nullopt;
    const auto cmp_no_cc = compare_bench_reports(base, no_cc_cur, 2.0);
    CHECK(cmp_no_cc.passed);

    // Zero-slot concurrency on baseline side skipped cleanly
    const auto cmp_zero_cc = compare_bench_reports(zero_cc, base, 2.0);
    CHECK(cmp_zero_cc.passed);

    // 5. apply_calibrated_bandwidth updates category, summary & roofline_profile ceilings cleanly
    BenchReport cal_rep = base;
    RooflineProfiler rprof;
    rprof.set_enabled(true);
    rprof.set_peak_gddr_gbps(640.0);
    rprof.record_sample(Phase::Gemm, 1.0, 500000000ULL); // 500 GB/s
    cal_rep.roofline = rprof.snapshot();
    apply_calibrated_bandwidth(cal_rep, 625.0, 52.0);
    CHECK(cal_rep.peak_gddr_gbps == doctest::Approx(625.0));
    CHECK(cal_rep.calibrated_read_gbps == doctest::Approx(625.0));
    CHECK(cal_rep.calibrated_pcie_h2d_gbps == doctest::Approx(52.0));
    CHECK(cal_rep.summary.roofline_pct == doctest::Approx((cal_rep.summary.achieved_gbps / 625.0) * 100.0));
    CHECK(cal_rep.categories[0].roofline_pct == doctest::Approx((cal_rep.categories[0].achieved_gbps / 625.0) * 100.0));
    CHECK(cal_rep.roofline->peak_gddr_gbps == doctest::Approx(625.0));
    CHECK(cal_rep.roofline->phases[static_cast<size_t>(Phase::Gemm)].roofline_pct == doctest::Approx(80.0));

    // Non-positive / non-finite values are no-ops; absent roofline handled cleanly
    BenchReport cal_noop = base;
    cal_noop.roofline = std::nullopt;
    apply_calibrated_bandwidth(cal_noop, 0.0, -5.0);
    CHECK(cal_noop.peak_gddr_gbps == doctest::Approx(base.peak_gddr_gbps));
    apply_calibrated_bandwidth(cal_noop, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity());
    CHECK(cal_noop.peak_gddr_gbps == doctest::Approx(base.peak_gddr_gbps));
    apply_calibrated_bandwidth(cal_noop, 600.0, 51.0);
    CHECK(cal_noop.peak_gddr_gbps == doctest::Approx(600.0));
}

TEST_CASE("ADR-0012 CPU: weight_profile & weights JSON Round-Trip, Legacy Inference & Mismatch Guard") {
    // 1. Default agentic_v1 report round-trips weight_profile & all 8 weights
    BenchReport ag{};
    ag.model_name     = "Muse-Glimmer-1.5-30B-Q4_K";
    ag.architecture   = "muse-glimmer";
    ag.weight_profile = std::string(kWeightProfileAgenticV1);
    ag.max_tokens     = kDefaultAgenticMaxTokens;
    ag.weights        = builtin_bench_weights(false);
    for (const auto& spec : builtin_bench_prompts(false)) {
        CategoryBenchResult c{};
        c.category     = std::string(spec.category);
        c.weight       = spec.weight;
        c.turns        = spec.turns.empty() ? 1u : static_cast<uint32_t>(spec.turns.size());
        c.ttft_ms      = 120.0;
        c.warm_ttft_ms = (c.turns > 1u) ? 45.0 : 0.0;
        c.decode_tok_s = 160.0;
        ag.categories.push_back(std::move(c));
    }
    ag.summary.weighted_decode_tok_s = 160.0;
    ag.summary.update_p50_ms         = 34.0;

    const std::string ag_txt = format_bench_report_text(ag);
    CHECK(ag_txt.find("weight_profile=agentic_v1") != std::string::npos);
    CHECK(ag_txt.find("max_tok=2048") != std::string::npos);
    CHECK(format_bench_report_markdown(ag).find("weight_profile=`agentic_v1`") != std::string::npos);

    const std::string ag_json_str = bench_report_to_json(ag);
    const auto ag_j = nlohmann::json::parse(ag_json_str);
    CHECK(ag_j.at("weight_profile").get<std::string>() == "agentic_v1");
    CHECK(ag_j.at("max_tokens").get<uint32_t>() == 2048u);
    REQUIRE(ag_j.at("weights").is_object());
    CHECK(ag_j.at("weights").size() == 8u);
    CHECK(ag_j.at("weights").at("chat").get<double>() == doctest::Approx(0.25));
    CHECK(ag_j.at("weights").at("thinking").get<double>() == doctest::Approx(0.20));
    CHECK(ag_j.at("weights").at("math").get<double>() == doctest::Approx(0.05));
    CHECK(ag_j.at("categories")[0].at("turns").get<uint32_t>() == 4u);
    CHECK(ag_j.at("categories")[0].at("warm_ttft_ms").get<double>() == doctest::Approx(45.0));
    CHECK_FALSE(ag_j.at("categories")[1].contains("warm_ttft_ms"));

    auto ag_rt = parse_bench_report_json(ag_json_str);
    REQUIRE(ag_rt.ok());
    CHECK(ag_rt.value().weight_profile == "agentic_v1");
    CHECK(ag_rt.value().max_tokens == 2048u);
    REQUIRE(ag_rt.value().weights.size() == 8u);
    CHECK(ag_rt.value().weights.at("chat") == doctest::Approx(0.25));
    REQUIRE(ag_rt.value().categories.size() == 8u);
    CHECK(ag_rt.value().categories[0].turns == 4u);
    CHECK(ag_rt.value().categories[0].warm_ttft_ms == doctest::Approx(45.0));

    // 2. legacy_bb6 report round-trips cleanly (including empty-weights fallback on empty categories)
    BenchReport leg{};
    leg.model_name     = "Muse-Glimmer-1.5-30B-Q4_K";
    leg.architecture   = "muse-glimmer";
    leg.weight_profile = std::string(kWeightProfileLegacyBb6);
    leg.summary.weighted_decode_tok_s = 185.0;
    leg.summary.update_p50_ms         = 34.0;
    CHECK(format_bench_report_text(leg).find("weight_profile=legacy_bb6") != std::string::npos);
    const std::string leg_json_str = bench_report_to_json(leg);
    const auto leg_j = nlohmann::json::parse(leg_json_str);
    CHECK(leg_j.at("weight_profile").get<std::string>() == "legacy_bb6");
    REQUIRE(leg_j.at("weights").is_object());
    CHECK(leg_j.at("weights").size() == 6u);
    CHECK(leg_j.at("weights").at("code").get<double>() == doctest::Approx(0.30));
    CHECK(leg_j.at("weights").at("reasoning").get<double>() == doctest::Approx(0.20));

    auto leg_rt = parse_bench_report_json(leg_json_str);
    REQUIRE(leg_rt.ok());
    CHECK(leg_rt.value().weight_profile == "legacy_bb6");
    CHECK(leg_rt.value().weights.size() == 6u);

    // 3. Pre-ADR-0012 JSON inference (missing weight_profile inferred from categories or weights)
    auto old_leg = parse_bench_report_json(R"({
        "categories": [
            {"category": "code", "weight": 0.30, "decode_tok_s": 200.0},
            {"category": "reasoning", "weight": 0.20, "decode_tok_s": 170.0}
        ],
        "summary": {"weighted_decode_tok_s": 188.0, "update_p50_ms": 34.0}
    })");
    REQUIRE(old_leg.ok());
    CHECK(old_leg.value().weight_profile == "legacy_bb6");
    CHECK(old_leg.value().weights.at("reasoning") == doctest::Approx(0.20));

    auto inferred_ag_from_weights = parse_bench_report_json(R"({
        "weights": {"code": 0.15, "chat": 0.25, "bad": "ignored"},
        "summary": {"weighted_decode_tok_s": 165.0}
    })");
    REQUIRE(inferred_ag_from_weights.ok());
    CHECK(inferred_ag_from_weights.value().weight_profile == "agentic_v1");
    CHECK(inferred_ag_from_weights.value().weights.count("bad") == 0u);

    auto inferred_ag_from_cats = parse_bench_report_json(R"({
        "weights": ["not_an_object"],
        "categories": [
            {"category": "code", "weight": 0.15, "decode_tok_s": 190.0},
            {"category": "thinking", "weight": 0.20, "decode_tok_s": 150.0}
        ]
    })");
    REQUIRE(inferred_ag_from_cats.ok());
    CHECK(inferred_ag_from_cats.value().weight_profile == "agentic_v1");

    // Direct resolve_bench_weight_profile from categories-only (empty weight_profile & empty weights)
    BenchReport cats_only_math{};
    cats_only_math.weight_profile.clear();
    CategoryBenchResult cm_other{};
    cm_other.category = "code";
    CategoryBenchResult cm_math{};
    cm_math.category  = "math";
    cats_only_math.categories.push_back(cm_other);
    CHECK(resolve_bench_weight_profile(cats_only_math).empty());
    cats_only_math.categories.push_back(cm_math);
    CHECK(resolve_bench_weight_profile(cats_only_math) == "agentic_v1");

    BenchReport untagged{};
    untagged.weight_profile.clear();
    CHECK(resolve_bench_weight_profile(untagged).empty());
    CHECK(format_bench_report_text(untagged).find("weight_profile=agentic_v1") != std::string::npos);
    CHECK(format_bench_report_markdown(untagged).find("weight_profile=`agentic_v1`") != std::string::npos);
    CHECK(nlohmann::json::parse(bench_report_to_json(untagged)).at("weight_profile").get<std::string>() == "agentic_v1");
    CHECK(compare_bench_reports(untagged, ag_rt.value(), 2.0).passed);
    CHECK(compare_bench_reports(ag_rt.value(), untagged, 2.0).passed);

    // 4. compare_bench_reports rejects cross-profile comparison (legacy_bb6 vs agentic_v1) loudly!
    const auto cmp_mismatch = compare_bench_reports(leg_rt.value(), ag_rt.value(), 2.0);
    CHECK_FALSE(cmp_mismatch.passed);
    CHECK(cmp_mismatch.profile_mismatch);
    CHECK(cmp_mismatch.baseline_weight_profile == "legacy_bb6");
    CHECK(cmp_mismatch.current_weight_profile  == "agentic_v1");
    CHECK(cmp_mismatch.deltas.empty());
    REQUIRE(cmp_mismatch.regressions.size() == 1u);
    CHECK(cmp_mismatch.regressions[0].find("weight_profile mismatch") != std::string::npos);
    const std::string mismatch_tbl = format_bench_comparison_table(cmp_mismatch);
    CHECK(mismatch_tbl.find("VERDICT: FAIL (weight_profile mismatch") != std::string::npos);
    CHECK(mismatch_tbl.find("--legacy") != std::string::npos);

    // Matching legacy_bb6 baseline vs legacy_bb6 current passes cleanly
    const auto cmp_leg_ok = compare_bench_reports(leg_rt.value(), old_leg.value(), 2.0);
    CHECK(cmp_leg_ok.passed);
    CHECK_FALSE(cmp_leg_ok.profile_mismatch);
}

// ===========================================================================
// 6. WP-H3 / WP-H4 / Quant-Slice Zone 1 Pure-C++ Evaluators & Formatters
// ===========================================================================
TEST_CASE("WP-H3/H4 CPU: QuantBench Gates A/B/C, LongCtx Scaling & Slice Roofline Formatters") {
    // 1. Clean passing QuantBenchReport (Gates A, B, C all PASS)
    QuantBenchReport qr{};
    qr.gpu_name             = "Radeon RX 9070 XT";
    qr.gcn_arch_name        = "gfx1201";
    qr.gfx12_native_wmma    = true;
    qr.calibrated_read_gbps = 620.0;
    qr.l2_flush_mb          = 128u;
    qr.wall_ms              = 14200.0;

    QuantBenchRow q4k{};
    q4k.quant_name         = "Q4_K";
    q4k.bpw                = 4.5;
    q4k.compiled           = true;
    q4k.square.weight_bytes = 25000000u;
    q4k.square.t16_ms       = 0.050;
    q4k.square.t512_tflops  = 160.0;
    q4k.swiglu.weight_bytes = 150000000u;
    q4k.swiglu.t1_ms        = 0.310;
    q4k.swiglu.t1_gbps      = 483.0;
    q4k.swiglu.t1_bw_pct    = 78.0;
    q4k.swiglu.t16_ms       = 0.300;
    q4k.swiglu.t16_gbps     = 500.0;
    q4k.swiglu.t16_bw_pct   = 80.6;
    q4k.swiglu.t512_ms      = 0.850;
    q4k.swiglu.t512_tflops  = 160.0;

    QuantBenchRow iq3s{};
    iq3s.quant_name         = "IQ3_S";
    iq3s.bpw                = 3.4375;
    iq3s.compiled           = true;
    iq3s.square.t16_ms      = 0.045;
    iq3s.square.t512_tflops = 140.0;
    iq3s.swiglu.t16_ms      = 0.260;
    iq3s.swiglu.t512_ms     = 0.960;
    iq3s.swiglu.t512_tflops = 141.0;

    QuantBenchRow uncompiled{};
    uncompiled.quant_name = "FAKE_OFF";
    uncompiled.compiled   = false;

    QuantBenchRow fp8{};
    fp8.quant_name          = "FP8";
    fp8.bpw                 = 8.0;
    fp8.is_native_float     = true;
    fp8.compiled            = true;
    fp8.swiglu.t16_ms       = 0.550;
    fp8.swiglu.t512_tflops  = 190.0;

    qr.quants = {q4k, iq3s, uncompiled, fp8};

    MixedQuantBenchRow mp{};
    mp.name               = "IQ2_XXS+IQ3_S";
    mp.quant_a            = "IQ2_XXS";
    mp.quant_b            = "IQ3_S";
    mp.swiglu_t16_ms      = 0.260;
    mp.swiglu_ref_t16_ms  = 0.250; // +4.0% <= 12%
    mp.swiglu_t512_ms     = 0.980;
    mp.swiglu_ref_t512_ms = 0.950; // +3.2% <= 12%
    mp.qkvg_t16_ms        = 0.105;
    mp.qkvg_ref_t16_ms    = 0.100; // +5.0% <= 12%
    mp.qkvg_t512_ms       = 0.420;
    mp.qkvg_ref_t512_ms   = 0.400; // +5.0% <= 12%
    qr.mixed_pairs        = {mp};

    evaluate_quant_bench_gates(qr);
    CHECK(qr.gates.gate_a_passed);
    CHECK(qr.gates.gate_b_passed);
    CHECK(qr.gates.gate_c_passed);
    CHECK(qr.gates.all_passed);
    CHECK(qr.quants[0].swiglu.t512_pct_of_q4k == doctest::Approx(100.0));
    CHECK(qr.quants[1].swiglu.t512_pct_of_q4k == doctest::Approx((141.0 / 160.0) * 100.0));

    const std::string qr_txt = format_quant_bench_text(qr);
    CHECK(qr_txt.find("OVERALL: PASS") != std::string::npos);
    CHECK(qr_txt.find("IQ2_XXS+IQ3_S") != std::string::npos);
    const auto qr_j = nlohmann::json::parse(quant_bench_report_to_json(qr));
    CHECK(qr_j.at("tool").get<std::string>() == "valinor_bench_quants");
    CHECK(qr_j.at("gates").at("all_passed").get<bool>());
    CHECK(qr_j.at("quants").size() == 4u);
    CHECK(qr_j.at("mixed_pairs").size() == 1u);

    // 2. Trigger ALL 3 Gate Failures (A: SwiGLU + Square slow, B: > +12% mixed overhead, C: < 75% Q4_K TFLOPS)
    QuantBenchReport qr_fail = qr;
    qr_fail.quants[1].swiglu.t16_ms       = 0.400; // > 1.10 * 0.300
    qr_fail.quants[1].square.t16_ms       = 0.070; // > 1.10 * 0.050
    qr_fail.quants[1].swiglu.t512_tflops  = 100.0; // 62.5% < 75%
    qr_fail.mixed_pairs[0].swiglu_t16_ms  = 0.300; // +20% > 12%
    qr_fail.mixed_pairs[0].qkvg_ref_t16_ms = 0.0;  // zero ref -> 0% overhead branch
    evaluate_quant_bench_gates(qr_fail);
    CHECK_FALSE(qr_fail.gates.gate_a_passed);
    CHECK_FALSE(qr_fail.gates.gate_b_passed);
    CHECK_FALSE(qr_fail.gates.gate_c_passed);
    CHECK_FALSE(qr_fail.gates.all_passed);
    CHECK(qr_fail.gates.gate_a_failures.size() == 2u);
    CHECK(qr_fail.gates.gate_b_failures.size() == 1u);
    CHECK(qr_fail.gates.gate_c_failures.size() == 1u);
    const std::string qr_fail_txt = format_quant_bench_text(qr_fail);
    CHECK(qr_fail_txt.find("OVERALL: FAIL") != std::string::npos);

    // 3. Long-context KV byte computation & scaling verdict
    engine::ModelSpec mspec{};
    mspec.n_layers               = 4u;
    mspec.n_head_kv              = 2u;
    mspec.head_dim               = 256u;
    mspec.swa_window             = 4096u;
    mspec.sliding_window_pattern = {true, true, true, false}; // 3 SWA + 1 Full
    CHECK(compute_kv_bytes_read_per_step(mspec, engine::kernels::KvDtype::F16, engine::kernels::KvDtype::F16, 0u) == 0u);
    const uint64_t kv_512 = compute_kv_bytes_read_per_step(
        mspec, engine::kernels::KvDtype::F16, engine::kernels::KvDtype::F16, 512u);
    const uint64_t kv_32k = compute_kv_bytes_read_per_step(
        mspec, engine::kernels::KvDtype::F16, engine::kernels::KvDtype::F16, 32768u);
    CHECK(kv_512 > 0u);
    CHECK(kv_32k > kv_512);

    LongCtxBenchReport lcr{};
    lcr.model_name         = "Muse-30B";
    lcr.architecture       = "muse-glimmer";
    lcr.hardware_label     = "1x RX 9070 XT";
    lcr.max_ctx            = 65536u;
    lcr.speculative_active = true;
    lcr.points = {
        LongCtxPointResult{512u,   16u, 16u, 64u, 30.0, 31.0, 4.0, 133.0, kv_512, 0u},
        LongCtxPointResult{32768u, 16u, 16u, 64u, 30.8, 32.0, 4.0, 129.0, kv_32k, 0u},
    };
    finalize_long_ctx_report(lcr, 620.0);
    CHECK(lcr.passed);
    CHECK(lcr.delta_ms == doctest::Approx(0.8));
    CHECK(lcr.physical_kv_read_ms > 0.0);
    const std::string lc_txt = format_long_ctx_report_text(lcr);
    CHECK(lc_txt.find("verdict             : PASS") != std::string::npos);
    const auto lc_j = nlohmann::json::parse(long_ctx_report_to_json(lcr));
    CHECK(lc_j.at("tool").get<std::string>() == "valinor_bench_long_ctx");
    CHECK(lc_j.at("passed").get<bool>());

    // Empty / single-point edge cases & failing slope
    LongCtxBenchReport lcr_one{};
    lcr_one.points = {LongCtxPointResult{512u, 1u, 16u, 16u, 10.0, 11.0, 1.0, 100.0, kv_512, 1u}};
    finalize_long_ctx_report(lcr_one, 600.0);
    CHECK(lcr_one.passed);
    CHECK(lcr_one.graph_thrash_captures == 1u);

    LongCtxBenchReport lcr_bad = lcr;
    lcr_bad.points[1].update_p50_ms = 40.0; // +10 ms >> limit
    finalize_long_ctx_report(lcr_bad, 620.0);
    CHECK_FALSE(lcr_bad.passed);
    CHECK(format_long_ctx_report_text(lcr_bad).find("verdict             : FAIL") != std::string::npos);

    // 4. SliceBenchReport calibrated BW & MALL artifact detection
    SliceBenchReport sr{};
    sr.model_name              = "muse-2L-Q4_K";
    sr.architecture            = "muse-glimmer";
    sr.quant_label             = "Q4_K";
    sr.n_layers                = 2u;
    sr.max_ctx                 = 2048u;
    sr.load_ms                 = 420.0;
    sr.all_fp8_w_scales_finite = true;
    sr.active_weight_bytes     = 1100000000ULL;
    sr.layer_weight_bytes      = 544407552ULL;
    sr.layer_params            = 970000000ULL;
    sr.decode_t1.T             = 1u;
    sr.decode_t1.eff_read_gbps = 500.0;
    sr.decode_t16.T            = 16u;
    sr.decode_t16.eff_read_gbps = 700.0; // > 1.05 * 620 -> MALL_ARTIFACT!
    sr.prefill_t512.T          = 512u;
    sr.prefill_t512.eff_tflops = 155.0;

    apply_slice_calibrated_bw(sr, 0.0); // no-op
    CHECK(sr.calibrated_read_gbps == doctest::Approx(0.0));
    apply_slice_calibrated_bw(sr, 620.0);
    CHECK(sr.calibrated_read_gbps == doctest::Approx(620.0));
    CHECK_FALSE(sr.decode_t1.mall_artifact_flag);
    CHECK(sr.decode_t16.mall_artifact_flag);
    CHECK(sr.decode_t1.bw_pct == doctest::Approx((500.0 / 620.0) * 100.0));

    const std::string sr_txt = format_slice_bench_text(sr);
    CHECK(sr_txt.find("[MALL_ARTIFACT]") != std::string::npos);
    const auto sr_j = nlohmann::json::parse(slice_bench_report_to_json(sr));
    CHECK(sr_j.at("tool").get<std::string>() == "valinor_bench_slice");
    CHECK(sr_j.at("decode_t16").at("mall_artifact_flag").get<bool>());

    // 5. WP 1D.1 Shape-Aliasing Roofline helpers (--bench-shapes)
    CHECK(shape_bench_op_name(ShapeBenchOp::Gemm) == "gemm");
    CHECK(shape_bench_op_name(ShapeBenchOp::SwiGlu) == "swiglu");
    CHECK(shape_bench_op_name(ShapeBenchOp::Qkvg) == "qkvg");
    CHECK(shape_bench_op_name(static_cast<ShapeBenchOp>(99)) == "unknown");

    const auto specs = default_shape_aliasing_specs();
    CHECK(specs.size() == 13u);
    CHECK(compute_wmma_peak_tflops(0u, 2400.0, true, true) == doctest::Approx(0.0));
    CHECK(compute_wmma_peak_tflops(32u, 0.0, true, true) == doctest::Approx(0.0));
    CHECK(compute_wmma_peak_tflops(32u, 2400.0, true, true) == doctest::Approx(314.5728).epsilon(1e-3));
    CHECK(compute_wmma_peak_tflops(32u, 2400.0, true, false) == doctest::Approx(157.2864).epsilon(1e-3));
    CHECK(compute_wmma_peak_tflops(42u, 2400.0, false, false) == doctest::Approx(103.2192).epsilon(1e-3));

    ShapeBenchReport sbr{};
    sbr.gpu_name          = "Test-RDNA4";
    sbr.gcn_arch_name     = "gfx1201";
    sbr.wgp_count         = 32u;
    sbr.cu_count          = 64u;
    sbr.clock_mhz         = 2400.0;
    sbr.wmma_peak_tflops  = 314.5728;
    sbr.gfx12_native_wmma = true;
    sbr.gfx12_tiled_act   = true;
    sbr.prefill_t         = 2048u;
    sbr.wall_ms           = 3500.0;
    sbr.cells.push_back(ShapeBenchCell{
        "k16384_4096x16384", "gemm", "FP8", 2048u, 4096u, 16384u, 8192u, true, true, 67108864ULL, 1.50, 183.25, 58.3
    });
    const std::string sbr_txt = format_shape_bench_text(sbr);
    CHECK(sbr_txt.find("gfx12_tiled_act=on") != std::string::npos);
    CHECK(sbr_txt.find("k16384_4096x16384") != std::string::npos);
    const auto sbr_j = nlohmann::json::parse(shape_bench_report_to_json(sbr));
    CHECK(sbr_j.at("tool").get<std::string>() == "valinor_bench_shapes");
    CHECK(sbr_j.at("gfx12_tiled_act").get<bool>());
    REQUIRE(sbr_j.at("cells").size() == 1u);
    CHECK(sbr_j.at("cells")[0].at("tile_pow2").get<bool>());
}

TEST_CASE("Round 1 CAT3-LOW-10 & CAT3-HIGH-4: QuantBench Gate A 4-decimal formatting and FP8 Gate C enforcement") {
    QuantBenchReport r{};
    QuantBenchRow q4k{};
    q4k.quant_name          = "Q4_K";
    q4k.compiled            = true;
    q4k.is_native_float     = false;
    q4k.bpw                 = 4.50;
    q4k.swiglu.t16_ms       = 0.2000;
    q4k.square.t16_ms       = 0.0430;
    q4k.swiglu.t512_tflops  = 180.0;
    q4k.square.t512_tflops  = 180.0;

    QuantBenchRow iq4ks{};
    iq4ks.quant_name         = "IQ4_KS";
    iq4ks.compiled           = true;
    iq4ks.is_native_float    = false;
    iq4ks.bpw                = 4.38;
    iq4ks.swiglu.t16_ms      = 0.2305; // > 1.10 * 0.2000 = 0.2200
    iq4ks.square.t16_ms      = 0.0480; // > 1.10 * 0.0430 = 0.0473
    iq4ks.swiglu.t512_tflops = 175.0;
    iq4ks.square.t512_tflops = 175.0;

    QuantBenchRow fp8{};
    fp8.quant_name           = "FP8";
    fp8.compiled             = true;
    fp8.is_native_float      = true;
    fp8.bpw                  = 8.00;
    fp8.swiglu.t16_ms        = 0.3600;
    fp8.square.t16_ms        = 0.0650;
    fp8.swiglu.t512_tflops   = 134.0; // 74.4% < 75.0% -> must FAIL Gate C!
    fp8.square.t512_tflops   = 134.0;

    r.quants = {q4k, iq4ks, fp8};
    evaluate_quant_bench_gates(r);
    CHECK_FALSE(r.gates.gate_a_passed);
    CHECK_FALSE(r.gates.gate_c_passed);
    CHECK_FALSE(r.gates.all_passed);
    REQUIRE(r.gates.gate_a_failures.size() == 2u);
    CHECK(r.gates.gate_a_failures[0].find("0.2305 ms > 1.10x Q4_K (0.2200 ms; Q4_K=0.2000 ms)") != std::string::npos);
    CHECK(r.gates.gate_a_failures[1].find("0.0480 ms > 1.10x Q4_K (0.0473 ms; Q4_K=0.0430 ms)") != std::string::npos);
    REQUIRE(r.gates.gate_c_failures.size() == 1u);
    CHECK(r.gates.gate_c_failures[0].find("FP8:") != std::string::npos);

    // Passing FP8 (>= 75% Q4_K) + passing IQ4_KS clears all gates.
    r.quants[1].swiglu.t16_ms     = 0.2150;
    r.quants[1].square.t16_ms     = 0.0450;
    r.quants[2].swiglu.t512_tflops = 165.0;
    evaluate_quant_bench_gates(r);
    CHECK(r.gates.gate_a_passed);
    CHECK(r.gates.gate_c_passed);
    CHECK(r.gates.all_passed);
}

TEST_CASE("Round 2 CAT3-R2-HIGH-2 & CAT3-R2-LOW-1: Unified dynamic BW+WMMA LongCtx gate & ShapeBench FP16 operating peak") {
    // 1. Dynamic ModelSpec attention FLOPs across hybrid SWA + Full layers (Muse-Glimmer 52L: 13 Full + 39 SWA)
    engine::ModelSpec muse{};
    muse.n_layers    = 52u;
    muse.n_head_q    = 32u;
    muse.n_head_kv   = 2u;
    muse.head_dim    = 128u;
    muse.swa_window  = 2048u;
    muse.sliding_window_pattern.assign(52u, true);
    for (uint32_t l = 3u; l < 52u; l += 4u) {
        muse.sliding_window_pattern[l] = false; // 13 full layers
    }
    CHECK(compute_attn_flops_per_step(muse, 0u, 512u) == 0u);
    CHECK(compute_attn_flops_per_step(muse, 16u, 0u) == 0u);
    const uint64_t f_512  = compute_attn_flops_per_step(muse, 16u, 512u);
    const uint64_t f_48k  = compute_attn_flops_per_step(muse, 16u, 48000u);
    const uint64_t kv_512 = compute_kv_bytes_read_per_step(muse, engine::kernels::KvDtype::Q8, engine::kernels::KvDtype::Q4, 512u);
    const uint64_t kv_48k = compute_kv_bytes_read_per_step(muse, engine::kernels::KvDtype::Q8, engine::kernels::KvDtype::Q4, 48000u);
    CHECK(f_48k - f_512 == 177536499712ULL);

    CHECK(estimate_fp16_operating_wmma_peak_tflops("gfx1100", 1u) == doctest::Approx(87.09));
    CHECK(estimate_fp16_operating_wmma_peak_tflops("gfx1100", 2u) == doctest::Approx(174.18));
    CHECK(estimate_fp16_operating_wmma_peak_tflops("gfx1201", 1u) == doctest::Approx(195.0));
    CHECK(estimate_fp16_operating_wmma_peak_tflops("unknown", 1u) == doctest::Approx(0.0));

    // 2. 1x gfx1100 (87.09 TF FP16): phys_kv ~0.894 ms + phys_comp ~2.039 ms -> unified limit ~5.13 ms!
    LongCtxBenchReport r1x{};
    r1x.model_name         = "Muse-30B";
    r1x.architecture       = "muse-glimmer";
    r1x.hardware_label     = "1x RX 7900 XT (gfx1100)";
    r1x.world_size         = 1u;
    r1x.max_ctx            = 65536u;
    r1x.speculative_active = true;
    r1x.points = {
        LongCtxPointResult{512u,   16u, 16u, 80u, 28.500, 29.2, 5.0, 175.0, kv_512, 0u, f_512},
        LongCtxPointResult{48000u, 16u, 16u, 80u, 31.101, 32.0, 5.0, 160.0, kv_48k, 0u, f_48k},
    };
    finalize_long_ctx_report(r1x, 774.4);
    CHECK(r1x.gcn_arch_name == "gfx1100");
    CHECK(r1x.delta_attn_flops == 177536499712ULL);
    CHECK(r1x.physical_attn_compute_ms == doctest::Approx(177536499712.0 / (87.09 * 1e9)).epsilon(1e-3));
    CHECK(r1x.physical_total_ms == doctest::Approx(r1x.physical_kv_read_ms + r1x.physical_attn_compute_ms));
    CHECK(r1x.gate_limit_ms == doctest::Approx(1.75 * r1x.physical_total_ms));
    CHECK(r1x.passed);

    const auto j1x = nlohmann::json::parse(long_ctx_report_to_json(r1x));
    CHECK(j1x.at("delta_attn_flops").get<uint64_t>() == 177536499712ULL);
    CHECK(j1x.at("physical_attn_compute_ms").get<double>() == doctest::Approx(r1x.physical_attn_compute_ms));
    CHECK(j1x.at("physical_total_ms").get<double>() == doctest::Approx(r1x.physical_total_ms));
    CHECK(j1x.at("limit_ms").get<double>() == doctest::Approx(r1x.gate_limit_ms));
    CHECK(j1x.at("passed").get<bool>());

    // 3. Model-agnostic fallback path (non-Muse model populated via layer counts when point attn_flops == 0)
    LongCtxBenchReport r_other{};
    r_other.gcn_arch_name      = "gfx1100";
    r_other.world_size         = 2u;
    r_other.n_full_attn_layers = 6u;
    r_other.n_swa_attn_layers  = 0u;
    r_other.n_head_q           = 32u;
    r_other.head_dim           = 128u;
    r_other.points = {
        LongCtxPointResult{512u,   16u, 16u, 80u, 20.00, 20.5, 5.0, 250.0, 10000000ULL, 0u, 0u},
        LongCtxPointResult{48000u, 16u, 16u, 80u, 21.40, 22.0, 5.0, 230.0, 700000000ULL, 0u, 0u},
    };
    finalize_long_ctx_report(r_other, 1550.0);
    const uint64_t exp_other_flops =
        static_cast<uint64_t>(48000u - 512u) * 6ull * 4ull * 16ull * 32ull * 128ull;
    CHECK(r_other.delta_attn_flops == exp_other_flops);
    CHECK(r_other.physical_attn_compute_ms == doctest::Approx(static_cast<double>(exp_other_flops) / (174.18 * 1e9)).epsilon(1e-3));
    CHECK(r_other.passed);
    r_other.points[1].update_p50_ms = 21.60; // 1.60 ms > ~1.53 ms unified floor -> FAIL
    finalize_long_ctx_report(r_other, 1550.0);
    CHECK_FALSE(r_other.passed);

    // 4. ShapeBenchReport exposes BOTH FP16 operating peak % (195 TF on gfx12) and FP8 peak %
    ShapeBenchReport sbr{};
    sbr.gpu_name          = "RX 9070 XT";
    sbr.gcn_arch_name     = "gfx1201";
    sbr.wgp_count         = 32u;
    sbr.cu_count          = 64u;
    sbr.clock_mhz         = 2400.0;
    sbr.wmma_peak_tflops  = 314.5728;
    sbr.gfx12_native_wmma = true;
    sbr.gfx12_tiled_act   = true;
    sbr.cells.push_back(ShapeBenchCell{
        "k16384_4096x16384", "gemm", "Q4_K", 2048u, 4096u, 16384u, 4608u, false, true, 37748736ULL, 1.60, 170.0, 54.04
    });
    const std::string stxt = format_shape_bench_text(sbr);
    CHECK(stxt.find("fp16_op_peak=195.0 TF") != std::string::npos);
    CHECK(stxt.find("FP16Peak%") != std::string::npos);
    const auto sj = nlohmann::json::parse(shape_bench_report_to_json(sbr));
    CHECK(sj.at("fp16_operating_peak_tflops").get<double>() == doctest::Approx(195.0));
    CHECK(sj.at("cells")[0].at("fp16_peak_pct").get<double>() == doctest::Approx((170.0 / 195.0) * 100.0));
}
