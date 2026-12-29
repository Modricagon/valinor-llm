#include "valinor/engine/bench/bench_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace valinor::engine::bench {

namespace {

double compute_gbps_gpu(uint64_t bytes, double ms) noexcept {
    if (bytes == 0u || ms <= 0.0 || !std::isfinite(ms)) {
        return 0.0;
    }
    return static_cast<double>(bytes) / (ms * 1.0e6);
}

} // namespace

core::Result<BenchReport> run_benchmark(
    models::MuseGlimmerRunner& runner,
    const vocab::Tokenizer* tokenizer,
    const BenchConfig& cfg) {
    const auto& sp = runner.spec();
    if (sp.n_layers == 0u || sp.vocab_size == 0u || sp.max_ctx < 8u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "run_benchmark: runner not loaded");
    }

    const bool prev_prof = runner.profile_roofline_enabled();
    const bool prev_dma  = runner.dma_timing_enabled();
    struct ProfRestore {
        models::MuseGlimmerRunner* r;
        bool                       prev_prof;
        bool                       prev_dma;
        ~ProfRestore() {
            r->set_profile_roofline(prev_prof);
            r->set_dma_timing_enabled(prev_dma);
        }
    } restore{&runner, prev_prof, prev_dma};

    // Quick warmup pass (outside roofline measurement) so HIP graphs & caches are hot
    if (cfg.warmup_tokens > 0u) {
        runner.set_profile_roofline(false);
        runner.clear_kv();
        runner.clear_prefix_cache();
        auto wp = build_cold_prefill_tokens(std::min<uint32_t>(16u, sp.max_ctx / 4u), sp.vocab_size, 0x1234u);
        SamplingConfig greedy{};
        greedy.temperature = 0.0f;
        ForwardRequest pre_req{};
        pre_req.seq_id           = 900u;
        pre_req.tokens           = wp;
        pre_req.sampling         = greedy;
        pre_req.capture_taps     = (runner.drafter() != nullptr);
        pre_req.use_prefix_cache = false;
        auto pr = runner.prefill(pre_req);
        if (!pr.ok()) {
            return pr.status();
        }
        int32_t tok = pr.value().next_token;
        if (runner.drafter() != nullptr) {
            const int32_t s0 = 0;
            (void)runner.drafter()->commit_accepted(
                std::span<const int32_t>(&tok, 1u), std::span<const int32_t>(&s0, 1u));
        }
        for (uint32_t w = 0u; w < cfg.warmup_tokens; ++w) {
            if (runner.drafter() != nullptr) {
                auto sr = runner.speculative_step(900u, tok, greedy);
                if (!sr.ok()) return sr.status();
                tok = sr.value().next_token;
            } else {
                ForwardRequest dec{};
                dec.seq_id           = 900u;
                dec.tokens           = std::span<const int32_t>(&tok, 1u);
                dec.sampling         = greedy;
                dec.use_prefix_cache = false;
                auto dr = runner.decode_step(dec);
                if (!dr.ok()) return dr.status();
                tok = dr.value().next_token;
            }
        }
        runner.free_seq(900u);
    }

    runner.set_profile_roofline(cfg.profile_roofline);
    if (cfg.profile_roofline) {
        runner.reset_roofline_profile();
    }
    runner.set_dma_timing_enabled(true);
    runner.reset_dma_timing();

    BenchReport report{};
    report.model_name          = sp.model_name;
    report.architecture        = sp.architecture;
    report.hardware_label      = cfg.hardware_label;
    report.quant_label         = cfg.quant_label;
    report.drafter_label       = cfg.drafter_label;
    report.date_label          = cfg.date_label;
    report.scale               = cfg.scale;
    report.world_size          = runner.world_size();
    report.max_ctx             = sp.max_ctx;
    report.speculative_active  = (runner.drafter() != nullptr);
    report.active_weight_bytes = runner.total_active_weight_bytes();
    report.peak_gddr_gbps      = runner.peak_gddr_bandwidth_gbps();

    const uint32_t target_gen = resolve_decode_tokens(cfg, sp.max_ctx);
    const uint32_t max_prompt = (sp.max_ctx > target_gen + 24u) ? (sp.max_ctx - target_gen - 20u) : 8u;
    const auto prompts = builtin_bench_prompts();
    SamplingConfig greedy{};
    greedy.temperature = 0.0f;

    // 1. 5-Category Decode Sweep
    for (size_t idx = 0u; idx < prompts.size(); ++idx) {
        const auto& spec = prompts[idx];
        runner.clear_kv();
        runner.clear_prefix_cache();

        const uint32_t seq_id = static_cast<uint32_t>(100u + idx);
        auto prompt_ids = encode_bench_prompt(
            tokenizer, spec.prompt_text, sp.vocab_size, 16u, max_prompt, static_cast<uint32_t>(idx + 1u));

        ForwardRequest pre_req{};
        pre_req.seq_id           = seq_id;
        pre_req.tokens           = prompt_ids;
        pre_req.sampling         = greedy;
        pre_req.capture_taps     = (runner.drafter() != nullptr);
        pre_req.use_prefix_cache = false;

        const auto t_pre0 = std::chrono::steady_clock::now();
        auto pre_res = runner.prefill(pre_req);
        const auto t_pre1 = std::chrono::steady_clock::now();
        if (!pre_res.ok()) {
            return pre_res.status();
        }
        const double ttft_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

        int32_t cur_tok = pre_res.value().next_token;
        if (runner.drafter() != nullptr) {
            const int32_t s0 = 0;
            if (auto st = runner.drafter()->commit_accepted(
                    std::span<const int32_t>(&cur_tok, 1u), std::span<const int32_t>(&s0, 1u)); !st.ok()) {
                return st;
            }
        }

        CategoryBenchResult cres{};
        cres.category      = std::string(spec.category);
        cres.weight        = spec.weight;
        cres.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        cres.ttft_ms       = ttft_ms;
        cres.update_latencies_ms.reserve(target_gen);

        uint32_t generated = 0u;
        uint32_t updates   = 0u;
        uint32_t cur_len   = pre_res.value().seq_len_after;
        const uint32_t tree_pad = runner.tree_config().pad_to;

        const auto t_dec0 = std::chrono::steady_clock::now();
        while (generated < target_gen) {
            const auto t_u0 = std::chrono::steady_clock::now();
            if (runner.drafter() != nullptr && (cur_len + tree_pad <= sp.max_ctx)) {
                auto sr = runner.speculative_step(seq_id, cur_tok, greedy);
                if (!sr.ok()) {
                    return sr.status();
                }
                const uint32_t acc = std::max<uint32_t>(1u, sr.value().accepted_count);
                generated += std::min<uint32_t>(acc, target_gen - generated);
                cur_tok    = sr.value().next_token;
                cur_len    = sr.value().seq_len_after;
            } else {
                if (cur_len + 1u > sp.max_ctx) {
                    break;
                }
                ForwardRequest dec{};
                dec.seq_id           = seq_id;
                dec.tokens           = std::span<const int32_t>(&cur_tok, 1u);
                dec.sampling         = greedy;
                dec.use_prefix_cache = false;
                auto dr = runner.decode_step(dec);
                if (!dr.ok()) {
                    return dr.status();
                }
                generated += 1u;
                cur_tok    = dr.value().next_token;
                cur_len    = dr.value().seq_len_after;
            }
            const auto t_u1 = std::chrono::steady_clock::now();
            cres.update_latencies_ms.push_back(std::chrono::duration<double, std::milli>(t_u1 - t_u0).count());
            ++updates;
        }
        const auto t_dec1 = std::chrono::steady_clock::now();
        runner.free_seq(seq_id);

        cres.generated_tokens = generated;
        cres.updates          = updates;
        cres.decode_ms        = std::max(1e-6, std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count());
        cres.decode_tok_s     = (static_cast<double>(generated) * 1000.0) / cres.decode_ms;
        cres.tok_per_update   = (updates > 0u) ? (static_cast<double>(generated) / static_cast<double>(updates)) : 1.0;

        auto sorted_lat = cres.update_latencies_ms;
        std::sort(sorted_lat.begin(), sorted_lat.end());
        cres.update_p50_ms = compute_percentile_ms(sorted_lat, 50.0);
        cres.update_p99_ms = compute_percentile_ms(sorted_lat, 99.0);
        cres.achieved_gbps = compute_gbps_gpu(static_cast<uint64_t>(updates) * report.active_weight_bytes, cres.decode_ms);
        cres.roofline_pct =
            (report.peak_gddr_gbps > 0.0) ? (cres.achieved_gbps / report.peak_gddr_gbps) * 100.0 : 0.0;

        report.categories.push_back(std::move(cres));
    }

    report.summary = compute_weighted_bench_summary(
        report.categories, report.active_weight_bytes, report.peak_gddr_gbps);

    // Harvest genuine in-engine decode H2D DMA telemetry before cold prefill sweep!
    runner.flush_dma_timing(true);
    {
        const auto tel = runner.telemetry();
        if (tel.in_engine_h2d_timed_transfers > 0u) {
            InEngineH2dSummary h2d{};
            h2d.transfers                   = tel.in_engine_h2d_timed_transfers;
            h2d.total_bytes                 = tel.in_engine_h2d_timed_bytes;
            h2d.total_ms                    = tel.in_engine_h2d_timed_ms;
            h2d.in_engine_h2d_transfer_gbps = tel.in_engine_h2d_transfer_gbps;
            h2d.ffn_transfers               = tel.in_engine_h2d_ffn_transfers;
            h2d.ffn_bytes                   = tel.in_engine_h2d_ffn_bytes;
            h2d.ffn_total_ms                = tel.in_engine_h2d_ffn_ms;
            h2d.ffn_gbps                    = tel.in_engine_h2d_ffn_gbps;
            h2d.fc_transfers                = tel.in_engine_h2d_fc_transfers;
            h2d.fc_bytes                    = tel.in_engine_h2d_fc_bytes;
            h2d.fc_total_ms                 = tel.in_engine_h2d_fc_ms;
            h2d.fc_gbps                     = tel.in_engine_h2d_fc_gbps;
            report.in_engine_h2d            = h2d;
        }
    }
    runner.set_dma_timing_enabled(false);

    // 2. Cold Prefill Sweep (clears KV + prefix cache before EVERY point!)
    const auto prefill_lens = resolve_prefill_lengths(cfg, sp.max_ctx);
    for (size_t i = 0u; i < prefill_lens.size(); ++i) {
        const uint32_t plen = prefill_lens[i];
        runner.clear_kv();
        runner.clear_prefix_cache();

        auto ptoks = build_cold_prefill_tokens(plen, sp.vocab_size, 0xA5A50000u + static_cast<uint32_t>(i));
        ForwardRequest pre_req{};
        pre_req.seq_id           = static_cast<uint32_t>(200u + i);
        pre_req.tokens           = ptoks;
        pre_req.sampling         = greedy;
        pre_req.capture_taps     = false; // Pure cold prefill sweep (no decode step)
        pre_req.use_prefix_cache = false;

        const auto t0 = std::chrono::steady_clock::now();
        auto pr = runner.prefill(pre_req);
        const auto t1 = std::chrono::steady_clock::now();
        if (!pr.ok()) {
            return pr.status();
        }
        runner.free_seq(pre_req.seq_id);

        const double ms = std::max(1e-6, std::chrono::duration<double, std::milli>(t1 - t0).count());
        PrefillBenchResult pbr{};
        pbr.prompt_tokens = plen;
        pbr.elapsed_ms    = ms;
        pbr.prefill_tok_s = (static_cast<double>(plen) * 1000.0) / ms;
        report.prefill.push_back(pbr);
    }

    if (cfg.profile_roofline) {
        report.roofline = runner.roofline_profiler().snapshot();
    }

    runner.clear_kv();
    runner.clear_prefix_cache();
    return report;
}

} // namespace valinor::engine::bench
