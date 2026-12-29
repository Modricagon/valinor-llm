#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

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

struct CalibratedCeilings {
    double read_gbps     = 0.0;
    double pcie_h2d_gbps = 0.0;
};

CalibratedCeilings resolve_calibrated_ceilings(
    IModelRunner& runner,
    const BenchConfig& cfg) {
    CalibratedCeilings out{};
    if (cfg.calibrated_read_gbps > 0.0) {
        out.read_gbps     = cfg.calibrated_read_gbps;
        out.pcie_h2d_gbps = cfg.calibrated_pcie_h2d_gbps;
        return out;
    }
    if (!cfg.auto_hw_cal || cfg.scale == BenchScale::Toy) {
        return out;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    // Only allocate the 2x512 MiB calibration buffers in-process if >= 1280 MiB free VRAM remains
    // on each active physical rank (CLI main.cpp runs calibration BEFORE model load so even tight
    // 16 GiB GPUs get calibrated ceilings with 0 MiB WDDM spill!).
    constexpr uint64_t kMinFreeForCalBytes = 1280ull * 1024ull * 1024ull;
    const uint32_t world = std::max<uint32_t>(1u, runner.world_size());
    std::vector<int> seen_devs;
    seen_devs.reserve(world);
    for (uint32_t r = 0u; r < world; ++r) {
        const int dev_id = runner.rank_device_id(r);
        if (std::find(seen_devs.begin(), seen_devs.end(), dev_id) != seen_devs.end()) {
            continue;
        }
        seen_devs.push_back(dev_id);
        auto guard = runtime::HipDeviceGuard::make(dev_id);
        if (!guard.ok()) {
            continue;
        }
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || free_b < kMinFreeForCalBytes) {
            continue;
        }
        auto cal = runtime::measure_gpu_bandwidth_512_mib(dev_id, 2u, 5u);
        if (cal.ok()) {
            out.read_gbps += cal.value().read_only_512_mib_gbps;
            if (out.pcie_h2d_gbps <= 0.0) {
                out.pcie_h2d_gbps = cal.value().pcie_h2d_224_mib_gbps;
            }
        }
    }
#else
    (void)runner;
#endif
    return out;
}

} // namespace

core::Result<BenchReport> run_benchmark(
    IModelRunner& runner,
    const vocab::Tokenizer* tokenizer,
    const BenchConfig& cfg) {
    const auto t_bench_start = std::chrono::steady_clock::now();

    const auto& sp = runner.spec();
    if (sp.n_layers == 0u || sp.vocab_size == 0u || sp.max_ctx < 8u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "run_benchmark: runner not loaded");
    }

    const bool   prev_prof = runner.profile_roofline_enabled();
    const bool   prev_dma  = runner.dma_timing_enabled();
    const double prev_peak = runner.peak_gddr_bandwidth_gbps();
    struct ProfRestore {
        IModelRunner* r;
        bool          prev_prof;
        bool          prev_dma;
        double        prev_peak;
        ~ProfRestore() {
            r->set_profile_roofline(prev_prof);
            r->set_dma_timing_enabled(prev_dma);
            if (prev_peak > 0.0) {
                r->set_peak_gddr_bandwidth_gbps(prev_peak);
            }
        }
    } restore{&runner, prev_prof, prev_dma, prev_peak};

    // 0. Hardware bandwidth calibration ceiling (uses pre-load calibration when passed by CLI)
    const CalibratedCeilings cal = resolve_calibrated_ceilings(runner, cfg);
    const double effective_peak_gbps =
        (cal.read_gbps > 0.0) ? cal.read_gbps : runner.peak_gddr_bandwidth_gbps();
    if (cal.read_gbps > 0.0) {
        runner.set_peak_gddr_bandwidth_gbps(cal.read_gbps);
    }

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
            if (auto st = runner.drafter()->commit_accepted(
                    std::span<const int32_t>(&tok, 1u), std::span<const int32_t>(&s0, 1u)); !st.ok()) {
                return st;
            }
            if (auto st = runner.flush_deferred_drafter_work(900u); !st.ok()) {
                return st;
            }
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
    report.model_name               = sp.model_name;
    report.architecture             = sp.architecture;
    report.hardware_label           = cfg.hardware_label;
    report.quant_label              = cfg.quant_label;
    report.drafter_label            = cfg.drafter_label;
    report.date_label               = cfg.date_label;
    report.scale                    = cfg.scale;
    report.world_size               = runner.world_size();
    report.max_ctx                  = sp.max_ctx;
    report.speculative_active       = (runner.drafter() != nullptr);
    report.pure_prefill             = cfg.pure_prefill;
    report.temperature              = std::max(0.0f, cfg.temperature);
    report.seed                     = cfg.seed;
    report.active_weight_bytes      = runner.total_active_weight_bytes();
    report.peak_gddr_gbps           = effective_peak_gbps;
    report.calibrated_read_gbps     = cal.read_gbps;
    report.calibrated_pcie_h2d_gbps = cal.pcie_h2d_gbps;

    const uint32_t target_gen = resolve_decode_tokens(cfg, sp.max_ctx);
    const uint32_t max_prompt = (sp.max_ctx > target_gen + 24u) ? (sp.max_ctx - target_gen - 20u) : 8u;
    const auto prompts        = builtin_bench_prompts();

    // 1. 6-Category BetterBench-Weighted Decode Sweep
    for (size_t idx = 0u; idx < prompts.size(); ++idx) {
        const auto& spec = prompts[idx];
        runner.clear_kv();
        runner.clear_prefix_cache();

        std::string formatted_prompt;
        std::string_view prompt_sv = spec.prompt_text;
        bool parse_special = false;
        if (!cfg.raw_prompts && cfg.prompt_formatter) {
            formatted_prompt = cfg.prompt_formatter(spec.category, spec.prompt_text);
            if (!formatted_prompt.empty()) {
                prompt_sv                  = formatted_prompt;
                parse_special              = true;
                report.chat_template_applied = true;
            }
        }

        const uint32_t seq_id = static_cast<uint32_t>(100u + idx);
        auto prompt_ids = encode_bench_prompt(
            tokenizer, prompt_sv, sp.vocab_size, 16u, max_prompt, static_cast<uint32_t>(idx + 1u), parse_special);

        SamplingConfig base_samp{};
        base_samp.temperature = report.temperature;
        base_samp.rng_seed    = cfg.seed + static_cast<uint64_t>(idx);
        base_samp.rng_counter = 0u;

        ForwardRequest pre_req{};
        pre_req.seq_id           = seq_id;
        pre_req.tokens           = prompt_ids;
        pre_req.sampling         = base_samp;
        pre_req.capture_taps     = (runner.drafter() != nullptr);
        pre_req.use_prefix_cache = false;

        // True TTFT includes prefill() + commit_accepted() + deferred drafter tap/restore setup.
        const auto t_pre0 = std::chrono::steady_clock::now();
        auto pre_res = runner.prefill(pre_req);
        if (!pre_res.ok()) {
            return pre_res.status();
        }
        int32_t cur_tok = pre_res.value().next_token;
        if (runner.drafter() != nullptr) {
            const int32_t s0 = 0;
            if (auto st = runner.drafter()->commit_accepted(
                    std::span<const int32_t>(&cur_tok, 1u), std::span<const int32_t>(&s0, 1u)); !st.ok()) {
                return st;
            }
            if (auto st = runner.flush_deferred_drafter_work(seq_id); !st.ok()) {
                return st;
            }
        }
        const auto t_pre1 = std::chrono::steady_clock::now();
        const double ttft_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

        CategoryBenchResult cres{};
        cres.category      = std::string(spec.category);
        cres.weight        = spec.weight;
        cres.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        cres.ttft_ms       = ttft_ms;
        cres.update_latencies_ms.reserve(target_gen);

        uint32_t generated      = 0u;
        uint32_t updates        = 0u;
        uint32_t cur_len        = pre_res.value().seq_len_after;
        const uint32_t tree_pad = runner.tree_config().pad_to;

        const auto t_dec0 = std::chrono::steady_clock::now();
        while (generated < target_gen) {
            SamplingConfig step_samp = base_samp;
            step_samp.rng_counter    = static_cast<uint64_t>(updates) + 1u;
            const auto t_u0          = std::chrono::steady_clock::now();
            if (runner.drafter() != nullptr && (cur_len + tree_pad <= sp.max_ctx)) {
                auto sr = runner.speculative_step(seq_id, cur_tok, step_samp);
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
                dec.sampling         = step_samp;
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
    //    Default capture_taps = (runner.drafter() != nullptr) && !cfg.pure_prefill,
    //    timed through commit_accepted() + deferred drafter restore/tap ingest.
    SamplingConfig pre_greedy{};
    pre_greedy.temperature = 0.0f;
    const auto prefill_lens = resolve_prefill_lengths(cfg, sp.max_ctx);
    for (size_t i = 0u; i < prefill_lens.size(); ++i) {
        const uint32_t plen = prefill_lens[i];
        runner.clear_kv();
        runner.clear_prefix_cache();

        const bool capture_taps = (runner.drafter() != nullptr) && !cfg.pure_prefill;
        auto ptoks = build_cold_prefill_tokens(plen, sp.vocab_size, 0xA5A50000u + static_cast<uint32_t>(i));
        ForwardRequest pre_req{};
        pre_req.seq_id           = static_cast<uint32_t>(200u + i);
        pre_req.tokens           = ptoks;
        pre_req.sampling         = pre_greedy;
        pre_req.capture_taps     = capture_taps;
        pre_req.use_prefix_cache = false;

        const auto t0 = std::chrono::steady_clock::now();
        auto pr = runner.prefill(pre_req);
        if (!pr.ok()) {
            return pr.status();
        }
        if (capture_taps) {
            const int32_t tok0 = pr.value().next_token;
            const int32_t s0   = 0;
            if (auto st = runner.drafter()->commit_accepted(
                    std::span<const int32_t>(&tok0, 1u), std::span<const int32_t>(&s0, 1u)); !st.ok()) {
                return st;
            }
            if (auto st = runner.flush_deferred_drafter_work(pre_req.seq_id); !st.ok()) {
                return st;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (!capture_taps && runner.drafter() != nullptr && runner.drafter()->is_evicted()) {
            // Pure-prefill isolation: restore any evicted drafter outside timing.
            if (auto st = runner.flush_deferred_drafter_work(pre_req.seq_id); !st.ok()) {
                return st;
            }
        }
        runner.free_seq(pre_req.seq_id);

        const double ms = std::max(1e-6, std::chrono::duration<double, std::milli>(t1 - t0).count());
        PrefillBenchResult pbr{};
        pbr.prompt_tokens = plen;
        pbr.elapsed_ms    = ms;
        pbr.prefill_tok_s = (static_cast<double>(plen) * 1000.0) / ms;
        report.prefill.push_back(pbr);
    }

    // 3. Optional Batched Concurrency Decode Bench (--bench-concurrency [N]: N slots x 32 decode_batch steps)
    if (cfg.concurrency > 0u) {
        runner.clear_kv();
        runner.clear_prefix_cache();

        const uint32_t n_slots = std::min<uint32_t>(cfg.concurrency, std::max<uint32_t>(1u, runner.max_parallel_slots()));
        const uint32_t prompt_len = std::clamp<uint32_t>(32u, 8u, std::max<uint32_t>(8u, sp.max_ctx / 8u));
        const uint32_t steps      = resolve_concurrency_steps(cfg, sp.max_ctx, prompt_len);

        std::vector<int32_t> cur_tokens(n_slots, 0);
        for (uint32_t s = 0u; s < n_slots; ++s) {
            auto ptoks = build_cold_prefill_tokens(prompt_len, sp.vocab_size, 0xC00C0000u + s);
            SamplingConfig slot_samp{};
            slot_samp.temperature = report.temperature;
            slot_samp.rng_seed    = cfg.seed + 1000u + s;
            ForwardRequest pre_req{};
            pre_req.seq_id           = 300u + s;
            pre_req.tokens           = ptoks;
            pre_req.sampling         = slot_samp;
            pre_req.capture_taps     = false;
            pre_req.use_prefix_cache = false;
            auto pr = runner.prefill(pre_req);
            if (!pr.ok()) {
                return pr.status();
            }
            cur_tokens[s] = pr.value().next_token;
        }

        std::vector<BatchDecodeItem> items(n_slots);
        // Untimed 1-step warmup so batched HIP graph capture does not pollute p99
        if (prompt_len + steps + 2u <= sp.max_ctx) {
            for (uint32_t s = 0u; s < n_slots; ++s) {
                items[s].seq_id               = 300u + s;
                items[s].token_id             = cur_tokens[s];
                items[s].sampling.temperature = report.temperature;
                items[s].sampling.rng_seed    = cfg.seed + 1000u + s;
                items[s].sampling.rng_counter = 1u;
                items[s].use_prefix_cache     = false;
            }
            auto wr = runner.decode_batch(BatchDecodeRequest{items});
            if (!wr.ok()) {
                return wr.status();
            }
            for (uint32_t s = 0u; s < n_slots; ++s) {
                cur_tokens[s] = wr.value().next_tokens[s];
            }
        }

        std::vector<double> step_latencies;
        step_latencies.reserve(steps);
        const auto t_c0 = std::chrono::steady_clock::now();
        for (uint32_t st_idx = 0u; st_idx < steps; ++st_idx) {
            for (uint32_t s = 0u; s < n_slots; ++s) {
                items[s].seq_id               = 300u + s;
                items[s].token_id             = cur_tokens[s];
                items[s].sampling.temperature = report.temperature;
                items[s].sampling.rng_seed    = cfg.seed + 1000u + s;
                items[s].sampling.rng_counter = static_cast<uint64_t>(st_idx) + 2u;
                items[s].use_prefix_cache     = false;
            }
            const auto ts0 = std::chrono::steady_clock::now();
            auto br = runner.decode_batch(BatchDecodeRequest{items});
            const auto ts1 = std::chrono::steady_clock::now();
            if (!br.ok()) {
                return br.status();
            }
            step_latencies.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
            for (uint32_t s = 0u; s < n_slots; ++s) {
                cur_tokens[s] = br.value().next_tokens[s];
            }
        }
        const auto t_c1 = std::chrono::steady_clock::now();

        for (uint32_t s = 0u; s < n_slots; ++s) {
            runner.free_seq(300u + s);
        }

        ConcurrencyBenchResult ccr{};
        ccr.n_slots          = n_slots;
        ccr.steps            = steps;
        ccr.generated_tokens = n_slots * steps;
        ccr.elapsed_ms       = std::max(1e-6, std::chrono::duration<double, std::milli>(t_c1 - t_c0).count());
        ccr.aggregate_tok_s  = (static_cast<double>(ccr.generated_tokens) * 1000.0) / ccr.elapsed_ms;
        std::sort(step_latencies.begin(), step_latencies.end());
        ccr.step_p50_ms      = compute_percentile_ms(step_latencies, 50.0);
        ccr.step_p99_ms      = compute_percentile_ms(step_latencies, 99.0);
        report.concurrency   = ccr;
    }

    if (cfg.profile_roofline) {
        report.roofline = runner.roofline_snapshot();
    }

    runner.clear_kv();
    runner.clear_prefix_cache();

    const auto t_bench_end = std::chrono::steady_clock::now();
    report.bench_wall_ms   = std::chrono::duration<double, std::milli>(t_bench_end - t_bench_start).count();
    return report;
}

} // namespace valinor::engine::bench
