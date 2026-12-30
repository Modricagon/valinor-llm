#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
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

bool is_bench_eog_token(
    int32_t token_id,
    const vocab::Tokenizer* tokenizer,
    int32_t spec_eos_id) noexcept {
    if (tokenizer != nullptr && tokenizer->valid() && tokenizer->is_eog(token_id)) {
        return true;
    }
    return (spec_eos_id >= 0 && token_id == spec_eos_id);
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
            if (auto st = runner.flush_deferred_drafter_work(900u, /*force_sync=*/true); !st.ok()) {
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
    report.weight_profile           = std::string(bench_weight_profile_name(cfg.legacy_weights));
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
    const bool     stop_on_eos = !cfg.legacy_weights;
    report.max_tokens          = target_gen;
    const auto prompts        = builtin_bench_prompts(cfg.legacy_weights);
    for (const auto& spec : prompts) {
        report.weights[std::string(spec.category)] = spec.weight;
    }

    // 1. Weighted Decode Sweep (ADR-0012 Rev 2: 8-category agentic_v1 default with 4-turn chat
    //    and max_tokens=2048 EOS-stopped, or exact 6-category legacy_bb6 with --legacy)
    for (size_t idx = 0u; idx < prompts.size(); ++idx) {
        const auto& spec = prompts[idx];
        // Clear KV & prefix cache ONLY before Turn 1 so Turn 1 starts strictly cold while
        // multi-turn conversations (e.g., 4-turn `chat`) reuse the warm KV prefix across Turns 2..N.
        runner.clear_kv();
        runner.clear_prefix_cache();

        const bool is_multi_turn = (spec.turns.size() > 1u);
        const size_t n_turns     = is_multi_turn ? spec.turns.size() : 1u;

        CategoryBenchResult cres{};
        cres.category = std::string(spec.category);
        cres.weight   = spec.weight;
        cres.turns    = static_cast<uint32_t>(n_turns);
        cres.update_latencies_ms.reserve(target_gen);

        std::vector<BenchChatMessage> messages;
        if (is_multi_turn) {
            messages.reserve(n_turns * 2u);
        }

        uint32_t total_generated = 0u;
        uint32_t total_updates   = 0u;
        double   total_decode_ms = 0.0;
        std::vector<double> warm_ttfts_ms;
        if (is_multi_turn) {
            warm_ttfts_ms.reserve(n_turns - 1u);
        }

        const uint32_t tree_pad = runner.tree_config().pad_to;
        const uint32_t seq_id   = static_cast<uint32_t>(100u + idx);

        for (size_t turn_idx = 0u; turn_idx < n_turns; ++turn_idx) {
            const std::string_view user_turn_sv =
                is_multi_turn ? std::string_view(spec.turns[turn_idx]) : spec.prompt_text;
            if (is_multi_turn) {
                messages.push_back(BenchChatMessage{"user", std::string(user_turn_sv)});
            }

            std::string formatted_prompt;
            std::string_view prompt_sv = user_turn_sv;
            bool parse_special = false;
            if (!cfg.raw_prompts) {
                if (cfg.conversation_formatter) {
                    if (is_multi_turn) {
                        formatted_prompt = cfg.conversation_formatter(spec.category, messages);
                    } else {
                        std::vector<BenchChatMessage> single_msg{
                            BenchChatMessage{"user", std::string(user_turn_sv)}};
                        formatted_prompt = cfg.conversation_formatter(spec.category, single_msg);
                    }
                } else if (cfg.prompt_formatter) {
                    if (is_multi_turn && messages.size() > 1u) {
                        formatted_prompt = cfg.prompt_formatter(spec.category, format_bench_raw_dialogue(messages));
                    } else {
                        formatted_prompt = cfg.prompt_formatter(spec.category, user_turn_sv);
                    }
                }
                if (!formatted_prompt.empty()) {
                    prompt_sv                    = formatted_prompt;
                    parse_special                = true;
                    report.chat_template_applied = true;
                }
            }
            if (formatted_prompt.empty() && is_multi_turn && messages.size() > 1u) {
                formatted_prompt = format_bench_raw_dialogue(messages);
                prompt_sv        = formatted_prompt;
            }

            const uint32_t min_decode_headroom = std::min<uint32_t>(target_gen, 16u);
            const uint32_t max_prompt =
                (sp.max_ctx > min_decode_headroom + 8u)
                    ? (sp.max_ctx - min_decode_headroom - 4u)
                    : 8u;
            const uint32_t seed_off = static_cast<uint32_t>(idx * 16u + turn_idx + 1u);
            auto prompt_ids = encode_bench_prompt(
                tokenizer, prompt_sv, sp.vocab_size, 16u, max_prompt, seed_off, parse_special);

            if (turn_idx == 0u) {
                cres.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
            }

            const uint32_t avail_ctx =
                (sp.max_ctx > static_cast<uint32_t>(prompt_ids.size()) + 1u)
                    ? (sp.max_ctx - static_cast<uint32_t>(prompt_ids.size()) - 1u)
                    : 1u;
            const uint32_t turn_target_gen = std::max<uint32_t>(1u, std::min<uint32_t>(target_gen, avail_ctx));

            SamplingConfig base_samp{};
            base_samp.temperature = report.temperature;
            base_samp.rng_seed    = cfg.seed + static_cast<uint64_t>(idx * 16u + turn_idx);
            base_samp.rng_counter = 0u;

            ForwardRequest pre_req{};
            pre_req.seq_id           = seq_id;
            pre_req.tokens           = prompt_ids;
            pre_req.sampling         = base_samp;
            pre_req.capture_taps     = (runner.drafter() != nullptr);
            pre_req.use_prefix_cache = is_multi_turn;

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
                if (auto st = runner.flush_deferred_drafter_work(seq_id, /*force_sync=*/true); !st.ok()) {
                    return st;
                }
            }
            const auto t_pre1 = std::chrono::steady_clock::now();
            const double turn_ttft_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
            if (turn_idx == 0u) {
                cres.ttft_ms = turn_ttft_ms;
            } else {
                warm_ttfts_ms.push_back(turn_ttft_ms);
            }

            std::vector<int32_t> turn_gen_tokens;
            if (is_multi_turn) {
                turn_gen_tokens.reserve(std::min<uint32_t>(turn_target_gen + 1u, 2049u));
                if (!is_bench_eog_token(cur_tok, tokenizer, sp.eos_token_id)) {
                    turn_gen_tokens.push_back(cur_tok);
                }
            }

            uint32_t turn_generated = 0u;
            uint32_t turn_updates   = 0u;
            uint32_t cur_len        = pre_res.value().seq_len_after;
            bool     hit_eos        = false;

            const auto t_dec0 = std::chrono::steady_clock::now();
            while (turn_generated < turn_target_gen && !hit_eos) {
                SamplingConfig step_samp = base_samp;
                step_samp.rng_counter    = static_cast<uint64_t>(turn_updates) + 1u;
                const auto t_u0          = std::chrono::steady_clock::now();
                if (runner.drafter() != nullptr && (cur_len + tree_pad <= sp.max_ctx)) {
                    auto sr = runner.speculative_step(seq_id, cur_tok, step_samp);
                    if (!sr.ok()) {
                        return sr.status();
                    }
                    const uint32_t raw_acc = std::max<uint32_t>(1u, sr.value().accepted_count);
                    const uint32_t limit   = std::min<uint32_t>(raw_acc, turn_target_gen - turn_generated);
                    uint32_t step_added    = 0u;
                    for (uint32_t ai = 0u; ai < limit; ++ai) {
                        const int32_t tok =
                            (ai < sr.value().accepted_count) ? sr.value().accepted_tokens[ai] : sr.value().next_token;
                        ++step_added;
                        if (stop_on_eos && is_bench_eog_token(tok, tokenizer, sp.eos_token_id)) {
                            hit_eos = true;
                            break;
                        }
                        if (is_multi_turn) {
                            turn_gen_tokens.push_back(tok);
                        }
                    }
                    turn_generated += step_added;
                    cur_tok         = sr.value().next_token;
                    cur_len         = sr.value().seq_len_after;
                } else {
                    if (cur_len + 1u > sp.max_ctx) {
                        break;
                    }
                    ForwardRequest dec{};
                    dec.seq_id           = seq_id;
                    dec.tokens           = std::span<const int32_t>(&cur_tok, 1u);
                    dec.sampling         = step_samp;
                    dec.use_prefix_cache = is_multi_turn;
                    auto dr = runner.decode_step(dec);
                    if (!dr.ok()) {
                        return dr.status();
                    }
                    turn_generated += 1u;
                    cur_tok         = dr.value().next_token;
                    cur_len         = dr.value().seq_len_after;
                    if (stop_on_eos && is_bench_eog_token(cur_tok, tokenizer, sp.eos_token_id)) {
                        hit_eos = true;
                    } else if (is_multi_turn) {
                        turn_gen_tokens.push_back(cur_tok);
                    }
                }
                const auto t_u1 = std::chrono::steady_clock::now();
                cres.update_latencies_ms.push_back(std::chrono::duration<double, std::milli>(t_u1 - t_u0).count());
                ++turn_updates;
            }
            const auto t_dec1 = std::chrono::steady_clock::now();
            runner.free_seq(seq_id);

            total_generated += turn_generated;
            total_updates   += turn_updates;
            total_decode_ms += std::max(1e-6, std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count());

            if (is_multi_turn && (turn_idx + 1u) < n_turns) {
                std::string raw_reply;
                if (tokenizer != nullptr && tokenizer->valid() && !turn_gen_tokens.empty()) {
                    raw_reply = tokenizer->decode(turn_gen_tokens, /*skip_special=*/false);
                }
                messages.push_back(BenchChatMessage{"assistant", extract_bench_assistant_reply(raw_reply)});
            }
        }

        if (!warm_ttfts_ms.empty()) {
            std::sort(warm_ttfts_ms.begin(), warm_ttfts_ms.end());
            cres.warm_ttft_ms = compute_percentile_ms(warm_ttfts_ms, 50.0);
        }

        cres.generated_tokens = total_generated;
        cres.updates          = total_updates;
        cres.decode_ms        = std::max(1e-6, total_decode_ms);
        cres.decode_tok_s     = (static_cast<double>(total_generated) * 1000.0) / cres.decode_ms;
        cres.tok_per_update   = (total_updates > 0u)
                                    ? (static_cast<double>(total_generated) / static_cast<double>(total_updates))
                                    : 1.0;

        auto sorted_lat = cres.update_latencies_ms;
        std::sort(sorted_lat.begin(), sorted_lat.end());
        cres.update_p50_ms = compute_percentile_ms(sorted_lat, 50.0);
        cres.update_p99_ms = compute_percentile_ms(sorted_lat, 99.0);
        cres.achieved_gbps = compute_gbps_gpu(
            static_cast<uint64_t>(total_updates) * report.active_weight_bytes, cres.decode_ms);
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
            if (auto st = runner.flush_deferred_drafter_work(pre_req.seq_id, /*force_sync=*/true); !st.ok()) {
                return st;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (!capture_taps && runner.drafter() != nullptr && runner.drafter()->is_evicted()) {
            // Pure-prefill isolation: restore any evicted drafter outside timing.
            if (auto st = runner.flush_deferred_drafter_work(pre_req.seq_id, /*force_sync=*/true); !st.ok()) {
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

// ---------------------------------------------------------------------------
// WP-H3 All-33-Quant + Mixed-Quant GPU Micro-Roofline Sweep (--bench-quants)
// ---------------------------------------------------------------------------
namespace {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
uint32_t bench_xorshift32(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

void put_le16_b(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void put_le32_b(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

double quant_nominal_bpw(kernels::QuantId q) noexcept {
    const uint32_t bs = kernels::gguf_quant_block_size(q);
    const uint32_t bb = kernels::gguf_quant_block_bytes(q);
    return (bs > 0u) ? (static_cast<double>(bb) * 8.0 / static_cast<double>(bs)) : 0.0;
}

bool is_native_float_quant(kernels::QuantId q) noexcept {
    return q == kernels::QuantId::BF16 || q == kernels::QuantId::F16 || q == kernels::QuantId::FP8;
}

// Synthesize a compact 128-row strip of realistic finite GGUF blocks for any active Tier-A quant,
// repack into canonical RdnaTile32x256 tiles, compute exact fp8_w_scale, and replicate across rows.
core::Result<kernels::WeightTensor> upload_synthetic_repacked_matrix(
    kernels::QuantId quant,
    uint32_t rows,
    uint32_t cols,
    uint32_t seed,
    runtime::HipDeviceBuffer& dst_buf,
    size_t dst_offset_bytes,
    const runtime::HipStream& stream) {
    using namespace kernels;
    const uint64_t total_b = repacked_matrix_bytes(quant, rows, cols);
    if (total_b == 0u || dst_offset_bytes + total_b > dst_buf.size_bytes()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "bench-quants: destination buffer too small");
    }

    const uint32_t strip_rows = std::min<uint32_t>(rows, 128u);
    const uint64_t raw_row_b  = raw_gguf_row_bytes(quant, cols);
    if (raw_row_b == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "bench-quants: invalid raw_gguf_row_bytes");
    }

    std::vector<uint8_t> raw_strip(static_cast<size_t>(raw_row_b * strip_rows), 0u);
    uint32_t rng = seed ? seed : 0x56414C33u;
    const uint32_t bs = gguf_quant_block_size(quant);
    const uint32_t bb = gguf_quant_block_bytes(quant);

    for (uint32_t r = 0u; r < strip_rows; ++r) {
        uint8_t* row = raw_strip.data() + static_cast<size_t>(r) * raw_row_b;
        switch (quant) {
            case QuantId::BF16:
            case QuantId::F16:
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float v = (static_cast<int>(bench_xorshift32(rng) % 201u) - 100) * 0.005f;
                    put_le16_b(row + static_cast<size_t>(c) * 2u, (quant == QuantId::BF16) ? f32_to_bf16(v) : f32_to_f16(v));
                }
                break;
            case QuantId::FP8:
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float v = (static_cast<int>(bench_xorshift32(rng) % 201u) - 100) * 0.005f;
                    row[c] = f32_to_fp8_e4m3(v);
                }
                break;
            case QuantId::Q4_K:
            case QuantId::Q5_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * bb;
                    put_le16_b(blk + 0u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 9u) + 1) * 0.002f));
                    put_le16_b(blk + 2u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 7u) + 1) * 0.006f));
                    for (uint32_t i = 4u; i < bb; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                }
                break;
            case QuantId::Q6_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 210u;
                    for (uint32_t i = 0u; i < 192u; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                    for (uint32_t i = 0u; i < 16u; ++i) blk[192u + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(bench_xorshift32(rng) % 31u) - 15));
                    put_le16_b(blk + 208u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 9u) + 1) * 0.001f));
                }
                break;
            case QuantId::Q2_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 84u;
                    for (uint32_t i = 0u; i < 80u; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                    put_le16_b(blk + 80u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 9u) + 1) * 0.004f));
                    put_le16_b(blk + 82u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 7u) + 1) * 0.005f));
                }
                break;
            case QuantId::Q3_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 110u;
                    for (uint32_t i = 0u; i < 108u; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                    put_le16_b(blk + 108u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 9u) + 1) * 0.0015f));
                }
                break;
            case QuantId::MXFP4:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 17u;
                    blk[0] = static_cast<uint8_t>(120u + (bench_xorshift32(rng) % 5u));
                    for (uint32_t i = 1u; i < 17u; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                }
                break;
            case QuantId::NVFP4:
                for (uint32_t b = 0u; b < cols / 64u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 36u;
                    for (uint32_t s = 0u; s < 4u; ++s) blk[s] = static_cast<uint8_t>(0x18u + (bench_xorshift32(rng) % 0x18u));
                    for (uint32_t i = 4u; i < 36u; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                }
                break;
            case QuantId::IQ4_KS:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 140u;
                    const float d = (static_cast<int>(bench_xorshift32(rng) % 5u) + 1) * 0.00002f;
                    uint32_t dbits = 0u;
                    std::memcpy(&dbits, &d, sizeof(float));
                    put_le32_b(blk + 0u, dbits);
                    for (uint32_t i = 4u; i < 140u; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                }
                break;
            case QuantId::Q4_1:
            case QuantId::Q5_1:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * bb;
                    put_le16_b(blk + 0u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 9u) + 1) * 0.004f));
                    put_le16_b(blk + 2u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 11u) - 5) * 0.01f));
                    for (uint32_t i = 4u; i < bb; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                }
                break;
            case QuantId::IQ1_M:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 56u;
                    for (uint32_t i = 0u; i < 48u; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                    const uint16_t db = f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 7u) + 1) * 0.004f);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint16_t lo12 = static_cast<uint16_t>(bench_xorshift32(rng) & 0x0FFFu);
                        const uint16_t hi4  = static_cast<uint16_t>(((db >> (4u * k)) & 0x0Fu) << 12u);
                        put_le16_b(blk + 48u + k * 2u, static_cast<uint16_t>(lo12 | hi4));
                    }
                }
                break;
            default:
                // Q8_0, Q2_0, Q4_0, Q5_0, IQ2_*, IQ3_*, IQ4_NL, IQ4_XS, IQ4_K, IQ5_K, IQ6_K, IQ1_S:
                // all store their primary FP16 scale `d` at byte offset 0.
                for (uint32_t b = 0u; b < cols / bs; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * bb;
                    put_le16_b(blk + 0u, f32_to_f16((static_cast<int>(bench_xorshift32(rng) % 7u) + 1) * 0.0005f));
                    for (uint32_t i = 2u; i < bb; ++i) blk[i] = static_cast<uint8_t>(bench_xorshift32(rng) & 0xFFu);
                }
                break;
        }
    }

    const uint64_t strip_repack_b = repacked_matrix_bytes(quant, strip_rows, cols);
    std::vector<uint8_t> strip_repacked(static_cast<size_t>(strip_repack_b), 0u);
    if (auto st = repack_gguf_rows_to_tile32x256(quant, raw_strip, 0u, strip_rows, cols, strip_repacked); !st.ok()) {
        return st;
    }
    const float fp8_scale = compute_tile32x256_fp8_w_scale(quant, strip_repacked, strip_rows, cols);

    // Upload first strip, then replicate across all remaining row tiles via fast D2D copies.
    if (auto st = dst_buf.copy_from_host_async(
            strip_repacked.data(), static_cast<size_t>(strip_repack_b), stream, dst_offset_bytes); !st.ok()) {
        return st;
    }
    const uint8_t* src_dev = static_cast<const uint8_t*>(dst_buf.data()) + dst_offset_bytes;
    uint64_t filled = strip_repack_b;
    while (filled < total_b) {
        const uint64_t chunk = std::min(filled, total_b - filled);
        if (auto st = dst_buf.copy_from_device_async(
                src_dev, static_cast<size_t>(chunk), stream, dst_offset_bytes + static_cast<size_t>(filled)); !st.ok()) {
            return st;
        }
        filled += chunk;
    }
    if (auto st = stream.synchronize(); !st.ok()) {
        return st;
    }

    WeightTensor wt = WeightTensor::make_repacked(
        static_cast<const uint8_t*>(dst_buf.data()) + dst_offset_bytes, rows, cols, quant);
    wt.fp8_w_scale = (std::isfinite(fp8_scale) && fp8_scale > 0.0f) ? fp8_scale : 1.0f;
    return wt;
}

constexpr uint32_t kFlushGridBlocks = 512u;
constexpr size_t   kFlushSinkBytes  = static_cast<size_t>(kFlushGridBlocks) * 8u * sizeof(uint32_t);
#endif

core::Status flush_gpu_l2_mall(
    const runtime::HipStream& stream,
    runtime::HipDeviceBuffer& l2_buf,
    runtime::HipDeviceBuffer& l2_sink) {
    if (!l2_buf.valid() || l2_buf.size_bytes() == 0u) {
        return core::Status::Ok();
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (l2_sink.valid() && l2_sink.size_bytes() >= kFlushSinkBytes) {
        return runtime::detail::launch_hw_cal_read_only_u4(
            l2_buf.data(), l2_buf.size_bytes(), l2_sink.as<uint32_t>(), kFlushGridBlocks, stream);
    }
    return l2_buf.memset_async(0, l2_buf.size_bytes(), stream);
#else
    (void)stream;
    (void)l2_sink;
    return core::Status::Ok();
#endif
}

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
// Per-iteration bracketed HIP event GPU kernel timer (CAT3-R2-BLOCKER-1):
//   - When do_l2_flush is true, brackets ONLY launch_fn() with dedicated fresh (ev_start, ev_stop)
//     HIP event pairs after each flush_gpu_l2_mall(), eliminating 100% of single-shot flush_batch_ms
//     subtraction drift (~3.1 us WDDM thermal/clock drift on 42 us Square T=16 kernels!).
//   - Uses distinct non-reused HipEvent pairs across every iteration (100% immune to Windows WDDM
//     hipEventElapsedTime reuse glitches!).
template <typename LaunchFn>
core::Result<double> time_gpu_kernel_median_ms(
    const runtime::HipStream& stream,
    runtime::HipDeviceBuffer& l2_buf,
    runtime::HipDeviceBuffer& l2_sink,
    bool do_l2_flush,
    uint32_t batch_size,
    double /*unused_flush_batch_ms*/,
    uint32_t warmup_iters,
    uint32_t measure_iters,
    LaunchFn&& launch_fn) {
    const uint32_t k_batch = std::max<uint32_t>(1u, batch_size);
    const uint32_t k_iters = std::max<uint32_t>(1u, measure_iters);
    for (uint32_t w = 0u; w < warmup_iters; ++w) {
        if (auto st = launch_fn(); !st.ok()) {
            return st;
        }
    }
    if (auto st = stream.synchronize(); !st.ok()) {
        return st;
    }

    const size_t total_pairs = do_l2_flush ? (static_cast<size_t>(k_iters) * 3u)
                                           : static_cast<size_t>(k_iters);
    std::vector<runtime::HipEvent> ev_starts;
    std::vector<runtime::HipEvent> ev_stops;
    ev_starts.reserve(total_pairs);
    ev_stops.reserve(total_pairs);
    for (size_t p = 0u; p < total_pairs; ++p) {
        auto s_ev = runtime::HipEvent::create(stream.device_id(), /*enable_timing=*/true);
        auto e_ev = runtime::HipEvent::create(stream.device_id(), /*enable_timing=*/true);
        if (!s_ev.ok()) return s_ev.status();
        if (!e_ev.ok()) return e_ev.status();
        ev_starts.push_back(std::move(s_ev.value()));
        ev_stops.push_back(std::move(e_ev.value()));
    }

    std::vector<double> samples;
    samples.reserve(k_iters);
    if (do_l2_flush) {
        // CAT3-R2-BLOCKER-1: Symmetric A-B-A inline calibration after an untimed 2-flush
        // queue-wakeup preamble inside the same submission:
        //   [2x flush wakeup] -> [A: k_batch x flush] -> [B: k_batch x (flush+kernel)] -> [A2: k_batch x flush]
        // Cancels WDDM queue-wakeup bias, thermal/clock ramp, and single-shot flush_batch_ms drift
        // without injecting per-launch sync latency or flush-tail event overlap!
        for (uint32_t it = 0u; it < k_iters; ++it) {
            const size_t idx_f1 = static_cast<size_t>(it) * 3u;
            const size_t idx_k  = idx_f1 + 1u;
            const size_t idx_f2 = idx_f1 + 2u;
            for (uint32_t w = 0u; w < 2u; ++w) {
                if (auto st = flush_gpu_l2_mall(stream, l2_buf, l2_sink); !st.ok()) {
                    return st;
                }
            }
            if (auto st = ev_starts[idx_f1].record(stream); !st.ok()) return st;
            for (uint32_t b = 0u; b < k_batch; ++b) {
                if (auto st = flush_gpu_l2_mall(stream, l2_buf, l2_sink); !st.ok()) return st;
            }
            if (auto st = ev_stops[idx_f1].record(stream); !st.ok()) return st;

            if (auto st = ev_starts[idx_k].record(stream); !st.ok()) return st;
            for (uint32_t b = 0u; b < k_batch; ++b) {
                if (auto st = flush_gpu_l2_mall(stream, l2_buf, l2_sink); !st.ok()) return st;
                if (auto st = launch_fn(); !st.ok()) return st;
            }
            if (auto st = ev_stops[idx_k].record(stream); !st.ok()) return st;

            if (auto st = ev_starts[idx_f2].record(stream); !st.ok()) return st;
            for (uint32_t b = 0u; b < k_batch; ++b) {
                if (auto st = flush_gpu_l2_mall(stream, l2_buf, l2_sink); !st.ok()) return st;
            }
            if (auto st = ev_stops[idx_f2].record(stream); !st.ok()) return st;

            if (auto st = stream.synchronize(); !st.ok()) return st;
            auto dt_f1 = runtime::HipEvent::elapsed_ms(ev_starts[idx_f1], ev_stops[idx_f1]);
            if (!dt_f1.ok()) return dt_f1.status();
            auto dt_k = runtime::HipEvent::elapsed_ms(ev_starts[idx_k], ev_stops[idx_k]);
            if (!dt_k.ok()) return dt_k.status();
            auto dt_f2 = runtime::HipEvent::elapsed_ms(ev_starts[idx_f2], ev_stops[idx_f2]);
            if (!dt_f2.ok()) return dt_f2.status();
            const double dt_f_avg = 0.5 * (static_cast<double>(dt_f1.value()) + static_cast<double>(dt_f2.value()));
            const double net_ms   = std::max(1e-4, static_cast<double>(dt_k.value()) - dt_f_avg);
            samples.push_back(net_ms / static_cast<double>(k_batch));
        }
    } else {
        for (uint32_t it = 0u; it < k_iters; ++it) {
            if (auto st = ev_starts[it].record(stream); !st.ok()) {
                return st;
            }
            for (uint32_t b = 0u; b < k_batch; ++b) {
                if (auto st = launch_fn(); !st.ok()) {
                    return st;
                }
            }
            if (auto st = ev_stops[it].record(stream); !st.ok()) {
                return st;
            }
            if (auto st = stream.synchronize(); !st.ok()) {
                return st;
            }
            auto dt = runtime::HipEvent::elapsed_ms(ev_starts[it], ev_stops[it]);
            if (!dt.ok()) {
                return dt.status();
            }
            samples.push_back(std::max(1e-4, static_cast<double>(dt.value()) / static_cast<double>(k_batch)));
        }
    }
    std::sort(samples.begin(), samples.end());
    return compute_percentile_ms(samples, 50.0);
}
#endif

} // namespace

core::Result<QuantBenchReport> run_quant_micro_roofline_bench(const QuantBenchConfig& cfg) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const auto t_all0 = std::chrono::steady_clock::now();

    auto devs_res = runtime::query_hip_device_info();
    if (!devs_res.ok()) {
        return devs_res.status();
    }
    int dev_id = cfg.device_id;
    if (dev_id < 0) {
        auto pref = runtime::select_preferred_hip_device(devs_res.value());
        if (!pref.ok()) {
            return pref.status();
        }
        dev_id = pref.value();
    }

    auto dev_guard = runtime::HipDeviceGuard::make(dev_id);
    if (!dev_guard.ok()) {
        return dev_guard.status();
    }

    QuantBenchReport report{};
    report.square_n    = cfg.square_n;
    report.square_k    = cfg.square_k;
    report.ffn_n       = cfg.ffn_n;
    report.ffn_k       = cfg.ffn_k;
    report.prefill_t   = cfg.prefill_t;
    report.l2_flush_mb = cfg.l2_flush_mb;
    for (const auto& d : devs_res.value()) {
        if (d.device_id == dev_id) {
            report.gpu_name      = d.name;
            report.gcn_arch_name = d.gcn_arch_name;
            break;
        }
    }

    // 1. Calibrate sustained 512 MiB read-only VRAM bandwidth before allocating test buffers
    //    (6 warmup batches so cold-idle discrete GPUs ramp MCLK/SCLK to boost before sampling).
    auto cal_res = runtime::measure_gpu_bandwidth_512_mib(dev_id, 6u, 7u);
    if (!cal_res.ok()) {
        return cal_res.status();
    }
    report.calibrated_read_gbps = cal_res.value().read_only_512_mib_gbps;

    const bool dev_is_gfx12   = kernels::is_gfx12_device(dev_id);
    const bool eff_gfx12_wmma = cfg.gfx12_wmma_on && dev_is_gfx12;
    const bool eff_tiled_act  = cfg.gfx12_tiled_act_on && eff_gfx12_wmma;
    report.gfx12_native_wmma  = eff_gfx12_wmma;
    kernels::ScopedGfx12NativeWmma wmma_guard(eff_gfx12_wmma);
    kernels::ScopedGfx12TiledAct   tiled_guard(eff_tiled_act);

    auto stream_res = runtime::HipStream::create(dev_id);
    if (!stream_res.ok()) return stream_res.status();
    auto stream = std::move(stream_res.value());

    // Pre-allocate reusable weight buffers (BF16 max size for ffn_n x ffn_k) + activations + scratch + L2 flush.
    const size_t max_mat_bytes = static_cast<size_t>(
        kernels::repacked_matrix_bytes(kernels::QuantId::BF16, cfg.ffn_n, cfg.ffn_k));
    const size_t max_k = std::max(cfg.square_k, cfg.ffn_k);
    const size_t max_n = std::max(cfg.square_n, cfg.ffn_n);
    const size_t max_t = std::max<size_t>(16u, cfg.prefill_t);

    auto wa_res = runtime::HipDeviceBuffer::allocate(max_mat_bytes, dev_id);
    auto wb_res = runtime::HipDeviceBuffer::allocate(max_mat_bytes, dev_id);
    auto x_res  = runtime::HipDeviceBuffer::allocate(max_t * max_k * sizeof(uint16_t), dev_id);
    auto y_res  = runtime::HipDeviceBuffer::allocate(max_t * max_n * sizeof(uint16_t), dev_id);
    if (!wa_res.ok()) return wa_res.status();
    if (!wb_res.ok()) return wb_res.status();
    if (!x_res.ok())  return x_res.status();
    if (!y_res.ok())  return y_res.status();
    auto w_a_buf = std::move(wa_res.value());
    auto w_b_buf = std::move(wb_res.value());
    auto x_buf   = std::move(x_res.value());
    auto y_buf   = std::move(y_res.value());

    // Extra QKVG output buffers: [4096, 512, 512, 4096]
    constexpr uint32_t kQkvgRows[4] = {4096u, 512u, 512u, 4096u};
    runtime::HipDeviceBuffer qkvg_out_bufs[4];
    for (int m = 0; m < 4; ++m) {
        auto ob = runtime::HipDeviceBuffer::allocate(max_t * kQkvgRows[m] * sizeof(uint16_t), dev_id);
        if (!ob.ok()) return ob.status();
        qkvg_out_bufs[m] = std::move(ob.value());
    }

    size_t scratch_b = std::max<size_t>(
        kernels::gfx12_act_fp8_required_bytes(cfg.prefill_t, static_cast<uint32_t>(max_k)),
        std::max<size_t>(
            kernels::gemm_swiglu_required_scratch_bytes(cfg.ffn_n, cfg.ffn_k, 16u),
            kernels::gemm_qkvg_required_scratch_bytes(4096u, 512u, 512u, 4096u, cfg.square_k, 16u)));
    scratch_b = std::max<size_t>(scratch_b, 4ull * 1024ull * 1024ull);
    auto scr_res = runtime::HipDeviceBuffer::allocate(scratch_b, dev_id);
    if (!scr_res.ok()) return scr_res.status();
    auto scratch_buf = std::move(scr_res.value());

    runtime::HipDeviceBuffer l2_buf;
    runtime::HipDeviceBuffer l2_sink;
    constexpr uint32_t kDecodeBatch  = 6u;
    constexpr uint32_t kPrefillBatch = 3u;
    double flush_batch_ms = 0.0;
    if (cfg.l2_flush_mb > 0u) {
        auto lb = runtime::HipDeviceBuffer::allocate(static_cast<size_t>(cfg.l2_flush_mb) << 20u, dev_id);
        auto ls = runtime::HipDeviceBuffer::allocate(kFlushSinkBytes, dev_id);
        if (!lb.ok()) return lb.status();
        if (!ls.ok()) return ls.status();
        l2_buf  = std::move(lb.value());
        l2_sink = std::move(ls.value());
        if (auto st = l2_buf.memset_async(0x5A, l2_buf.size_bytes(), stream); !st.ok()) return st;
        if (auto st = l2_sink.memset_async(0, l2_sink.size_bytes(), stream); !st.ok()) return st;
        if (auto st = stream.synchronize(); !st.ok()) return st;
    }

    // Initialize realistic bounded FP16 activation matrix X[max_t, max_k]
    {
        std::vector<uint16_t> x_host(max_t * max_k);
        uint32_t xrng = 0x13579BDFu;
        for (size_t i = 0u; i < x_host.size(); ++i) {
            const float v = (static_cast<int>(bench_xorshift32(xrng) % 201u) - 100) * 0.01f;
            x_host[i] = kernels::f32_to_f16(v);
        }
        if (auto st = x_buf.copy_from_host(x_host.data(), x_host.size() * sizeof(uint16_t)); !st.ok()) {
            return st;
        }
    }

    // 2. Sweep ALL 33 active Tier-A quants
    report.quants.reserve(kernels::kAllTierAQuantIds.size());
    for (size_t qi = 0u; qi < kernels::kAllTierAQuantIds.size(); ++qi) {
        const kernels::QuantId q = kernels::kAllTierAQuantIds[qi];
        QuantBenchRow row{};
        row.quant_name      = std::string(kernels::quant_id_name(q));
        row.bpw             = quant_nominal_bpw(q);
        row.is_native_float = is_native_float_quant(q);
        row.compiled        = kernels::is_quant_compiled(q);
        if (!row.compiled) {
            report.quants.push_back(std::move(row));
            continue;
        }

        // Upload synthetic repacked W_gate & W_up [ffn_n x ffn_k]
        auto wg_res = upload_synthetic_repacked_matrix(q, cfg.ffn_n, cfg.ffn_k, 1001u + static_cast<uint32_t>(qi) * 17u, w_a_buf, 0u, stream);
        if (!wg_res.ok()) return wg_res.status();
        auto wu_res = upload_synthetic_repacked_matrix(q, cfg.ffn_n, cfg.ffn_k, 2003u + static_cast<uint32_t>(qi) * 29u, w_b_buf, 0u, stream);
        if (!wu_res.ok()) return wu_res.status();
        const auto W_gate = wg_res.value();
        const auto W_up   = wu_res.value();

        // Square view [square_n x square_k] aliases the first square_n rows of W_gate (exact Tile32x256 prefix!)
        kernels::WeightTensor W_sq = kernels::WeightTensor::make_repacked(w_a_buf.data(), cfg.square_n, cfg.square_k, q);
        W_sq.fp8_w_scale = W_gate.fp8_w_scale;

        const bool do_flush = (cfg.l2_flush_mb > 0u);
        const double cal_bw = report.calibrated_read_gbps;
        // Re-boost GPU clocks (~5 ms) after host-side CPU repack pause before timing sub-100us kernels.
        if (do_flush) {
            for (uint32_t b = 0u; b < 24u; ++b) {
                if (auto st = flush_gpu_l2_mall(stream, l2_buf, l2_sink); !st.ok()) return st;
            }
            if (auto st = stream.synchronize(); !st.ok()) return st;
        }

        // 2a. Square GEMM [square_n x square_k]
        row.square.weight_bytes = W_sq.total_bytes();
        {
            auto ms = time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, do_flush, kDecodeBatch, flush_batch_ms, cfg.decode_warmup, cfg.decode_iters, [&]() {
                return kernels::gemm_f16_in_f16_out(stream, W_sq, x_buf.data(), y_buf.data(), 1u, scratch_buf.data(), scratch_buf.size_bytes(), false, 0u);
            });
            if (!ms.ok()) return ms.status();
            row.square.t1_ms     = ms.value();
            row.square.t1_gbps   = compute_gbps_gpu(row.square.weight_bytes, row.square.t1_ms);
            row.square.t1_bw_pct = (cal_bw > 0.0) ? (row.square.t1_gbps / cal_bw) * 100.0 : 0.0;
        }
        {
            auto ms = time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, do_flush, kDecodeBatch, flush_batch_ms, cfg.decode_warmup, cfg.decode_iters, [&]() {
                return kernels::gemm_f16_in_f16_out(stream, W_sq, x_buf.data(), y_buf.data(), 16u, scratch_buf.data(), scratch_buf.size_bytes(), false, 0u);
            });
            if (!ms.ok()) return ms.status();
            row.square.t16_ms     = ms.value();
            row.square.t16_gbps   = compute_gbps_gpu(row.square.weight_bytes, row.square.t16_ms);
            row.square.t16_bw_pct = (cal_bw > 0.0) ? (row.square.t16_gbps / cal_bw) * 100.0 : 0.0;
        }
        {
            auto ms = time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, false, kPrefillBatch, 0.0, cfg.prefill_warmup, cfg.prefill_iters, [&]() {
                return kernels::gemm_f16_in_f16_out(stream, W_sq, x_buf.data(), y_buf.data(), cfg.prefill_t, scratch_buf.data(), scratch_buf.size_bytes(), false, 0u);
            });
            if (!ms.ok()) return ms.status();
            row.square.t512_ms = ms.value();
            const double flops = 2.0 * static_cast<double>(cfg.prefill_t) * cfg.square_n * cfg.square_k;
            row.square.t512_tflops = (row.square.t512_ms > 0.0) ? (flops / (row.square.t512_ms * 1.0e9)) : 0.0;
        }

        // 2b. Fused SwiGLU FFN [ffn_n x ffn_k] (2 matrices: W_gate + W_up)
        row.swiglu.weight_bytes = W_gate.total_bytes() + W_up.total_bytes();
        {
            auto ms = time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, do_flush, kDecodeBatch, flush_batch_ms, cfg.decode_warmup, cfg.decode_iters, [&]() {
                return kernels::gemm_swiglu_f16_in_f16_out(stream, W_gate, W_up, x_buf.data(), y_buf.data(), 1u, scratch_buf.data(), scratch_buf.size_bytes(), 0u);
            });
            if (!ms.ok()) return ms.status();
            row.swiglu.t1_ms     = ms.value();
            row.swiglu.t1_gbps   = compute_gbps_gpu(row.swiglu.weight_bytes, row.swiglu.t1_ms);
            row.swiglu.t1_bw_pct = (cal_bw > 0.0) ? (row.swiglu.t1_gbps / cal_bw) * 100.0 : 0.0;
        }
        {
            auto ms = time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, do_flush, kDecodeBatch, flush_batch_ms, cfg.decode_warmup, cfg.decode_iters, [&]() {
                return kernels::gemm_swiglu_f16_in_f16_out(stream, W_gate, W_up, x_buf.data(), y_buf.data(), 16u, scratch_buf.data(), scratch_buf.size_bytes(), 0u);
            });
            if (!ms.ok()) return ms.status();
            row.swiglu.t16_ms     = ms.value();
            row.swiglu.t16_gbps   = compute_gbps_gpu(row.swiglu.weight_bytes, row.swiglu.t16_ms);
            row.swiglu.t16_bw_pct = (cal_bw > 0.0) ? (row.swiglu.t16_gbps / cal_bw) * 100.0 : 0.0;
        }
        {
            auto ms = time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, false, kPrefillBatch, 0.0, cfg.prefill_warmup, cfg.prefill_iters, [&]() {
                return kernels::gemm_swiglu_f16_in_f16_out(stream, W_gate, W_up, x_buf.data(), y_buf.data(), cfg.prefill_t, scratch_buf.data(), scratch_buf.size_bytes(), 0u);
            });
            if (!ms.ok()) return ms.status();
            row.swiglu.t512_ms = ms.value();
            const double flops = 4.0 * static_cast<double>(cfg.prefill_t) * cfg.ffn_n * cfg.ffn_k;
            row.swiglu.t512_tflops = (row.swiglu.t512_ms > 0.0) ? (flops / (row.swiglu.t512_ms * 1.0e9)) : 0.0;
        }

        report.quants.push_back(std::move(row));
    }

    // 3. Sweep the 3 mandatory Mixed-Quant Pairs (Gate B): SwiGLU + 50/50 QKVG
    struct PairSpec {
        const char*      name;
        kernels::QuantId a;
        kernels::QuantId b;
    };
    static constexpr PairSpec kMixedPairs[3] = {
        {"IQ2_XXS+IQ3_S", kernels::QuantId::IQ2_XXS, kernels::QuantId::IQ3_S},
        {"IQ3_S+IQ1_M",   kernels::QuantId::IQ3_S,   kernels::QuantId::IQ1_M},
        {"Q4_K+Q5_K",     kernels::QuantId::Q4_K,    kernels::QuantId::Q5_K},
    };

    auto find_pure_row = [&](kernels::QuantId q) -> const QuantBenchRow* {
        const std::string_view qn = kernels::quant_id_name(q);
        for (const auto& r : report.quants) {
            if (r.quant_name == qn && r.compiled) return &r;
        }
        return nullptr;
    };

    const bool do_flush = (cfg.l2_flush_mb > 0u);
    for (size_t pi = 0u; pi < 3u; ++pi) {
        const auto& ps = kMixedPairs[pi];
        if (!kernels::is_quant_compiled(ps.a) || !kernels::is_quant_compiled(ps.b)) {
            continue;
        }
        auto wa_res2 = upload_synthetic_repacked_matrix(ps.a, cfg.ffn_n, cfg.ffn_k, 5001u + static_cast<uint32_t>(pi) * 31u, w_a_buf, 0u, stream);
        auto wb_res2 = upload_synthetic_repacked_matrix(ps.b, cfg.ffn_n, cfg.ffn_k, 6007u + static_cast<uint32_t>(pi) * 37u, w_b_buf, 0u, stream);
        if (!wa_res2.ok()) return wa_res2.status();
        if (!wb_res2.ok()) return wb_res2.status();
        const auto W_a = wa_res2.value();
        const auto W_b = wb_res2.value();

        MixedQuantBenchRow mp{};
        mp.name    = ps.name;
        mp.quant_a = std::string(kernels::quant_id_name(ps.a));
        mp.quant_b = std::string(kernels::quant_id_name(ps.b));

        // 3a. Mixed SwiGLU (W_gate=A, W_up=B) vs constituent pure average
        if (const auto* ra = find_pure_row(ps.a); ra != nullptr) {
            if (const auto* rb = find_pure_row(ps.b); rb != nullptr) {
                mp.swiglu_ref_t16_ms  = 0.5 * (ra->swiglu.t16_ms + rb->swiglu.t16_ms);
                mp.swiglu_ref_t512_ms = 0.5 * (ra->swiglu.t512_ms + rb->swiglu.t512_ms);
            }
        }
        // Re-boost GPU clocks (~5 ms) after dual host-side CPU repack pause before timing mixed SwiGLU T=16.
        if (do_flush) {
            for (uint32_t b = 0u; b < 24u; ++b) {
                if (auto st = flush_gpu_l2_mall(stream, l2_buf, l2_sink); !st.ok()) return st;
            }
            if (auto st = stream.synchronize(); !st.ok()) return st;
        }
        {
            auto ms = time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, do_flush, kDecodeBatch, flush_batch_ms, cfg.decode_warmup, cfg.decode_iters, [&]() {
                return kernels::gemm_swiglu_f16_in_f16_out(stream, W_a, W_b, x_buf.data(), y_buf.data(), 16u, scratch_buf.data(), scratch_buf.size_bytes(), 0u);
            });
            if (!ms.ok()) return ms.status();
            mp.swiglu_t16_ms = ms.value();
        }
        {
            auto ms = time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, false, kPrefillBatch, 0.0, cfg.prefill_warmup, cfg.prefill_iters, [&]() {
                return kernels::gemm_swiglu_f16_in_f16_out(stream, W_a, W_b, x_buf.data(), y_buf.data(), cfg.prefill_t, scratch_buf.data(), scratch_buf.size_bytes(), 0u);
            });
            if (!ms.ok()) return ms.status();
            mp.swiglu_t512_ms = ms.value();
        }

        // 3b. 50/50 Mixed QKVG ([4096]=A, [512]=A, [512]=B, [4096]=B) vs homogeneous QKVG(A) & QKVG(B)
        auto make_qkvg_views = [&](const uint8_t* base_ptr, kernels::QuantId q, float fp8_s, kernels::WeightTensor out_w[4]) {
            size_t off = 0u;
            for (int m = 0; m < 4; ++m) {
                out_w[m] = kernels::WeightTensor::make_repacked(base_ptr + off, kQkvgRows[m], cfg.square_k, q);
                out_w[m].fp8_w_scale = fp8_s;
                off += static_cast<size_t>(out_w[m].total_bytes());
            }
        };
        kernels::WeightTensor qa_w[4], qb_w[4];
        make_qkvg_views(static_cast<const uint8_t*>(w_a_buf.data()), ps.a, W_a.fp8_w_scale, qa_w);
        make_qkvg_views(static_cast<const uint8_t*>(w_b_buf.data()), ps.b, W_b.fp8_w_scale, qb_w);

        auto run_qkvg = [&](const kernels::WeightTensor& wq, const kernels::WeightTensor& wk,
                            const kernels::WeightTensor& wv, const kernels::WeightTensor& wg,
                            uint32_t T, bool flush, uint32_t batch_n, double flush_ms_b, uint32_t warm, uint32_t iters) -> core::Result<double> {
            return time_gpu_kernel_median_ms(stream, l2_buf, l2_sink, flush, batch_n, flush_ms_b, warm, iters, [&]() {
                return kernels::gemm_qkvg_f16_in_f16_out(
                    stream, wq, wk, wv, &wg, x_buf.data(),
                    qkvg_out_bufs[0].data(), qkvg_out_bufs[1].data(), qkvg_out_bufs[2].data(), qkvg_out_bufs[3].data(),
                    T, scratch_buf.data(), scratch_buf.size_bytes(), 0u);
            });
        };

        auto qa16 = run_qkvg(qa_w[0], qa_w[1], qa_w[2], qa_w[3], 16u, do_flush, kDecodeBatch, flush_batch_ms, cfg.decode_warmup, cfg.decode_iters);
        auto qb16 = run_qkvg(qb_w[0], qb_w[1], qb_w[2], qb_w[3], 16u, do_flush, kDecodeBatch, flush_batch_ms, cfg.decode_warmup, cfg.decode_iters);
        auto qm16 = run_qkvg(qa_w[0], qa_w[1], qb_w[2], qb_w[3], 16u, do_flush, kDecodeBatch, flush_batch_ms, cfg.decode_warmup, cfg.decode_iters);
        if (!qa16.ok()) return qa16.status();
        if (!qb16.ok()) return qb16.status();
        if (!qm16.ok()) return qm16.status();
        mp.qkvg_ref_t16_ms = 0.5 * (qa16.value() + qb16.value());
        mp.qkvg_t16_ms     = qm16.value();

        auto qa512 = run_qkvg(qa_w[0], qa_w[1], qa_w[2], qa_w[3], cfg.prefill_t, false, kPrefillBatch, 0.0, cfg.prefill_warmup, cfg.prefill_iters);
        auto qb512 = run_qkvg(qb_w[0], qb_w[1], qb_w[2], qb_w[3], cfg.prefill_t, false, kPrefillBatch, 0.0, cfg.prefill_warmup, cfg.prefill_iters);
        auto qm512 = run_qkvg(qa_w[0], qa_w[1], qb_w[2], qb_w[3], cfg.prefill_t, false, kPrefillBatch, 0.0, cfg.prefill_warmup, cfg.prefill_iters);
        if (!qa512.ok()) return qa512.status();
        if (!qb512.ok()) return qb512.status();
        if (!qm512.ok()) return qm512.status();
        mp.qkvg_ref_t512_ms = 0.5 * (qa512.value() + qb512.value());
        mp.qkvg_t512_ms     = qm512.value();

        report.mixed_pairs.push_back(std::move(mp));
    }

    evaluate_quant_bench_gates(report);
    const auto t_all1 = std::chrono::steady_clock::now();
    report.wall_ms = std::chrono::duration<double, std::milli>(t_all1 - t_all0).count();
    return report;
#else
    (void)cfg;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "--bench-quants requires VALINOR_ENABLE_HIP=ON");
#endif
}

// ---------------------------------------------------------------------------
// WP-H4 Tier-1 Long-Context Decode Scaling Probe (--bench-long-ctx)
// ---------------------------------------------------------------------------
core::Result<LongCtxBenchReport> run_long_ctx_benchmark(
    IModelRunner& runner,
    const LongCtxBenchConfig& cfg) {
    const auto t0_all = std::chrono::steady_clock::now();
    const auto& sp    = runner.spec();
    if (sp.n_layers == 0u || sp.vocab_size == 0u || sp.max_ctx < 256u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "run_long_ctx_benchmark: runner not loaded or max_ctx < 256");
    }

    const bool prev_prof = runner.profile_roofline_enabled();
    runner.set_profile_roofline(false);
    struct ProfRestore {
        IModelRunner* r;
        bool          prev;
        ~ProfRestore() { r->set_profile_roofline(prev); }
    } restore{&runner, prev_prof};

    LongCtxBenchReport report{};
    report.model_name           = sp.model_name;
    report.architecture         = sp.architecture;
    report.hardware_label       = cfg.hardware_label;
    report.gcn_arch_name        = cfg.gcn_arch_name;
    report.world_size           = runner.world_size();
    report.max_ctx              = sp.max_ctx;
    report.speculative_active   = (runner.drafter() != nullptr);
    report.calibrated_read_gbps = cfg.calibrated_read_gbps;
    report.swa_window           = sp.swa_window;
    report.n_head_q             = sp.n_head_q;
    report.head_dim             = sp.head_dim;
    for (uint32_t l = 0u; l < sp.n_layers; ++l) {
        const bool is_swa = (l < sp.sliding_window_pattern.size()) && sp.sliding_window_pattern[l];
        if (is_swa) {
            ++report.n_swa_attn_layers;
        } else {
            ++report.n_full_attn_layers;
        }
    }

    const bool use_spec = (runner.drafter() != nullptr);
    const uint32_t step_t = use_spec ? runner.tree_config().pad_to : 1u;
    const uint32_t n_updates = std::max<uint32_t>(4u, cfg.decode_updates);

    std::vector<uint32_t> depths = cfg.depths;
    if (depths.empty()) {
        depths = {512u, 8192u, 16384u, 32768u};
    }
    if (sp.max_ctx >= 65536u && std::find(depths.begin(), depths.end(), 48000u) == depths.end()) {
        depths.push_back(48000u);
    }

    SamplingConfig greedy{};
    greedy.temperature = 0.0f;
    greedy.rng_seed    = 42u;

    for (size_t di = 0u; di < depths.size(); ++di) {
        const uint32_t kv_len = depths[di];
        if (kv_len + 128u > sp.max_ctx) {
            continue;
        }
        runner.clear_kv();
        runner.clear_prefix_cache();

        const uint32_t seq_id = static_cast<uint32_t>(500u + di);
        auto prompt_toks = build_cold_prefill_tokens(kv_len, sp.vocab_size, 0x4C435458u + static_cast<uint32_t>(di));
        ForwardRequest pre_req{};
        pre_req.seq_id           = seq_id;
        pre_req.tokens           = prompt_toks;
        pre_req.sampling         = greedy;
        pre_req.capture_taps     = use_spec;
        pre_req.use_prefix_cache = false;

        auto pr = runner.prefill(pre_req);
        if (!pr.ok()) {
            return pr.status();
        }
        int32_t cur_tok = pr.value().next_token;
        uint32_t cur_len = pr.value().seq_len_after;
        if (use_spec) {
            const int32_t s0 = 0;
            if (auto st = runner.drafter()->commit_accepted(
                    std::span<const int32_t>(&cur_tok, 1u), std::span<const int32_t>(&s0, 1u)); !st.ok()) {
                return st;
            }
            if (auto st = runner.flush_deferred_drafter_work(seq_id, /*force_sync=*/true); !st.ok()) {
                return st;
            }
        }

        // Untimed warmup updates (captures graph for this KV bucket cleanly)
        for (uint32_t w = 0u; w < cfg.warmup_updates; ++w) {
            if (use_spec && cur_len + step_t <= sp.max_ctx) {
                auto sr = runner.speculative_step(seq_id, cur_tok, greedy);
                if (!sr.ok()) return sr.status();
                cur_tok = sr.value().next_token;
                cur_len = sr.value().seq_len_after;
            } else if (cur_len + 1u <= sp.max_ctx) {
                ForwardRequest dec{};
                dec.seq_id           = seq_id;
                dec.tokens           = std::span<const int32_t>(&cur_tok, 1u);
                dec.sampling         = greedy;
                dec.use_prefix_cache = false;
                auto dr = runner.decode_step(dec);
                if (!dr.ok()) return dr.status();
                cur_tok = dr.value().next_token;
                cur_len = dr.value().seq_len_after;
            }
        }

        const uint64_t cap_before = runner.telemetry().graph_captures;
        std::vector<double> lats;
        lats.reserve(n_updates);
        uint32_t gen_toks = 0u;
        uint32_t done_upd = 0u;
        const auto td0 = std::chrono::steady_clock::now();
        for (uint32_t u = 0u; u < n_updates; ++u) {
            const auto tu0 = std::chrono::steady_clock::now();
            if (use_spec && cur_len + step_t <= sp.max_ctx) {
                auto sr = runner.speculative_step(seq_id, cur_tok, greedy);
                if (!sr.ok()) return sr.status();
                gen_toks += std::max<uint32_t>(1u, sr.value().accepted_count);
                cur_tok   = sr.value().next_token;
                cur_len   = sr.value().seq_len_after;
            } else if (cur_len + 1u <= sp.max_ctx) {
                ForwardRequest dec{};
                dec.seq_id           = seq_id;
                dec.tokens           = std::span<const int32_t>(&cur_tok, 1u);
                dec.sampling         = greedy;
                dec.use_prefix_cache = false;
                auto dr = runner.decode_step(dec);
                if (!dr.ok()) return dr.status();
                gen_toks += 1u;
                cur_tok   = dr.value().next_token;
                cur_len   = dr.value().seq_len_after;
            } else {
                break;
            }
            const auto tu1 = std::chrono::steady_clock::now();
            lats.push_back(std::chrono::duration<double, std::milli>(tu1 - tu0).count());
            ++done_upd;
        }
        const auto td1 = std::chrono::steady_clock::now();
        const uint64_t cap_after = runner.telemetry().graph_captures;
        runner.free_seq(seq_id);

        if (done_upd == 0u) {
            continue;
        }
        const double dec_ms = std::max(1e-6, std::chrono::duration<double, std::milli>(td1 - td0).count());
        std::sort(lats.begin(), lats.end());
        LongCtxPointResult pt{};
        pt.kv_tokens            = kv_len;
        pt.decode_tokens_step   = step_t;
        pt.updates              = done_upd;
        pt.generated_tokens     = gen_toks;
        pt.update_p50_ms        = compute_percentile_ms(lats, 50.0);
        pt.update_p99_ms        = compute_percentile_ms(lats, 99.0);
        pt.tok_per_update       = static_cast<double>(gen_toks) / static_cast<double>(done_upd);
        pt.decode_tok_s         = (static_cast<double>(gen_toks) * 1000.0) / dec_ms;
        pt.kv_bytes_read        = compute_kv_bytes_read_per_step(sp, runner.kv_k_dtype(), runner.kv_v_dtype(), kv_len);
        pt.attn_flops           = compute_attn_flops_per_step(sp, step_t, kv_len);
        pt.graph_captures_delta = (cap_after >= cap_before) ? (cap_after - cap_before) : 0u;
        report.points.push_back(pt);
    }

    runner.clear_kv();
    runner.clear_prefix_cache();
    finalize_long_ctx_report(report, cfg.calibrated_read_gbps);
    const auto t1_all = std::chrono::steady_clock::now();
    report.wall_ms = std::chrono::duration<double, std::milli>(t1_all - t0_all).count();
    return report;
}

// ---------------------------------------------------------------------------
// 2-Layer Quant-Slice Roofline Profiler (--bench-slice, Rules A/B/C)
// ---------------------------------------------------------------------------
core::Result<SliceBenchReport> run_slice_benchmark(
    IModelRunner& runner,
    const SliceBenchConfig& cfg) {
    const auto t0_all = std::chrono::steady_clock::now();
    const auto& sp    = runner.spec();
    if (sp.n_layers == 0u || sp.vocab_size == 0u || sp.max_ctx < 64u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "run_slice_benchmark: runner not loaded");
    }

    const bool prev_prof = runner.profile_roofline_enabled();
    struct ProfRestore {
        IModelRunner* r;
        bool          prev;
        ~ProfRestore() { r->set_profile_roofline(prev); }
    } restore{&runner, prev_prof};

    // Optional Rule B MALL/L2 flush resources (pre-allocated outside timed loops)
    struct RankFlushBuf {
        runtime::HipStream       stream;
        runtime::HipDeviceBuffer buf;
        runtime::HipDeviceBuffer sink;
    };
    std::vector<RankFlushBuf> flush_ranks;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (cfg.l2_flush_mb > 0u) {
        std::vector<int> seen_devs;
        for (uint32_t r = 0u; r < std::max<uint32_t>(1u, runner.world_size()); ++r) {
            const int d = runner.rank_device_id(r);
            if (std::find(seen_devs.begin(), seen_devs.end(), d) != seen_devs.end()) {
                continue;
            }
            seen_devs.push_back(d);
            auto st_res = runtime::HipStream::create(d);
            auto bf_res = runtime::HipDeviceBuffer::allocate(static_cast<size_t>(cfg.l2_flush_mb) << 20u, d);
            auto sk_res = runtime::HipDeviceBuffer::allocate(kFlushSinkBytes, d);
            if (!st_res.ok()) return st_res.status();
            if (!bf_res.ok()) return bf_res.status();
            if (!sk_res.ok()) return sk_res.status();
            if (auto ms = bf_res.value().memset_async(0xA5, bf_res.value().size_bytes(), st_res.value()); !ms.ok()) {
                return ms;
            }
            if (auto ms = sk_res.value().memset_async(0, sk_res.value().size_bytes(), st_res.value()); !ms.ok()) {
                return ms;
            }
            if (auto sy = st_res.value().synchronize(); !sy.ok()) return sy;
            flush_ranks.push_back(RankFlushBuf{
                std::move(st_res.value()), std::move(bf_res.value()), std::move(sk_res.value())});
        }
    }
#endif

    auto do_l2_flush = [&]() -> core::Status {
        for (auto& fr : flush_ranks) {
            if (auto st = flush_gpu_l2_mall(fr.stream, fr.buf, fr.sink); !st.ok()) {
                return st;
            }
            if (auto sy = fr.stream.synchronize(); !sy.ok()) {
                return sy;
            }
        }
        return core::Status::Ok();
    };

    SliceBenchReport report{};
    report.model_name              = sp.model_name;
    report.architecture            = sp.architecture;
    report.quant_label             = cfg.quant_label;
    report.hardware_label          = cfg.hardware_label;
    report.world_size              = runner.world_size();
    report.n_layers                = sp.n_layers;
    report.max_ctx                 = sp.max_ctx;
    report.load_ms                 = cfg.load_ms;
    report.all_fp8_w_scales_finite = runner.all_fp8_w_scales_finite();
    report.active_weight_bytes     = runner.total_active_weight_bytes();
    report.layer_weight_bytes      = runner.layer_weight_bytes();
    report.layer_params            = runner.layer_param_count();
    report.calibrated_read_gbps    = cfg.calibrated_read_gbps;
    report.l2_flush_mb             = cfg.l2_flush_mb;

    SamplingConfig greedy{};
    greedy.temperature = 0.0f;
    greedy.rng_seed    = 42u;

    struct StepPhaseSample {
        double   layer_gemm_ms  = 0.0;
        double   attn_ms        = 0.0;
        double   norm_ms        = 0.0;
        double   tp_p2p_ms      = 0.0;
        double   lm_head_ms     = 0.0;
        double   embed_ms       = 0.0;
        double   sample_ms      = 0.0;
        double   layer_total_ms = 0.0;
        double   outer_ms       = 0.0;
        uint64_t gemm_calls     = 0u;
    };

    auto capture_one_step_phases = [&]() -> StepPhaseSample {
        StepPhaseSample s{};
        const auto snap_opt = runner.roofline_snapshot();
        if (!snap_opt.has_value()) {
            return s;
        }
        const auto& snap = *snap_opt;
        s.gemm_calls     = snap.phases[static_cast<size_t>(Phase::Gemm)].calls;
        s.layer_gemm_ms  = snap.phases[static_cast<size_t>(Phase::Gemm)].total_ms;
        s.attn_ms        = snap.phases[static_cast<size_t>(Phase::Attention)].total_ms;
        s.norm_ms        = snap.phases[static_cast<size_t>(Phase::Norm)].total_ms;
        s.tp_p2p_ms      = snap.phases[static_cast<size_t>(Phase::TpP2p)].total_ms;
        s.lm_head_ms     = snap.phases[static_cast<size_t>(Phase::LmHead)].total_ms;
        s.embed_ms       = snap.phases[static_cast<size_t>(Phase::Other)].total_ms;
        s.sample_ms      = snap.phases[static_cast<size_t>(Phase::Sample)].total_ms;
        s.layer_total_ms = s.layer_gemm_ms + s.attn_ms + s.norm_ms + s.tp_p2p_ms;
        s.outer_ms       = s.lm_head_ms + s.embed_ms + s.sample_ms;
        return s;
    };

    // Robust median aggregation across per-step GPU event snapshots: rejects any step
    // where Windows WDDM hipEventElapsedTime dropped a negative event (gemm_calls < expected)
    // and filters out single-step preemption spikes via median selection.
    auto aggregate_step_phases = [&](const std::vector<StepPhaseSample>& samples,
                                     double& layer_gemm_ms, double& attn_ms, double& norm_ms,
                                     double& tp_p2p_ms, double& lm_head_ms, double& embed_ms,
                                     double& sample_ms, double& layer_total_ms, double& outer_ms) {
        if (samples.empty()) {
            return;
        }
        uint64_t expected_gemm_calls = 0u;
        for (const auto& s : samples) {
            expected_gemm_calls = std::max(expected_gemm_calls, s.gemm_calls);
        }
        auto median_field = [&](auto getter) -> double {
            std::vector<double> vals;
            vals.reserve(samples.size());
            for (const auto& s : samples) {
                if (expected_gemm_calls == 0u || s.gemm_calls == expected_gemm_calls) {
                    vals.push_back(getter(s));
                }
            }
            if (vals.empty()) {
                for (const auto& s : samples) vals.push_back(getter(s));
            }
            std::sort(vals.begin(), vals.end());
            return compute_percentile_ms(vals, 50.0);
        };
        layer_gemm_ms  = median_field([](const StepPhaseSample& s) { return s.layer_gemm_ms; });
        attn_ms        = median_field([](const StepPhaseSample& s) { return s.attn_ms; });
        norm_ms        = median_field([](const StepPhaseSample& s) { return s.norm_ms; });
        tp_p2p_ms      = median_field([](const StepPhaseSample& s) { return s.tp_p2p_ms; });
        lm_head_ms     = median_field([](const StepPhaseSample& s) { return s.lm_head_ms; });
        embed_ms       = median_field([](const StepPhaseSample& s) { return s.embed_ms; });
        sample_ms      = median_field([](const StepPhaseSample& s) { return s.sample_ms; });
        layer_total_ms = layer_gemm_ms + attn_ms + norm_ms + tp_p2p_ms;
        outer_ms       = lm_head_ms + embed_ms + sample_ms;
    };

    const uint32_t prompt_len = std::min<uint32_t>(64u, std::max<uint32_t>(16u, sp.max_ctx / 8u));
    const double layer_scale_52 = (sp.n_layers > 0u) ? (52.0 / static_cast<double>(sp.n_layers)) : 1.0;

    // -----------------------------------------------------------------------
    // 1. Decode T = 1 (HIP Graph wall timing + GPU-event Roofline breakdown)
    // -----------------------------------------------------------------------
    {
        const uint32_t warm = std::max<uint32_t>(2u, cfg.warmup_steps);
        const uint32_t n_st = std::max<uint32_t>(4u, cfg.decode_steps);
        const uint32_t n_pr = std::max<uint32_t>(2u, cfg.profile_decode_steps);

        runner.set_profile_roofline(false);
        runner.clear_kv();
        runner.clear_prefix_cache();
        auto ptoks = build_cold_prefill_tokens(prompt_len, sp.vocab_size, 0x511C0001u);
        ForwardRequest pre{};
        pre.seq_id           = 701u;
        pre.tokens           = ptoks;
        pre.sampling         = greedy;
        pre.use_prefix_cache = false;
        auto pr = runner.prefill(pre);
        if (!pr.ok()) return pr.status();
        int32_t tok = pr.value().next_token;

        for (uint32_t w = 0u; w < warm; ++w) {
            ForwardRequest dec{};
            dec.seq_id           = 701u;
            dec.tokens           = std::span<const int32_t>(&tok, 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = false;
            auto dr = runner.decode_step(dec);
            if (!dr.ok()) return dr.status();
            tok = dr.value().next_token;
        }

        std::vector<double> lats;
        lats.reserve(n_st);
        for (uint32_t s = 0u; s < n_st; ++s) {
            if (!flush_ranks.empty()) {
                if (auto fs = do_l2_flush(); !fs.ok()) return fs;
            }
            ForwardRequest dec{};
            dec.seq_id           = 701u;
            dec.tokens           = std::span<const int32_t>(&tok, 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = false;
            const auto ts0 = std::chrono::steady_clock::now();
            auto dr = runner.decode_step(dec);
            const auto ts1 = std::chrono::steady_clock::now();
            if (!dr.ok()) return dr.status();
            tok = dr.value().next_token;
            lats.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
        }
        std::sort(lats.begin(), lats.end());
        report.decode_t1.T           = 1u;
        report.decode_t1.steps       = n_st;
        report.decode_t1.step_p50_ms = compute_percentile_ms(lats, 50.0);
        report.decode_t1.step_p99_ms = compute_percentile_ms(lats, 99.0);

        // GPU-event per-phase profiling pass (exact layer_gemm_ms vs lm_head_ms, median over steps!)
        runner.set_profile_roofline(true);
        std::vector<StepPhaseSample> t1_phase_samples;
        t1_phase_samples.reserve(n_pr);
        for (uint32_t s = 0u; s < n_pr; ++s) {
            if (!flush_ranks.empty()) {
                if (auto fs = do_l2_flush(); !fs.ok()) return fs;
            }
            runner.reset_roofline_profile();
            ForwardRequest dec{};
            dec.seq_id           = 701u;
            dec.tokens           = std::span<const int32_t>(&tok, 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = false;
            auto dr = runner.decode_step(dec);
            if (!dr.ok()) return dr.status();
            tok = dr.value().next_token;
            t1_phase_samples.push_back(capture_one_step_phases());
        }
        aggregate_step_phases(
            t1_phase_samples,
            report.decode_t1.layer_gemm_ms, report.decode_t1.attention_ms, report.decode_t1.norm_ms,
            report.decode_t1.tp_p2p_ms, report.decode_t1.lm_head_ms, report.decode_t1.embed_ms,
            report.decode_t1.sample_ms, report.decode_t1.layer_total_ms, report.decode_t1.outer_ms);
        report.decode_t1.eff_read_gbps = compute_gbps_gpu(report.layer_weight_bytes, report.decode_t1.layer_gemm_ms);
        report.decode_t1.projected_52l_step_ms =
            layer_scale_52 * report.decode_t1.layer_total_ms + report.decode_t1.outer_ms;
        runner.free_seq(701u);
    }

    // -----------------------------------------------------------------------
    // 2. Decode T = 16 (Synthetic 16-node verify_tree, zero drafter needed!)
    // -----------------------------------------------------------------------
    {
        const uint32_t warm = std::max<uint32_t>(2u, cfg.warmup_steps);
        const uint32_t n_st = std::max<uint32_t>(4u, cfg.decode_steps);
        const uint32_t n_pr = std::max<uint32_t>(2u, cfg.profile_decode_steps);

        auto reset_seq_for_t16 = [&](uint32_t seq_id, int32_t& out_tok, uint32_t& out_len) -> core::Status {
            runner.clear_kv();
            runner.clear_prefix_cache();
            auto ptoks = build_cold_prefill_tokens(prompt_len, sp.vocab_size, 0x511C0016u);
            ForwardRequest pre{};
            pre.seq_id           = seq_id;
            pre.tokens           = ptoks;
            pre.sampling         = greedy;
            pre.use_prefix_cache = false;
            auto pr = runner.prefill(pre);
            if (!pr.ok()) return pr.status();
            out_tok = pr.value().next_token;
            out_len = pr.value().seq_len_after;
            return core::Status::Ok();
        };

        auto make_verify_tree = [&](int32_t anchor) -> DraftTree {
            std::array<int32_t, DraftTree::kMaxNodes> toks{};
            toks[0] = anchor;
            const uint32_t safe_v = std::max<uint32_t>(32u, sp.vocab_size);
            for (uint32_t i = 1u; i < DraftTree::kMaxNodes; ++i) {
                toks[i] = static_cast<int32_t>((static_cast<uint32_t>(anchor) + 17u * i + 5u) % safe_v);
            }
            return DraftTree::make_chain(std::span<const int32_t>(toks.data(), DraftTree::kMaxNodes), {}, DraftTree::kMaxNodes);
        };

        runner.set_profile_roofline(false);
        int32_t tok = 1;
        uint32_t cur_len = 0u;
        if (auto st = reset_seq_for_t16(702u, tok, cur_len); !st.ok()) return st;

        for (uint32_t w = 0u; w < warm; ++w) {
            if (cur_len + DraftTree::kMaxNodes + 2u > sp.max_ctx) {
                if (auto st = reset_seq_for_t16(702u, tok, cur_len); !st.ok()) return st;
            }
            const auto tree = make_verify_tree(tok);
            auto vr = runner.verify_tree(702u, tree, greedy, false);
            if (!vr.ok()) return vr.status();
            tok     = vr.value().next_token;
            cur_len = vr.value().seq_len_after;
        }

        std::vector<double> lats;
        lats.reserve(n_st);
        for (uint32_t s = 0u; s < n_st; ++s) {
            if (cur_len + DraftTree::kMaxNodes + 2u > sp.max_ctx) {
                if (auto st = reset_seq_for_t16(702u, tok, cur_len); !st.ok()) return st;
            }
            if (!flush_ranks.empty()) {
                if (auto fs = do_l2_flush(); !fs.ok()) return fs;
            }
            const auto tree = make_verify_tree(tok);
            const auto ts0 = std::chrono::steady_clock::now();
            auto vr = runner.verify_tree(702u, tree, greedy, false);
            const auto ts1 = std::chrono::steady_clock::now();
            if (!vr.ok()) return vr.status();
            tok     = vr.value().next_token;
            cur_len = vr.value().seq_len_after;
            lats.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
        }
        std::sort(lats.begin(), lats.end());
        report.decode_t16.T           = DraftTree::kMaxNodes;
        report.decode_t16.steps       = n_st;
        report.decode_t16.step_p50_ms = compute_percentile_ms(lats, 50.0);
        report.decode_t16.step_p99_ms = compute_percentile_ms(lats, 99.0);

        // GPU-event per-phase profiling pass for T=16 (median over steps!)
        runner.set_profile_roofline(true);
        std::vector<StepPhaseSample> t16_phase_samples;
        t16_phase_samples.reserve(n_pr);
        for (uint32_t s = 0u; s < n_pr; ++s) {
            if (cur_len + DraftTree::kMaxNodes + 2u > sp.max_ctx) {
                if (auto st = reset_seq_for_t16(702u, tok, cur_len); !st.ok()) return st;
            }
            if (!flush_ranks.empty()) {
                if (auto fs = do_l2_flush(); !fs.ok()) return fs;
            }
            runner.reset_roofline_profile();
            const auto tree = make_verify_tree(tok);
            auto vr = runner.verify_tree(702u, tree, greedy, false);
            if (!vr.ok()) return vr.status();
            tok     = vr.value().next_token;
            cur_len = vr.value().seq_len_after;
            t16_phase_samples.push_back(capture_one_step_phases());
        }
        aggregate_step_phases(
            t16_phase_samples,
            report.decode_t16.layer_gemm_ms, report.decode_t16.attention_ms, report.decode_t16.norm_ms,
            report.decode_t16.tp_p2p_ms, report.decode_t16.lm_head_ms, report.decode_t16.embed_ms,
            report.decode_t16.sample_ms, report.decode_t16.layer_total_ms, report.decode_t16.outer_ms);
        report.decode_t16.eff_read_gbps = compute_gbps_gpu(report.layer_weight_bytes, report.decode_t16.layer_gemm_ms);
        report.decode_t16.projected_52l_step_ms =
            layer_scale_52 * report.decode_t16.layer_total_ms + report.decode_t16.outer_ms;
        runner.free_seq(702u);
    }

    // -----------------------------------------------------------------------
    // 3. Prefill T = 512 (6 timed passes with GPU-event Roofline breakdown)
    // -----------------------------------------------------------------------
    {
        const uint32_t pre_t = std::min<uint32_t>(cfg.prefill_tokens, sp.max_ctx - 16u);
        const uint32_t iters = std::max<uint32_t>(2u, cfg.prefill_iters);
        auto ptoks = build_cold_prefill_tokens(pre_t, sp.vocab_size, 0x511C0512u);

        // Warmup pass
        runner.set_profile_roofline(false);
        runner.clear_kv();
        runner.clear_prefix_cache();
        {
            ForwardRequest pre{};
            pre.seq_id           = 703u;
            pre.tokens           = ptoks;
            pre.sampling         = greedy;
            pre.use_prefix_cache = false;
            auto wr = runner.prefill(pre);
            if (!wr.ok()) return wr.status();
            runner.free_seq(703u);
        }

        runner.set_profile_roofline(true);
        std::vector<double> pre_lats;
        pre_lats.reserve(iters);
        std::vector<StepPhaseSample> pre_phase_samples;
        pre_phase_samples.reserve(iters);
        for (uint32_t it = 0u; it < iters; ++it) {
            runner.clear_kv();
            runner.clear_prefix_cache();
            runner.reset_roofline_profile();
            ForwardRequest pre{};
            pre.seq_id           = 703u;
            pre.tokens           = ptoks;
            pre.sampling         = greedy;
            pre.use_prefix_cache = false;
            const auto tp0 = std::chrono::steady_clock::now();
            auto pr = runner.prefill(pre);
            const auto tp1 = std::chrono::steady_clock::now();
            if (!pr.ok()) return pr.status();
            runner.free_seq(703u);
            pre_lats.push_back(std::chrono::duration<double, std::milli>(tp1 - tp0).count());
            pre_phase_samples.push_back(capture_one_step_phases());
        }
        std::sort(pre_lats.begin(), pre_lats.end());
        report.prefill_t512.T              = pre_t;
        report.prefill_t512.iters          = iters;
        report.prefill_t512.elapsed_p50_ms = compute_percentile_ms(pre_lats, 50.0);
        report.prefill_t512.prefill_tok_s  =
            (report.prefill_t512.elapsed_p50_ms > 0.0)
                ? (static_cast<double>(pre_t) * 1000.0 / report.prefill_t512.elapsed_p50_ms)
                : 0.0;
        aggregate_step_phases(
            pre_phase_samples,
            report.prefill_t512.layer_gemm_ms, report.prefill_t512.attention_ms, report.prefill_t512.norm_ms,
            report.prefill_t512.tp_p2p_ms, report.prefill_t512.lm_head_ms, report.prefill_t512.embed_ms,
            report.prefill_t512.sample_ms, report.prefill_t512.layer_total_ms, report.prefill_t512.outer_ms);
        const double pre_flops = 2.0 * static_cast<double>(pre_t) * static_cast<double>(report.layer_params);
        report.prefill_t512.eff_tflops =
            (report.prefill_t512.layer_gemm_ms > 0.0) ? (pre_flops / (report.prefill_t512.layer_gemm_ms * 1.0e9)) : 0.0;
    }

    if (cfg.calibrated_read_gbps > 0.0) {
        apply_slice_calibrated_bw(report, cfg.calibrated_read_gbps);
    }

    runner.clear_kv();
    runner.clear_prefix_cache();
    const auto t1_all = std::chrono::steady_clock::now();
    report.wall_ms = std::chrono::duration<double, std::milli>(t1_all - t0_all).count();
    return report;
}

// ---------------------------------------------------------------------------
// WP 1D.1 RDNA 4 Stride-Aliasing Microbenchmark & Roofline Diagnostic (--bench-shapes)
// ---------------------------------------------------------------------------
core::Result<ShapeBenchReport> run_shape_aliasing_bench(const ShapeBenchConfig& cfg) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const auto t_all0 = std::chrono::steady_clock::now();

    auto devs_res = runtime::query_hip_device_info();
    if (!devs_res.ok()) {
        return devs_res.status();
    }
    int dev_id = cfg.device_id;
    if (dev_id < 0) {
        auto pref = runtime::select_preferred_hip_device(devs_res.value());
        if (!pref.ok()) {
            return pref.status();
        }
        dev_id = pref.value();
    }

    auto dev_guard = runtime::HipDeviceGuard::make(dev_id);
    if (!dev_guard.ok()) {
        return dev_guard.status();
    }

    hipDeviceProp_t prop{};
    if (const hipError_t herr = hipGetDeviceProperties(&prop, dev_id); herr != hipSuccess) {
        return runtime::hip_error_status(herr, "run_shape_aliasing_bench: hipGetDeviceProperties", dev_id);
    }

    const std::vector<ShapeBenchSpec> specs = cfg.shapes.empty() ? default_shape_aliasing_specs() : cfg.shapes;
    const uint32_t prefill_t = std::max<uint32_t>(128u, cfg.prefill_t);

    const bool dev_is_gfx12   = kernels::is_gfx12_device(dev_id);
    const bool eff_gfx12_wmma = cfg.gfx12_wmma_on && dev_is_gfx12;
    const bool eff_tiled_act  = cfg.gfx12_tiled_act_on && eff_gfx12_wmma;
    kernels::ScopedGfx12NativeWmma wmma_guard(eff_gfx12_wmma);
    kernels::ScopedGfx12TiledAct   tiled_guard(eff_tiled_act);

    ShapeBenchReport report{};
    for (const auto& d : devs_res.value()) {
        if (d.device_id == dev_id) {
            report.gpu_name      = d.name;
            report.gcn_arch_name = d.gcn_arch_name;
            break;
        }
    }
    report.wgp_count         = static_cast<uint32_t>(std::max(0, prop.multiProcessorCount));
    report.cu_count          = report.wgp_count * 2u;
    report.clock_mhz         = static_cast<double>(std::max(0, prop.clockRate)) / 1000.0;
    report.gfx12_native_wmma = eff_gfx12_wmma;
    report.gfx12_tiled_act   = eff_tiled_act;
    report.prefill_t         = prefill_t;
    report.wmma_peak_tflops  = compute_wmma_peak_tflops(
        report.wgp_count, report.clock_mhz, dev_is_gfx12, eff_gfx12_wmma);
    report.fp16_operating_peak_tflops =
        estimate_fp16_operating_wmma_peak_tflops(report.gcn_arch_name, 1u);

    auto stream_res = runtime::HipStream::create(dev_id);
    if (!stream_res.ok()) return stream_res.status();
    auto stream = std::move(stream_res.value());

    // Compute upper buffer bounds across all requested shapes and quants.
    size_t max_mat_bytes = 0u;
    uint32_t max_n       = 0u;
    uint32_t max_k       = 0u;
    uint32_t max_qkvg_r[4] = {0u, 0u, 0u, 0u};
    for (const auto& sp : specs) {
        max_k = std::max(max_k, sp.k);
        if (sp.op == ShapeBenchOp::Qkvg) {
            uint64_t sum_bf16 = 0u;
            uint32_t sum_n    = 0u;
            for (int m = 0; m < 4; ++m) {
                sum_n += sp.qkvg_rows[m];
                max_qkvg_r[m] = std::max(max_qkvg_r[m], sp.qkvg_rows[m]);
                sum_bf16 += kernels::repacked_matrix_bytes(kernels::QuantId::BF16, sp.qkvg_rows[m], sp.k);
            }
            max_n         = std::max(max_n, sum_n);
            max_mat_bytes = std::max<size_t>(max_mat_bytes, static_cast<size_t>(sum_bf16));
        } else {
            max_n         = std::max(max_n, sp.n);
            max_mat_bytes = std::max<size_t>(
                max_mat_bytes,
                static_cast<size_t>(kernels::repacked_matrix_bytes(kernels::QuantId::BF16, sp.n, sp.k)));
        }
    }

    auto wa_res = runtime::HipDeviceBuffer::allocate(max_mat_bytes, dev_id);
    auto wb_res = runtime::HipDeviceBuffer::allocate(max_mat_bytes, dev_id);
    auto x_res  = runtime::HipDeviceBuffer::allocate(static_cast<size_t>(prefill_t) * max_k * sizeof(uint16_t), dev_id);
    auto y_res  = runtime::HipDeviceBuffer::allocate(static_cast<size_t>(prefill_t) * max_n * sizeof(uint16_t), dev_id);
    if (!wa_res.ok()) return wa_res.status();
    if (!wb_res.ok()) return wb_res.status();
    if (!x_res.ok())  return x_res.status();
    if (!y_res.ok())  return y_res.status();
    auto w_a_buf = std::move(wa_res.value());
    auto w_b_buf = std::move(wb_res.value());
    auto x_buf   = std::move(x_res.value());
    auto y_buf   = std::move(y_res.value());

    runtime::HipDeviceBuffer qkvg_out_bufs[4];
    for (int m = 0; m < 4; ++m) {
        if (max_qkvg_r[m] > 0u) {
            auto ob = runtime::HipDeviceBuffer::allocate(
                static_cast<size_t>(prefill_t) * max_qkvg_r[m] * sizeof(uint16_t), dev_id);
            if (!ob.ok()) return ob.status();
            qkvg_out_bufs[m] = std::move(ob.value());
        }
    }

    const size_t scratch_b = std::max<size_t>(
        kernels::gfx12_act_fp8_required_bytes(prefill_t, max_k),
        4ull * 1024ull * 1024ull);
    auto scr_res = runtime::HipDeviceBuffer::allocate(scratch_b, dev_id);
    if (!scr_res.ok()) return scr_res.status();
    auto scratch_buf = std::move(scr_res.value());

    // Initialize realistic bounded FP16 activation matrix X[prefill_t, max_k]
    {
        std::vector<uint16_t> x_host(static_cast<size_t>(prefill_t) * max_k);
        uint32_t xrng = 0x2468ACE1u;
        for (size_t i = 0u; i < x_host.size(); ++i) {
            const float v = (static_cast<int>(bench_xorshift32(xrng) % 201u) - 100) * 0.01f;
            x_host[i] = kernels::f32_to_f16(v);
        }
        if (auto st = x_buf.copy_from_host(x_host.data(), x_host.size() * sizeof(uint16_t)); !st.ok()) {
            return st;
        }
    }

    // Representative stride-aliasing sweep quants:
    //   non-pow2 tiles: Q4_K (4608 B), Q8_0 (8704 B), MXFP4 (4352 B)
    //   pow2 tiles:     FP8 (8192 B), BF16 (16384 B), F16 (16384 B)
    static constexpr kernels::QuantId kSweepQuants[6] = {
        kernels::QuantId::Q4_K,
        kernels::QuantId::Q8_0,
        kernels::QuantId::MXFP4,
        kernels::QuantId::FP8,
        kernels::QuantId::BF16,
        kernels::QuantId::F16,
    };

    auto is_pow2_u32 = [](uint32_t v) noexcept -> bool {
        return v != 0u && (v & (v - 1u)) == 0u;
    };

    runtime::HipDeviceBuffer dummy_l2;
    runtime::HipDeviceBuffer dummy_sink;
    constexpr uint32_t kPrefillBatch = 3u;
    report.cells.reserve(specs.size() * 6u);

    for (size_t qi = 0u; qi < 6u; ++qi) {
        const kernels::QuantId q = kSweepQuants[qi];
        if (!kernels::is_quant_compiled(q)) {
            continue;
        }
        const uint32_t tile_b = static_cast<uint32_t>(kernels::repacked_matrix_bytes(q, 32u, 256u));

        for (size_t si = 0u; si < specs.size(); ++si) {
            const auto& sp = specs[si];
            ShapeBenchCell cell{};
            cell.shape_name = sp.name;
            cell.op_name    = std::string(shape_bench_op_name(sp.op));
            cell.quant_name = std::string(kernels::quant_id_name(q));
            cell.t          = prefill_t;
            cell.k          = sp.k;
            cell.tile_bytes = tile_b;
            cell.tile_pow2  = is_pow2_u32(tile_b);
            cell.k_pow2     = is_pow2_u32(sp.k);

            double flops = 0.0;
            core::Result<double> ms_res = core::Status::Error(core::ErrorCode::InternalError, "uninitialized");

            if (sp.op == ShapeBenchOp::Gemm) {
                cell.n = sp.n;
                auto w_res = upload_synthetic_repacked_matrix(
                    q, sp.n, sp.k, 7001u + static_cast<uint32_t>(qi * 97u + si * 13u), w_a_buf, 0u, stream);
                if (!w_res.ok()) return w_res.status();
                const auto W = w_res.value();
                cell.weight_bytes = W.total_bytes();
                flops = 2.0 * static_cast<double>(prefill_t) * static_cast<double>(sp.n) * static_cast<double>(sp.k);
                ms_res = time_gpu_kernel_median_ms(
                    stream, dummy_l2, dummy_sink, false, kPrefillBatch, 0.0,
                    cfg.warmup_iters, cfg.measure_iters, [&]() {
                        return kernels::gemm_f16_in_f16_out(
                            stream, W, x_buf.data(), y_buf.data(), prefill_t,
                            scratch_buf.data(), scratch_buf.size_bytes(), false, 0u);
                    });
            } else if (sp.op == ShapeBenchOp::SwiGlu) {
                cell.n = sp.n;
                auto wg_res = upload_synthetic_repacked_matrix(
                    q, sp.n, sp.k, 8009u + static_cast<uint32_t>(qi * 97u + si * 13u), w_a_buf, 0u, stream);
                auto wu_res = upload_synthetic_repacked_matrix(
                    q, sp.n, sp.k, 9011u + static_cast<uint32_t>(qi * 97u + si * 13u), w_b_buf, 0u, stream);
                if (!wg_res.ok()) return wg_res.status();
                if (!wu_res.ok()) return wu_res.status();
                const auto Wg = wg_res.value();
                const auto Wu = wu_res.value();
                cell.weight_bytes = Wg.total_bytes() + Wu.total_bytes();
                flops = 4.0 * static_cast<double>(prefill_t) * static_cast<double>(sp.n) * static_cast<double>(sp.k);
                ms_res = time_gpu_kernel_median_ms(
                    stream, dummy_l2, dummy_sink, false, kPrefillBatch, 0.0,
                    cfg.warmup_iters, cfg.measure_iters, [&]() {
                        return kernels::gemm_swiglu_f16_in_f16_out(
                            stream, Wg, Wu, x_buf.data(), y_buf.data(), prefill_t,
                            scratch_buf.data(), scratch_buf.size_bytes(), 0u);
                    });
            } else {
                uint32_t sum_n = 0u;
                size_t   off   = 0u;
                kernels::WeightTensor wqkvg[4];
                for (int m = 0; m < 4; ++m) {
                    sum_n += sp.qkvg_rows[m];
                    auto wm_res = upload_synthetic_repacked_matrix(
                        q, sp.qkvg_rows[m], sp.k,
                        10007u + static_cast<uint32_t>(qi * 97u + si * 13u + m * 7u),
                        w_a_buf, off, stream);
                    if (!wm_res.ok()) return wm_res.status();
                    wqkvg[m] = wm_res.value();
                    off += static_cast<size_t>(wqkvg[m].total_bytes());
                }
                cell.n            = sum_n;
                cell.weight_bytes = off;
                flops = 2.0 * static_cast<double>(prefill_t) * static_cast<double>(sum_n) * static_cast<double>(sp.k);
                ms_res = time_gpu_kernel_median_ms(
                    stream, dummy_l2, dummy_sink, false, kPrefillBatch, 0.0,
                    cfg.warmup_iters, cfg.measure_iters, [&]() {
                        return kernels::gemm_qkvg_f16_in_f16_out(
                            stream, wqkvg[0], wqkvg[1], wqkvg[2], &wqkvg[3], x_buf.data(),
                            qkvg_out_bufs[0].data(), qkvg_out_bufs[1].data(),
                            qkvg_out_bufs[2].data(), qkvg_out_bufs[3].data(),
                            prefill_t, scratch_buf.data(), scratch_buf.size_bytes(), 0u);
                    });
            }

            if (!ms_res.ok()) return ms_res.status();
            cell.elapsed_ms = ms_res.value();
            cell.tflops     = (cell.elapsed_ms > 0.0) ? (flops / (cell.elapsed_ms * 1.0e9)) : 0.0;
            cell.peak_pct      = (report.wmma_peak_tflops > 0.0) ? (cell.tflops / report.wmma_peak_tflops) * 100.0 : 0.0;
            cell.fp16_peak_pct = (report.fp16_operating_peak_tflops > 0.0)
                                     ? (cell.tflops / report.fp16_operating_peak_tflops) * 100.0
                                     : 0.0;
            report.cells.push_back(std::move(cell));
        }
    }

    const auto t_all1 = std::chrono::steady_clock::now();
    report.wall_ms = std::chrono::duration<double, std::milli>(t_all1 - t_all0).count();
    return report;
#else
    (void)cfg;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "--bench-shapes requires VALINOR_ENABLE_HIP=ON");
#endif
}

} // namespace valinor::engine::bench
