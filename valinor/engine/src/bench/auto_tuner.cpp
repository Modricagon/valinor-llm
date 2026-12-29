#include "valinor/engine/bench/auto_tuner.hpp"
#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace valinor::engine::bench {

namespace {

bool approx_eq(double a, double b) noexcept {
    return std::abs(a - b) <= 1e-6;
}

std::string check_candidate_sanity(
    const AutoTuneProbeMetrics& m,
    const std::vector<int32_t>& baseline_greedy,
    uint64_t max_vram_override) {
    if (!m.eval_error.empty()) {
        return "evaluator error: " + m.eval_error;
    }
    if (!m.outputs_finite) {
        return "non-finite output/logits detected";
    }
    if (!std::isfinite(m.decode_tok_s) || m.decode_tok_s <= 0.0 ||
        !std::isfinite(m.p50_ms) || !std::isfinite(m.p99_ms) ||
        !std::isfinite(m.ttft_ms) || !std::isfinite(m.tok_per_update)) {
        return "non-finite or non-positive throughput/latency";
    }
    const uint64_t eff_limit = (max_vram_override > 0u) ? max_vram_override : m.vram_limit_bytes;
    if (!m.vram_safe || (eff_limit > 0u && m.vram_used_bytes > eff_limit)) {
        return "VRAM budget exceeded";
    }
    if (!baseline_greedy.empty() && !m.greedy_tokens.empty()) {
        const size_t n = std::min(baseline_greedy.size(), m.greedy_tokens.size());
        for (size_t i = 0u; i < n; ++i) {
            if (baseline_greedy[i] != m.greedy_tokens[i]) {
                return "greedy token mismatch at offset " + std::to_string(i);
            }
        }
    }
    return {};
}

std::vector<std::vector<double>> build_tp_shard_candidates(
    const std::vector<double>& base_weights,
    uint32_t world_size) {
    std::vector<std::vector<double>> out;
    if (world_size < 2u) {
        return out;
    }

    auto normalize = [&](std::vector<double> w) -> std::vector<double> {
        double sum = 0.0;
        for (double& x : w) {
            x = std::clamp(x, 0.15, 0.85);
            sum += x;
        }
        if (sum > 0.0) {
            for (double& x : w) x /= sum;
        }
        return w;
    };

    std::vector<double> base = base_weights;
    if (base.size() != world_size) {
        base.assign(world_size, 1.0 / static_cast<double>(world_size));
    } else {
        base = normalize(base);
    }

    // Uniform 1/N
    out.push_back(std::vector<double>(world_size, 1.0 / static_cast<double>(world_size)));

    // +5% and -5% rank-0 perturbations distributed across remaining ranks
    for (double delta : {0.05, -0.05}) {
        std::vector<double> pert = base;
        pert[0] += delta;
        const double rest_delta = -delta / static_cast<double>(world_size - 1u);
        for (uint32_t r = 1u; r < world_size; ++r) {
            pert[r] += rest_delta;
        }
        out.push_back(normalize(std::move(pert)));
    }
    return out;
}

} // namespace

bool AutoTuneCandidate::operator==(const AutoTuneCandidate& o) const noexcept {
    if (draft_n_max != o.draft_n_max ||
        suffix_lookup_depth != o.suffix_lookup_depth ||
        gemm_split_k != o.gemm_split_k ||
        tp_q8_prefill_threshold != o.tp_q8_prefill_threshold ||
        tp_draft_shard != o.tp_draft_shard ||
        !approx_eq(tree_alpha, o.tree_alpha) ||
        !approx_eq(tree_min_p, o.tree_min_p) ||
        shard_weights.size() != o.shard_weights.size()) {
        return false;
    }
    for (size_t i = 0u; i < shard_weights.size(); ++i) {
        if (!approx_eq(shard_weights[i], o.shard_weights[i])) {
            return false;
        }
    }
    return true;
}

std::string AutoTuneCandidate::compact_label() const {
    std::ostringstream oss;
    oss << std::fixed
        << "n=" << draft_n_max
        << " a=" << std::setprecision(2) << tree_alpha
        << " p=" << std::setprecision(3) << tree_min_p
        << " suf=" << suffix_lookup_depth
        << " sk=" << gemm_split_k;
    if (shard_weights.size() >= 2u) {
        oss << " q8tp=" << tp_q8_prefill_threshold;
        oss << " tdraft=" << (tp_draft_shard ? "on" : "off");
        oss << " tp=[";
        for (size_t i = 0u; i < shard_weights.size(); ++i) {
            if (i > 0u) oss << ',';
            oss << std::setprecision(2) << shard_weights[i];
        }
        oss << ']';
    }
    return oss.str();
}

core::TunedProfile build_tuned_profile(
    const AutoTuneConfig& cfg,
    const AutoTuneEvalRecord& baseline,
    const AutoTuneEvalRecord& winner) {
    core::TunedProfile prof{};
    prof.hardware_signature  = cfg.hardware_signature;
    prof.model_header_hash   = cfg.model_header_hash;
    prof.drafter_header_hash = cfg.drafter_header_hash;
    prof.model_name          = cfg.model_name;
    prof.gemm_split_k        = winner.candidate.gemm_split_k;
    if (cfg.has_drafter) {
        prof.draft_n_max = winner.candidate.draft_n_max;
        prof.tree_alpha  = winner.candidate.tree_alpha;
        prof.tree_min_p  = winner.candidate.tree_min_p;
    }
    if (cfg.has_suffix_drafter) {
        prof.suffix_lookup_depth = winner.candidate.suffix_lookup_depth;
    }
    if (cfg.world_size >= 2u) {
        prof.tp_q8_prefill_threshold = winner.candidate.tp_q8_prefill_threshold;
        if (cfg.has_drafter && cfg.drafter_n_layers >= core::kTpDraftShardMinLayers) {
            prof.tp_draft_shard = winner.candidate.tp_draft_shard;
        }
        if (winner.candidate.shard_weights.size() == cfg.world_size) {
            prof.shard_weights = winner.candidate.shard_weights;
        }
    }
    prof.baseline_decode_tps = baseline.metrics.decode_tok_s;
    prof.tuned_decode_tps    = winner.metrics.decode_tok_s;
    prof.speedup_pct =
        (baseline.metrics.decode_tok_s > 0.0)
            ? ((winner.metrics.decode_tok_s - baseline.metrics.decode_tok_s) / baseline.metrics.decode_tok_s) * 100.0
            : 0.0;
    return prof;
}

core::Result<AutoTuneReport> run_auto_tune(
    const AutoTuneConfig& cfg,
    const AutoTuneEvalFn& evaluator,
    const core::IFileSystem* fs) {
    if (!evaluator) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "run_auto_tune: null evaluator");
    }

    AutoTuneReport report{};
    report.hardware_signature  = cfg.hardware_signature;
    report.model_header_hash   = cfg.model_header_hash;
    report.drafter_header_hash = cfg.drafter_header_hash;
    report.profile_key         = core::compute_tuned_profile_key(
        cfg.hardware_signature, cfg.model_header_hash, cfg.drafter_header_hash);
    report.disk_reloads        = 0u;

    std::vector<AutoTuneCandidate> evaluated;
    std::vector<AutoTuneEvalRecord> records;
    std::vector<int32_t> baseline_greedy;

    auto already_evaluated = [&](const AutoTuneCandidate& c) -> bool {
        return std::find(evaluated.begin(), evaluated.end(), c) != evaluated.end();
    };

    auto eval_one = [&](std::string_view axis, const AutoTuneCandidate& cand, bool is_baseline) -> AutoTuneEvalRecord {
        evaluated.push_back(cand);
        AutoTuneEvalRecord rec{};
        rec.trial_index = static_cast<uint32_t>(records.size());
        rec.phase_axis  = std::string(axis);
        rec.candidate   = cand;
        rec.metrics     = evaluator(cand);
        ++report.trials_evaluated;

        const std::string err = check_candidate_sanity(
            rec.metrics, is_baseline ? std::vector<int32_t>{} : baseline_greedy, cfg.max_vram_bytes);
        if (err.empty()) {
            rec.accepted = true;
            if (is_baseline) {
                baseline_greedy = rec.metrics.greedy_tokens;
            }
        } else {
            rec.accepted      = false;
            rec.reject_reason = err;
            ++report.trials_rejected;
        }
        records.push_back(rec);
        return rec;
    };

    // 1. Evaluate baseline configuration first
    AutoTuneCandidate base_cand = cfg.baseline;
    if (cfg.world_size >= 2u && base_cand.shard_weights.size() != cfg.world_size) {
        base_cand.shard_weights.assign(cfg.world_size, 1.0 / static_cast<double>(cfg.world_size));
    }
    AutoTuneEvalRecord base_rec = eval_one("baseline", base_cand, /*is_baseline=*/true);
    if (!base_rec.accepted) {
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "auto-tune baseline failed sanity check: " + base_rec.reject_reason);
    }
    report.baseline = base_rec;
    AutoTuneEvalRecord best = base_rec;

    auto is_better = [](const AutoTuneEvalRecord& a, const AutoTuneEvalRecord& b) noexcept -> bool {
        if (!a.accepted) return false;
        if (a.metrics.decode_tok_s > b.metrics.decode_tok_s * 1.0001) {
            return true;
        }
        if (std::abs(a.metrics.decode_tok_s - b.metrics.decode_tok_s) <= b.metrics.decode_tok_s * 0.0001) {
            const double p50_tol = std::max(1e-6, std::abs(b.metrics.p50_ms) * 0.0001);
            if (std::abs(a.metrics.p50_ms - b.metrics.p50_ms) > p50_tol) {
                return a.metrics.p50_ms < b.metrics.p50_ms;
            }
            return a.metrics.ttft_ms < b.metrics.ttft_ms;
        }
        return false;
    };

    // Generic coordinate-descent sweep helper with deduplication & smart pruning
    auto sweep_axis = [&](std::string_view axis, const std::vector<AutoTuneCandidate>& candidates) {
        uint32_t bad_streak = 0u;
        for (size_t i = 0u; i < candidates.size(); ++i) {
            const auto& cand = candidates[i];
            if (already_evaluated(cand)) {
                continue;
            }
            const auto rec = eval_one(axis, cand, /*is_baseline=*/false);
            if (is_better(rec, best)) {
                best       = rec;
                bad_streak = 0u;
            } else if (rec.accepted) {
                const bool severe_drop =
                    best.metrics.decode_tok_s > 0.0 &&
                    rec.metrics.decode_tok_s < best.metrics.decode_tok_s * (1.0 - cfg.prune_drop_threshold);
                if (severe_drop) {
                    ++bad_streak;
                    // Prune remaining tail of this axis after a severely degraded probe
                    if (bad_streak >= 1u && i + 1u < candidates.size()) {
                        for (size_t j = i + 1u; j < candidates.size(); ++j) {
                            if (!already_evaluated(candidates[j])) {
                                AutoTuneEvalRecord prec{};
                                prec.trial_index   = static_cast<uint32_t>(records.size());
                                prec.phase_axis    = std::string(axis);
                                prec.candidate     = candidates[j];
                                prec.accepted      = false;
                                prec.pruned        = true;
                                prec.reject_reason = "pruned (throughput drop > threshold)";
                                records.push_back(std::move(prec));
                                ++report.trials_pruned;
                            }
                        }
                        break;
                    }
                }
            }
        }
    };

    // 2. Axis 1: Kernel split-K override {0, 1, 2, 4}
    {
        const std::vector<int32_t> grid = !cfg.grid_gemm_split_k.empty()
                                              ? cfg.grid_gemm_split_k
                                              : (cfg.quick_mode ? std::vector<int32_t>{0, 1, 2}
                                                                : std::vector<int32_t>{0, 1, 2, 4});
        std::vector<AutoTuneCandidate> cands;
        for (int32_t sk : grid) {
            auto c = best.candidate;
            c.gemm_split_k = sk;
            cands.push_back(std::move(c));
        }
        sweep_axis("gemm_split_k", cands);
    }

    // 3. Axes 2..4: Speculative decoding knobs (when drafter active)
    if (cfg.has_drafter) {
        {
            const std::vector<int32_t> grid = !cfg.grid_draft_n_max.empty()
                                                  ? cfg.grid_draft_n_max
                                                  : (cfg.quick_mode ? std::vector<int32_t>{4, 7, 15}
                                                                    : std::vector<int32_t>{4, 7, 11, 15});
            std::vector<AutoTuneCandidate> cands;
            for (int32_t n : grid) {
                auto c = best.candidate;
                c.draft_n_max = n;
                cands.push_back(std::move(c));
            }
            sweep_axis("draft_n_max", cands);
        }
        {
            const std::vector<double> grid = !cfg.grid_tree_alpha.empty()
                                                 ? cfg.grid_tree_alpha
                                                 : std::vector<double>{0.5, 0.7, 1.0};
            std::vector<AutoTuneCandidate> cands;
            for (double a : grid) {
                auto c = best.candidate;
                c.tree_alpha = a;
                cands.push_back(std::move(c));
            }
            sweep_axis("tree_alpha", cands);
        }
        {
            const std::vector<double> grid = !cfg.grid_tree_min_p.empty()
                                                 ? cfg.grid_tree_min_p
                                                 : (cfg.quick_mode ? std::vector<double>{0.0, 0.02, 0.05}
                                                                   : std::vector<double>{0.0, 0.01, 0.02, 0.05});
            std::vector<AutoTuneCandidate> cands;
            for (double mp : grid) {
                auto c = best.candidate;
                c.tree_min_p = mp;
                cands.push_back(std::move(c));
            }
            sweep_axis("tree_min_p", cands);
        }
    }

    // 4. Axis 5: Suffix lookup depth (when suffix drafter active)
    if (cfg.has_suffix_drafter) {
        const std::vector<int32_t> grid = !cfg.grid_suffix_depth.empty()
                                              ? cfg.grid_suffix_depth
                                              : (cfg.quick_mode ? std::vector<int32_t>{0, 8, 12}
                                                                : std::vector<int32_t>{0, 4, 8, 12});
        std::vector<AutoTuneCandidate> cands;
        for (int32_t d : grid) {
            auto c = best.candidate;
            c.suffix_lookup_depth = d;
            cands.push_back(std::move(c));
        }
        sweep_axis("suffix_depth", cands);
    }

    // 5. Axis 6: Asymmetric N-GPU TP shard balance & Q8 prefill AllReduce threshold (when world_size >= 2)
    if (cfg.world_size >= 2u) {
        const auto shard_grid = build_tp_shard_candidates(best.candidate.shard_weights, cfg.world_size);
        std::vector<AutoTuneCandidate> cands;
        for (const auto& sw : shard_grid) {
            auto c = best.candidate;
            c.shard_weights = sw;
            cands.push_back(std::move(c));
        }
        sweep_axis("tp_shard_balance", cands);

        const std::vector<int32_t> q8_grid = !cfg.grid_tp_q8_prefill_threshold.empty()
                                                 ? cfg.grid_tp_q8_prefill_threshold
                                                 : (cfg.quick_mode ? std::vector<int32_t>{0, 64, 128}
                                                                   : std::vector<int32_t>{0, 64, 128, 256});
        std::vector<AutoTuneCandidate> q8_cands;
        for (int32_t thresh : q8_grid) {
            auto c = best.candidate;
            c.tp_q8_prefill_threshold = thresh;
            q8_cands.push_back(std::move(c));
        }
        sweep_axis("tp_q8_prefill_threshold", q8_cands);

        if (cfg.has_drafter && cfg.drafter_n_layers >= core::kTpDraftShardMinLayers) {
            const std::vector<bool> td_grid = !cfg.grid_tp_draft_shard.empty()
                                                  ? cfg.grid_tp_draft_shard
                                                  : std::vector<bool>{false, true};
            std::vector<AutoTuneCandidate> td_cands;
            for (bool sh : td_grid) {
                auto c = best.candidate;
                c.tp_draft_shard = sh;
                td_cands.push_back(std::move(c));
            }
            sweep_axis("tp_draft_shard", td_cands);
        }
    }

    // Compute per-trial speedup vs baseline and sort ranked report
    const double base_tps = std::max(1e-9, report.baseline.metrics.decode_tok_s);
    for (auto& rec : records) {
        if (rec.accepted) {
            rec.speedup_pct = ((rec.metrics.decode_tok_s - base_tps) / base_tps) * 100.0;
        }
    }
    best.speedup_pct   = ((best.metrics.decode_tok_s - base_tps) / base_tps) * 100.0;
    report.winner      = best;
    report.speedup_pct = best.speedup_pct;

    report.ranked_trials = std::move(records);
    std::stable_sort(report.ranked_trials.begin(), report.ranked_trials.end(),
                     [](const AutoTuneEvalRecord& a, const AutoTuneEvalRecord& b) {
                         if (a.accepted != b.accepted) return a.accepted > b.accepted;
                         if (a.accepted) {
                             if (std::abs(a.metrics.decode_tok_s - b.metrics.decode_tok_s) > 1e-6) {
                                 return a.metrics.decode_tok_s > b.metrics.decode_tok_s;
                             }
                             if (std::abs(a.metrics.p50_ms - b.metrics.p50_ms) > 1e-6) {
                                 return a.metrics.p50_ms < b.metrics.p50_ms;
                             }
                             return a.metrics.ttft_ms < b.metrics.ttft_ms;
                         }
                         return a.trial_index < b.trial_index;
                     });

    // 6. Build and persist TunedProfile for Autopilot auto-load
    report.profile = build_tuned_profile(cfg, report.baseline, report.winner);
    if (!cfg.config_dir.empty()) {
        const auto out_path = core::tuned_profile_path(
            cfg.config_dir, cfg.hardware_signature, cfg.model_header_hash, cfg.drafter_header_hash);
        if (auto st = core::save_tuned_profile(out_path, report.profile, fs); !st.ok()) {
            return st;
        }
        report.saved_profile_path = out_path;
    }

    return report;
}

std::string format_auto_tune_report_text(const AutoTuneReport& r) {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "=== Valinor Native Live Auto-Tuner Report ===\n";
    oss << "Profile Key:  " << r.profile_key << "\n";
    oss << "Disk Reloads: " << r.disk_reloads
        << " | Evaluated: " << r.trials_evaluated
        << " | Pruned: " << r.trials_pruned
        << " | Rejected: " << r.trials_rejected << "\n";
    oss << "Baseline:     " << std::setprecision(1) << r.baseline.metrics.decode_tok_s
        << " tok/s (p50=" << std::setprecision(2) << r.baseline.metrics.p50_ms
        << " ms, p99=" << r.baseline.metrics.p99_ms
        << " ms, TTFT=" << r.baseline.metrics.ttft_ms
        << " ms, tok/upd=" << r.baseline.metrics.tok_per_update
        << ") [" << r.baseline.candidate.compact_label() << "]\n";
    oss << "Winner:       " << std::setprecision(1) << r.winner.metrics.decode_tok_s
        << " tok/s (p50=" << std::setprecision(2) << r.winner.metrics.p50_ms
        << " ms, p99=" << r.winner.metrics.p99_ms
        << " ms, TTFT=" << r.winner.metrics.ttft_ms
        << " ms, tok/upd=" << r.winner.metrics.tok_per_update
        << ", " << std::showpos << std::setprecision(1) << r.speedup_pct << std::noshowpos
        << "%) [" << r.winner.candidate.compact_label() << "]\n";
    if (!r.saved_profile_path.empty()) {
        oss << "Saved Profile:" << " " << r.saved_profile_path.string() << "\n";
    }
    oss << "\nRanked Candidates:\n";
    oss << "Rank Axis              tok/s  Speedup  tok/upd   p50(ms)   p99(ms)  TTFT(ms) Status / Config\n";
    oss << "---- --------------- ------- -------- -------- --------- --------- --------- ----------------------------------\n";
    uint32_t rank = 1u;
    for (const auto& t : r.ranked_trials) {
        oss << std::right << std::setw(4) << rank++ << ' '
            << std::left << std::setw(15) << t.phase_axis << ' '
            << std::right << std::setw(7) << std::setprecision(1) << t.metrics.decode_tok_s << ' '
            << std::setw(7) << std::showpos << std::setprecision(1) << t.speedup_pct << std::noshowpos << "% "
            << std::setw(8) << std::setprecision(2) << t.metrics.tok_per_update << ' '
            << std::setw(9) << std::setprecision(2) << t.metrics.p50_ms << ' '
            << std::setw(9) << std::setprecision(2) << t.metrics.p99_ms << ' '
            << std::setw(9) << std::setprecision(2) << t.metrics.ttft_ms << ' ';
        if (t.accepted) {
            oss << "OK     " << t.candidate.compact_label();
        } else if (t.pruned) {
            oss << "PRUNED (" << t.reject_reason << ") " << t.candidate.compact_label();
        } else {
            oss << "REJECT (" << t.reject_reason << ") " << t.candidate.compact_label();
        }
        oss << "\n";
    }
    return oss.str();
}

std::string auto_tune_report_to_json(const AutoTuneReport& r) {
    nlohmann::json j;
    j["hardware_signature"]  = r.hardware_signature;
    j["model_header_hash"]   = r.model_header_hash;
    j["drafter_header_hash"] = r.drafter_header_hash;
    j["profile_key"]         = r.profile_key;
    j["saved_profile_path"]  = r.saved_profile_path.string();
    j["disk_reloads"]        = r.disk_reloads;
    j["trials_evaluated"]    = r.trials_evaluated;
    j["trials_pruned"]       = r.trials_pruned;
    j["trials_rejected"]     = r.trials_rejected;
    j["speedup_pct"]         = r.speedup_pct;

    auto encode_rec = [](const AutoTuneEvalRecord& t) -> nlohmann::json {
        return {
            {"trial_index", t.trial_index},
            {"axis", t.phase_axis},
            {"accepted", t.accepted},
            {"pruned", t.pruned},
            {"reject_reason", t.reject_reason},
            {"speedup_pct", t.speedup_pct},
            {"decode_tok_s", t.metrics.decode_tok_s},
            {"tok_per_update", t.metrics.tok_per_update},
            {"p50_ms", t.metrics.p50_ms},
            {"p99_ms", t.metrics.p99_ms},
            {"ttft_ms", t.metrics.ttft_ms},
            {"candidate", {
                {"draft_n_max", t.candidate.draft_n_max},
                {"tree_alpha", t.candidate.tree_alpha},
                {"tree_min_p", t.candidate.tree_min_p},
                {"suffix_lookup_depth", t.candidate.suffix_lookup_depth},
                {"gemm_split_k", t.candidate.gemm_split_k},
                {"tp_q8_prefill_threshold", t.candidate.tp_q8_prefill_threshold},
                {"tp_draft_shard", t.candidate.tp_draft_shard},
                {"shard_weights", t.candidate.shard_weights},
            }},
        };
    };

    j["baseline"] = encode_rec(r.baseline);
    j["winner"]   = encode_rec(r.winner);
    nlohmann::json trials = nlohmann::json::array();
    for (const auto& t : r.ranked_trials) {
        trials.push_back(encode_rec(t));
    }
    j["ranked_trials"] = std::move(trials);
    return j.dump(2);
}

} // namespace valinor::engine::bench
