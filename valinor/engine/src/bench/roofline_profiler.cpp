#include "valinor/engine/bench/roofline_profiler.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace valinor::engine::bench {

namespace {

size_t phase_index(Phase p) noexcept {
    const size_t idx = static_cast<size_t>(p);
    return (idx < kPhaseCount) ? idx : static_cast<size_t>(Phase::Other);
}

double bytes_ms_to_gbps(uint64_t bytes, double total_ms) noexcept {
    if (bytes == 0u || total_ms <= 0.0 || !std::isfinite(total_ms)) {
        return 0.0;
    }
    // bytes / (total_ms * 1e-3 s) / 1e9 = bytes / (total_ms * 1e6)
    return static_cast<double>(bytes) / (total_ms * 1.0e6);
}

} // namespace

std::string_view phase_name(Phase phase) noexcept {
    switch (phase) {
        case Phase::Gemm:      return "GEMM";
        case Phase::Attention: return "Attention";
        case Phase::Norm:      return "Norm";
        case Phase::TpP2p:     return "TP_P2P";
        case Phase::Draft:     return "Draft";
        case Phase::Sample:    return "Sample";
        case Phase::Other:     return "Other";
        case Phase::LmHead:    return "LM_Head";
        case Phase::Count:     break;
    }
    return "Other";
}

double compute_percentile_ms(std::vector<double>& sorted_ms, double pct) noexcept {
    if (sorted_ms.empty()) {
        return 0.0;
    }
    const double clamped = std::clamp(pct, 0.0, 100.0);
    const double pos     = (clamped / 100.0) * static_cast<double>(sorted_ms.size() - 1u);
    const size_t lo      = static_cast<size_t>(std::floor(pos));
    const size_t hi      = static_cast<size_t>(std::ceil(pos));
    if (lo == hi) {
        return sorted_ms[lo];
    }
    const double frac = pos - static_cast<double>(lo);
    return sorted_ms[lo] * (1.0 - frac) + sorted_ms[hi] * frac;
}

void RooflineProfiler::reset() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& a : accum_) {
        a.calls             = 0u;
        a.total_ms          = 0.0;
        a.min_ms            = 0.0;
        a.max_ms            = 0.0;
        a.theoretical_bytes = 0u;
        a.samples_ms.clear();
        a.ring_cursor       = 0u;
    }
    pending_count_ = 0u;
}

void RooflineProfiler::record_sample(Phase phase, double duration_ms, uint64_t theoretical_bytes) {
    if (!std::isfinite(duration_ms) || duration_ms < 0.0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto& a = accum_[phase_index(phase)];
    if (a.calls == 0u) {
        a.min_ms = duration_ms;
        a.max_ms = duration_ms;
    } else {
        a.min_ms = std::min(a.min_ms, duration_ms);
        a.max_ms = std::max(a.max_ms, duration_ms);
    }
    ++a.calls;
    a.total_ms          += duration_ms;
    a.theoretical_bytes += theoretical_bytes;
    if (a.samples_ms.size() < kMaxStoredSamplesPerPhase) {
        a.samples_ms.push_back(duration_ms);
    } else {
        a.samples_ms[a.ring_cursor] = duration_ms;
        a.ring_cursor = (a.ring_cursor + 1u) % kMaxStoredSamplesPerPhase;
    }
}

core::Status RooflineProfiler::reserve_gpu_events(size_t max_pairs, int device_id) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (max_pairs == 0u) {
        return core::Status::Ok();
    }
    if (event_pool_.size() >= max_pairs && (device_id < 0 || event_device_ == device_id)) {
        return core::Status::Ok();
    }
    std::vector<EventPair> pool;
    pool.reserve(max_pairs);
    for (size_t i = 0u; i < max_pairs; ++i) {
        auto s = runtime::HipEvent::create(device_id, /*enable_timing=*/true);
        if (!s.ok()) {
            return s.status();
        }
        auto e = runtime::HipEvent::create(device_id, /*enable_timing=*/true);
        if (!e.ok()) {
            return e.status();
        }
        EventPair pair{};
        pair.start = std::move(s.value());
        pair.end   = std::move(e.value());
        pool.push_back(std::move(pair));
    }
    event_pool_    = std::move(pool);
    event_device_  = device_id;
    pending_count_ = 0u;
#if defined(_WIN32)
    // Calibrate Windows WDDM stream submit+sync overhead once outside hot loops
    // so steady_clock GPU-phase profiling avoids ROCm-on-Windows hipEventElapsedTime glitches.
    win_sync_overhead_ms_ = 0.0;
    {
        auto st_res  = runtime::HipStream::create(device_id);
        auto buf_res = runtime::HipDeviceBuffer::allocate(64u, device_id);
        if (st_res.ok() && buf_res.ok()) {
            auto& st  = st_res.value();
            auto& buf = buf_res.value();
            for (int w = 0; w < 5; ++w) {
                (void)buf.memset_async(0, 4u, st);
                (void)st.synchronize();
            }
            std::vector<double> ov;
            ov.reserve(15u);
            for (int it = 0; it < 15; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                (void)buf.memset_async(0, 4u, st);
                (void)st.synchronize();
                const auto t1 = std::chrono::steady_clock::now();
                ov.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ov.begin(), ov.end());
            win_sync_overhead_ms_ = std::clamp(compute_percentile_ms(ov, 50.0), 0.0, 0.080);
        }
    }
#endif
    return core::Status::Ok();
#else
    (void)max_pairs;
    event_device_ = device_id;
    return core::Status::Ok();
#endif
}

int32_t RooflineProfiler::begin_gpu_phase(
    const runtime::HipStream& stream,
    Phase phase,
    uint64_t theoretical_bytes) noexcept {
    if (!is_enabled()) {
        return -1;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || pending_count_ >= event_pool_.size()) {
        return -1;
    }
    const size_t slot = pending_count_;
    auto& pair = event_pool_[slot];
#if defined(_WIN32)
    (void)stream.synchronize();
    pair.host_t0           = std::chrono::steady_clock::now();
    pair.host_ms           = -1.0;
    pair.phase             = phase;
    pair.theoretical_bytes = theoretical_bytes;
    pair.closed            = false;
    ++pending_count_;
    return static_cast<int32_t>(slot);
#else
    if (!pair.start.valid() || !pair.end.valid()) {
        return -1;
    }
    if (!pair.start.record(stream).ok()) {
        return -1;
    }
    pair.phase             = phase;
    pair.theoretical_bytes = theoretical_bytes;
    pair.closed            = false;
    ++pending_count_;
    return static_cast<int32_t>(slot);
#endif
#else
    (void)stream;
    (void)phase;
    (void)theoretical_bytes;
    return -1;
#endif
}

void RooflineProfiler::end_gpu_phase(const runtime::HipStream& stream, int32_t slot) noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (slot < 0 || static_cast<size_t>(slot) >= pending_count_ || !stream.valid()) {
        return;
    }
    auto& pair = event_pool_[static_cast<size_t>(slot)];
#if defined(_WIN32)
    (void)stream.synchronize();
    const auto t1 = std::chrono::steady_clock::now();
    const double raw_ms = std::chrono::duration<double, std::milli>(t1 - pair.host_t0).count();
    pair.host_ms = std::max(0.0, raw_ms - win_sync_overhead_ms_);
    pair.closed  = true;
#else
    if (pair.end.record(stream).ok()) {
        pair.closed = true;
    }
#endif
#else
    (void)stream;
    (void)slot;
#endif
}

void RooflineProfiler::flush_gpu_events() noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (pending_count_ == 0u) {
        return;
    }
#if defined(_WIN32)
    for (size_t i = 0u; i < pending_count_; ++i) {
        auto& pair = event_pool_[i];
        if (!pair.closed) {
            continue;
        }
        if (std::isfinite(pair.host_ms) && pair.host_ms >= 0.0) {
            record_sample(pair.phase, pair.host_ms, pair.theoretical_bytes);
        }
        pair.host_ms = -1.0;
        pair.closed  = false;
    }
    pending_count_ = 0u;
#else
    // Synchronize the last closed end event once so all preceding pairs are ready.
    for (size_t i = pending_count_; i > 0u; --i) {
        auto& pair = event_pool_[i - 1u];
        if (pair.closed && pair.end.valid()) {
            (void)pair.end.synchronize();
            break;
        }
    }
    for (size_t i = 0u; i < pending_count_; ++i) {
        auto& pair = event_pool_[i];
        if (!pair.closed) {
            continue;
        }
        auto ms = runtime::HipEvent::elapsed_ms(pair.start, pair.end);
        if (ms.ok() && std::isfinite(ms.value()) && ms.value() >= 0.0f) {
            record_sample(pair.phase, static_cast<double>(ms.value()), pair.theoretical_bytes);
        }
        pair.closed = false;
    }
    pending_count_ = 0u;
#endif
#else
    pending_count_ = 0u;
#endif
}

RooflineSnapshot RooflineProfiler::snapshot() const {
    RooflineSnapshot snap{};
    snap.enabled        = is_enabled();
    snap.peak_gddr_gbps = peak_gddr_gbps();

    std::array<PhaseAccum, kPhaseCount> copy{};
    {
        std::lock_guard<std::mutex> lock(mu_);
        copy = accum_;
    }

    double total_ms = 0.0;
    uint64_t total_bytes = 0u;
    for (size_t i = 0u; i < kPhaseCount; ++i) {
        total_ms    += copy[i].total_ms;
        total_bytes += copy[i].theoretical_bytes;
    }
    snap.total_ms                = total_ms;
    snap.total_theoretical_bytes = total_bytes;
    snap.overall_achieved_gbps   = bytes_ms_to_gbps(total_bytes, total_ms);
    snap.overall_roofline_pct =
        (snap.peak_gddr_gbps > 0.0) ? (snap.overall_achieved_gbps / snap.peak_gddr_gbps) * 100.0 : 0.0;

    for (size_t i = 0u; i < kPhaseCount; ++i) {
        auto& ps             = snap.phases[i];
        ps.phase             = static_cast<Phase>(i);
        ps.calls             = copy[i].calls;
        ps.total_ms          = copy[i].total_ms;
        ps.min_ms            = copy[i].min_ms;
        ps.max_ms            = copy[i].max_ms;
        ps.theoretical_bytes = copy[i].theoretical_bytes;
        if (!copy[i].samples_ms.empty()) {
            std::sort(copy[i].samples_ms.begin(), copy[i].samples_ms.end());
            ps.p50_ms = compute_percentile_ms(copy[i].samples_ms, 50.0);
            ps.p99_ms = compute_percentile_ms(copy[i].samples_ms, 99.0);
        }
        ps.achieved_gbps = bytes_ms_to_gbps(ps.theoretical_bytes, ps.total_ms);
        ps.roofline_pct =
            (snap.peak_gddr_gbps > 0.0) ? (ps.achieved_gbps / snap.peak_gddr_gbps) * 100.0 : 0.0;
        ps.share_pct = (total_ms > 0.0) ? (ps.total_ms / total_ms) * 100.0 : 0.0;
    }

    return snap;
}

std::string format_roofline_text(const RooflineSnapshot& snap) {
    std::ostringstream oss;
    oss << "=== Valinor Live Roofline Profile ===\n";
    oss << std::fixed << std::setprecision(2);
    oss << "Enabled: " << (snap.enabled ? "yes" : "no")
        << " | Peak GDDR: " << snap.peak_gddr_gbps << " GB/s"
        << " | Total: " << snap.total_ms << " ms"
        << " | Achieved: " << snap.overall_achieved_gbps << " GB/s"
        << " (" << snap.overall_roofline_pct << "% roofline)\n";
    oss << "Phase        Calls   Total(ms)   Share%    Min(ms)    p50(ms)    p99(ms)    Max(ms)      GB/s   Roof%\n";
    oss << "---------- ------- ----------- -------- ---------- ---------- ---------- ---------- --------- -------\n";
    for (const auto& p : snap.phases) {
        if (p.calls == 0u) {
            continue;
        }
        oss << std::left << std::setw(10) << phase_name(p.phase) << ' '
            << std::right << std::setw(7) << p.calls << ' '
            << std::setw(11) << std::setprecision(3) << p.total_ms << ' '
            << std::setw(7) << std::setprecision(1) << p.share_pct << "% "
            << std::setw(10) << std::setprecision(3) << p.min_ms << ' '
            << std::setw(10) << std::setprecision(3) << p.p50_ms << ' '
            << std::setw(10) << std::setprecision(3) << p.p99_ms << ' '
            << std::setw(10) << std::setprecision(3) << p.max_ms << ' '
            << std::setw(9) << std::setprecision(1) << p.achieved_gbps << ' '
            << std::setw(6) << std::setprecision(1) << p.roofline_pct << "%\n";
    }
    return oss.str();
}

std::string format_roofline_json(const RooflineSnapshot& snap) {
    nlohmann::json j;
    j["enabled"]                 = snap.enabled;
    j["peak_gddr_gbps"]          = snap.peak_gddr_gbps;
    j["total_ms"]                = snap.total_ms;
    j["total_theoretical_bytes"] = snap.total_theoretical_bytes;
    j["overall_achieved_gbps"]   = snap.overall_achieved_gbps;
    j["overall_roofline_pct"]    = snap.overall_roofline_pct;

    nlohmann::json phases = nlohmann::json::object();
    for (const auto& p : snap.phases) {
        phases[std::string(phase_name(p.phase))] = {
            {"calls", p.calls},
            {"total_ms", p.total_ms},
            {"min_ms", p.min_ms},
            {"p50_ms", p.p50_ms},
            {"p99_ms", p.p99_ms},
            {"max_ms", p.max_ms},
            {"theoretical_bytes", p.theoretical_bytes},
            {"achieved_gbps", p.achieved_gbps},
            {"roofline_pct", p.roofline_pct},
            {"share_pct", p.share_pct},
        };
    }
    j["phases"] = std::move(phases);
    return j.dump();
}

std::string RooflineProfiler::format_summary_text() const {
    return format_roofline_text(snapshot());
}

std::string RooflineProfiler::to_json() const {
    return format_roofline_json(snapshot());
}

} // namespace valinor::engine::bench
