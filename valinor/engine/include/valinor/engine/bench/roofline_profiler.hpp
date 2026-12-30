#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::engine::bench {

// ---------------------------------------------------------------------------
// RooflineProfiler — Lightweight Per-Phase Live GPU/Host Roofline Profiler
//   - Canonical phases: GEMM, Attention, Norm, TP_P2P, Draft, Sample, Other
//   - ZERO overhead when disabled (single relaxed atomic load, 0 event records)
//   - Pre-allocated move-only HipEvent pair pool when enabled (zero mid-loop alloc)
//   - Bounded sample ring per phase for exact min/max and accurate p50/p99
// ---------------------------------------------------------------------------
enum class Phase : uint8_t {
    Gemm      = 0,
    Attention = 1,
    Norm      = 2,
    TpP2p     = 3,
    Draft     = 4,
    Sample    = 5,
    Other     = 6,
    LmHead    = 7,
    Count     = 8,
};

inline constexpr size_t kPhaseCount = static_cast<size_t>(Phase::Count);

[[nodiscard]] std::string_view phase_name(Phase phase) noexcept;

struct PhaseStats {
    Phase    phase             = Phase::Other;
    uint64_t calls             = 0u;
    double   total_ms          = 0.0;
    double   min_ms            = 0.0;
    double   p50_ms            = 0.0;
    double   p99_ms            = 0.0;
    double   max_ms            = 0.0;
    uint64_t theoretical_bytes = 0u;
    double   achieved_gbps     = 0.0;
    double   roofline_pct      = 0.0;
    double   share_pct         = 0.0;
};

struct RooflineSnapshot {
    bool                                enabled                 = false;
    double                              peak_gddr_gbps          = 0.0;
    double                              total_ms                = 0.0;
    uint64_t                            total_theoretical_bytes = 0u;
    double                              overall_achieved_gbps   = 0.0;
    double                              overall_roofline_pct    = 0.0;
    std::array<PhaseStats, kPhaseCount> phases{};
};

class RooflineProfiler {
public:
    static constexpr size_t kMaxStoredSamplesPerPhase = 4096u;
    static constexpr size_t kDefaultGpuEventPoolSize  = 1024u;

    RooflineProfiler() = default;
    ~RooflineProfiler() = default;

    RooflineProfiler(const RooflineProfiler&) = delete;
    RooflineProfiler& operator=(const RooflineProfiler&) = delete;

    // Zero-overhead toggle (relaxed atomic)
    void set_enabled(bool enabled) noexcept {
        enabled_.store(enabled, std::memory_order_relaxed);
    }

    [[nodiscard]] bool is_enabled() const noexcept {
        return enabled_.load(std::memory_order_relaxed);
    }

    void set_peak_gddr_gbps(double peak_gbps) noexcept {
        peak_gddr_gbps_.store(peak_gbps > 0.0 ? peak_gbps : 0.0, std::memory_order_relaxed);
    }

    [[nodiscard]] double peak_gddr_gbps() const noexcept {
        return peak_gddr_gbps_.load(std::memory_order_relaxed);
    }

    // Clears accumulated counters/samples without freeing pre-allocated GPU event pairs.
    void reset() noexcept;

    // Pure-C++ sample recording (thread-safe, O(1) bounded memory).
    void record_sample(Phase phase, double duration_ms, uint64_t theoretical_bytes = 0u);

    // Pre-allocates move-only HipEvent timing pairs outside HotLoopGuard.
    [[nodiscard]] core::Status reserve_gpu_events(
        size_t max_pairs = kDefaultGpuEventPoolSize,
        int device_id = -1);

    [[nodiscard]] size_t gpu_event_capacity() const noexcept { return event_pool_.size(); }
    [[nodiscard]] size_t pending_gpu_events() const noexcept { return pending_count_; }

    // Records a start/end timing event pair on `stream` if enabled and pool capacity remains.
    // Returns slot index >= 0 when active, or -1 when disabled/unavailable (zero overhead).
    [[nodiscard]] int32_t begin_gpu_phase(
        const runtime::HipStream& stream,
        Phase phase,
        uint64_t theoretical_bytes = 0u) noexcept;

    void end_gpu_phase(const runtime::HipStream& stream, int32_t slot) noexcept;

    // Reads elapsed times for all completed GPU event pairs since last flush.
    // Call after stream sync / mailbox wait. Resets pending event cursor to 0.
    void flush_gpu_events() noexcept;

    [[nodiscard]] RooflineSnapshot snapshot() const;
    [[nodiscard]] std::string      format_summary_text() const;
    [[nodiscard]] std::string      to_json() const;

    // RAII host-timer helper (zero overhead when disabled or profiler == nullptr).
    class ScopedHostPhase {
    public:
        ScopedHostPhase(
            RooflineProfiler* profiler,
            Phase phase,
            uint64_t theoretical_bytes = 0u) noexcept
            : profiler_(profiler),
              phase_(phase),
              bytes_(theoretical_bytes),
              active_(profiler != nullptr && profiler->is_enabled()) {
            if (active_) {
                start_ = std::chrono::steady_clock::now();
            }
        }

        ~ScopedHostPhase() noexcept {
            if (active_) {
                const auto end = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(end - start_).count();
                profiler_->record_sample(phase_, ms, bytes_);
            }
        }

        ScopedHostPhase(const ScopedHostPhase&) = delete;
        ScopedHostPhase& operator=(const ScopedHostPhase&) = delete;

    private:
        RooflineProfiler*                  profiler_ = nullptr;
        Phase                              phase_    = Phase::Other;
        uint64_t                           bytes_    = 0u;
        bool                               active_   = false;
        std::chrono::steady_clock::time_point start_{};
    };

    // RAII GPU-event helper (zero overhead when disabled or profiler == nullptr).
    class ScopedGpuPhase {
    public:
        ScopedGpuPhase(
            RooflineProfiler* profiler,
            const runtime::HipStream& stream,
            Phase phase,
            uint64_t theoretical_bytes = 0u) noexcept
            : profiler_(profiler), stream_(&stream) {
            if (profiler_ != nullptr && profiler_->is_enabled()) {
                slot_ = profiler_->begin_gpu_phase(stream, phase, theoretical_bytes);
            }
        }

        ~ScopedGpuPhase() noexcept {
            if (slot_ >= 0 && profiler_ != nullptr && stream_ != nullptr) {
                profiler_->end_gpu_phase(*stream_, slot_);
            }
        }

        ScopedGpuPhase(const ScopedGpuPhase&) = delete;
        ScopedGpuPhase& operator=(const ScopedGpuPhase&) = delete;

    private:
        RooflineProfiler*         profiler_ = nullptr;
        const runtime::HipStream* stream_   = nullptr;
        int32_t                   slot_     = -1;
    };

private:
    struct PhaseAccum {
        uint64_t            calls             = 0u;
        double              total_ms          = 0.0;
        double              min_ms            = 0.0;
        double              max_ms            = 0.0;
        uint64_t            theoretical_bytes = 0u;
        std::vector<double> samples_ms;
        size_t              ring_cursor       = 0u;
    };

    struct EventPair {
        runtime::HipEvent                     start;
        runtime::HipEvent                     end;
        std::chrono::steady_clock::time_point host_t0{};
        double                                host_ms           = -1.0;
        Phase                                 phase             = Phase::Other;
        uint64_t                              theoretical_bytes = 0u;
        bool                                  closed            = false;
    };

    std::atomic<bool>                    enabled_{false};
    std::atomic<double>                  peak_gddr_gbps_{0.0};
    mutable std::mutex                   mu_;
    std::array<PhaseAccum, kPhaseCount>  accum_{};
    std::vector<EventPair>               event_pool_;
    size_t                               pending_count_        = 0u;
    int                                  event_device_         = -1;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP && defined(_WIN32)
    double                               win_sync_overhead_ms_ = 0.0;
#endif
};

[[nodiscard]] double compute_percentile_ms(std::vector<double>& sorted_ms, double pct) noexcept;
[[nodiscard]] std::string format_roofline_text(const RooflineSnapshot& snap);
[[nodiscard]] std::string format_roofline_json(const RooflineSnapshot& snap);

} // namespace valinor::engine::bench
