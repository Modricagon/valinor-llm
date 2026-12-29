#pragma once

#include "valinor/core/autopilot.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace valinor::engine::runtime {

// ---------------------------------------------------------------------------
// Arbitrary N-GPU Cross-Generation WorldConfig (ADR-0005, ADR-0009)
// ---------------------------------------------------------------------------
struct RankDeviceInfo {
    uint32_t      rank               = 0;
    int           device_id          = 0;
    core::GpuArch arch               = core::GpuArch::Unknown;
    uint32_t      gfx_target_version = 0;
    uint64_t      vram_total_bytes   = 0;
    uint64_t      vram_free_bytes    = 0;
    uint64_t      vram_budget_bytes  = 0;
    double        bandwidth_gbps     = 0.0;
    double        shard_weight       = 1.0;
    bool          is_unified         = false;
    std::string   name;
    std::string   pci_bus_id;
};

struct WorldConfig {
    uint32_t                    rank             = 0;
    uint32_t                    world_size       = 1;
    bool                        same_gpu_virtual = false;
    std::vector<RankDeviceInfo> ranks;

    [[nodiscard]] bool                is_cross_gen() const noexcept;
    [[nodiscard]] core::Status        validate() const;
    [[nodiscard]] std::vector<double> shard_weights() const;

    [[nodiscard]] static WorldConfig single_gpu(
        int device_id = 0,
        core::GpuArch arch = core::GpuArch::Unknown);

    [[nodiscard]] static WorldConfig same_gpu_virtual_world(
        int device_id,
        uint32_t n_ranks,
        core::GpuArch arch = core::GpuArch::Unknown,
        std::span<const double> weights = {});

    [[nodiscard]] static core::Result<WorldConfig> from_autopilot_plan(
        const core::AutopilotPlan& plan);
};

// Filters HIP devices for multi-GPU TP: keeps M1-supported Wave32 GPUs and excludes
// small/integrated iGPUs whenever discrete GPUs are present (H2). When preserve_order
// is false, orders larger-VRAM / faster discrete GPUs first (Rank 0).
[[nodiscard]] std::vector<HipDeviceInfo> filter_tp_hip_devices(
    std::span<const HipDeviceInfo> hip_devices,
    bool preserve_order = false);

// Maps an AutopilotPlan's ordered ranks (honoring plan.ranks[r].rocm_ordinal, PCI bus ID,
// and sorted shard_weight) onto discovered HIP devices while excluding non-selected iGPUs (H2).
[[nodiscard]] core::Result<WorldConfig> build_world_config_from_plan_and_hip_devices(
    const core::AutopilotPlan& plan,
    std::span<const core::GpuDeviceInfo> probed_gpus,
    std::span<const HipDeviceInfo> hip_devices);

// ---------------------------------------------------------------------------
// Calibrated Asymmetric Row Sharding (Zone 1 Pure-C++)
// ---------------------------------------------------------------------------
struct ShardRange {
    uint64_t start = 0;
    uint64_t end   = 0;

    [[nodiscard]] uint64_t count() const noexcept { return end > start ? (end - start) : 0; }
    [[nodiscard]] bool     empty() const noexcept { return end <= start; }
    [[nodiscard]] bool     operator==(const ShardRange& other) const noexcept {
        return start == other.start && end == other.end;
    }
};

[[nodiscard]] core::Result<std::vector<ShardRange>> compute_calibrated_shards(
    uint64_t total_rows,
    uint64_t tile_align,
    std::span<const double> rank_weights);

// ---------------------------------------------------------------------------
// GQA KV-Head Mapping & Replication for Arbitrary N GPUs (Zone 1 Pure-C++)
// ---------------------------------------------------------------------------
struct RankKvHeadAssignment {
    uint32_t rank               = 0;
    uint32_t q_head_start       = 0;
    uint32_t q_head_count       = 0;
    uint32_t kv_head_start      = 0;
    uint32_t kv_head_count      = 0;
    uint32_t replication_factor = 1;
    bool     replicated         = false;
};

struct KvHeadMap {
    uint32_t                          n_head_q       = 0;
    uint32_t                          n_head_kv      = 0;
    uint32_t                          world_size     = 1;
    uint32_t                          gqa_ratio      = 1;
    bool                              any_replicated = false;
    std::vector<RankKvHeadAssignment> ranks;
};

[[nodiscard]] core::Result<KvHeadMap> compute_kv_head_mapping(
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t world_size);

// ---------------------------------------------------------------------------
// AllReduce Strategy Selection (Zone 1 Pure-C++)
// ---------------------------------------------------------------------------
enum class AllReduceStrategy : uint8_t {
    None                     = 0, // N == 1
    Bar1P2pDirect            = 1, // N == 2 with verified P2P
    P2pMeshOrRing            = 2, // N >= 3 with verified P2P
    CoherentHostGatherReduce = 3, // T <= 16 or P2P unavailable / cross-gen fallback
    CoherentHostTwoStage     = 4, // Large prefill fallback (T > 16)
};

[[nodiscard]] std::string_view allreduce_strategy_name(AllReduceStrategy s) noexcept;

[[nodiscard]] AllReduceStrategy select_allreduce_strategy(
    const WorldConfig& cfg,
    bool p2p_available,
    uint32_t n_tokens,
    bool allow_cross_gen_p2p = false) noexcept;

// ---------------------------------------------------------------------------
// Deterministic IEEE-754 FP16/FP32 & Symmetric Q8 Slab Reduction Helpers (Zone 1)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kTpQ8BlockSize = 32u;

struct TpQ8SlabLayout {
    uint64_t count         = 0;
    uint64_t n_blocks      = 0;
    uint64_t quants_offset = 0;
    uint64_t scales_offset = 0;
    uint64_t total_bytes   = 0;
};

[[nodiscard]] TpQ8SlabLayout compute_tp_q8_slab_layout(uint64_t count) noexcept;

[[nodiscard]] bool should_use_tp_q8_allreduce(
    uint32_t world_size,
    uint32_t n_tokens,
    uint32_t threshold) noexcept;

[[nodiscard]] float    fp16_bits_to_fp32(uint16_t h) noexcept;
[[nodiscard]] uint16_t fp32_to_fp16_bits(float f) noexcept;

void cpu_quantize_q8_slab(
    const float* src,
    int8_t* dst_q,
    uint16_t* dst_scales,
    size_t count) noexcept;

void cpu_dequantize_q8_slab(
    const int8_t* src_q,
    const uint16_t* src_scales,
    float* dst,
    size_t count) noexcept;

void cpu_allreduce_sum_q8_slabs(
    std::span<const int8_t* const> q_inputs,
    std::span<const uint16_t* const> scale_inputs,
    float* out,
    size_t count) noexcept;

void cpu_allreduce_sum_fp32(
    std::span<const float* const> inputs,
    float* out,
    size_t count) noexcept;

void cpu_allreduce_sum_fp16(
    std::span<const uint16_t* const> inputs,
    uint16_t* out,
    size_t count) noexcept;

// ---------------------------------------------------------------------------
// TpBarrier & TpWorkerPool — TSan-clean Generation-Counted Multi-Rank Sync
// ---------------------------------------------------------------------------
class TpBarrier {
public:
    explicit TpBarrier(uint32_t participant_count = 1) noexcept;

    TpBarrier(const TpBarrier&) = delete;
    TpBarrier& operator=(const TpBarrier&) = delete;

    void arrive_and_wait() noexcept;
    [[nodiscard]] uint32_t participant_count() const noexcept { return count_; }
    [[nodiscard]] uint64_t generation() const noexcept {
        return generation_.load(std::memory_order_acquire);
    }

private:
    uint32_t              count_ = 1;
    std::atomic<uint32_t> arrived_{0};
    std::atomic<uint64_t> generation_{0};
};

class TpWorkerPool {
public:
    explicit TpWorkerPool(uint32_t world_size = 1);
    ~TpWorkerPool();

    TpWorkerPool(const TpWorkerPool&) = delete;
    TpWorkerPool& operator=(const TpWorkerPool&) = delete;

    using RankTask = std::function<core::Status(uint32_t rank)>;

    [[nodiscard]] core::Status parallel_for_ranks(const RankTask& fn);

    [[nodiscard]] uint32_t world_size() const noexcept { return world_size_; }
    [[nodiscard]] size_t   worker_thread_count() const noexcept { return workers_.size(); }

private:
    void worker_loop(uint32_t rank);

    uint32_t                      world_size_ = 1;
    std::vector<std::thread>      workers_;
    std::mutex                    dispatch_mu_;
    std::condition_variable       dispatch_cv_;
    std::atomic<uint64_t>         dispatch_epoch_{0};
    std::atomic<bool>             stop_{false};
    std::atomic<const RankTask*>  active_task_{nullptr};
    std::atomic<uint32_t>         sleeping_workers_{0};
    std::vector<core::Status>     rank_statuses_;
    TpBarrier                     complete_barrier_;
};

// ---------------------------------------------------------------------------
// TpWorld — Multi-Rank GPU Runtime & Deterministic AllReduce
// ---------------------------------------------------------------------------
struct TpWorldOptions {
    size_t max_allreduce_bytes = 4ULL * 1024 * 1024; // 4 MiB per-rank staging slab
    bool   enable_p2p          = true;
    bool   allow_cross_gen_p2p = false;
};

struct TpAllReduceStats {
    uint64_t calls_total         = 0;
    uint64_t calls_p2p           = 0;
    uint64_t calls_coherent_host = 0;
    uint64_t calls_q8            = 0;
    uint64_t total_elements      = 0;
};

class TpWorld {
public:
    TpWorld() noexcept = default;
    ~TpWorld() = default;

    TpWorld(const TpWorld&) = delete;
    TpWorld& operator=(const TpWorld&) = delete;
    TpWorld(TpWorld&&) noexcept = default;
    TpWorld& operator=(TpWorld&&) noexcept = default;

    [[nodiscard]] static core::Result<TpWorld> create(
        const WorldConfig& config,
        const TpWorldOptions& options = {});

    [[nodiscard]] core::Status parallel_for_ranks(const TpWorkerPool::RankTask& fn);

    [[nodiscard]] core::Status allreduce_sum_fp32(
        std::span<float* const> rank_dev_ptrs,
        size_t count,
        uint32_t n_tokens = 1);

    [[nodiscard]] core::Status allreduce_sum_fp16(
        std::span<uint16_t* const> rank_dev_ptrs,
        size_t count,
        uint32_t n_tokens = 1);

    [[nodiscard]] core::Status allreduce_sum_q8(
        std::span<float* const> rank_dev_ptrs,
        size_t count,
        uint32_t n_tokens = 1);

    [[nodiscard]] core::Status synchronize_all();

    [[nodiscard]] const WorldConfig&      config() const noexcept { return config_; }
    [[nodiscard]] uint32_t                world_size() const noexcept { return config_.world_size; }
    [[nodiscard]] bool                    p2p_available() const noexcept { return p2p_available_; }
    [[nodiscard]] core::GpuArch           rank_arch(uint32_t rank) const noexcept;
    [[nodiscard]] HipStream&              stream(uint32_t rank);
    [[nodiscard]] const HipStream&        stream(uint32_t rank) const;
    [[nodiscard]] AllReduceStrategy       select_strategy(uint32_t n_tokens) const noexcept;
    [[nodiscard]] TpAllReduceStats        allreduce_stats() const noexcept { return stats_; }
    void                                  record_fused_p2p_allreduce(
        uint64_t calls,
        uint64_t elems,
        bool is_q8 = false) noexcept {
        stats_.calls_total    += calls;
        stats_.calls_p2p      += calls;
        if (is_q8) {
            stats_.calls_q8   += calls;
        }
        stats_.total_elements += elems;
    }
    [[nodiscard]] size_t                  staging_slot_bytes() const noexcept { return staging_slot_bytes_; }

private:
    WorldConfig                   config_{};
    TpWorldOptions                options_{};
    bool                          p2p_available_    = false;
    size_t                        staging_slot_bytes_ = 0;
    std::unique_ptr<TpWorkerPool> pool_;
    std::vector<HipStream>        streams_;
    std::vector<HipEvent>         ready_events_;
    std::vector<HipEvent>         done_events_;
    std::vector<HipDeviceBuffer>  p2p_scratch_;
    HipPinnedBuffer               host_staging_;
    HipPinnedBuffer               peer_ptr_table_;
    TpAllReduceStats              stats_{};
};

// Internal GPU kernel launchers implemented in tp_runtime_kernels.hip (VALINOR_HAS_HIP == 1)
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
namespace detail {

[[nodiscard]] core::Status launch_tp_allreduce_sum_f32(
    const float* const* peer_ptrs_dev,
    uint32_t world_size,
    float* out_dev,
    uint32_t count,
    const HipStream& stream);

[[nodiscard]] core::Status launch_tp_allreduce_sum_f16(
    const uint16_t* const* peer_ptrs_dev,
    uint32_t world_size,
    uint16_t* out_dev,
    uint32_t count,
    const HipStream& stream);

[[nodiscard]] core::Status launch_tp_q8_quantize(
    const float* src_f32_dev,
    int8_t* dst_q_dev,
    uint16_t* dst_scales_dev,
    uint32_t count,
    const HipStream& stream);

[[nodiscard]] core::Status launch_tp_allreduce_sum_q8_to_f32(
    const int8_t* const* peer_q_ptrs_dev,
    const uint16_t* const* peer_scale_ptrs_dev,
    uint32_t world_size,
    float* out_f32_dev,
    uint32_t count,
    const HipStream& stream);

[[nodiscard]] core::Status launch_mailbox_publish(
    void* mailbox_dev,
    uint64_t seq,
    uint32_t accepted_count,
    int32_t next_anchor_id,
    uint32_t flags,
    const int32_t* tokens_dev,
    const int32_t* slots_dev,
    const HipStream& stream);

} // namespace detail
#endif

} // namespace valinor::engine::runtime
