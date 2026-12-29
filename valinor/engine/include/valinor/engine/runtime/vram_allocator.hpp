#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace valinor::engine::runtime {

inline constexpr uint64_t kDefaultVramAlignment = 256;

enum class VramZoneId : uint8_t {
    StaticWeights     = 0,
    StateAndKv        = 1,
    ActivationScratch = 2,
    DynamicPool       = 3,
};

[[nodiscard]] std::string_view vram_zone_name(VramZoneId zone) noexcept;

enum class KvBackingMode : uint8_t {
    Vram             = 0,
    HostMappedSparse = 1, // --kv-host-sparse GPU-mapped pinned host backing
};

[[nodiscard]] std::string_view kv_backing_mode_name(KvBackingMode mode) noexcept;

enum class LeaseOwnerKind : uint8_t {
    MoeCache       = 0,
    DrafterWeights = 1,
    VisionEncoder  = 2,
    PrefillStaging = 3,
};

[[nodiscard]] std::string_view lease_owner_kind_name(LeaseOwnerKind kind) noexcept;

using LeaseId       = uint64_t;
using EvictCallback = std::function<void(LeaseId)>;
inline constexpr LeaseId kInvalidLeaseId = 0;

[[nodiscard]] bool is_power_of_two(uint64_t value) noexcept;
[[nodiscard]] std::optional<uint64_t> align_up_u64(uint64_t value, uint64_t alignment) noexcept;

// ---------------------------------------------------------------------------
// Zone 1 Pure-C++ Bump Sub-Allocator Ledger
// ---------------------------------------------------------------------------
struct ZoneUsage {
    uint64_t capacity_bytes   = 0;
    uint64_t used_bytes       = 0;
    uint64_t peak_bytes       = 0;
    uint64_t allocation_count = 0;
};

class BumpLedger {
public:
    explicit BumpLedger(uint64_t capacity_bytes = 0) noexcept
        : capacity_bytes_(capacity_bytes) {}

    [[nodiscard]] core::Result<uint64_t> allocate(
        uint64_t bytes,
        uint64_t align = kDefaultVramAlignment);

    [[nodiscard]] core::Status reset(uint64_t to_offset = 0);

    [[nodiscard]] uint64_t  capacity() const noexcept { return capacity_bytes_; }
    [[nodiscard]] uint64_t  used() const noexcept { return offset_; }
    [[nodiscard]] uint64_t  peak() const noexcept { return peak_; }
    [[nodiscard]] uint64_t  remaining() const noexcept { return capacity_bytes_ - offset_; }
    [[nodiscard]] uint64_t  allocation_count() const noexcept { return alloc_count_; }
    [[nodiscard]] ZoneUsage usage() const noexcept {
        return ZoneUsage{capacity_bytes_, offset_, peak_, alloc_count_};
    }

private:
    uint64_t capacity_bytes_ = 0;
    uint64_t offset_         = 0;
    uint64_t peak_           = 0;
    uint64_t alloc_count_    = 0;
};

// ---------------------------------------------------------------------------
// n_kv-Bucketed Prefill Scratch Planner (--ubatch-fit-nkv)
// ---------------------------------------------------------------------------
struct PrefillScratchConfig {
    uint64_t available_prefill_bytes = 0;
    uint64_t bytes_per_token_base    = 0; // FFN/QKV scratch per token
    uint64_t bytes_per_token_nkv     = 0; // Attention score scratch per (token * bucket_nkv)
    uint32_t min_ubatch              = 32;
    uint32_t max_ubatch              = 2048;
    uint32_t ubatch_step             = 32;
};

struct PrefillBucketSelection {
    uint32_t bucket_n_kv    = 0;
    uint32_t fitted_ubatch  = 0;
    uint64_t required_bytes = 0;
};

[[nodiscard]] uint32_t select_nkv_bucket(uint32_t n_kv) noexcept;
[[nodiscard]] core::Result<PrefillBucketSelection> fit_prefill_ubatch_for_nkv(
    const PrefillScratchConfig& cfg,
    uint32_t n_kv);

// Selects evenly interleaved overflow FFN layers in [1, n_layers - 1] (or all layers when
// overflow_count >= n_layers) so async ping-pong H2D DMA overlaps cleanly with VRAM compute.
[[nodiscard]] std::vector<bool> select_overflow_ffn_layers(
    uint32_t n_layers,
    uint32_t overflow_count);

// Constructs a calibrated PrefillScratchConfig for dense models under --ubatch-fit-nkv so short
// prompts run at full max_ubatch while ultra-long contexts (64K..1M) smoothly adapt micro-batch size.
[[nodiscard]] PrefillScratchConfig build_dense_prefill_scratch_config(
    uint32_t hidden_size,
    uint32_t q_dim_local,
    uint32_t kv_dim_local,
    uint32_t ffn_local,
    uint32_t n_head_q_local,
    uint32_t max_ubatch,
    uint64_t available_scratch_bytes = 0) noexcept;

// Dead-liveness aliased single-GPU dense prefill scratch layout (WP 1C.4):
//   - Region 0: residual_f32 (+ optional loop_entry_f32)
//   - Region 1: max(h_norm_f16, W_down FP8 activation scratch)
//   - Region 2: max(ffn_hidden_f16, [q, k, v, gate, attn_out] + Attention FP8 activation scratch)
//   - Region 3: max(sublayer_f32, SwiGLU FP8 activation scratch)
// Disjoint from decode_scratch (T <= 16) so the entire prefill_slab is 100% idle during decode
// and can be safely reused as fixed-address DENSE_HOST_STREAM decode Staging Slot 0!
struct DensePrefillSlabLayout {
    uint64_t residual_off           = 0;
    uint64_t loop_entry_off         = 0;
    uint64_t h_norm_off             = 0;
    uint64_t wdown_fp8_scratch_off  = 0;
    uint64_t wdown_fp8_scratch_b    = 0;
    uint64_t ffn_hidden_off         = 0;
    uint64_t q_off                  = 0;
    uint64_t k_off                  = 0;
    uint64_t v_off                  = 0;
    uint64_t gate_off               = 0;
    uint64_t attn_out_off           = 0;
    uint64_t attn_fp8_scratch_off   = 0;
    uint64_t attn_fp8_scratch_b     = 0;
    uint64_t sublayer_off           = 0;
    uint64_t swiglu_fp8_scratch_off = 0;
    uint64_t swiglu_fp8_scratch_b   = 0;
    uint64_t total_bytes            = 0;
};

[[nodiscard]] DensePrefillSlabLayout compute_dense_prefill_slab_layout(
    uint32_t max_batch_tokens,
    uint32_t hidden_size,
    uint32_t q_dim_local,
    uint32_t kv_dim_local,
    uint32_t ffn_local,
    bool needs_loop_entry_save = false) noexcept;

// Sub-layer / full-layer async H2D staging inside the unused upper tail of prefill_slab_dev_
// when DynamicPool is occupied (e.g. short prompts < spec_prefill_evict_tokens where DFlash2
// stays resident). Active prefill scratch for chunk T is tightly packed at [0, active_layout.total_bytes),
// leaving [stage_offset, slab_total_bytes) strictly disjoint and 256B-aligned for overflow FFN staging.
enum class PrefillTailStageMode : uint8_t {
    None           = 0,
    DownOnly       = 1,
    GateUpThenDown = 2,
    FullLayer      = 3,
};

[[nodiscard]] std::string_view prefill_tail_stage_mode_name(PrefillTailStageMode mode) noexcept;

struct PrefillSlabTailStagePlan {
    DensePrefillSlabLayout active_layout{};
    PrefillTailStageMode   mode           = PrefillTailStageMode::None;
    uint64_t               stage_offset   = 0;
    uint64_t               stage_capacity = 0;
};

[[nodiscard]] PrefillSlabTailStagePlan plan_prefill_slab_tail_staging(
    uint64_t slab_total_bytes,
    uint32_t T,
    uint32_t hidden_size,
    uint32_t q_dim_local,
    uint32_t kv_dim_local,
    uint32_t ffn_local,
    bool     needs_loop_entry_save,
    uint64_t gate_up_bytes,
    uint64_t down_bytes,
    uint64_t full_layer_bytes) noexcept;

// ---------------------------------------------------------------------------
// Zone 1 Pure-C++ DynamicPool Free-List & Priority/Eviction Ledger
// ---------------------------------------------------------------------------
struct LeaseRequest {
    LeaseOwnerKind owner_kind                 = LeaseOwnerKind::MoeCache;
    uint64_t       bytes                      = 0;
    uint64_t       align                      = kDefaultVramAlignment;
    int32_t        priority                   = 0;
    bool           evictable                  = true;
    bool           allow_same_priority_evict  = false;
    EvictCallback  on_evict;
};

struct LeaseAllocation {
    LeaseId        id     = kInvalidLeaseId;
    LeaseOwnerKind kind   = LeaseOwnerKind::MoeCache;
    uint64_t       offset = 0;
    uint64_t       size   = 0;
};

struct DynamicPoolStats {
    uint64_t capacity_bytes     = 0;
    uint64_t used_bytes         = 0;
    uint64_t peak_bytes         = 0;
    uint64_t free_bytes         = 0;
    uint64_t largest_free_block = 0;
    size_t   free_block_count   = 0;
    size_t   active_lease_count = 0;
    uint64_t eviction_count     = 0;
    uint64_t evicted_bytes      = 0;
};

class DynamicPoolLedger {
public:
    explicit DynamicPoolLedger(uint64_t capacity_bytes = 0);

    [[nodiscard]] core::Result<LeaseAllocation> try_lease(const LeaseRequest& request);
    bool                                        release(LeaseId id);
    size_t                                      evict_kind(LeaseOwnerKind kind);
    size_t                                      evict_all_evictable();
    bool                                        touch(LeaseId id);

    [[nodiscard]] bool             is_active(LeaseId id) const noexcept;
    [[nodiscard]] DynamicPoolStats stats() const noexcept;
    [[nodiscard]] bool             check_invariants() const noexcept;

private:
    struct FreeSpan {
        uint64_t offset = 0;
        uint64_t size   = 0;
    };

    struct LeaseRecord {
        LeaseId        id        = kInvalidLeaseId;
        LeaseOwnerKind kind      = LeaseOwnerKind::MoeCache;
        uint64_t       offset    = 0;
        uint64_t       size      = 0;
        int32_t        priority  = 0;
        uint64_t       lru_seq   = 0;
        bool           evictable = true;
        EvictCallback  on_evict;
    };

    std::optional<uint64_t> try_allocate_from_free_list(uint64_t bytes, uint64_t align);
    void                    return_span_and_coalesce(uint64_t offset, uint64_t size);
    void                    evict_record_unlocked(LeaseId id);

    uint64_t                                 capacity_bytes_ = 0;
    uint64_t                                 used_bytes_     = 0;
    uint64_t                                 peak_bytes_     = 0;
    uint64_t                                 eviction_count_ = 0;
    uint64_t                                 evicted_bytes_  = 0;
    uint64_t                                 next_lease_id_  = 1;
    uint64_t                                 next_lru_seq_   = 1;
    std::vector<FreeSpan>                    free_spans_;
    std::unordered_map<LeaseId, LeaseRecord> leases_;
};

// ---------------------------------------------------------------------------
// Move-Only DynamicLease RAII Handle (works with both Ledger & VramArena)
// ---------------------------------------------------------------------------
class DynamicLease {
public:
    DynamicLease() noexcept = default;
    DynamicLease(
        DynamicPoolLedger* ledger,
        LeaseId id,
        LeaseOwnerKind kind,
        void* ptr,
        uint64_t offset,
        uint64_t size) noexcept
        : ledger_(ledger),
          id_(id),
          kind_(kind),
          ptr_(ptr),
          offset_(offset),
          size_(size) {}

    ~DynamicLease() noexcept;

    DynamicLease(const DynamicLease&) = delete;
    DynamicLease& operator=(const DynamicLease&) = delete;
    DynamicLease(DynamicLease&& other) noexcept;
    DynamicLease& operator=(DynamicLease&& other) noexcept;

    void release() noexcept;
    bool touch() noexcept;

    [[nodiscard]] bool           active() const noexcept;
    [[nodiscard]] LeaseId        id() const noexcept { return id_; }
    [[nodiscard]] LeaseOwnerKind kind() const noexcept { return kind_; }
    [[nodiscard]] void*          data() const noexcept { return ptr_; }
    [[nodiscard]] uint64_t       offset() const noexcept { return offset_; }
    [[nodiscard]] uint64_t       size_bytes() const noexcept { return size_; }

    template <typename T>
    [[nodiscard]] T* as() const noexcept {
        return static_cast<T*>(ptr_);
    }

private:
    DynamicPoolLedger* ledger_ = nullptr;
    LeaseId            id_     = kInvalidLeaseId;
    LeaseOwnerKind     kind_   = LeaseOwnerKind::MoeCache;
    void*              ptr_    = nullptr;
    uint64_t           offset_ = 0;
    uint64_t           size_   = 0;
};

// ---------------------------------------------------------------------------
// 4-Zone VRAM Budget Planning & Telemetry (Zone 1 Pure-C++)
// ---------------------------------------------------------------------------
struct VramBudgetRequest {
    uint64_t      total_vram_bytes         = 0;
    uint64_t      vram_reserve_bytes       = 0;
    uint64_t      static_weights_bytes     = 0;
    uint64_t      state_and_kv_bytes       = 0;
    uint64_t      activation_scratch_bytes = 0;
    uint64_t      min_dynamic_pool_bytes   = 0;
    KvBackingMode kv_backing_mode          = KvBackingMode::Vram;
    uint64_t      host_sparse_kv_bytes     = 0;
    uint64_t      alignment                = kDefaultVramAlignment;
};

struct VramZoneBudget {
    uint64_t      static_weights_bytes     = 0;
    uint64_t      state_and_kv_bytes       = 0;
    uint64_t      activation_scratch_bytes = 0;
    uint64_t      dynamic_pool_bytes       = 0;
    KvBackingMode kv_backing_mode          = KvBackingMode::Vram;
    uint64_t      host_sparse_kv_bytes     = 0;
    uint64_t      alignment                = kDefaultVramAlignment;

    [[nodiscard]] uint64_t total_vram_bytes() const noexcept {
        return static_weights_bytes + state_and_kv_bytes +
               activation_scratch_bytes + dynamic_pool_bytes;
    }
};

class VramZonePlanner {
public:
    [[nodiscard]] static core::Result<VramZoneBudget> plan(const VramBudgetRequest& req);
};

struct VramTelemetry {
    ZoneUsage        static_weights{};
    ZoneUsage        state_and_kv{};
    ZoneUsage        activation_scratch{};
    ZoneUsage        host_sparse_kv{};
    DynamicPoolStats dynamic_pool{};
    uint64_t         decode_scratch_watermark  = 0;
    uint64_t         total_vram_capacity_bytes = 0;
    uint64_t         total_vram_used_bytes     = 0;
};

struct VramSlice {
    void*      ptr    = nullptr;
    uint64_t   offset = 0;
    uint64_t   size   = 0;
    VramZoneId zone   = VramZoneId::StaticWeights;

    template <typename T>
    [[nodiscard]] T* as() const noexcept {
        return static_cast<T*>(ptr);
    }
};

struct HostMappedSlice {
    void*    host_ptr   = nullptr;
    void*    device_ptr = nullptr;
    uint64_t offset     = 0;
    uint64_t size       = 0;

    template <typename T>
    [[nodiscard]] T* host_as() const noexcept {
        return static_cast<T*>(host_ptr);
    }
    template <typename T>
    [[nodiscard]] T* device_as() const noexcept {
        return static_cast<T*>(device_ptr);
    }
};

// ---------------------------------------------------------------------------
// VramArena — GPU-backed Unified 4-Zone Static Allocator (1 hipMalloc/zone)
// ---------------------------------------------------------------------------
class VramArena {
public:
    VramArena() noexcept = default;
    ~VramArena() noexcept = default;

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;
    VramArena(VramArena&&) noexcept = default;
    VramArena& operator=(VramArena&&) noexcept = default;

    [[nodiscard]] static core::Result<VramArena> create(
        int device_id,
        const VramZoneBudget& budget);

    // Sub-allocations perform ONLY pointer arithmetic on pre-allocated slabs (HotLoopGuard-safe!).
    [[nodiscard]] core::Result<VramSlice> alloc_static_weight(
        uint64_t bytes,
        uint64_t align = kDefaultVramAlignment);

    [[nodiscard]] core::Result<VramSlice> alloc_state_kv(
        uint64_t bytes,
        uint64_t align = kDefaultVramAlignment);

    [[nodiscard]] core::Result<HostMappedSlice> alloc_host_sparse_kv(
        uint64_t bytes,
        uint64_t align = kDefaultVramAlignment);

    [[nodiscard]] core::Result<VramSlice> reserve_decode_scratch(
        uint64_t bytes,
        uint64_t align = kDefaultVramAlignment);

    void lock_decode_scratch() noexcept;

    [[nodiscard]] core::Result<VramSlice> alloc_prefill_scratch(
        uint64_t bytes,
        uint64_t align = kDefaultVramAlignment);

    [[nodiscard]] core::Status reset_prefill_scratch();

    [[nodiscard]] core::Result<DynamicLease> try_lease_dynamic(const LeaseRequest& request);
    size_t                                   evict_dynamic_kind(LeaseOwnerKind kind);

    [[nodiscard]] VramTelemetry telemetry() const noexcept;
    [[nodiscard]] int           device_id() const noexcept { return device_id_; }
    [[nodiscard]] const VramZoneBudget& budget() const noexcept { return budget_; }
    [[nodiscard]] bool          has_host_sparse_kv() const noexcept { return host_sparse_kv_buf_.valid(); }

private:
    int             device_id_ = -1;
    VramZoneBudget  budget_{};

    HipDeviceBuffer static_weights_buf_;
    HipDeviceBuffer state_and_kv_buf_;
    HipDeviceBuffer activation_scratch_buf_;
    HipDeviceBuffer dynamic_pool_buf_;
    HipPinnedBuffer host_sparse_kv_buf_;

    BumpLedger                         static_weights_ledger_;
    BumpLedger                         state_and_kv_ledger_;
    BumpLedger                         activation_scratch_ledger_;
    BumpLedger                         host_sparse_kv_ledger_;
    std::unique_ptr<DynamicPoolLedger> dynamic_pool_ledger_;
    uint64_t                           decode_scratch_watermark_ = 0;
    bool                               decode_scratch_locked_    = false;
};

} // namespace valinor::engine::runtime
