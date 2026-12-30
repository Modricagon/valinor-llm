#include "valinor/engine/kernels/paged_attention.hpp"
#include "paged_attention_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace valinor::engine::kernels {

namespace {

constexpr uint32_t kMaxAutoAttentionSplits     = 16u;
constexpr uint32_t kMaxOverrideAttentionSplits = 32u;
constexpr uint32_t kMaxWmmaAttentionSplits     = 64u;
constexpr uint32_t kMinBlocksPerSplit          = 8u; // 128 tokens per split minimum

inline uint64_t align_up_256_attn(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

} // namespace

uint32_t query_paged_attention_device_wgp_count(int device_id) noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (device_id < 0 || device_id >= 32) {
        return 0u;
    }
    static std::atomic<uint32_t> g_wgp[32]{};
    const uint32_t cached = g_wgp[device_id].load(std::memory_order_acquire);
    if (cached != 0u) {
        return cached;
    }
    hipDeviceProp_t prop{};
    uint32_t wgps = 0u;
    if (hipGetDeviceProperties(&prop, device_id) == hipSuccess && prop.multiProcessorCount > 0) {
        wgps = static_cast<uint32_t>(prop.multiProcessorCount);
    }
    if (wgps > 0u) {
        g_wgp[device_id].store(wgps, std::memory_order_release);
    }
    return wgps;
#else
    (void)device_id;
    return 0u;
#endif
}

uint32_t select_paged_attention_splits(
    uint32_t T,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t n_kv_hint,
    uint32_t num_splits_override,
    uint32_t wgp_count) noexcept {
    if (T == 0u || n_head_q == 0u || head_dim == 0u || T > 128u) {
        return 1u;
    }
    const bool is_wmma_decode        = (T >= 8u && T <= 16u && (head_dim == 64u || head_dim == 128u));
    const bool is_wmma_small_prefill = (T > 16u && T <= 128u && (head_dim == 64u || head_dim == 128u));
    if (T > 16u && !is_wmma_small_prefill) {
        return 1u;
    }
    if (num_splits_override > 0u) {
        const uint32_t max_cap =
            (is_wmma_decode || is_wmma_small_prefill) ? kMaxWmmaAttentionSplits : kMaxOverrideAttentionSplits;
        return std::min<uint32_t>(std::max<uint32_t>(1u, num_splits_override), max_cap);
    }
    const uint32_t total_blocks = (n_kv_hint + kKvBlockSize - 1u) / kKvBlockSize;
    // WMMA decode path (T in [8, 16], head_dim in {64, 128}) & warm small-prefill split-KV
    // (17 <= T <= 128 when n_kv >= 2048, CAT5-R2-H1(b)):
    //   - T <= 16 & <= 64 blocks (1024 KV tokens): 1 split (dsplit, 0 merge overhead)
    //   - 17 <= T <= 128 & < 128 blocks (< 2048 KV tokens): 1 split (prefill_wmma, 0 merge overhead)
    //   - >= threshold: ramp splits across q_tiles = ceil(T/16) to saturate all WGPs on pipelined gqa8
    //     while capping T * num_splits <= 16 * ref16_splits so zero extra split-KV scratch VRAM is required!
    if (is_wmma_decode || is_wmma_small_prefill) {
        constexpr uint32_t kWmmaShortKvMaxBlocks  = 64u;  // <= 1024 KV tokens -> dsplit; >= 2048 SWA -> pipelined gqa8!
        constexpr uint32_t kWarmPrefillMinBlocks  = 128u; // >= 2048 KV tokens -> split-KV for 17 <= T <= 128!
        constexpr uint32_t kWmmaMinBlocksPerSplit = 16u;  // 256 KV tokens / split (legacy fallback without WGP count)
        if (is_wmma_small_prefill) {
            if (total_blocks < kWarmPrefillMinBlocks) {
                return 1u;
            }
        } else if (total_blocks <= kWmmaShortKvMaxBlocks) {
            return 1u;
        }
        const uint32_t q_tiles = (T + 15u) / 16u;
        if (wgp_count >= 16u && n_head_q >= 8u && (n_head_q % 8u) == 0u) {
            constexpr uint32_t kGqa8MinBlocksPerSplit = 4u; // 64 KV tokens (2 full 32-tok pipelined gqa8 iters!)
            const uint32_t gqa8_groups  = n_head_q / 8u;
            const uint32_t base_wgs     = gqa8_groups * q_tiles;
            const uint32_t wgs_per_wave = wgp_count * 2u; // gqa8 (27.1 KiB LDS) -> 2 WGs/WGP
            // SWA (<= 128 blocks = 2048 KV) & wide GPUs (>= 80 WGs/wave) / TP=2: 1 exact full wave;
            // long full-attention (> 128 blocks) on 32-WGP GPUs at 1x full Q-head count: 2 exact waves (128 WGs).
            const uint32_t target_wgs =
                (total_blocks <= 128u || wgs_per_wave >= 80u || gqa8_groups <= 2u)
                    ? wgs_per_wave
                    : (wgs_per_wave * 2u);
            const uint32_t desired = (target_wgs + base_wgs - 1u) / base_wgs;
            uint32_t max_s = std::min<uint32_t>(
                total_blocks / kGqa8MinBlocksPerSplit, kMaxWmmaAttentionSplits);
            if (is_wmma_small_prefill) {
                const uint32_t ref16_des = (target_wgs + gqa8_groups - 1u) / gqa8_groups;
                const uint32_t ref16_s   = std::max<uint32_t>(1u, std::min<uint32_t>(ref16_des, max_s));
                const uint32_t sc_cap    = std::max<uint32_t>(1u, (16u * ref16_s) / T);
                max_s                    = std::min<uint32_t>(max_s, sc_cap);
            }
            return std::max<uint32_t>(1u, std::min<uint32_t>(desired, max_s));
        }
        const uint32_t gqa_groups =
            (n_head_q >= 4u && (n_head_q % 4u) == 0u) ? (n_head_q / 4u) : n_head_q;
        const uint32_t base_wgs   = gqa_groups * q_tiles;
        const uint32_t target_wgs = 256u;
        const uint32_t desired    = (target_wgs + base_wgs - 1u) / base_wgs;
        uint32_t max_s            = std::min<uint32_t>(
            total_blocks / kWmmaMinBlocksPerSplit, kMaxOverrideAttentionSplits);
        if (is_wmma_small_prefill) {
            const uint32_t ref16_des = (target_wgs + gqa_groups - 1u) / gqa_groups;
            const uint32_t ref16_s   = std::max<uint32_t>(1u, std::min<uint32_t>(ref16_des, max_s));
            const uint32_t sc_cap    = std::max<uint32_t>(1u, (16u * ref16_s) / T);
            max_s                    = std::min<uint32_t>(max_s, sc_cap);
        }
        return std::max<uint32_t>(1u, std::min<uint32_t>(desired, max_s));
    }
    if (total_blocks < (kMinBlocksPerSplit * 2u)) {
        return 1u;
    }
    const uint32_t base_wgs   = T * n_head_q;
    const uint32_t target_wgs = 256u;
    if (base_wgs >= target_wgs) {
        return 1u;
    }
    const uint32_t desired = (target_wgs + base_wgs - 1u) / base_wgs;
    const uint32_t max_s   = std::min<uint32_t>(total_blocks / kMinBlocksPerSplit, kMaxAutoAttentionSplits);
    return std::max<uint32_t>(1u, std::min<uint32_t>(desired, max_s));
}

size_t paged_attention_required_scratch_bytes(
    uint32_t T,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t n_kv_hint,
    uint32_t num_splits_override,
    uint32_t wgp_count) noexcept {
    const uint32_t num_splits = select_paged_attention_splits(
        T, n_head_q, head_dim, n_kv_hint, num_splits_override, wgp_count);
    if (num_splits <= 1u) {
        return 0u;
    }
    const uint64_t slot_floats = static_cast<uint64_t>(head_dim) + 4ull; // [m, l, pad, pad, o[0..D-1]]
    const uint64_t total_bytes =
        static_cast<uint64_t>(T) *
        static_cast<uint64_t>(n_head_q) *
        static_cast<uint64_t>(num_splits) *
        slot_floats *
        sizeof(float);
    return static_cast<size_t>(align_up_256_attn(total_bytes));
}

uint32_t select_paged_attention_batched_splits(
    uint32_t B,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t max_n_kv_hint,
    uint32_t num_splits_override) noexcept {
    if (B == 0u || B > runtime::kMaxParallelSlots || n_head_q == 0u || head_dim == 0u) {
        return 1u;
    }
    if (num_splits_override > 0u) {
        return std::min<uint32_t>(std::max<uint32_t>(1u, num_splits_override), kMaxOverrideAttentionSplits);
    }
    const uint32_t total_blocks = (max_n_kv_hint + kKvBlockSize - 1u) / kKvBlockSize;
    if (total_blocks < (kMinBlocksPerSplit * 2u)) {
        return 1u;
    }
    const uint32_t base_wgs   = B * n_head_q;
    const uint32_t target_wgs = 256u;
    if (base_wgs >= target_wgs) {
        return 1u;
    }
    const uint32_t desired = (target_wgs + base_wgs - 1u) / base_wgs;
    const uint32_t max_s   = std::min<uint32_t>(total_blocks / kMinBlocksPerSplit, kMaxAutoAttentionSplits);
    return std::max<uint32_t>(1u, std::min<uint32_t>(desired, max_s));
}

size_t paged_attention_batched_required_scratch_bytes(
    uint32_t B,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t max_n_kv_hint,
    uint32_t num_splits_override) noexcept {
    const uint32_t num_splits = select_paged_attention_batched_splits(
        B, n_head_q, head_dim, max_n_kv_hint, num_splits_override);
    if (num_splits <= 1u) {
        return 0u;
    }
    const uint64_t slot_floats = static_cast<uint64_t>(head_dim) + 4ull;
    const uint64_t total_bytes =
        static_cast<uint64_t>(B) *
        static_cast<uint64_t>(n_head_q) *
        static_cast<uint64_t>(num_splits) *
        slot_floats *
        sizeof(float);
    return static_cast<size_t>(align_up_256_attn(total_bytes));
}

bool kv_compact_tail_is_noop(std::span<const int32_t> accepted_slots) noexcept {
    for (size_t i = 0; i < accepted_slots.size(); ++i) {
        if (accepted_slots[i] != static_cast<int32_t>(i)) {
            return false;
        }
    }
    return true;
}

core::Status launch_paged_attention(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: invalid HipStream");
    }
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    if (params.n_head_q == 0u || params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kKvSubBlock) != 0u || params.head_dim > 256u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: invalid head geometry");
    }
    if (params.gqa_ratio_override == 0u) {
        if ((params.n_head_q % params.n_head_kv) != 0u) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: n_head_q not divisible by n_head_kv");
        }
    } else {
        const uint32_t kv_first = params.gqa_q_offset / params.gqa_ratio_override;
        const uint32_t kv_last  = (params.gqa_q_offset + params.n_head_q - 1u) / params.gqa_ratio_override;
        if (kv_first < params.gqa_kv_offset || kv_last >= params.gqa_kv_offset + params.n_head_kv) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: straddling GQA offset out of range");
        }
    }
    if (!is_valid_kv_dtype(params.k_dtype) || !is_valid_kv_dtype(params.v_dtype)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: invalid K/V dtype");
    }
    if (params.q_f16 == nullptr || params.k_pool == nullptr || params.v_pool == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: null Q/K/V pointer");
    }
    if (params.out_f16 == nullptr && params.out_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: both out_f16 and out_f32 are null");
    }
    if (params.step_params_dev == nullptr && params.block_table_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: missing block_table");
    }

    uint32_t n_kv_hint = std::max(params.n_kv, params.max_n_kv_hint);
    if (params.swa_window > 0u) {
        n_kv_hint = std::min(n_kv_hint, params.swa_window);
    }
    const uint32_t wgp_count = query_paged_attention_device_wgp_count(stream.device_id());
    const bool disallow_split_17_128 = (params.T > 16u && params.tree_mask_dev != nullptr);
    const uint32_t num_splits = disallow_split_17_128
                                    ? 1u
                                    : select_paged_attention_splits(
                                          params.T, params.n_head_q, params.head_dim, n_kv_hint,
                                          params.num_splits_override, wgp_count);
    const size_t req_scratch = disallow_split_17_128
                                   ? 0u
                                   : paged_attention_required_scratch_bytes(
                                         params.T, params.n_head_q, params.head_dim, n_kv_hint,
                                         params.num_splits_override, wgp_count);
    if (req_scratch > 0u && (params.scratch == nullptr || params.scratch_bytes < req_scratch)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: insufficient split-KV scratch");
    }

    core::Status st = core::Status::Ok();
    switch (params.k_dtype) {
        case KvDtype::F16: st = detail::hip_launch_paged_fa2_k_f16(stream, params, num_splits); break;
        case KvDtype::Fp8: st = detail::hip_launch_paged_fa2_k_fp8(stream, params, num_splits); break;
        case KvDtype::Q8:  st = detail::hip_launch_paged_fa2_k_q8(stream, params, num_splits);  break;
        case KvDtype::Q6:  st = detail::hip_launch_paged_fa2_k_q6(stream, params, num_splits);  break;
        case KvDtype::Q5:  st = detail::hip_launch_paged_fa2_k_q5(stream, params, num_splits);  break;
        case KvDtype::Q4:  st = detail::hip_launch_paged_fa2_k_q4(stream, params, num_splits);  break;
        default:
            return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention: unsupported k_dtype");
    }
    if (!st.ok()) {
        return st;
    }
    const bool ran_split_wmma_17_128 =
        (params.T > 16u && params.T <= 128u && params.tree_mask_dev == nullptr &&
         (params.head_dim == 64u || params.head_dim == 128u));
    if ((params.T <= 16u || ran_split_wmma_17_128) && num_splits > 1u) {
        return detail::hip_launch_paged_fa2_merge(stream, params, num_splits);
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_paged_attention requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_paged_attention_batched(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: invalid HipStream");
    }
    if (params.B == 0u) {
        return core::Status::Ok();
    }
    if (params.B > runtime::kMaxParallelSlots) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: B exceeds kMaxParallelSlots");
    }
    if (params.n_head_q == 0u || params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kKvSubBlock) != 0u || params.head_dim > 256u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: invalid head geometry");
    }
    if (params.gqa_ratio_override == 0u) {
        if ((params.n_head_q % params.n_head_kv) != 0u) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: n_head_q not divisible by n_head_kv");
        }
    } else {
        const uint32_t kv_first = params.gqa_q_offset / params.gqa_ratio_override;
        const uint32_t kv_last  = (params.gqa_q_offset + params.n_head_q - 1u) / params.gqa_ratio_override;
        if (kv_first < params.gqa_kv_offset || kv_last >= params.gqa_kv_offset + params.n_head_kv) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: straddling GQA offset out of range");
        }
    }
    if (!is_valid_kv_dtype(params.k_dtype) || !is_valid_kv_dtype(params.v_dtype)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: invalid K/V dtype");
    }
    if (params.q_f16 == nullptr || params.k_pool == nullptr || params.v_pool == nullptr ||
        params.batch_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: null Q/K/V/batch pointer");
    }
    if (params.out_f16 == nullptr && params.out_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: both out_f16 and out_f32 are null");
    }

    const uint32_t num_splits = select_paged_attention_batched_splits(
        params.B, params.n_head_q, params.head_dim, params.max_n_kv_hint, params.num_splits_override);
    const size_t req_scratch = paged_attention_batched_required_scratch_bytes(
        params.B, params.n_head_q, params.head_dim, params.max_n_kv_hint, params.num_splits_override);
    if (req_scratch > 0u && (params.scratch == nullptr || params.scratch_bytes < req_scratch)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: insufficient split-KV scratch");
    }

    core::Status st = core::Status::Ok();
    switch (params.k_dtype) {
        case KvDtype::F16: st = detail::hip_launch_paged_fa2_batched_k_f16(stream, params, num_splits); break;
        case KvDtype::Fp8: st = detail::hip_launch_paged_fa2_batched_k_fp8(stream, params, num_splits); break;
        case KvDtype::Q8:  st = detail::hip_launch_paged_fa2_batched_k_q8(stream, params, num_splits);  break;
        case KvDtype::Q6:  st = detail::hip_launch_paged_fa2_batched_k_q6(stream, params, num_splits);  break;
        case KvDtype::Q5:  st = detail::hip_launch_paged_fa2_batched_k_q5(stream, params, num_splits);  break;
        case KvDtype::Q4:  st = detail::hip_launch_paged_fa2_batched_k_q4(stream, params, num_splits);  break;
        default:
            return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_paged_attention_batched: unsupported k_dtype");
    }
    if (!st.ok()) {
        return st;
    }
    if (num_splits > 1u) {
        return detail::hip_launch_paged_fa2_merge_batched(stream, params, num_splits);
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_paged_attention_batched requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_kv_compact_tail(
    const runtime::HipStream& stream,
    const KvCompactTailParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_kv_compact_tail: invalid HipStream");
    }
    if (params.accepted_count == 0u) {
        return core::Status::Ok();
    }
    if (params.n_head_kv == 0u || params.head_dim == 0u || (params.head_dim % kKvSubBlock) != 0u || params.head_dim > 512u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_kv_compact_tail: invalid head geometry");
    }
    if (!is_valid_kv_dtype(params.k_dtype) || !is_valid_kv_dtype(params.v_dtype)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_kv_compact_tail: invalid K/V dtype");
    }
    if (params.k_pool == nullptr || params.v_pool == nullptr ||
        params.block_table_dev == nullptr || params.accepted_slots_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_kv_compact_tail: null pointer argument");
    }
    return detail::hip_launch_kv_compact_tail(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_kv_compact_tail requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_kv_compact_tail_batched(
    const runtime::HipStream& stream,
    const KvCompactTailBatchedParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || params.n_head_kv == 0u || params.head_dim == 0u ||
        (params.head_dim % kKvSubBlock) != 0u || params.head_dim > 512u ||
        !is_valid_kv_dtype(params.k_dtype) || !is_valid_kv_dtype(params.v_dtype) ||
        params.layers_dev == nullptr || params.accepted_slots_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_kv_compact_tail_batched: invalid argument");
    }
    if (params.accepted_count == 0u || params.n_layers == 0u) {
        return core::Status::Ok();
    }
    return detail::hip_launch_kv_compact_tail_batched(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_kv_compact_tail_batched requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_kv_copy_block_partial(
    const runtime::HipStream& stream,
    const KvCopyBlockPartialParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_kv_copy_block_partial: invalid HipStream");
    }
    if (params.valid_tokens == 0u || params.src_block == params.dst_block) {
        return core::Status::Ok();
    }
    if (params.valid_tokens > kKvBlockSize || params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kKvSubBlock) != 0u || params.head_dim > 512u ||
        !is_valid_kv_dtype(params.k_dtype) || !is_valid_kv_dtype(params.v_dtype) ||
        params.k_pool == nullptr || params.v_pool == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_kv_copy_block_partial: invalid argument");
    }
    return detail::hip_launch_kv_copy_block_partial(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_kv_copy_block_partial requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status preload_paged_attention_module(
    const runtime::HipStream& stream,
    KvDtype k_dtype) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "preload_paged_attention_module: invalid HipStream");
    }
    core::Status st = core::Status::Ok();
    switch (k_dtype) {
        case KvDtype::F16: st = detail::hip_preload_paged_fa2_k_f16(stream); break;
        case KvDtype::Fp8: st = detail::hip_preload_paged_fa2_k_fp8(stream); break;
        case KvDtype::Q8:  st = detail::hip_preload_paged_fa2_k_q8(stream);  break;
        case KvDtype::Q6:  st = detail::hip_preload_paged_fa2_k_q6(stream);  break;
        case KvDtype::Q5:  st = detail::hip_preload_paged_fa2_k_q5(stream);  break;
        case KvDtype::Q4:  st = detail::hip_preload_paged_fa2_k_q4(stream);  break;
        default:
            return core::Status::Error(core::ErrorCode::InvalidArgument, "preload_paged_attention_module: unsupported k_dtype");
    }
    if (!st.ok()) {
        return st;
    }
    return detail::hip_preload_paged_fa2_aux(stream);
#else
    (void)stream;
    (void)k_dtype;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "preload_paged_attention_module requires VALINOR_ENABLE_HIP=ON");
#endif
}

} // namespace valinor::engine::kernels
