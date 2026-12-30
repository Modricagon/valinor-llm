#include "kv_device_helpers.cuh"
#include "paged_attention_internal.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif

namespace valinor::engine::kernels::detail {

namespace {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kMergeMaxSub = 8u;

__device__ __forceinline__ float merge_sigmoid_dev(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 1.0f;
    }
    return 1.0f / (1.0f + expf(-x));
}

// Deterministic Split-KV reduction in fixed split order 0..num_splits-1 (ZERO atomicAdd)
__launch_bounds__(32)
__global__ void k_paged_fa2_merge(
    const float* __restrict__ scratch_f32,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t num_splits) {
    const uint32_t h_q   = blockIdx.x;
    const uint32_t t     = blockIdx.y;
    const uint32_t lane  = threadIdx.x;
    const uint32_t n_sub = head_dim >> 5u;

    const size_t slot_stride = static_cast<size_t>(head_dim) + 4u;
    const size_t base_slot   = (static_cast<size_t>(t) * n_head_q + h_q) * num_splits;
    const size_t q_off       = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;

    // Uniform wave fast path for <= 32 splits (zero second-pass load/exp/branch overhead);
    // 2-pass Wave32 path cleanly supports 33..64 splits (e.g. 42 splits on 84-CU RX 7900 XT TP=2).
    const float ms0 = (lane < num_splits) ? scratch_f32[(base_slot + lane) * slot_stride + 0u] : -INFINITY;
    const float ls0 = (lane < num_splits) ? scratch_f32[(base_slot + lane) * slot_stride + 1u] : 0.0f;
    float w0 = 0.0f;
    float w1 = 0.0f;
    float inv_l = 0.0f;
    if (num_splits <= 32u) {
        const float m_global = wave32_max((ls0 > 0.0f) ? ms0 : -INFINITY);
        w0 = (ls0 > 0.0f) ? expf(ms0 - m_global) : 0.0f;
        const float l_global = wave32_sum(ls0 * w0);
        inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    } else {
        const uint32_t lane1 = lane + 32u;
        const float ms1 = (lane1 < num_splits) ? scratch_f32[(base_slot + lane1) * slot_stride + 0u] : -INFINITY;
        const float ls1 = (lane1 < num_splits) ? scratch_f32[(base_slot + lane1) * slot_stride + 1u] : 0.0f;
        const float m_local  = fmaxf((ls0 > 0.0f) ? ms0 : -INFINITY, (ls1 > 0.0f) ? ms1 : -INFINITY);
        const float m_global = wave32_max(m_local);
        w0 = (ls0 > 0.0f) ? expf(ms0 - m_global) : 0.0f;
        w1 = (ls1 > 0.0f) ? expf(ms1 - m_global) : 0.0f;
        const float l_global = wave32_sum(ls0 * w0 + ls1 * w1);
        inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    }

    // Fast 128-bit vectorized path for head_dim == 128 (4x fewer memory transactions!)
    if (n_sub == 4u) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const uint32_t d4 = lane * 4u;
        const uint32_t s_lo_end = (num_splits < 32u) ? num_splits : 32u;
        for (uint32_t s = 0u; s < s_lo_end; ++s) {
            const float w = __shfl(w0, static_cast<int>(s));
            if (w == 0.0f) {
                continue;
            }
            const float* src = scratch_f32 + (base_slot + s) * slot_stride;
            const float4 v   = *reinterpret_cast<const float4*>(src + 4u + d4);
            acc.x = fmaf(v.x, w, acc.x);
            acc.y = fmaf(v.y, w, acc.y);
            acc.z = fmaf(v.z, w, acc.z);
            acc.w = fmaf(v.w, w, acc.w);
        }
        if (num_splits > 32u) {
            for (uint32_t s = 32u; s < num_splits; ++s) {
                const float w = __shfl(w1, static_cast<int>(s - 32u));
                if (w == 0.0f) {
                    continue;
                }
                const float* src = scratch_f32 + (base_slot + s) * slot_stride;
                const float4 v   = *reinterpret_cast<const float4*>(src + 4u + d4);
                acc.x = fmaf(v.x, w, acc.x);
                acc.y = fmaf(v.y, w, acc.y);
                acc.z = fmaf(v.z, w, acc.z);
                acc.w = fmaf(v.w, w, acc.w);
            }
        }
        float v0 = acc.x * inv_l;
        float v1 = acc.y * inv_l;
        float v2 = acc.z * inv_l;
        float v3 = acc.w * inv_l;
        if (gate_f16 != nullptr) {
            const uint2 g_raw = *reinterpret_cast<const uint2*>(gate_f16 + q_off + d4);
            v0 *= merge_sigmoid_dev(kv_u16_f16_to_f32(static_cast<uint16_t>(g_raw.x & 0xFFFFu)));
            v1 *= merge_sigmoid_dev(kv_u16_f16_to_f32(static_cast<uint16_t>(g_raw.x >> 16u)));
            v2 *= merge_sigmoid_dev(kv_u16_f16_to_f32(static_cast<uint16_t>(g_raw.y & 0xFFFFu)));
            v3 *= merge_sigmoid_dev(kv_u16_f16_to_f32(static_cast<uint16_t>(g_raw.y >> 16u)));
        }
        if (out_f16 != nullptr) {
            const uint16_t h0 = kv_f32_to_u16_f16(v0);
            const uint16_t h1 = kv_f32_to_u16_f16(v1);
            const uint16_t h2 = kv_f32_to_u16_f16(v2);
            const uint16_t h3 = kv_f32_to_u16_f16(v3);
            *reinterpret_cast<uint2*>(out_f16 + q_off + d4) = make_uint2(
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16u));
        }
        if (out_f32 != nullptr) {
            *reinterpret_cast<float4*>(out_f32 + q_off + d4) = make_float4(v0, v1, v2, v3);
        }
        return;
    }

    float o_acc[kMergeMaxSub];
    #pragma unroll
    for (uint32_t sb = 0u; sb < kMergeMaxSub; ++sb) {
        o_acc[sb] = 0.0f;
    }

    for (uint32_t s = 0u; s < num_splits; ++s) {
        const float w = (s < 32u) ? __shfl(w0, static_cast<int>(s)) : __shfl(w1, static_cast<int>(s - 32u));
        if (w == 0.0f) {
            continue;
        }
        const float* src = scratch_f32 + (base_slot + s) * slot_stride;
        #pragma unroll
        for (uint32_t sb = 0u; sb < kMergeMaxSub; ++sb) {
            if (sb < n_sub) {
                const uint32_t d = (sb << 5u) + lane;
                o_acc[sb] = fmaf(src[4u + d], w, o_acc[sb]);
            }
        }
    }

    #pragma unroll
    for (uint32_t sb = 0u; sb < kMergeMaxSub; ++sb) {
        if (sb < n_sub) {
            const uint32_t d = (sb << 5u) + lane;
            float val = o_acc[sb] * inv_l;
            if (gate_f16 != nullptr) {
                val *= merge_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
            }
            if (out_f16 != nullptr) {
                out_f16[q_off + d] = kv_f32_to_u16_f16(val);
            }
            if (out_f32 != nullptr) {
                out_f32[q_off + d] = val;
            }
        }
    }
}

// Single-launch DFS side-branch KV tail compaction (ADR-0006)
// Grid: (n_head_kv, 2) where blockIdx.y == 0 compacts K pool and blockIdx.y == 1 compacts V pool.
// Each Wave32 copies ascending accepted slots i = 0..accepted_count-1 in lockstep across BLOCK_SIZE=16 boundaries.
__device__ __forceinline__ void kv_compact_tail_body(
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ accepted_slots,
    uint32_t base_slot,
    uint32_t accepted_count,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t swa_ring_blocks,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    const uint32_t h_kv  = blockIdx.x;
    const bool     is_v  = (blockIdx.y != 0u);
    const uint32_t lane  = threadIdx.x;

    uint8_t*      pool   = is_v ? v_pool : k_pool;
    const KvDtype dtype  = static_cast<KvDtype>(is_v ? v_dtype_u32 : k_dtype_u32);
    const uint32_t lo_b  = kv_tok_lo_bytes_dev(dtype, head_dim);
    const uint32_t hi_b  = kv_tok_hi_bytes_dev(dtype, head_dim);
    const uint32_t sc_b  = kv_tok_scale_bytes_dev(dtype, head_dim);
    const uint32_t lo_sl = kKvBlockSize * lo_b;
    const uint32_t pl_sl = lo_sl + kKvBlockSize * hi_b;

    for (uint32_t i = 0u; i < accepted_count; ++i) {
        const uint32_t src_slot = base_slot + static_cast<uint32_t>(accepted_slots[i]);
        const uint32_t dst_slot = base_slot + i;
        if (src_slot == dst_slot) {
            continue;
        }
        const uint32_t src_l_blk = src_slot / kKvBlockSize;
        const uint32_t dst_l_blk = dst_slot / kKvBlockSize;
        const uint32_t src_tok   = src_slot % kKvBlockSize;
        const uint32_t dst_tok   = dst_slot % kKvBlockSize;

        const uint32_t src_bt_i = (swa_ring_blocks > 0u) ? (src_l_blk % swa_ring_blocks) : src_l_blk;
        const uint32_t dst_bt_i = (swa_ring_blocks > 0u) ? (dst_l_blk % swa_ring_blocks) : dst_l_blk;
        const uint32_t src_pblk = static_cast<uint32_t>(block_table[src_bt_i]);
        const uint32_t dst_pblk = static_cast<uint32_t>(block_table[dst_bt_i]);

        uint8_t* src_hb = pool + kv_head_base_offset_dev(dtype, n_head_kv, head_dim, src_pblk, h_kv);
        uint8_t* dst_hb = pool + kv_head_base_offset_dev(dtype, n_head_kv, head_dim, dst_pblk, h_kv);

        // Copy lo payload (16B-aligned multiple of 16 bytes -> uint32_t copies)
        const uint32_t* src_lo_u32 = reinterpret_cast<const uint32_t*>(src_hb + static_cast<size_t>(src_tok) * lo_b);
        uint32_t*       dst_lo_u32 = reinterpret_cast<uint32_t*>(dst_hb + static_cast<size_t>(dst_tok) * lo_b);
        const uint32_t  lo_words   = lo_b >> 2u;
        for (uint32_t w = lane; w < lo_words; w += 32u) {
            dst_lo_u32[w] = src_lo_u32[w];
        }

        // Copy optional hi payload (Q5/Q6, always multiple of 4 bytes)
        if (hi_b > 0u) {
            const uint32_t* src_hi_u32 = reinterpret_cast<const uint32_t*>(src_hb + lo_sl + static_cast<size_t>(src_tok) * hi_b);
            uint32_t*       dst_hi_u32 = reinterpret_cast<uint32_t*>(dst_hb + lo_sl + static_cast<size_t>(dst_tok) * hi_b);
            const uint32_t  hi_words   = hi_b >> 2u;
            for (uint32_t w = lane; w < hi_words; w += 32u) {
                dst_hi_u32[w] = src_hi_u32[w];
            }
        }

        // Copy optional scale slab (multiple of 2 bytes)
        if (sc_b > 0u) {
            const uint16_t* src_sc_u16 = reinterpret_cast<const uint16_t*>(src_hb + pl_sl + static_cast<size_t>(src_tok) * sc_b);
            uint16_t*       dst_sc_u16 = reinterpret_cast<uint16_t*>(dst_hb + pl_sl + static_cast<size_t>(dst_tok) * sc_b);
            const uint32_t  sc_halves  = sc_b >> 1u;
            for (uint32_t h = lane; h < sc_halves; h += 32u) {
                dst_sc_u16[h] = src_sc_u16[h];
            }
        }
        __syncthreads();
    }
}

__launch_bounds__(32)
__global__ void k_kv_compact_tail(
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ accepted_slots,
    uint32_t base_slot,
    uint32_t accepted_count,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t swa_ring_blocks,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    kv_compact_tail_body(
        k_pool, v_pool, block_table, accepted_slots, base_slot, accepted_count,
        n_head_kv, head_dim, swa_ring_blocks, k_dtype_u32, v_dtype_u32);
}

// Single-launch batched multi-layer DFS side-branch KV compaction: grid = (n_head_kv, 2, n_layers).
__launch_bounds__(32)
__global__ void k_kv_compact_tail_batched(
    const KvCompactLayerDesc* __restrict__ layers,
    const int32_t* __restrict__ accepted_slots,
    uint32_t base_slot,
    uint32_t accepted_count,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    const KvCompactLayerDesc& desc = layers[blockIdx.z];
    kv_compact_tail_body(
        static_cast<uint8_t*>(desc.k_pool),
        static_cast<uint8_t*>(desc.v_pool),
        desc.block_table_dev,
        accepted_slots,
        base_slot,
        accepted_count,
        n_head_kv,
        head_dim,
        desc.swa_ring_blocks,
        k_dtype_u32,
        v_dtype_u32);
}

// Mid-block Copy-on-Write partial KV block copy: copies tokens [0..valid_tokens) from src_block -> dst_block.
// Grid: (n_head_kv, 2, 1), Block: (32, 1, 1).
__launch_bounds__(32)
__global__ void k_kv_copy_block_partial(
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    uint32_t src_block,
    uint32_t dst_block,
    uint32_t valid_tokens,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    const uint32_t h_kv = blockIdx.x;
    const bool     is_v = (blockIdx.y != 0u);
    const uint32_t lane = threadIdx.x;

    uint8_t*       pool  = is_v ? v_pool : k_pool;
    const KvDtype  dtype = static_cast<KvDtype>(is_v ? v_dtype_u32 : k_dtype_u32);
    const uint32_t lo_b  = kv_tok_lo_bytes_dev(dtype, head_dim);
    const uint32_t hi_b  = kv_tok_hi_bytes_dev(dtype, head_dim);
    const uint32_t sc_b  = kv_tok_scale_bytes_dev(dtype, head_dim);
    const uint32_t lo_sl = kKvBlockSize * lo_b;
    const uint32_t pl_sl = lo_sl + kKvBlockSize * hi_b;

    const uint8_t* src_hb = pool + kv_head_base_offset_dev(dtype, n_head_kv, head_dim, src_block, h_kv);
    uint8_t*       dst_hb = pool + kv_head_base_offset_dev(dtype, n_head_kv, head_dim, dst_block, h_kv);

    for (uint32_t tok = 0u; tok < valid_tokens; ++tok) {
        const uint32_t* src_lo_u32 = reinterpret_cast<const uint32_t*>(src_hb + static_cast<size_t>(tok) * lo_b);
        uint32_t*       dst_lo_u32 = reinterpret_cast<uint32_t*>(dst_hb + static_cast<size_t>(tok) * lo_b);
        const uint32_t  lo_words   = lo_b >> 2u;
        for (uint32_t w = lane; w < lo_words; w += 32u) {
            dst_lo_u32[w] = src_lo_u32[w];
        }

        if (hi_b > 0u) {
            const uint32_t* src_hi_u32 = reinterpret_cast<const uint32_t*>(src_hb + lo_sl + static_cast<size_t>(tok) * hi_b);
            uint32_t*       dst_hi_u32 = reinterpret_cast<uint32_t*>(dst_hb + lo_sl + static_cast<size_t>(tok) * hi_b);
            const uint32_t  hi_words   = hi_b >> 2u;
            for (uint32_t w = lane; w < hi_words; w += 32u) {
                dst_hi_u32[w] = src_hi_u32[w];
            }
        }

        if (sc_b > 0u) {
            const uint16_t* src_sc_u16 = reinterpret_cast<const uint16_t*>(src_hb + pl_sl + static_cast<size_t>(tok) * sc_b);
            uint16_t*       dst_sc_u16 = reinterpret_cast<uint16_t*>(dst_hb + pl_sl + static_cast<size_t>(tok) * sc_b);
            const uint32_t  sc_halves  = sc_b >> 1u;
            for (uint32_t h = lane; h < sc_halves; h += 32u) {
                dst_sc_u16[h] = src_sc_u16[h];
            }
        }
    }
}

core::Status check_hip_aux(const char* name) {
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(name);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

} // namespace

core::Status hip_launch_paged_fa2_merge(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_paged_fa2_merge,
        dim3(params.n_head_q, params.T, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const float*>(params.scratch),
        static_cast<const uint16_t*>(params.gate_f16_opt),
        static_cast<uint16_t*>(params.out_f16),
        params.out_f32,
        params.n_head_q,
        params.head_dim,
        num_splits);
    return check_hip_aux("k_paged_fa2_merge");
}

core::Status hip_launch_paged_fa2_merge_batched(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_paged_fa2_merge,
        dim3(params.n_head_q, params.B, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const float*>(params.scratch),
        static_cast<const uint16_t*>(params.gate_f16_opt),
        static_cast<uint16_t*>(params.out_f16),
        params.out_f32,
        params.n_head_q,
        params.head_dim,
        num_splits);
    return check_hip_aux("k_paged_fa2_merge");
}

core::Status hip_launch_kv_compact_tail(
    const runtime::HipStream& stream,
    const KvCompactTailParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_kv_compact_tail,
        dim3(params.n_head_kv, 2u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<uint8_t*>(params.k_pool),
        static_cast<uint8_t*>(params.v_pool),
        params.block_table_dev,
        params.accepted_slots_dev,
        params.base_slot,
        params.accepted_count,
        params.n_head_kv,
        params.head_dim,
        params.swa_ring_blocks,
        static_cast<uint32_t>(params.k_dtype),
        static_cast<uint32_t>(params.v_dtype));
    return check_hip_aux("k_kv_compact_tail");
}

core::Status hip_launch_kv_compact_tail_batched(
    const runtime::HipStream& stream,
    const KvCompactTailBatchedParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_kv_compact_tail_batched,
        dim3(params.n_head_kv, 2u, params.n_layers),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        params.layers_dev,
        params.accepted_slots_dev,
        params.base_slot,
        params.accepted_count,
        params.n_head_kv,
        params.head_dim,
        static_cast<uint32_t>(params.k_dtype),
        static_cast<uint32_t>(params.v_dtype));
    return check_hip_aux("k_kv_compact_tail_batched");
}

core::Status hip_launch_kv_copy_block_partial(
    const runtime::HipStream& stream,
    const KvCopyBlockPartialParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_kv_copy_block_partial,
        dim3(params.n_head_kv, 2u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<uint8_t*>(params.k_pool),
        static_cast<uint8_t*>(params.v_pool),
        params.src_block,
        params.dst_block,
        params.valid_tokens,
        params.n_head_kv,
        params.head_dim,
        static_cast<uint32_t>(params.k_dtype),
        static_cast<uint32_t>(params.v_dtype));
    return check_hip_aux("k_kv_copy_block_partial");
}

namespace {
__launch_bounds__(32)
__global__ void k_tu_preload_fa2_aux_nop() {}
} // namespace

core::Status hip_preload_paged_fa2_aux(const runtime::HipStream& stream) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_tu_preload_fa2_aux_nop,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle());
    return check_hip_aux("k_tu_preload_fa2_aux_nop");
}

} // namespace valinor::engine::kernels::detail
