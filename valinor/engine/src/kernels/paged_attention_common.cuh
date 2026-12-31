#pragma once

#include "kv_device_helpers.cuh"
#include "paged_attention_internal.hpp"
#include "wmma_adapter.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif

#if defined(__HIP_DEVICE_COMPILE__)
extern "C" __device__ float __ocml_native_exp2_f32(float);
#endif

namespace valinor::engine::kernels::detail {

namespace fa2_dev {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kFa2Threads = 128u; // 4 Wave32s
constexpr uint32_t kFa2Waves   = 4u;
constexpr uint32_t kMaxSubBlks = 8u;   // Supports head_dim up to 256 (8 * 32)

__device__ __forceinline__ float fa2_fast_exp2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Native LLVM/OCML v_exp_f32 intrinsic (NOT opaque inline asm) so AMDGPU
    // GCNHazardRecognizer tracks TRANS->VALU dependencies and emits the
    // architecture-required GFX11 VALUTransUseHazard wait / GFX12 TRANS32_DEP.
    return __ocml_native_exp2_f32(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float fa2_fast_rcpf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Native LLVM v_rcp_f32 intrinsic so GCNHazardRecognizer tracks TRANS->VALU hazards.
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f / x;
#endif
}

template <int Ctrl>
__device__ __forceinline__ float fa2_dpp_f32(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u = static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), Ctrl, 0xf, 0xf, true));
    return __uint_as_float(u);
#else
    return v;
#endif
}

// 16-lane half-wave butterfly reductions (lanes 0..15 and 16..31 independently) via 4 single-cycle
// native DPP instructions (ZERO ds_bpermute LDS round-trips, bit-exact on GFX11 & GFX12!).
__device__ __forceinline__ float fa2_reduce16_max(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, fa2_dpp_f32<0xB1>(v));  // quad_perm:[1,0,3,2] (xor 1)
    v = fmaxf(v, fa2_dpp_f32<0x4E>(v));  // quad_perm:[2,3,0,1] (xor 2)
    v = fmaxf(v, fa2_dpp_f32<0x141>(v)); // row_half_mirror     (swap quads 0<->1, 2<->3)
    v = fmaxf(v, fa2_dpp_f32<0x140>(v)); // row_mirror          (swap halves 0..7 <-> 8..15)
    return v;
#else
    v = fmaxf(v, __shfl_xor(v, 1));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 8));
    return v;
#endif
}

__device__ __forceinline__ float fa2_reduce16_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += fa2_dpp_f32<0xB1>(v);
    v += fa2_dpp_f32<0x4E>(v);
    v += fa2_dpp_f32<0x141>(v);
    v += fa2_dpp_f32<0x140>(v);
    return v;
#else
    v += __shfl_xor(v, 1);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 8);
    return v;
#endif
}

__device__ __forceinline__ float safe_sigmoid_dev(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 1.0f;
    }
    return fa2_fast_rcpf(1.0f + fa2_fast_exp2f(-x * 1.44269504088896340736f));
}

// ---------------------------------------------------------------------------
// Decode / Verify Paged Split-Scale FlashAttention (T <= 16, Static HIP Graph Ready)
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T>
__launch_bounds__(kFa2Threads)
__global__ void k_paged_fa2_decode(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    float* __restrict__ scratch_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const uint32_t* __restrict__ tree_mask_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t num_splits,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    __shared__ float q_lds[256];
    __shared__ float s_wave_m[kFa2Waves];
    __shared__ float s_wave_l[kFa2Waves];
    __shared__ float s_wave_o[kFa2Waves][256];

    const uint32_t h_q      = blockIdx.x;
    const uint32_t t        = blockIdx.y;
    const uint32_t split_id = blockIdx.z;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);
    const uint32_t n_sub     = head_dim >> 5u;
    const size_t   q_off     = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;

    // Load Q[t, h_q, 0..head_dim-1] once into LDS shared by all 4 waves
    for (uint32_t d = tid; d < head_dim; d += kFa2Threads) {
        q_lds[d] = kv_u16_f16_to_f32(q_f16[q_off + d]);
    }
    __syncthreads();

    const uint32_t  n_kv_dyn   = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t  q_base_dyn = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const int32_t*  bt         = (block_table_override != nullptr)
                                     ? block_table_override
                                     : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const uint32_t* tmask      = (tree_mask_override != nullptr)
                                     ? tree_mask_override
                                     : ((step_params_dev != nullptr) ? step_params_dev->tree_mask_dev : nullptr);

    const bool     has_tree   = (tmask != nullptr);
    const uint32_t n_prefix   = (has_tree && n_kv_dyn >= T) ? (n_kv_dyn - T) : 0u;
    const uint32_t tmask_bits = has_tree ? tmask[t] : 0u;
    const uint32_t q_depth    = (has_tree && tmask_bits != 0u)
                                    ? (static_cast<uint32_t>(__popc(tmask_bits)) - 1u)
                                    : t;
    const uint32_t q_pos      = q_base_dyn + q_depth;

    const uint32_t kv_end = (!has_tree && (causal_flag != 0u))
                                ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                : n_kv_dyn;
    const uint32_t kv_start = (swa_window > 0u && q_pos >= swa_window)
                                  ? (q_pos - swa_window + 1u)
                                  : 0u;

    const uint32_t b_min      = kv_start / kKvBlockSize;
    const uint32_t b_max      = (kv_end > kv_start) ? ((kv_end + kKvBlockSize - 1u) / kKvBlockSize) : b_min;
    const uint32_t total_blks = b_max - b_min;
    const uint32_t blk_start  = b_min + (total_blks * split_id) / num_splits;
    const uint32_t blk_end    = b_min + (total_blks * (split_id + 1u)) / num_splits;

    float o_acc[kMaxSubBlks];
    #pragma unroll
    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
        o_acc[sb] = 0.0f;
    }
    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (uint32_t b = blk_start + wave_id; b < blk_end; b += kFa2Waves) {
        const uint32_t bt_idx      = (swa_ring_blocks > 0u) ? (b % swa_ring_blocks) : b;
        const uint32_t phys_blk    = static_cast<uint32_t>(bt[bt_idx]);
        const uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(K_T, n_head_kv, head_dim, phys_blk, h_kv);
        const uint8_t* v_head_base = v_pool + kv_head_base_offset_dev(V_T, n_head_kv, head_dim, phys_blk, h_kv);
        const uint32_t blk_kv0     = b * kKvBlockSize;

        float lane_score = -INFINITY;
        float m_blk      = -INFINITY;

        for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
            const uint32_t kv_pos = blk_kv0 + tok;
            bool valid = (kv_pos >= kv_start && kv_pos < kv_end);
            if (valid && has_tree && kv_pos >= n_prefix) {
                const uint32_t tree_idx = kv_pos - n_prefix;
                valid = (tree_idx < 32u) && (((tmask_bits >> tree_idx) & 1u) != 0u);
            }
            float score = -INFINITY;
            if (valid) {
                float dot = 0.0f;
                #pragma unroll
                for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                    if (sb < n_sub) {
                        const float qv = q_lds[(sb << 5u) + lane];
                        const float kv = kv_dequant_lane_dev<K_T>(k_head_base, head_dim, tok, sb, lane);
                        dot = fmaf(qv, kv, dot);
                    }
                }
                score = wave32_sum(dot) * scale;
            }
            if (lane == tok) {
                lane_score = score;
            }
            m_blk = fmaxf(m_blk, score);
        }

        if (isfinite(m_blk)) {
            const float m_new = fmaxf(m_w, m_blk);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            #pragma unroll
            for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                o_acc[sb] *= alpha;
            }
            l_w *= alpha;
            m_w = m_new;

            // Compute all 16 block softmax weights in parallel across lanes 0..15
            const float lane_p = (lane < kKvBlockSize && isfinite(lane_score)) ? expf(lane_score - m_w) : 0.0f;

            for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
                const float p = __shfl(lane_p, static_cast<int>(tok));
                if (p > 0.0f) {
                    l_w += p;
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                        if (sb < n_sub) {
                            const float vv = kv_dequant_lane_dev<V_T>(v_head_base, head_dim, tok, sb, lane);
                            o_acc[sb] = fmaf(p, vv, o_acc[sb]);
                        }
                    }
                }
            }
        }
    }

    // Store per-wave accumulators to LDS and reduce deterministically in Wave 0 (order 0..3)
    if (lane == 0u) {
        s_wave_m[wave_id] = m_w;
        s_wave_l[wave_id] = l_w;
    }
    #pragma unroll
    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
        if (sb < n_sub) {
            s_wave_o[wave_id][(sb << 5u) + lane] = o_acc[sb];
        }
    }
    __syncthreads();

    if (wave_id != 0u) {
        return;
    }

    float m_tot = -INFINITY;
    #pragma unroll
    for (uint32_t w = 0u; w < kFa2Waves; ++w) {
        if (s_wave_l[w] > 0.0f) {
            m_tot = fmaxf(m_tot, s_wave_m[w]);
        }
    }

    float l_tot = 0.0f;
    float w_sc0 = 0.0f, w_sc1 = 0.0f, w_sc2 = 0.0f, w_sc3 = 0.0f;
    if (s_wave_l[0] > 0.0f) { w_sc0 = expf(s_wave_m[0] - m_tot); l_tot += s_wave_l[0] * w_sc0; }
    if (s_wave_l[1] > 0.0f) { w_sc1 = expf(s_wave_m[1] - m_tot); l_tot += s_wave_l[1] * w_sc1; }
    if (s_wave_l[2] > 0.0f) { w_sc2 = expf(s_wave_m[2] - m_tot); l_tot += s_wave_l[2] * w_sc2; }
    if (s_wave_l[3] > 0.0f) { w_sc3 = expf(s_wave_m[3] - m_tot); l_tot += s_wave_l[3] * w_sc3; }

    if (num_splits == 1u) {
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        #pragma unroll
        for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
            if (sb < n_sub) {
                const uint32_t d = (sb << 5u) + lane;
                float o_val = s_wave_o[0][d] * w_sc0 + s_wave_o[1][d] * w_sc1 +
                              s_wave_o[2][d] * w_sc2 + s_wave_o[3][d] * w_sc3;
                o_val *= inv_l;
                if (gate_f16 != nullptr) {
                    o_val *= safe_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
                }
                if (out_f16 != nullptr) {
                    out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
                }
                if (out_f32 != nullptr) {
                    out_f32[q_off + d] = o_val;
                }
            }
        }
    } else {
        const size_t slot_stride = static_cast<size_t>(head_dim) + 4u;
        const size_t slot_idx    = (static_cast<size_t>(t) * n_head_q + h_q) * num_splits + split_id;
        float*       dst         = scratch_f32 + slot_idx * slot_stride;
        if (lane == 0u) {
            dst[0] = m_tot;
            dst[1] = l_tot;
        }
        #pragma unroll
        for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
            if (sb < n_sub) {
                const uint32_t d = (sb << 5u) + lane;
                dst[4u + d] = s_wave_o[0][d] * w_sc0 + s_wave_o[1][d] * w_sc1 +
                              s_wave_o[2][d] * w_sc2 + s_wave_o[3][d] * w_sc3;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Batched Multi-Slot Decode Paged Split-Scale FlashAttention (B = 1..32, Static HIP Graph Ready)
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T>
__launch_bounds__(kFa2Threads)
__global__ void k_paged_fa2_decode_batched(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    float* __restrict__ scratch_f32,
    const runtime::BatchStepParams* __restrict__ batch_params_dev,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t num_splits,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    __shared__ float q_lds[256];
    __shared__ float s_wave_m[kFa2Waves];
    __shared__ float s_wave_l[kFa2Waves];
    __shared__ float s_wave_o[kFa2Waves][256];

    const uint32_t h_q      = blockIdx.x;
    const uint32_t slot_b   = blockIdx.y;
    const uint32_t split_id = blockIdx.z;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);
    const uint32_t n_sub     = head_dim >> 5u;
    const size_t   q_off     = (static_cast<size_t>(slot_b) * n_head_q + h_q) * head_dim;

    for (uint32_t d = tid; d < head_dim; d += kFa2Threads) {
        q_lds[d] = kv_u16_f16_to_f32(q_f16[q_off + d]);
    }
    __syncthreads();

    const uint32_t q_pos    = batch_params_dev->positions[slot_b];
    const uint32_t n_kv_dyn = batch_params_dev->seq_lens[slot_b];
    const int32_t* bt       = (swa_ring_blocks > 0u)
                                  ? (batch_params_dev->swa_block_tables_dev + batch_params_dev->swa_bt_offsets[slot_b])
                                  : (batch_params_dev->full_block_tables_dev + batch_params_dev->full_bt_offsets[slot_b]);

    const uint32_t kv_end   = (causal_flag != 0u)
                                  ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                  : n_kv_dyn;
    const uint32_t kv_start = (swa_window > 0u && q_pos >= swa_window)
                                  ? (q_pos - swa_window + 1u)
                                  : 0u;

    const uint32_t b_min      = kv_start / kKvBlockSize;
    const uint32_t b_max      = (kv_end > kv_start) ? ((kv_end + kKvBlockSize - 1u) / kKvBlockSize) : b_min;
    const uint32_t total_blks = b_max - b_min;
    const uint32_t blk_start  = b_min + (total_blks * split_id) / num_splits;
    const uint32_t blk_end    = b_min + (total_blks * (split_id + 1u)) / num_splits;

    float o_acc[kMaxSubBlks];
    #pragma unroll
    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
        o_acc[sb] = 0.0f;
    }
    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (uint32_t b = blk_start + wave_id; b < blk_end; b += kFa2Waves) {
        const uint32_t bt_idx      = (swa_ring_blocks > 0u) ? (b % swa_ring_blocks) : b;
        const uint32_t phys_blk    = static_cast<uint32_t>(bt[bt_idx]);
        const uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(K_T, n_head_kv, head_dim, phys_blk, h_kv);
        const uint8_t* v_head_base = v_pool + kv_head_base_offset_dev(V_T, n_head_kv, head_dim, phys_blk, h_kv);
        const uint32_t blk_kv0     = b * kKvBlockSize;

        float lane_score = -INFINITY;
        float m_blk      = -INFINITY;

        for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
            const uint32_t kv_pos = blk_kv0 + tok;
            const bool     valid  = (kv_pos >= kv_start && kv_pos < kv_end);
            float          score  = -INFINITY;
            if (valid) {
                float dot = 0.0f;
                #pragma unroll
                for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                    if (sb < n_sub) {
                        const float qv = q_lds[(sb << 5u) + lane];
                        const float kv = kv_dequant_lane_dev<K_T>(k_head_base, head_dim, tok, sb, lane);
                        dot = fmaf(qv, kv, dot);
                    }
                }
                score = wave32_sum(dot) * scale;
            }
            if (lane == tok) {
                lane_score = score;
            }
            m_blk = fmaxf(m_blk, score);
        }

        if (isfinite(m_blk)) {
            const float m_new = fmaxf(m_w, m_blk);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            #pragma unroll
            for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                o_acc[sb] *= alpha;
            }
            l_w *= alpha;
            m_w = m_new;

            const float lane_p = (lane < kKvBlockSize && isfinite(lane_score)) ? expf(lane_score - m_w) : 0.0f;

            for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
                const float p = __shfl(lane_p, static_cast<int>(tok));
                if (p > 0.0f) {
                    l_w += p;
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                        if (sb < n_sub) {
                            const float vv = kv_dequant_lane_dev<V_T>(v_head_base, head_dim, tok, sb, lane);
                            o_acc[sb] = fmaf(p, vv, o_acc[sb]);
                        }
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        s_wave_m[wave_id] = m_w;
        s_wave_l[wave_id] = l_w;
    }
    #pragma unroll
    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
        if (sb < n_sub) {
            s_wave_o[wave_id][(sb << 5u) + lane] = o_acc[sb];
        }
    }
    __syncthreads();

    if (wave_id != 0u) {
        return;
    }

    float m_tot = -INFINITY;
    #pragma unroll
    for (uint32_t w = 0u; w < kFa2Waves; ++w) {
        if (s_wave_l[w] > 0.0f) {
            m_tot = fmaxf(m_tot, s_wave_m[w]);
        }
    }

    float l_tot = 0.0f;
    float w_sc0 = 0.0f, w_sc1 = 0.0f, w_sc2 = 0.0f, w_sc3 = 0.0f;
    if (s_wave_l[0] > 0.0f) { w_sc0 = expf(s_wave_m[0] - m_tot); l_tot += s_wave_l[0] * w_sc0; }
    if (s_wave_l[1] > 0.0f) { w_sc1 = expf(s_wave_m[1] - m_tot); l_tot += s_wave_l[1] * w_sc1; }
    if (s_wave_l[2] > 0.0f) { w_sc2 = expf(s_wave_m[2] - m_tot); l_tot += s_wave_l[2] * w_sc2; }
    if (s_wave_l[3] > 0.0f) { w_sc3 = expf(s_wave_m[3] - m_tot); l_tot += s_wave_l[3] * w_sc3; }

    if (num_splits == 1u) {
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        #pragma unroll
        for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
            if (sb < n_sub) {
                const uint32_t d = (sb << 5u) + lane;
                float o_val = s_wave_o[0][d] * w_sc0 + s_wave_o[1][d] * w_sc1 +
                              s_wave_o[2][d] * w_sc2 + s_wave_o[3][d] * w_sc3;
                o_val *= inv_l;
                if (gate_f16 != nullptr) {
                    o_val *= safe_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
                }
                if (out_f16 != nullptr) {
                    out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
                }
                if (out_f32 != nullptr) {
                    out_f32[q_off + d] = o_val;
                }
            }
        }
    } else {
        const size_t slot_stride = static_cast<size_t>(head_dim) + 4u;
        const size_t slot_idx    = (static_cast<size_t>(slot_b) * n_head_q + h_q) * num_splits + split_id;
        float*       dst         = scratch_f32 + slot_idx * slot_stride;
        if (lane == 0u) {
            dst[0] = m_tot;
            dst[1] = l_tot;
        }
        #pragma unroll
        for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
            if (sb < n_sub) {
                const uint32_t d = (sb << 5u) + lane;
                dst[4u + d] = s_wave_o[0][d] * w_sc0 + s_wave_o[1][d] * w_sc1 +
                              s_wave_o[2][d] * w_sc2 + s_wave_o[3][d] * w_sc3;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill Paged Split-Scale FlashAttention (T > 16, 4 Query Tokens per Workgroup)
// Cooperatively dequantizes 16-token K and V blocks into LDS (4x reuse!).
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T>
__launch_bounds__(kFa2Threads)
__global__ void k_paged_fa2_prefill(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const uint32_t* __restrict__ tree_mask_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    __shared__ float kv_lds[kKvBlockSize][256];
    __shared__ float q_lds[kFa2Waves][256];

    const uint32_t h_q     = blockIdx.x;
    const uint32_t t_tile  = blockIdx.y * kFa2Waves;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t t       = t_tile + wave_id;
    const bool     t_valid = (t < T);

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);
    const uint32_t n_sub     = head_dim >> 5u;

    const uint32_t  n_kv_dyn   = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t  q_base_dyn = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const int32_t*  bt         = (block_table_override != nullptr)
                                     ? block_table_override
                                     : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const uint32_t* tmask      = (tree_mask_override != nullptr)
                                     ? tree_mask_override
                                     : ((step_params_dev != nullptr) ? step_params_dev->tree_mask_dev : nullptr);

    const bool     has_tree   = (tmask != nullptr);
    const uint32_t n_prefix   = (has_tree && n_kv_dyn >= T) ? (n_kv_dyn - T) : 0u;
    const uint32_t tmask_bits = (has_tree && t_valid) ? tmask[t] : 0u;

    // Load 4 query tokens into q_lds[0..3]
    if (t_valid) {
        const size_t q_off = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;
        #pragma unroll
        for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
            if (sb < n_sub) {
                const uint32_t d = (sb << 5u) + lane;
                q_lds[wave_id][d] = kv_u16_f16_to_f32(q_f16[q_off + d]);
            }
        }
    }
    __syncthreads();

    const uint32_t q_pos_lo = q_base_dyn + t_tile;
    const uint32_t t_hi_idx = (t_tile + kFa2Waves - 1u < T) ? (t_tile + kFa2Waves - 1u) : (T - 1u);
    const uint32_t q_pos_hi = q_base_dyn + t_hi_idx;

    const uint32_t tile_kv_start = (swa_window > 0u && q_pos_lo >= swa_window)
                                       ? (q_pos_lo - swa_window + 1u)
                                       : 0u;
    const uint32_t tile_kv_end   = (!has_tree && (causal_flag != 0u))
                                       ? ((q_pos_hi + 1u < n_kv_dyn) ? (q_pos_hi + 1u) : n_kv_dyn)
                                       : n_kv_dyn;

    const uint32_t b_min = tile_kv_start / kKvBlockSize;
    const uint32_t b_max = (tile_kv_end > tile_kv_start)
                               ? ((tile_kv_end + kKvBlockSize - 1u) / kKvBlockSize)
                               : b_min;

    const uint32_t q_depth  = (has_tree && tmask_bits != 0u)
                                  ? (static_cast<uint32_t>(__popc(tmask_bits)) - 1u)
                                  : t;
    const uint32_t q_pos    = q_base_dyn + q_depth;
    const uint32_t kv_start = (swa_window > 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
    const uint32_t kv_end   = (!has_tree && (causal_flag != 0u))
                                  ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                  : n_kv_dyn;

    float o_acc[kMaxSubBlks];
    #pragma unroll
    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
        o_acc[sb] = 0.0f;
    }
    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (uint32_t b = b_min; b < b_max; ++b) {
        const uint32_t bt_idx      = (swa_ring_blocks > 0u) ? (b % swa_ring_blocks) : b;
        const uint32_t phys_blk    = static_cast<uint32_t>(bt[bt_idx]);
        const uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(K_T, n_head_kv, head_dim, phys_blk, h_kv);
        const uint8_t* v_head_base = v_pool + kv_head_base_offset_dev(V_T, n_head_kv, head_dim, phys_blk, h_kv);
        const uint32_t blk_kv0     = b * kKvBlockSize;

        // Cooperatively dequantize 16 K tokens into kv_lds (4 tokens per wave)
        for (uint32_t tok = wave_id; tok < kKvBlockSize; tok += kFa2Waves) {
            #pragma unroll
            for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                if (sb < n_sub) {
                    const uint32_t d = (sb << 5u) + lane;
                    kv_lds[tok][d] = kv_dequant_lane_dev<K_T>(k_head_base, head_dim, tok, sb, lane);
                }
            }
        }
        __syncthreads();

        float lane_p = 0.0f;
        bool  has_any = false;
        if (t_valid) {
            float lane_score = -INFINITY;
            float m_blk      = -INFINITY;
            for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
                const uint32_t kv_pos = blk_kv0 + tok;
                bool valid = (kv_pos >= kv_start && kv_pos < kv_end);
                if (valid && has_tree && kv_pos >= n_prefix) {
                    const uint32_t tree_idx = kv_pos - n_prefix;
                    valid = (tree_idx < 32u) && (((tmask_bits >> tree_idx) & 1u) != 0u);
                }
                float score = -INFINITY;
                if (valid) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                        if (sb < n_sub) {
                            const uint32_t d = (sb << 5u) + lane;
                            dot = fmaf(q_lds[wave_id][d], kv_lds[tok][d], dot);
                        }
                    }
                    score = wave32_sum(dot) * scale;
                }
                if (lane == tok) {
                    lane_score = score;
                }
                m_blk = fmaxf(m_blk, score);
            }

            if (isfinite(m_blk)) {
                has_any = true;
                const float m_new = fmaxf(m_w, m_blk);
                const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
                #pragma unroll
                for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                    o_acc[sb] *= alpha;
                }
                l_w *= alpha;
                m_w = m_new;
                lane_p = (lane < kKvBlockSize && isfinite(lane_score)) ? expf(lane_score - m_w) : 0.0f;
            }
        }
        __syncthreads();

        // Cooperatively dequantize 16 V tokens into kv_lds (4 tokens per wave)
        for (uint32_t tok = wave_id; tok < kKvBlockSize; tok += kFa2Waves) {
            #pragma unroll
            for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                if (sb < n_sub) {
                    const uint32_t d = (sb << 5u) + lane;
                    kv_lds[tok][d] = kv_dequant_lane_dev<V_T>(v_head_base, head_dim, tok, sb, lane);
                }
            }
        }
        __syncthreads();

        if (t_valid && has_any) {
            for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
                const float p = __shfl(lane_p, static_cast<int>(tok));
                if (p > 0.0f) {
                    l_w += p;
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
                        if (sb < n_sub) {
                            const uint32_t d = (sb << 5u) + lane;
                            o_acc[sb] = fmaf(p, kv_lds[tok][d], o_acc[sb]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!t_valid) {
        return;
    }

    const size_t q_off = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;
    const float  inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    #pragma unroll
    for (uint32_t sb = 0u; sb < kMaxSubBlks; ++sb) {
        if (sb < n_sub) {
            const uint32_t d = (sb << 5u) + lane;
            float o_val = o_acc[sb] * inv_l;
            if (gate_f16 != nullptr) {
                o_val *= safe_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
            }
            if (out_f16 != nullptr) {
                out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
            }
            if (out_f32 != nullptr) {
                out_f32[q_off + d] = o_val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-Throughput Wave32 WMMA Prefill Paged FlashAttention-2 (BM=64, BN=16)
// Supports HEAD_DIM = 64 and 128 across ALL 6 split-scale KV dtypes on RDNA3 & RDNA4.
// 4 Wave32s (128 threads): each wave owns 16 Q tokens (64 Q tokens/WG share K & V in LDS).
// Uses pure 16x16x16 FP16->FP32 WMMA for BOTH S = Q @ K^T and O += P @ V, with
// register-only online softmax via 4 half-wave shuffles (ZERO VGPR spills!).
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T, uint32_t HEAD_DIM>
__launch_bounds__(kFa2Threads, 2)
__global__ void k_paged_fa2_prefill_wmma(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    static_assert(HEAD_DIM == 64u || HEAD_DIM == 128u, "WMMA FA2 prefill supports HEAD_DIM 64 or 128");
    constexpr uint32_t kDBlocks   = HEAD_DIM / 16u;
    constexpr uint32_t kNSub      = HEAD_DIM / 32u;
    constexpr uint32_t kQStride   = HEAD_DIM + 8u; // Multiple of 8 (_Float16), 16B aligned, bank-conflict-free
    constexpr uint32_t kPStride   = 24u;           // Multiple of 8 (_Float16), 48B aligned, bank-conflict-free

    __shared__ _Float16 q_lds[64][kQStride];
    __shared__ _Float16 k_lds[kKvBlockSize][kQStride];
    __shared__ _Float16 vt_lds[HEAD_DIM][kPStride];
    __shared__ _Float16 p_lds[64][kPStride];

    const uint32_t h_q     = blockIdx.x;
    const uint32_t t_tile  = blockIdx.y * 64u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);

    const uint32_t n_kv_dyn   = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t q_base_dyn = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const int32_t* bt         = (block_table_override != nullptr)
                                    ? block_table_override
                                    : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);

    // Load 64 Q tokens into q_lds (vectorized 64-bit/32-bit coalesced loads; each wave owns 16 rows!)
    const uint32_t w_t0 = wave_id * 16u;
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t gt = t_tile + w_t0 + r;
        if constexpr (HEAD_DIM == 128u) {
            const uint2 val = (gt < T)
                ? reinterpret_cast<const uint2*>(q_f16 + (static_cast<size_t>(gt) * n_head_q + h_q) * 128u)[lane]
                : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&q_lds[w_t0 + r][lane * 4u]) = val;
        } else {
            const uint32_t val = (gt < T)
                ? reinterpret_cast<const uint32_t*>(q_f16 + (static_cast<size_t>(gt) * n_head_q + h_q) * 64u)[lane]
                : 0u;
            *reinterpret_cast<uint32_t*>(&q_lds[w_t0 + r][lane * 2u]) = val;
        }
    }

    const uint32_t q_pos_lo = q_base_dyn + t_tile;
    const uint32_t t_hi_idx = (t_tile + 63u < T) ? (t_tile + 63u) : (T - 1u);
    const uint32_t q_pos_hi = q_base_dyn + t_hi_idx;

    const uint32_t tile_kv_start    = (swa_window > 0u && q_pos_lo >= swa_window)
                                          ? (q_pos_lo - swa_window + 1u)
                                          : 0u;
    const uint32_t tile_kv_end      = (causal_flag != 0u)
                                          ? ((q_pos_hi + 1u < n_kv_dyn) ? (q_pos_hi + 1u) : n_kv_dyn)
                                          : n_kv_dyn;
    const uint32_t tile_kv_start_hi = (swa_window > 0u && q_pos_hi >= swa_window)
                                          ? (q_pos_hi - swa_window + 1u)
                                          : 0u;
    const uint32_t tile_kv_end_lo   = (causal_flag != 0u)
                                          ? ((q_pos_lo + 1u < n_kv_dyn) ? (q_pos_lo + 1u) : n_kv_dyn)
                                          : n_kv_dyn;
    const bool     tile_full_t      = (t_tile + 64u <= T);

    const uint32_t b_min = tile_kv_start / kKvBlockSize;
    const uint32_t b_max = (tile_kv_end > tile_kv_start)
                               ? ((tile_kv_end + kKvBlockSize - 1u) / kKvBlockSize)
                               : b_min;

    Float8 o_acc[kDBlocks];
    #pragma unroll
    for (uint32_t db = 0u; db < kDBlocks; ++db) {
        o_acc[db] = wmma_zero_acc();
    }
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }

    const uint32_t kv_tok     = wmma_out_col(lane); // 0..15
    const float    scale_log2 = scale * 1.44269504088896340736f; // scale * log2(e) -> single-instr v_exp_f32!

    for (uint32_t b = b_min; b < b_max; ++b) {
        const uint32_t bt_idx      = (swa_ring_blocks > 0u) ? (b % swa_ring_blocks) : b;
        const uint32_t phys_blk    = static_cast<uint32_t>(bt[bt_idx]);
        const uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(K_T, n_head_kv, HEAD_DIM, phys_blk, h_kv);
        const uint8_t* v_head_base = v_pool + kv_head_base_offset_dev(V_T, n_head_kv, HEAD_DIM, phys_blk, h_kv);
        const uint32_t blk_kv0     = b * kKvBlockSize;
        const bool     interior    = tile_full_t && (blk_kv0 >= tile_kv_start_hi) && (blk_kv0 + kKvBlockSize <= tile_kv_end_lo);

        // 1. Overlap BOTH K and V cooperative loads before a SINGLE __syncthreads() (2 barriers/blk instead of 4!)
        for (uint32_t tok = wave_id; tok < kKvBlockSize; tok += kFa2Waves) {
            const uint32_t kv_t      = blk_kv0 + tok;
            const bool     tok_valid = interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end));
            if constexpr (K_T == KvDtype::F16 && HEAD_DIM == 128u) {
                const uint2 val = tok_valid
                    ? reinterpret_cast<const uint2*>(k_head_base + static_cast<size_t>(tok) * 256u)[lane]
                    : make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&k_lds[tok][lane * 4u]) = val;
            } else if constexpr (K_T == KvDtype::F16 && HEAD_DIM == 64u) {
                const uint32_t val = tok_valid
                    ? reinterpret_cast<const uint32_t*>(k_head_base + static_cast<size_t>(tok) * 128u)[lane]
                    : 0u;
                *reinterpret_cast<uint32_t*>(&k_lds[tok][lane * 2u]) = val;
            } else {
                #pragma unroll
                for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                    const uint32_t d = (sb << 5u) + lane;
                    k_lds[tok][d] = tok_valid
                        ? static_cast<_Float16>(kv_dequant_lane_dev<K_T>(k_head_base, HEAD_DIM, tok, sb, lane))
                        : static_cast<_Float16>(0.0f);
                }
            }
        }
        // Vectorized 4-token packed V load & transpose into vt_lds (4x fewer LDS stores for F16 HEAD_DIM=128!)
        if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 128u) {
            const uint32_t tok0 = wave_id * 4u;
            const auto load_v_u2 = [&](uint32_t t_off) -> uint2 {
                const uint32_t kv_t = blk_kv0 + tok0 + t_off;
                const bool tv = interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end));
                return tv ? reinterpret_cast<const uint2*>(v_head_base + static_cast<size_t>(tok0 + t_off) * 256u)[lane]
                          : make_uint2(0u, 0u);
            };
            const uint2 r0 = load_v_u2(0u);
            const uint2 r1 = load_v_u2(1u);
            const uint2 r2 = load_v_u2(2u);
            const uint2 r3 = load_v_u2(3u);
            const uint32_t d0 = lane * 4u;
            // Pack 4 consecutive tokens [tok0..tok0+3] for each of d0+0..d0+3 into 64-bit uint2 stores!
            *reinterpret_cast<uint2*>(&vt_lds[d0 + 0u][tok0]) = make_uint2(
                (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16u),
                (r2.x & 0xFFFFu) | ((r3.x & 0xFFFFu) << 16u));
            *reinterpret_cast<uint2*>(&vt_lds[d0 + 1u][tok0]) = make_uint2(
                (r0.x >> 16u) | (r1.x & 0xFFFF0000u),
                (r2.x >> 16u) | (r3.x & 0xFFFF0000u));
            *reinterpret_cast<uint2*>(&vt_lds[d0 + 2u][tok0]) = make_uint2(
                (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16u),
                (r2.y & 0xFFFFu) | ((r3.y & 0xFFFFu) << 16u));
            *reinterpret_cast<uint2*>(&vt_lds[d0 + 3u][tok0]) = make_uint2(
                (r0.y >> 16u) | (r1.y & 0xFFFF0000u),
                (r2.y >> 16u) | (r3.y & 0xFFFF0000u));
        } else {
            for (uint32_t tok = wave_id; tok < kKvBlockSize; tok += kFa2Waves) {
                const uint32_t kv_t      = blk_kv0 + tok;
                const bool     tok_valid = interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end));
                if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 64u) {
                    const uint32_t raw = tok_valid
                        ? reinterpret_cast<const uint32_t*>(v_head_base + static_cast<size_t>(tok) * 128u)[lane]
                        : 0u;
                    _Float16 h2[2];
                    __builtin_memcpy(h2, &raw, 4u);
                    const uint32_t d0 = lane * 2u;
                    vt_lds[d0 + 0u][tok] = h2[0];
                    vt_lds[d0 + 1u][tok] = h2[1];
                } else {
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                        const uint32_t d = (sb << 5u) + lane;
                        vt_lds[d][tok] = tok_valid
                            ? static_cast<_Float16>(kv_dequant_lane_dev<V_T>(v_head_base, HEAD_DIM, tok, sb, lane))
                            : static_cast<_Float16>(0.0f);
                    }
                }
            }
        }
        __syncthreads();

        // 2. S = Q @ K^T (16x16 per wave) via kDBlocks Wave32 WMMAs
        Float8 s_acc = wmma_zero_acc();
        #pragma unroll
        for (uint32_t db = 0u; db < kDBlocks; ++db) {
            const WmmaFragAB qf = wmma_load_frag_lds(&q_lds[w_t0][db * 16u], kQStride, lane);
            const WmmaFragAB kf = wmma_load_frag_lds(&k_lds[0][db * 16u], kQStride, lane);
            s_acc = wmma_f32_16x16x16_f16(qf, kf, s_acc);
        }

        // 3. Masking + hardware exp2f online softmax in registers -> p_lds (single-wave LDS fence!)
        const uint32_t kv_pos = blk_kv0 + kv_tok;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m_local = wmma_out_row(lane, i);
            float s;
            if (interior) {
                s = s_acc[i] * scale_log2;
            } else {
                const uint32_t gt         = t_tile + w_t0 + m_local;
                const uint32_t q_pos      = q_base_dyn + gt;
                const uint32_t q_kv_start = (swa_window > 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
                const uint32_t q_kv_end   = (causal_flag != 0u)
                                                ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                                : n_kv_dyn;
                const bool valid = (gt < T) && (kv_pos >= q_kv_start) && (kv_pos < q_kv_end);
                s = valid ? (s_acc[i] * scale_log2) : -INFINITY;
            }

            float m_blk = fa2_reduce16_max(s);

            float p_val = 0.0f;
            if (interior || isfinite(m_blk)) {
                if (m_blk > m_row[i]) {
                    const float alpha = (l_row[i] > 0.0f) ? fa2_fast_exp2f(m_row[i] - m_blk) : 0.0f;
                    #pragma unroll
                    for (uint32_t db = 0u; db < kDBlocks; ++db) {
                        o_acc[db][i] *= alpha;
                    }
                    l_row[i] *= alpha;
                    m_row[i]  = m_blk;
                }
                p_val = (interior || isfinite(s)) ? fa2_fast_exp2f(s - m_row[i]) : 0.0f;
                const float l_blk = fa2_reduce16_sum(p_val);
                l_row[i] += l_blk;
            }
            p_lds[w_t0 + m_local][kv_tok] = static_cast<_Float16>(p_val);
        }
        // Each wave only reads its own p_lds rows; vt_lds was already populated before barrier #1!
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
#else
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
#endif

        // 4. O += P @ V (16xHEAD_DIM per wave) via kDBlocks Wave32 WMMAs
        const WmmaFragAB pf = wmma_load_frag_lds(&p_lds[w_t0][0], kPStride, lane);
        #pragma unroll
        for (uint32_t db = 0u; db < kDBlocks; ++db) {
            const WmmaFragAB vf = wmma_load_frag_lds(&vt_lds[db * 16u][0], kPStride, lane);
            o_acc[db] = wmma_f32_16x16x16_f16(pf, vf, o_acc[db]);
        }
        __syncthreads();
    }

    // 6. Epilogue: divide by l_row, apply optional attention output gate, write out_f16 / out_f32
    // Keep outer loop unroll(1) to prevent 64x sigmoid expansion & keep VGPRs low (2x occupancy!).
    const uint32_t col = wmma_out_col(lane);
    #pragma unroll 1
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t gt = t_tile + w_t0 + wmma_out_row(lane, i);
        if (gt >= T) {
            continue;
        }
        const float  inv_l = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
        const size_t q_off = (static_cast<size_t>(gt) * n_head_q + h_q) * HEAD_DIM;
        #pragma unroll
        for (uint32_t db = 0u; db < kDBlocks; ++db) {
            const uint32_t d = db * 16u + col;
            float o_val = o_acc[db][i] * inv_l;
            if (gate_f16 != nullptr) {
                o_val *= safe_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
            }
            if (out_f16 != nullptr) {
                out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
            }
            if (out_f32 != nullptr) {
                out_f32[q_off + d] = o_val;
            }
        }
    }
}

__device__ __forceinline__ void wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#else
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
#endif
}

__device__ __forceinline__ uint2 fa2_shfl_xor_u2(uint2 v, int mask) {
    return make_uint2(
        static_cast<uint32_t>(__shfl_xor(static_cast<int>(v.x), mask)),
        static_cast<uint32_t>(__shfl_xor(static_cast<int>(v.y), mask)));
}

template <KvDtype D>
inline constexpr bool kFastCompactKv128 =
    (D == KvDtype::Q8 || D == KvDtype::Q6 || D == KvDtype::Q4 || D == KvDtype::Fp8);

template <KvDtype D>
struct RawKv4Tok128 {
    uint4    q{};
    uint32_t sc = 0u;
};

template <>
struct RawKv4Tok128<KvDtype::Q8> {
    uint4    q{};
    uint16_t sc = 0u;
};

template <>
struct RawKv4Tok128<KvDtype::Fp8> {
    uint4    q{};
    uint16_t sc = 0u;
};

template <>
struct RawKv4Tok128<KvDtype::Q6> {
    uint2    q{};
    uint32_t hi = 0u;
    uint32_t sc = 0u;
};

template <>
struct RawKv4Tok128<KvDtype::Q4> {
    uint2    q{};
    uint32_t sc = 0u;
};

template <KvDtype D>
__device__ __forceinline__ RawKv4Tok128<D> load_raw_kv_4tok_128(
    const uint8_t* __restrict__ head_base,
    uint32_t local_t0,
    uint32_t lane,
    bool tok_valid) {
    RawKv4Tok128<D> r{};
    if (!tok_valid) {
        return r;
    }
    const uint32_t dt   = lane >> 3u;
    const uint32_t sb   = (lane & 7u) >> 1u;
    const uint32_t ltok = local_t0 + dt;
    if constexpr (D == KvDtype::Q8 || D == KvDtype::Fp8) {
        r.q  = reinterpret_cast<const uint4*>(head_base + static_cast<size_t>(local_t0) * 128u)[lane];
        r.sc = reinterpret_cast<const uint16_t*>(head_base + 2048u)[ltok * 4u + sb];
    } else if constexpr (D == KvDtype::Q6) {
        r.q  = reinterpret_cast<const uint2*>(head_base + static_cast<size_t>(local_t0) * 64u)[lane];
        r.hi = reinterpret_cast<const uint32_t*>(head_base + 1024u + static_cast<size_t>(local_t0) * 32u)[lane];
        r.sc = reinterpret_cast<const uint32_t*>(head_base + 1536u)[ltok * 4u + sb];
    } else if constexpr (D == KvDtype::Q4) {
        r.q  = reinterpret_cast<const uint2*>(head_base + static_cast<size_t>(local_t0) * 64u)[lane];
        r.sc = reinterpret_cast<const uint32_t*>(head_base + 1024u)[ltok * 4u + sb];
    }
    return r;
}

using Fa2Half2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ Fa2Half2 fa2_u32_as_f16x2(uint32_t u) {
    Fa2Half2 h{};
    __builtin_memcpy(&h, &u, sizeof(uint32_t));
    return h;
}

template <KvDtype D>
__device__ __forceinline__ void decode_raw_kv_16_f16(
    const RawKv4Tok128<D>& r,
    _Float16 out16[16]) {
    if constexpr (D == KvDtype::Q8) {
        // Native packed FP16 dequant: int8 in [-128,127] -> xor 0x80 -> [0,255] -> 0x6400|u = 1024+u -> sub 1152.0h -> mul d (bit-exact FP16, 2x VALU rate!)
        const uint32_t d_u32 = static_cast<uint32_t>(r.sc) | (static_cast<uint32_t>(r.sc) << 16u);
        const Fa2Half2 d2    = fa2_u32_as_f16x2(d_u32);
        const Fa2Half2 bias2 = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
        const uint32_t ws[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t wu  = ws[i] ^ 0x80808080u;
            const Fa2Half2 h02 = (fa2_u32_as_f16x2((wu & 0x00FF00FFu) | 0x64006400u) + bias2) * d2;
            const Fa2Half2 h13 = (fa2_u32_as_f16x2(((wu >> 8u) & 0x00FF00FFu) | 0x64006400u) + bias2) * d2;
            out16[i * 4u + 0u] = h02[0];
            out16[i * 4u + 1u] = h13[0];
            out16[i * 4u + 2u] = h02[1];
            out16[i * 4u + 3u] = h13[1];
        }
    } else if constexpr (D == KvDtype::Fp8) {
        const float    d     = kv_u16_f16_to_f32(r.sc);
        const uint32_t ws[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t w = ws[i];
            out16[i * 4u + 0u] = static_cast<_Float16>(d * fp8_e4m3_to_f32_dev(static_cast<uint8_t>(w & 0xFFu)));
            out16[i * 4u + 1u] = static_cast<_Float16>(d * fp8_e4m3_to_f32_dev(static_cast<uint8_t>((w >> 8u) & 0xFFu)));
            out16[i * 4u + 2u] = static_cast<_Float16>(d * fp8_e4m3_to_f32_dev(static_cast<uint8_t>((w >> 16u) & 0xFFu)));
            out16[i * 4u + 3u] = static_cast<_Float16>(d * fp8_e4m3_to_f32_dev(static_cast<uint8_t>((w >> 24u) & 0xFFu)));
        }
    } else if constexpr (D == KvDtype::Q6) {
        // Native packed FP16 dequant: combine 4-bit lo nibble + 2-bit hi crumb -> exact [0..63] in FP16 mantissa!
        // Compute p04 and p8c sequentially per j with sched_barrier to bound live VGPR pressure (0 spills on gfx11/gfx12).
        const uint32_t d_lo  = r.sc & 0xFFFFu;
        const uint32_t m_hi  = r.sc >> 16u;
        const Fa2Half2 d2    = fa2_u32_as_f16x2(d_lo | (d_lo << 16u));
        const Fa2Half2 m2    = fa2_u32_as_f16x2(m_hi | (m_hi << 16u));
        const Fa2Half2 bias2 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
        const uint32_t w0    = r.q.x;
        const uint32_t w1    = r.q.y;
        const uint32_t hi_w  = r.hi;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t hs  = hi_w >> (j * 2u);
            const uint32_t q04 = ((w0 >> (j * 4u)) & 0x000F000Fu) |
                                 ((hs & 0x00000003u) << 4u) | ((hs & 0x00000300u) << 12u);
            const Fa2Half2 p04 = (fa2_u32_as_f16x2(q04 | 0x64006400u) + bias2) * d2 + m2;
            out16[j]      = p04[0];
            out16[j + 4u] = p04[1];
            const uint32_t q8c = ((w1 >> (j * 4u)) & 0x000F000Fu) |
                                 ((hs & 0x00030000u) >> 12u) | ((hs & 0x03000000u) >> 4u);
            const Fa2Half2 p8c = (fa2_u32_as_f16x2(q8c | 0x64006400u) + bias2) * d2 + m2;
            out16[j + 8u]  = p8c[0];
            out16[j + 12u] = p8c[1];
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    } else if constexpr (D == KvDtype::Q4) {
        // Native packed FP16 dequant: nibble pairs (j, j+4) directly match V transpose layout (0,4),(1,5),(2,6),(3,7)!
        const uint32_t d_lo  = r.sc & 0xFFFFu;
        const uint32_t m_hi  = r.sc >> 16u;
        const Fa2Half2 d2    = fa2_u32_as_f16x2(d_lo | (d_lo << 16u));
        const Fa2Half2 m2    = fa2_u32_as_f16x2(m_hi | (m_hi << 16u));
        const Fa2Half2 bias2 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
        const uint32_t w0    = r.q.x;
        const uint32_t w1    = r.q.y;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const Fa2Half2 p04 = (fa2_u32_as_f16x2(((w0 >> (j * 4u)) & 0x000F000Fu) | 0x64006400u) + bias2) * d2 + m2;
            const Fa2Half2 p8c = (fa2_u32_as_f16x2(((w1 >> (j * 4u)) & 0x000F000Fu) | 0x64006400u) + bias2) * d2 + m2;
            out16[j]       = p04[0];
            out16[j + 4u]  = p04[1];
            out16[j + 8u]  = p8c[0];
            out16[j + 12u] = p8c[1];
        }
    }
}

// 16B-aligned XOR swizzle for vt_lds[HEAD_DIM][8] (uint2 = 4 _Float16 tokens per chunk, 64B/row = 16 banks).
// Preserves 16B (uint4) alignment for ds_load_b128 WMMA reads (0-way bank conflicts!) while eliminating
// 16-way/8-way ds_store_b64 conflicts on F16 and Q8/Q6/Q4/Fp8 V-transposes.
__device__ __forceinline__ uint32_t vt_lds_swiz_u2(uint32_t d, uint32_t c8) {
    return c8 ^ ((((d >> 1u) ^ (d >> 3u) ^ (d >> 4u)) & 3u) << 1u);
}

__device__ __forceinline__ WmmaFragAB wmma_load_vt_swiz_lds(
    const uint2 (*vt_lds)[8],
    uint32_t db_base_d,
    uint32_t half_blk_c8, // 0 for tokens 0..15, 4 for tokens 16..31
    uint32_t lane) {
    WmmaFragAB frag{};
    const uint32_t d = db_base_d + (lane & 15u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t c8  = half_blk_c8 + ((lane >> 4u) << 1u);
    const uint4    raw = *reinterpret_cast<const uint4*>(&vt_lds[d][vt_lds_swiz_u2(d, c8)]);
    __builtin_memcpy(&frag, &raw, sizeof(WmmaFragAB));
#else
    const uint4 raw0 = *reinterpret_cast<const uint4*>(&vt_lds[d][vt_lds_swiz_u2(d, half_blk_c8)]);
    const uint4 raw1 = *reinterpret_cast<const uint4*>(&vt_lds[d][vt_lds_swiz_u2(d, half_blk_c8 + 2u)]);
    uint4 tmp[2] = {raw0, raw1};
    __builtin_memcpy(&frag, tmp, sizeof(WmmaFragAB));
#endif
    return frag;
}

__device__ __forceinline__ void store_v_4tok_16dim_transposed_128_swiz(
    const _Float16 vh[16],
    uint32_t lane,
    uint32_t c8,
    uint2 (*vt_lds)[8]) {
    const uint32_t b     = lane & 7u;
    const uint32_t dt    = lane >> 3u;
    const uint32_t elem0 = b * 16u;

    const uint2 u0 = make_uint2(pack_f16x2(vh[0], vh[4]), pack_f16x2(vh[8],  vh[12]));
    const uint2 u1 = make_uint2(pack_f16x2(vh[1], vh[5]), pack_f16x2(vh[9],  vh[13]));
    const uint2 u2 = make_uint2(pack_f16x2(vh[2], vh[6]), pack_f16x2(vh[10], vh[14]));
    const uint2 u3 = make_uint2(pack_f16x2(vh[3], vh[7]), pack_f16x2(vh[11], vh[15]));

    const bool  odd_dt = ((dt & 1u) != 0u);
    const uint2 r0     = fa2_shfl_xor_u2(odd_dt ? u0 : u1, 8);
    const uint2 r1     = fa2_shfl_xor_u2(odd_dt ? u2 : u3, 8);
    const uint2 keep0  = odd_dt ? u1 : u0;
    const uint2 keep1  = odd_dt ? u3 : u2;
    const uint2 e0     = odd_dt ? r0    : keep0;
    const uint2 o0     = odd_dt ? keep0 : r0;
    const uint2 e2     = odd_dt ? r1    : keep1;
    const uint2 o2     = odd_dt ? keep1 : r1;

    const bool  hi_dt  = ((dt & 2u) != 0u);
    const uint2 re     = fa2_shfl_xor_u2(hi_dt ? e0 : e2, 16);
    const uint2 ro     = fa2_shfl_xor_u2(hi_dt ? o0 : o2, 16);
    const uint2 t0     = hi_dt ? re : e0;
    const uint2 t1     = hi_dt ? ro : o0;
    const uint2 t2     = hi_dt ? e2 : re;
    const uint2 t3     = hi_dt ? o2 : ro;

    const uint32_t d_base = elem0 + dt;
    vt_lds[d_base + 0u][vt_lds_swiz_u2(d_base + 0u, c8)] = make_uint2(
        (t0.x & 0xFFFFu) | ((t1.x & 0xFFFFu) << 16u),
        (t2.x & 0xFFFFu) | ((t3.x & 0xFFFFu) << 16u));
    vt_lds[d_base + 4u][vt_lds_swiz_u2(d_base + 4u, c8)] = make_uint2(
        (t0.x >> 16u) | (t1.x & 0xFFFF0000u),
        (t2.x >> 16u) | (t3.x & 0xFFFF0000u));
    vt_lds[d_base + 8u][vt_lds_swiz_u2(d_base + 8u, c8)] = make_uint2(
        (t0.y & 0xFFFFu) | ((t1.y & 0xFFFFu) << 16u),
        (t2.y & 0xFFFFu) | ((t3.y & 0xFFFFu) << 16u));
    vt_lds[d_base + 12u][vt_lds_swiz_u2(d_base + 12u, c8)] = make_uint2(
        (t0.y >> 16u) | (t1.y & 0xFFFF0000u),
        (t2.y >> 16u) | (t3.y & 0xFFFF0000u));
}

// 4-token x 16-dim register transpose -> 4x 64-bit ds_store_b64 into vt_lds[HEAD_DIM][40]
__device__ __forceinline__ void store_v_4tok_16dim_transposed_128(
    const _Float16 vh[16],
    uint32_t lane,
    uint32_t lds_t0,
    _Float16 (*vt_lds)[40]) {
    const uint32_t b     = lane & 7u;
    const uint32_t dt    = lane >> 3u;
    const uint32_t elem0 = b * 16u;

    const uint2 u0 = make_uint2(pack_f16x2(vh[0], vh[4]), pack_f16x2(vh[8],  vh[12]));
    const uint2 u1 = make_uint2(pack_f16x2(vh[1], vh[5]), pack_f16x2(vh[9],  vh[13]));
    const uint2 u2 = make_uint2(pack_f16x2(vh[2], vh[6]), pack_f16x2(vh[10], vh[14]));
    const uint2 u3 = make_uint2(pack_f16x2(vh[3], vh[7]), pack_f16x2(vh[11], vh[15]));

    const bool  odd_dt = ((dt & 1u) != 0u);
    const uint2 r0     = fa2_shfl_xor_u2(odd_dt ? u0 : u1, 8);
    const uint2 r1     = fa2_shfl_xor_u2(odd_dt ? u2 : u3, 8);
    const uint2 keep0  = odd_dt ? u1 : u0;
    const uint2 keep1  = odd_dt ? u3 : u2;
    const uint2 e0     = odd_dt ? r0    : keep0;
    const uint2 o0     = odd_dt ? keep0 : r0;
    const uint2 e2     = odd_dt ? r1    : keep1;
    const uint2 o2     = odd_dt ? keep1 : r1;

    const bool  hi_dt  = ((dt & 2u) != 0u);
    const uint2 re     = fa2_shfl_xor_u2(hi_dt ? e0 : e2, 16);
    const uint2 ro     = fa2_shfl_xor_u2(hi_dt ? o0 : o2, 16);
    const uint2 t0     = hi_dt ? re : e0;
    const uint2 t1     = hi_dt ? ro : o0;
    const uint2 t2     = hi_dt ? e2 : re;
    const uint2 t3     = hi_dt ? o2 : ro;

    const uint32_t d_base = elem0 + dt;
    *reinterpret_cast<uint2*>(&vt_lds[d_base + 0u][lds_t0]) = make_uint2(
        (t0.x & 0xFFFFu) | ((t1.x & 0xFFFFu) << 16u),
        (t2.x & 0xFFFFu) | ((t3.x & 0xFFFFu) << 16u));
    *reinterpret_cast<uint2*>(&vt_lds[d_base + 4u][lds_t0]) = make_uint2(
        (t0.x >> 16u) | (t1.x & 0xFFFF0000u),
        (t2.x >> 16u) | (t3.x & 0xFFFF0000u));
    *reinterpret_cast<uint2*>(&vt_lds[d_base + 8u][lds_t0]) = make_uint2(
        (t0.y & 0xFFFFu) | ((t1.y & 0xFFFFu) << 16u),
        (t2.y & 0xFFFFu) | ((t3.y & 0xFFFFu) << 16u));
    *reinterpret_cast<uint2*>(&vt_lds[d_base + 12u][lds_t0]) = make_uint2(
        (t0.y >> 16u) | (t1.y & 0xFFFF0000u),
        (t2.y >> 16u) | (t3.y & 0xFFFF0000u));
}

// ---------------------------------------------------------------------------
// High-Throughput Wave32 WMMA Prefill Paged FlashAttention-2 (BM=128, BN=32)
//   - 8 Wave32s (256 threads): each wave owns 16 Q tokens pinned in registers (q_reg[kDBlocks])!
//   - ZERO ds_load for Q inside the KV loop, 28.5 KiB LDS -> 2 WGs/CU (16 waves/CU)!
//   - Processes 2 KV blocks (32 KV tokens) per iteration with coalesced 128b/64b K/V loads,
//     software-pipelined next-block prefetch overlapped with Softmax + P@V WMMAs,
//     hoisted interior branchless softmax, and merged P0@V0 + P1@V1 WMMA accumulation!
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T, uint32_t HEAD_DIM>
__device__ __forceinline__ void run_paged_fa2_prefill_wmma_128x32_body(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    static_assert(HEAD_DIM == 64u || HEAD_DIM == 128u, "WMMA FA2 128x32 prefill supports HEAD_DIM 64 or 128");
    constexpr uint32_t kDBlocks = HEAD_DIM / 16u;
    constexpr uint32_t kNSub    = HEAD_DIM / 32u;
    constexpr uint32_t kQStride = HEAD_DIM + 8u;
    constexpr uint32_t kPStride = 40u; // 32 KV cols + 8 pad (16B aligned, bank-conflict-free)
    constexpr bool     kPipeKv  = (HEAD_DIM == 128u) && kFastCompactKv128<K_T> && kFastCompactKv128<V_T>;

    union Prefill128Smem {
        _Float16 q_stage[64][kQStride]; // 17.4 KiB staging buffer for portable RDNA3/4 Q->reg load
        struct {
            _Float16 k_lds[32][kQStride];        //  8.7 KiB
            _Float16 vt_lds[HEAD_DIM][kPStride]; // 10.2 KiB
            _Float16 p_lds[128][kPStride];       // 10.2 KiB -> 29.1 KiB total (4 WGs/WGP = 32 waves/WGP!)
        } main;
    };
    __shared__ Prefill128Smem smem;

    const uint32_t h_q     = blockIdx.x;
    // Launch longest causal Q tiles first so short trailing tiles finish in the tail wave!
    const uint32_t t_tile  = (gridDim.y - 1u - blockIdx.y) * 128u;
    const uint32_t tid     = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5u)));
#else
    const uint32_t wave_id = tid >> 5u; // 0..7
#endif
    const uint32_t lane    = tid & 31u;
    const uint32_t w_t0    = wave_id * 16u;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);

    const uint32_t n_kv_dyn   = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t q_base_dyn = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const int32_t* bt         = (block_table_override != nullptr)
                                    ? block_table_override
                                    : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);

    // 1. Load 128 Q rows in 2 portable 64-row staging passes directly into per-wave q_reg[kDBlocks]!
    WmmaFragAB q_reg[kDBlocks];
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const bool my_half = ((wave_id >> 2u) == half);
        if (my_half) {
            const uint32_t sub_w = wave_id & 3u;
            const uint32_t r0    = sub_w * 16u;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t gt = t_tile + half * 64u + r0 + r;
                if constexpr (HEAD_DIM == 128u) {
                    const uint2 val = (gt < T)
                        ? reinterpret_cast<const uint2*>(q_f16 + (static_cast<size_t>(gt) * n_head_q + h_q) * 128u)[lane]
                        : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&smem.q_stage[r0 + r][lane * 4u]) = val;
                } else {
                    const uint32_t val = (gt < T)
                        ? reinterpret_cast<const uint32_t*>(q_f16 + (static_cast<size_t>(gt) * n_head_q + h_q) * 64u)[lane]
                        : 0u;
                    *reinterpret_cast<uint32_t*>(&smem.q_stage[r0 + r][lane * 2u]) = val;
                }
            }
        }
        lds_barrier();
        if (my_half) {
            const uint32_t sub_w = wave_id & 3u;
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                q_reg[db] = wmma_load_frag_lds(&smem.q_stage[sub_w * 16u][db * 16u], kQStride, lane);
            }
        }
        lds_barrier();
    }

    const uint32_t q_pos_lo = q_base_dyn + t_tile;
    const uint32_t t_hi_idx = (t_tile + 127u < T) ? (t_tile + 127u) : (T - 1u);
    const uint32_t q_pos_hi = q_base_dyn + t_hi_idx;

    const uint32_t tile_kv_start    = (swa_window > 0u && q_pos_lo >= swa_window)
                                          ? (q_pos_lo - swa_window + 1u)
                                          : 0u;
    const uint32_t tile_kv_end      = (causal_flag != 0u)
                                          ? ((q_pos_hi + 1u < n_kv_dyn) ? (q_pos_hi + 1u) : n_kv_dyn)
                                          : n_kv_dyn;
    const uint32_t tile_kv_start_hi = (swa_window > 0u && q_pos_hi >= swa_window)
                                          ? (q_pos_hi - swa_window + 1u)
                                          : 0u;
    const uint32_t tile_kv_end_lo   = (causal_flag != 0u)
                                          ? ((q_pos_lo + 1u < n_kv_dyn) ? (q_pos_lo + 1u) : n_kv_dyn)
                                          : n_kv_dyn;
    const bool     tile_full_t      = (t_tile + 128u <= T);

    const uint32_t b_min = tile_kv_start / kKvBlockSize;
    const uint32_t b_max = (tile_kv_end > tile_kv_start)
                               ? ((tile_kv_end + kKvBlockSize - 1u) / kKvBlockSize)
                               : b_min;

    Float8 o_acc[kDBlocks];
    #pragma unroll
    for (uint32_t db = 0u; db < kDBlocks; ++db) {
        o_acc[db] = wmma_zero_acc();
    }
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        m_row[i] = -1.0e30f; // Finite floor: -INFINITY - m_row == -INFINITY -> exp2 == 0.0f without isfinite()!
        l_row[i] = 0.0f;
    }

    constexpr uint32_t kOutRowStride =
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        1u;
#else
        2u;
#endif
    const uint32_t q_pos_lane0 = q_base_dyn + t_tile + w_t0 + wmma_out_row(lane, 0u);
    const uint32_t q_pos_limit = q_base_dyn + T;
    const uint32_t kv_tok      = wmma_out_col(lane); // 0..15
    const float    scale_log2 = scale * 1.44269504088896340736f;
    const uint32_t blk_sel    = wave_id >> 2u;      // 0: waves 0..3 -> block b, 1: waves 4..7 -> block b+1
    const uint32_t local_t0   = (wave_id & 3u) * 4u;
    const uint32_t lds_t0     = wave_id * 4u;

    // Software-pipelined raw K/V register prefetch for compact quantized KV pairs (Q8/Q4/Fp8, D=128)
    RawKv4Tok128<K_T> pipe_k{};
    RawKv4Tok128<V_T> pipe_v{};
    auto prefetch_pipe_kv = [&](uint32_t pb) {
        if constexpr (kPipeKv) {
            const bool     p_has_b1    = (pb + 1u < b_max);
            const bool     p_my_valid  = (blk_sel == 0u) || p_has_b1;
            const uint32_t p_b_mine    = pb + blk_sel;
            const uint32_t p_bt_idx    = p_my_valid ? ((swa_ring_blocks > 0u) ? (p_b_mine % swa_ring_blocks) : p_b_mine) : 0u;
            const uint32_t p_phys_blk  = p_my_valid ? static_cast<uint32_t>(bt[p_bt_idx]) : 0u;
            const uint32_t p_kv_t      = p_b_mine * kKvBlockSize + local_t0 + (lane >> 3u);
            const bool     p_tok_valid = p_my_valid && (p_kv_t >= tile_kv_start) && (p_kv_t < tile_kv_end);
            const uint8_t* p_k_base    = p_my_valid
                ? (k_pool + kv_head_base_offset_dev(K_T, n_head_kv, HEAD_DIM, p_phys_blk, h_kv))
                : nullptr;
            const uint8_t* p_v_base    = p_my_valid
                ? (v_pool + kv_head_base_offset_dev(V_T, n_head_kv, HEAD_DIM, p_phys_blk, h_kv))
                : nullptr;
            pipe_k = load_raw_kv_4tok_128<K_T>(p_k_base, local_t0, lane, p_tok_valid);
            pipe_v = load_raw_kv_4tok_128<V_T>(p_v_base, local_t0, lane, p_tok_valid);
        }
    };

    if constexpr (kPipeKv) {
        if (b_min < b_max) {
            prefetch_pipe_kv(b_min);
        }
    }

    for (uint32_t b = b_min; b < b_max; b += 2u) {
        const bool     has_b1   = (b + 1u < b_max);
        const uint32_t blk_kv0  = b * kKvBlockSize;
        const bool     interior = tile_full_t && has_b1 &&
                                  (blk_kv0 >= tile_kv_start_hi) &&
                                  (blk_kv0 + 32u <= tile_kv_end_lo);

        // 2. Populate 32 K tokens + 32 transposed V tokens in LDS (1 barrier!)
        if constexpr (kPipeKv) {
            _Float16 kh[16];
            decode_raw_kv_16_f16<K_T>(pipe_k, kh);
            uint4 kv0{}, kv1{};
            __builtin_memcpy(&kv0, kh, 16u);
            __builtin_memcpy(&kv1, kh + 8u, 16u);
            const uint32_t k_row = lds_t0 + (lane >> 3u);
            const uint32_t k_col = (lane & 7u) * 16u;
            *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col])      = kv0;
            *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col + 8u]) = kv1;

            _Float16 vh[16];
            decode_raw_kv_16_f16<V_T>(pipe_v, vh);
            store_v_4tok_16dim_transposed_128(vh, lane, lds_t0, smem.main.vt_lds);
        } else {
            const bool     my_valid = (blk_sel == 0u) || has_b1;
            const uint32_t b_mine   = b + blk_sel;
            const uint32_t bt_idx   = my_valid ? ((swa_ring_blocks > 0u) ? (b_mine % swa_ring_blocks) : b_mine) : 0u;
            const uint32_t phys_blk = my_valid ? static_cast<uint32_t>(bt[bt_idx]) : 0u;
            const uint8_t* k_head_base = my_valid
                ? (k_pool + kv_head_base_offset_dev(K_T, n_head_kv, HEAD_DIM, phys_blk, h_kv))
                : nullptr;
            const uint8_t* v_head_base = my_valid
                ? (v_pool + kv_head_base_offset_dev(V_T, n_head_kv, HEAD_DIM, phys_blk, h_kv))
                : nullptr;
            const uint32_t my_kv0 = b_mine * kKvBlockSize;

            if constexpr (K_T == KvDtype::F16) {
                #pragma unroll
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    const uint32_t ltok      = local_t0 + dt;
                    const uint32_t kv_t      = my_kv0 + ltok;
                    const bool     tok_valid = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    if constexpr (HEAD_DIM == 128u) {
                        const uint2 val = tok_valid
                            ? reinterpret_cast<const uint2*>(k_head_base + static_cast<size_t>(ltok) * 256u)[lane]
                            : make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&smem.main.k_lds[lds_t0 + dt][lane * 4u]) = val;
                    } else {
                        const uint32_t val = tok_valid
                            ? reinterpret_cast<const uint32_t*>(k_head_base + static_cast<size_t>(ltok) * 128u)[lane]
                            : 0u;
                        *reinterpret_cast<uint32_t*>(&smem.main.k_lds[lds_t0 + dt][lane * 2u]) = val;
                    }
                }
            } else if constexpr (HEAD_DIM == 128u && kFastCompactKv128<K_T>) {
                const uint32_t kv_t      = my_kv0 + local_t0 + (lane >> 3u);
                const bool     tok_valid = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                const auto     rk        = load_raw_kv_4tok_128<K_T>(k_head_base, local_t0, lane, tok_valid);
                _Float16       kh[16];
                decode_raw_kv_16_f16<K_T>(rk, kh);
                uint4 kv0{}, kv1{};
                __builtin_memcpy(&kv0, kh, 16u);
                __builtin_memcpy(&kv1, kh + 8u, 16u);
                const uint32_t k_row = lds_t0 + (lane >> 3u);
                const uint32_t k_col = (lane & 7u) * 16u;
                *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col])      = kv0;
                *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col + 8u]) = kv1;
            } else {
                #pragma unroll 1
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    const uint32_t ltok      = local_t0 + dt;
                    const uint32_t kv_t      = my_kv0 + ltok;
                    const bool     tok_valid = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    if (tok_valid) {
                        #pragma unroll 1
                        for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                            const uint32_t d = (sb << 5u) + lane;
                            smem.main.k_lds[lds_t0 + dt][d] =
                                static_cast<_Float16>(kv_dequant_lane_dev<K_T>(k_head_base, HEAD_DIM, ltok, sb, lane));
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                            smem.main.k_lds[lds_t0 + dt][(sb << 5u) + lane] = static_cast<_Float16>(0.0f);
                        }
                    }
                }
            }

            if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 128u) {
                const auto load_v_u2 = [&](uint32_t dt) -> uint2 {
                    const uint32_t ltok = local_t0 + dt;
                    const uint32_t kv_t = my_kv0 + ltok;
                    const bool tv = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    return tv ? reinterpret_cast<const uint2*>(v_head_base + static_cast<size_t>(ltok) * 256u)[lane]
                              : make_uint2(0u, 0u);
                };
                const uint2 r0 = load_v_u2(0u);
                const uint2 r1 = load_v_u2(1u);
                const uint2 r2 = load_v_u2(2u);
                const uint2 r3 = load_v_u2(3u);
                const uint32_t d0 = lane * 4u;
                *reinterpret_cast<uint2*>(&smem.main.vt_lds[d0 + 0u][lds_t0]) = make_uint2(
                    (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16u),
                    (r2.x & 0xFFFFu) | ((r3.x & 0xFFFFu) << 16u));
                *reinterpret_cast<uint2*>(&smem.main.vt_lds[d0 + 1u][lds_t0]) = make_uint2(
                    (r0.x >> 16u) | (r1.x & 0xFFFF0000u),
                    (r2.x >> 16u) | (r3.x & 0xFFFF0000u));
                *reinterpret_cast<uint2*>(&smem.main.vt_lds[d0 + 2u][lds_t0]) = make_uint2(
                    (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16u),
                    (r2.y & 0xFFFFu) | ((r3.y & 0xFFFFu) << 16u));
                *reinterpret_cast<uint2*>(&smem.main.vt_lds[d0 + 3u][lds_t0]) = make_uint2(
                    (r0.y >> 16u) | (r1.y & 0xFFFF0000u),
                    (r2.y >> 16u) | (r3.y & 0xFFFF0000u));
            } else if constexpr (HEAD_DIM == 128u && kFastCompactKv128<V_T>) {
                const uint32_t kv_t      = my_kv0 + local_t0 + (lane >> 3u);
                const bool     tok_valid = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                const auto     rv        = load_raw_kv_4tok_128<V_T>(v_head_base, local_t0, lane, tok_valid);
                _Float16       vh[16];
                decode_raw_kv_16_f16<V_T>(rv, vh);
                store_v_4tok_16dim_transposed_128(vh, lane, lds_t0, smem.main.vt_lds);
            } else {
                #pragma unroll 1
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    const uint32_t ltok      = local_t0 + dt;
                    const uint32_t kv_t      = my_kv0 + ltok;
                    const bool     tok_valid = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 64u) {
                        const uint32_t raw = tok_valid
                            ? reinterpret_cast<const uint32_t*>(v_head_base + static_cast<size_t>(ltok) * 128u)[lane]
                            : 0u;
                        _Float16 h2[2];
                        __builtin_memcpy(h2, &raw, 4u);
                        const uint32_t d0 = lane * 2u;
                        smem.main.vt_lds[d0 + 0u][lds_t0 + dt] = h2[0];
                        smem.main.vt_lds[d0 + 1u][lds_t0 + dt] = h2[1];
                    } else if (tok_valid) {
                        #pragma unroll 1
                        for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                            const uint32_t d = (sb << 5u) + lane;
                            smem.main.vt_lds[d][lds_t0 + dt] =
                                static_cast<_Float16>(kv_dequant_lane_dev<V_T>(v_head_base, HEAD_DIM, ltok, sb, lane));
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                            smem.main.vt_lds[(sb << 5u) + lane][lds_t0 + dt] = static_cast<_Float16>(0.0f);
                        }
                    }
                }
            }
        }
        lds_barrier();

        // 3. S0 = Q @ K[0..15]^T, S1 = Q @ K[16..31]^T (ZERO ds_load for Q; 1-deep kf + GFX11 sched_barrier bounds VGPRs!)
        Float8 s_acc0 = wmma_zero_acc();
        {
            WmmaFragAB kf = wmma_load_frag_lds(&smem.main.k_lds[0][0], kQStride, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB kf_cur = kf;
                if (db + 1u < kDBlocks) {
                    kf = wmma_load_frag_lds(&smem.main.k_lds[0][(db + 1u) * 16u], kQStride, lane);
                }
                s_acc0 = wmma_f32_16x16x16_f16(q_reg[db], kf_cur, s_acc0);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }
        Float8 s_acc1 = wmma_zero_acc();
        {
            WmmaFragAB kf = wmma_load_frag_lds(&smem.main.k_lds[16][0], kQStride, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB kf_cur = kf;
                if (db + 1u < kDBlocks) {
                    kf = wmma_load_frag_lds(&smem.main.k_lds[16][(db + 1u) * 16u], kQStride, lane);
                }
                s_acc1 = wmma_f32_16x16x16_f16(q_reg[db], kf_cur, s_acc1);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }

        // Issue next block's coalesced K/V global loads NOW so full L2/L3/VRAM latency overlaps
        // completely behind online softmax + all 16 P@V WMMAs!
        if constexpr (kPipeKv) {
            if (b + 2u < b_max) {
                prefetch_pipe_kv(b + 2u);
            }
        }

        // 4. Unified 32-token fused online softmax (single unrolled loop -> ZERO v_movreld, ZERO 80-VGPR copies!)
        //    Non-interior boundary masking runs ONLY on <1% edge blocks via wave-uniform scalar branch.
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            s_acc0[i] *= scale_log2;
            s_acc1[i] *= scale_log2;
        }
        if (!interior) {
            const uint32_t kv_pos0 = blk_kv0 + kv_tok;
            const uint32_t kv_pos1 = blk_kv0 + 16u + kv_tok;
            const bool     kv0_in  = (kv_pos0 < n_kv_dyn);
            const bool     kv1_in  = has_b1 && (kv_pos1 < n_kv_dyn);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t q_pos  = q_pos_lane0 + i * kOutRowStride;
                const bool     row_ok = (q_pos < q_pos_limit);
                const bool     v0     = row_ok && kv0_in &&
                                        (causal_flag == 0u || kv_pos0 <= q_pos) &&
                                        (swa_window == 0u || kv_pos0 + swa_window > q_pos);
                const bool     v1     = row_ok && kv1_in &&
                                        (causal_flag == 0u || kv_pos1 <= q_pos) &&
                                        (swa_window == 0u || kv_pos1 + swa_window > q_pos);
                if (!v0) { s_acc0[i] = -INFINITY; }
                if (!v1) { s_acc1[i] = -INFINITY; }
            }
        }
        // 2x4-row horizontally interleaved DPP reductions + back-to-back v_exp_f32:
        // hides 4-cycle VALU_DEP_1 & 12-cycle TRANS32_DEP stalls and collapses 8 rescale branches -> 2!
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; g += 4u) {
            float mb[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                mb[j] = fmaxf(s_acc0[g + j], s_acc1[g + j]);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { mb[j] = fmaxf(mb[j], fa2_dpp_f32<0xB1>(mb[j])); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { mb[j] = fmaxf(mb[j], fa2_dpp_f32<0x4E>(mb[j])); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { mb[j] = fmaxf(mb[j], fa2_dpp_f32<0x141>(mb[j])); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { mb[j] = fmaxf(mb[j], fa2_dpp_f32<0x140>(mb[j])); }

            const bool any_upd = (mb[0] > m_row[g + 0u]) || (mb[1] > m_row[g + 1u]) ||
                                 (mb[2] > m_row[g + 2u]) || (mb[3] > m_row[g + 3u]);
            if (__any(any_upd)) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float m_new = fmaxf(m_row[g + j], mb[j]);
                    const float alpha = fa2_fast_exp2f(m_row[g + j] - m_new);
                    #pragma unroll
                    for (uint32_t db = 0u; db < kDBlocks; ++db) {
                        o_acc[db][g + j] *= alpha;
                    }
                    l_row[g + j] *= alpha;
                    m_row[g + j]  = m_new;
                }
            }
            float p0[4];
            float p1[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                p0[j] = fa2_fast_exp2f(s_acc0[g + j] - m_row[g + j]);
                p1[j] = fa2_fast_exp2f(s_acc1[g + j] - m_row[g + j]);
            }
            float ls[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] = p0[j] + p1[j]; }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] += fa2_dpp_f32<0xB1>(ls[j]); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] += fa2_dpp_f32<0x4E>(ls[j]); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] += fa2_dpp_f32<0x141>(ls[j]); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] += fa2_dpp_f32<0x140>(ls[j]); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t m_local = wmma_out_row(lane, g + j);
                l_row[g + j] += ls[j];
                smem.main.p_lds[w_t0 + m_local][kv_tok]       = static_cast<_Float16>(p0[j]);
                smem.main.p_lds[w_t0 + m_local][16u + kv_tok] = static_cast<_Float16>(p1[j]);
            }
        }
        wave_lds_fence();

        // 5. Direct FA2 accumulation: O += P0 @ V0 + P1 @ V1 (ZERO pv temp VGPRs, 1-deep vf + GFX11 sched_barrier!)
        {
            const WmmaFragAB pf0 = wmma_load_frag_lds(&smem.main.p_lds[w_t0][0], kPStride, lane);
            WmmaFragAB vf = wmma_load_frag_lds(&smem.main.vt_lds[0][0], kPStride, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB vf_cur = vf;
                if (db + 1u < kDBlocks) {
                    vf = wmma_load_frag_lds(&smem.main.vt_lds[(db + 1u) * 16u][0], kPStride, lane);
                }
                o_acc[db] = wmma_f32_16x16x16_f16(pf0, vf_cur, o_acc[db]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }
        {
            const WmmaFragAB pf1 = wmma_load_frag_lds(&smem.main.p_lds[w_t0][16], kPStride, lane);
            WmmaFragAB vf = wmma_load_frag_lds(&smem.main.vt_lds[0][16], kPStride, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB vf_cur = vf;
                if (db + 1u < kDBlocks) {
                    vf = wmma_load_frag_lds(&smem.main.vt_lds[(db + 1u) * 16u][16], kPStride, lane);
                }
                o_acc[db] = wmma_f32_16x16x16_f16(pf1, vf_cur, o_acc[db]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }
        lds_barrier();
    }

    // 6. Compact epilogue (unroll 1 on outer i -> low VGPRs, 0 spills!)
    const uint32_t col = wmma_out_col(lane);
    #pragma unroll 1
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t gt = t_tile + w_t0 + wmma_out_row(lane, i);
        if (gt >= T) {
            continue;
        }
        const float  inv_l = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
        const size_t q_off = (static_cast<size_t>(gt) * n_head_q + h_q) * HEAD_DIM;
        #pragma unroll
        for (uint32_t db = 0u; db < kDBlocks; ++db) {
            const uint32_t d = db * 16u + col;
            float o_val = o_acc[db][i] * inv_l;
            if (gate_f16 != nullptr) {
                o_val *= safe_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
            }
            if (out_f16 != nullptr) {
                out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
            }
            if (out_f32 != nullptr) {
                out_f32[q_off + d] = o_val;
            }
        }
    }
}

template <KvDtype K_T, KvDtype V_T, uint32_t HEAD_DIM>
__launch_bounds__(256, 2)
__global__ void k_paged_fa2_prefill_wmma_128x32(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    run_paged_fa2_prefill_wmma_128x32_body<K_T, V_T, HEAD_DIM>(
        q_f16, k_pool, v_pool, gate_f16, out_f16, out_f32,
        step_params_dev, block_table_override,
        T, n_head_q, n_head_kv, n_kv_fallback, q_pos_base_fallback,
        swa_window, swa_ring_blocks, gqa_ratio_override, gqa_q_offset, gqa_kv_offset,
        scale, causal_flag);
}

// ---------------------------------------------------------------------------
// Wave32 WMMA Paged Decode/Verify FlashAttention (2 <= T <= 16, HEAD_DIM in {64, 128})
//   - 1 workgroup (4 Wave32s) per (h_q, split_id), covering all T <= 16 tokens via 16x16x16 WMMA!
//   - 16x KV cache reuse across verify tokens; 4 waves split KV blocks with ZERO inner barriers!
//   - Supports ALL 36 KV dtype pairs, causal/non-causal, SWA, tree masks, output gate & Split-KV.
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T, uint32_t HEAD_DIM>
__launch_bounds__(kFa2Threads)
__global__ void k_paged_fa2_decode_wmma(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    float* __restrict__ scratch_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const uint32_t* __restrict__ tree_mask_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t num_splits,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    static_assert(HEAD_DIM == 64u || HEAD_DIM == 128u, "k_paged_fa2_decode_wmma requires HEAD_DIM 64 or 128");
    constexpr uint32_t kDBlocks   = HEAD_DIM / 16u;
    constexpr uint32_t kHalfBlks  = kDBlocks / 2u;
    constexpr uint32_t kHalfD     = HEAD_DIM / 2u;
    constexpr uint32_t kNSub      = HEAD_DIM / 32u;
    constexpr uint32_t kQStride   = HEAD_DIM + 8u;
    constexpr uint32_t kPStride   = 24u;

    __shared__ _Float16 q_lds[16][kQStride];
    __shared__ uint32_t tmask_lds[16];
    union WaveKv {
        _Float16 k_lds[kKvBlockSize][kQStride];
        _Float16 vt_lds[HEAD_DIM][kPStride];
    };
    union DecodeSmem {
        struct {
            WaveKv   kv[kFa2Waves];
            _Float16 p_lds[kFa2Waves][16][kPStride];
        } main;
        struct {
            float m[kFa2Waves][16];
            float l[kFa2Waves][16];
            float o[kFa2Waves][16][kHalfD];
        } red;
    };
    __shared__ DecodeSmem smem;

    const uint32_t h_q      = blockIdx.x;
    const uint32_t t_base   = blockIdx.y * 16u;
    const uint32_t T_tile   = (T > t_base) ? ((T - t_base < 16u) ? (T - t_base) : 16u) : 0u;
    const uint32_t split_id = blockIdx.z;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);

    const uint32_t  n_kv_dyn        = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t  q_base_dyn      = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const uint32_t  q_tile_base_dyn = q_base_dyn + t_base;
    const int32_t*  bt              = (block_table_override != nullptr)
                                          ? block_table_override
                                          : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const uint32_t* tmask           = (tree_mask_override != nullptr)
                                          ? tree_mask_override
                                          : ((step_params_dev != nullptr) ? step_params_dev->tree_mask_dev : nullptr);

    const bool     has_tree = (tmask != nullptr);
    const uint32_t n_prefix = (has_tree && n_kv_dyn >= T) ? (n_kv_dyn - T) : 0u;

    // 1. Cooperatively load Q[t_base..t_base+T_tile-1, h_q, 0..HEAD_DIM-1] into q_lds[16][kQStride] & tmask_lds[16]
    if (tid < 16u) {
        tmask_lds[tid] = (has_tree && tid < T_tile) ? tmask[t_base + tid] : 0u;
    }
    for (uint32_t t = wave_id; t < 16u; t += kFa2Waves) {
        if constexpr (HEAD_DIM == 128u) {
            const uint2 val = (t < T_tile)
                ? reinterpret_cast<const uint2*>(q_f16 + (static_cast<size_t>(t_base + t) * n_head_q + h_q) * 128u)[lane]
                : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&q_lds[t][lane * 4u]) = val;
        } else {
            const uint32_t val = (t < T_tile)
                ? reinterpret_cast<const uint32_t*>(q_f16 + (static_cast<size_t>(t_base + t) * n_head_q + h_q) * 64u)[lane]
                : 0u;
            *reinterpret_cast<uint32_t*>(&q_lds[t][lane * 2u]) = val;
        }
    }
    lds_barrier();

    // 2. Compute block range for this split across this Q-tile (clamping tree verify to live draft_n_nodes!)
    const uint32_t tile_kv_start  = (swa_window > 0u && q_tile_base_dyn >= swa_window)
                                        ? (q_tile_base_dyn - swa_window + 1u)
                                        : 0u;
    const uint32_t q_pos_hi       = q_tile_base_dyn + ((T_tile > 0u) ? (T_tile - 1u) : 0u);
    const uint32_t tree_valid_end = (has_tree && step_params_dev != nullptr && step_params_dev->draft_n_nodes > 0u)
                                        ? (n_prefix + step_params_dev->draft_n_nodes)
                                        : n_kv_dyn;
    const uint32_t tile_kv_end    = (!has_tree && (causal_flag != 0u))
                                        ? ((q_pos_hi + 1u < n_kv_dyn) ? (q_pos_hi + 1u) : n_kv_dyn)
                                        : ((tree_valid_end < n_kv_dyn) ? tree_valid_end : n_kv_dyn);

    const uint32_t b_min     = tile_kv_start / kKvBlockSize;
    const uint32_t b_max     = (tile_kv_end > tile_kv_start)
                                   ? ((tile_kv_end + kKvBlockSize - 1u) / kKvBlockSize)
                                   : b_min;
    const uint32_t total_blk = b_max - b_min;
    const uint32_t blk_start = b_min + (total_blk * split_id) / num_splits;
    const uint32_t blk_end   = b_min + (total_blk * (split_id + 1u)) / num_splits;

    Float8 o_acc[kDBlocks];
    #pragma unroll
    for (uint32_t db = 0u; db < kDBlocks; ++db) {
        o_acc[db] = wmma_zero_acc();
    }
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }

    const uint32_t kv_tok     = wmma_out_col(lane); // 0..15
    const float    scale_log2 = scale * 1.44269504088896340736f;

    // 3. Zero-barrier per-wave KV loop (each wave owns its private smem.main.kv[wave_id] & p_lds[wave_id]!)
    for (uint32_t b = blk_start + wave_id; b < blk_end; b += kFa2Waves) {
        const uint32_t bt_idx      = (swa_ring_blocks > 0u) ? (b % swa_ring_blocks) : b;
        const uint32_t phys_blk    = static_cast<uint32_t>(bt[bt_idx]);
        const uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(K_T, n_head_kv, HEAD_DIM, phys_blk, h_kv);
        const uint8_t* v_head_base = v_pool + kv_head_base_offset_dev(V_T, n_head_kv, HEAD_DIM, phys_blk, h_kv);
        const uint32_t blk_kv0     = b * kKvBlockSize;

        // 3a. Single Wave32 loads/dequantizes 16 K tokens into private kv[wave_id].k_lds; zero out-of-range slots!
        for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
            const uint32_t kv_t      = blk_kv0 + tok;
            const bool     tok_valid = (kv_t >= tile_kv_start) && (kv_t < tile_kv_end);
            if constexpr (K_T == KvDtype::F16 && HEAD_DIM == 128u) {
                const uint2 val = tok_valid
                    ? reinterpret_cast<const uint2*>(k_head_base + static_cast<size_t>(tok) * 256u)[lane]
                    : make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&smem.main.kv[wave_id].k_lds[tok][lane * 4u]) = val;
            } else if constexpr (K_T == KvDtype::F16 && HEAD_DIM == 64u) {
                const uint32_t val = tok_valid
                    ? reinterpret_cast<const uint32_t*>(k_head_base + static_cast<size_t>(tok) * 128u)[lane]
                    : 0u;
                *reinterpret_cast<uint32_t*>(&smem.main.kv[wave_id].k_lds[tok][lane * 2u]) = val;
            } else {
                #pragma unroll
                for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                    const uint32_t d = (sb << 5u) + lane;
                    smem.main.kv[wave_id].k_lds[tok][d] = tok_valid
                        ? static_cast<_Float16>(kv_dequant_lane_dev<K_T>(k_head_base, HEAD_DIM, tok, sb, lane))
                        : static_cast<_Float16>(0.0f);
                }
            }
        }
        wave_lds_fence();

        // 3b. S = Q @ K^T (16x16) via kDBlocks Wave32 WMMAs
        Float8 s_acc = wmma_zero_acc();
        #pragma unroll
        for (uint32_t db = 0u; db < kDBlocks; ++db) {
            const WmmaFragAB qf = wmma_load_frag_lds(&q_lds[0][db * 16u], kQStride, lane);
            const WmmaFragAB kf = wmma_load_frag_lds(&smem.main.kv[wave_id].k_lds[0][db * 16u], kQStride, lane);
            s_acc = wmma_f32_16x16x16_f16(qf, kf, s_acc);
        }

        // 3c. Masking (causal / SWA / tree) + hardware v_exp_f32 + DPP online softmax -> p_lds[wave_id]
        const uint32_t kv_pos = blk_kv0 + kv_tok;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t       = wmma_out_row(lane, i);
            const uint32_t tm      = has_tree ? tmask_lds[t] : 0u;
            const uint32_t q_depth = (has_tree && tm != 0u) ? (static_cast<uint32_t>(__popc(tm)) - 1u) : t;
            const uint32_t q_pos   = q_tile_base_dyn + q_depth;
            const uint32_t r_start = (swa_window > 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
            const uint32_t r_end   = (!has_tree && (causal_flag != 0u))
                                         ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                         : n_kv_dyn;
            bool valid = (t < T_tile) && (kv_pos >= r_start) && (kv_pos < r_end);
            if (valid && has_tree && kv_pos >= n_prefix) {
                const uint32_t tree_idx = kv_pos - n_prefix;
                valid = (tree_idx < 32u) && (((tm >> tree_idx) & 1u) != 0u);
            }
            const float s     = valid ? (s_acc[i] * scale_log2) : -INFINITY;
            const float m_blk = fa2_reduce16_max(s);

            float p_val = 0.0f;
            if (isfinite(m_blk)) {
                const float m_new = fmaxf(m_row[i], m_blk);
                const float alpha = (l_row[i] > 0.0f) ? fa2_fast_exp2f(m_row[i] - m_new) : 0.0f;
                #pragma unroll
                for (uint32_t db = 0u; db < kDBlocks; ++db) {
                    o_acc[db][i] *= alpha;
                }
                p_val = isfinite(s) ? fa2_fast_exp2f(s - m_new) : 0.0f;
                const float l_blk = fa2_reduce16_sum(p_val);
                l_row[i] = fmaf(l_row[i], alpha, l_blk);
                m_row[i] = m_new;
            }
            smem.main.p_lds[wave_id][t][kv_tok] = static_cast<_Float16>(p_val);
        }

        // 3d. Single Wave32 loads/transposes 16 V tokens into private kv[wave_id].vt_lds
        wave_lds_fence();
        if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 128u) {
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t tok0 = g * 4u;
                auto load_v_u2 = [&](uint32_t dt) -> uint2 {
                    const uint32_t kv_t = blk_kv0 + tok0 + dt;
                    const bool tv = (kv_t >= tile_kv_start) && (kv_t < tile_kv_end);
                    return tv ? reinterpret_cast<const uint2*>(v_head_base + static_cast<size_t>(tok0 + dt) * 256u)[lane]
                              : make_uint2(0u, 0u);
                };
                const uint2 r0 = load_v_u2(0u);
                const uint2 r1 = load_v_u2(1u);
                const uint2 r2 = load_v_u2(2u);
                const uint2 r3 = load_v_u2(3u);
                const uint32_t d0 = lane * 4u;
                *reinterpret_cast<uint2*>(&smem.main.kv[wave_id].vt_lds[d0 + 0u][tok0]) = make_uint2(
                    (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16u),
                    (r2.x & 0xFFFFu) | ((r3.x & 0xFFFFu) << 16u));
                *reinterpret_cast<uint2*>(&smem.main.kv[wave_id].vt_lds[d0 + 1u][tok0]) = make_uint2(
                    (r0.x >> 16u) | (r1.x & 0xFFFF0000u),
                    (r2.x >> 16u) | (r3.x & 0xFFFF0000u));
                *reinterpret_cast<uint2*>(&smem.main.kv[wave_id].vt_lds[d0 + 2u][tok0]) = make_uint2(
                    (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16u),
                    (r2.y & 0xFFFFu) | ((r3.y & 0xFFFFu) << 16u));
                *reinterpret_cast<uint2*>(&smem.main.kv[wave_id].vt_lds[d0 + 3u][tok0]) = make_uint2(
                    (r0.y >> 16u) | (r1.y & 0xFFFF0000u),
                    (r2.y >> 16u) | (r3.y & 0xFFFF0000u));
            }
        } else {
            for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
                const uint32_t kv_t      = blk_kv0 + tok;
                const bool     tok_valid = (kv_t >= tile_kv_start) && (kv_t < tile_kv_end);
                if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 64u) {
                    const uint32_t raw = tok_valid
                        ? reinterpret_cast<const uint32_t*>(v_head_base + static_cast<size_t>(tok) * 128u)[lane]
                        : 0u;
                    _Float16 h2[2];
                    __builtin_memcpy(h2, &raw, 4u);
                    const uint32_t d0 = lane * 2u;
                    smem.main.kv[wave_id].vt_lds[d0 + 0u][tok] = h2[0];
                    smem.main.kv[wave_id].vt_lds[d0 + 1u][tok] = h2[1];
                } else {
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                        const uint32_t d = (sb << 5u) + lane;
                        smem.main.kv[wave_id].vt_lds[d][tok] = tok_valid
                            ? static_cast<_Float16>(kv_dequant_lane_dev<V_T>(v_head_base, HEAD_DIM, tok, sb, lane))
                            : static_cast<_Float16>(0.0f);
                    }
                }
            }
        }
        wave_lds_fence();

        // 3e. O += P @ V (16xHEAD_DIM) via kDBlocks Wave32 WMMAs
        const WmmaFragAB pf = wmma_load_frag_lds(&smem.main.p_lds[wave_id][0][0], kPStride, lane);
        #pragma unroll
        for (uint32_t db = 0u; db < kDBlocks; ++db) {
            const WmmaFragAB vf = wmma_load_frag_lds(&smem.main.kv[wave_id].vt_lds[db * 16u][0], kPStride, lane);
            o_acc[db] = wmma_f32_16x16x16_f16(pf, vf, o_acc[db]);
        }
        wave_lds_fence();
    }

    // 4. Deterministic 4-wave reduction in LDS union (2 passes of D/2 -> <= 32 KiB total LDS!)
    lds_barrier();
    const uint32_t col = wmma_out_col(lane);
    if (col == 0u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            smem.red.m[wave_id][t] = m_row[i];
            smem.red.l[wave_id][t] = l_row[i];
        }
    }

    constexpr float kLn2 = 0.69314718055994530942f;
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t db_base = half * kHalfBlks;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            #pragma unroll
            for (uint32_t hdb = 0u; hdb < kHalfBlks; ++hdb) {
                const uint32_t d_local = hdb * 16u + col;
                smem.red.o[wave_id][t][d_local] = o_acc[db_base + hdb][i];
            }
        }
        lds_barrier();

        // All 4 waves cooperatively reduce & emit tokens t = wave_id, wave_id+4, ...
        for (uint32_t t = wave_id; t < T_tile; t += kFa2Waves) {
            const size_t t_global = static_cast<size_t>(t_base + t);
            float m_tot = -INFINITY;
            #pragma unroll
            for (uint32_t w = 0u; w < kFa2Waves; ++w) {
                if (smem.red.l[w][t] > 0.0f) {
                    m_tot = fmaxf(m_tot, smem.red.m[w][t]);
                }
            }
            float l_tot = 0.0f;
            float w_sc0 = 0.0f, w_sc1 = 0.0f, w_sc2 = 0.0f, w_sc3 = 0.0f;
            if (smem.red.l[0][t] > 0.0f) { w_sc0 = fa2_fast_exp2f(smem.red.m[0][t] - m_tot); l_tot += smem.red.l[0][t] * w_sc0; }
            if (smem.red.l[1][t] > 0.0f) { w_sc1 = fa2_fast_exp2f(smem.red.m[1][t] - m_tot); l_tot += smem.red.l[1][t] * w_sc1; }
            if (smem.red.l[2][t] > 0.0f) { w_sc2 = fa2_fast_exp2f(smem.red.m[2][t] - m_tot); l_tot += smem.red.l[2][t] * w_sc2; }
            if (smem.red.l[3][t] > 0.0f) { w_sc3 = fa2_fast_exp2f(smem.red.m[3][t] - m_tot); l_tot += smem.red.l[3][t] * w_sc3; }

            if (num_splits == 1u) {
                const float  inv_l = (l_tot > 0.0f) ? fa2_fast_rcpf(l_tot) : 0.0f;
                const size_t q_off = (t_global * n_head_q + h_q) * HEAD_DIM;
                for (uint32_t d_local = lane; d_local < kHalfD; d_local += 32u) {
                    const uint32_t d = half * kHalfD + d_local;
                    float o_val = smem.red.o[0][t][d_local] * w_sc0 +
                                  smem.red.o[1][t][d_local] * w_sc1 +
                                  smem.red.o[2][t][d_local] * w_sc2 +
                                  smem.red.o[3][t][d_local] * w_sc3;
                    o_val *= inv_l;
                    if (gate_f16 != nullptr) {
                        o_val *= safe_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
                    }
                    if (out_f16 != nullptr) {
                        out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
                    }
                    if (out_f32 != nullptr) {
                        out_f32[q_off + d] = o_val;
                    }
                }
            } else {
                const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 4u;
                const size_t slot_idx    = (t_global * n_head_q + h_q) * num_splits + split_id;
                float*       dst         = scratch_f32 + slot_idx * slot_stride;
                if (half == 0u && lane == 0u) {
                    dst[0] = (l_tot > 0.0f) ? (m_tot * kLn2) : -INFINITY;
                    dst[1] = l_tot;
                }
                for (uint32_t d_local = lane; d_local < kHalfD; d_local += 32u) {
                    const uint32_t d = half * kHalfD + d_local;
                    dst[4u + d] = smem.red.o[0][t][d_local] * w_sc0 +
                                  smem.red.o[1][t][d_local] * w_sc1 +
                                  smem.red.o[2][t][d_local] * w_sc2 +
                                  smem.red.o[3][t][d_local] * w_sc3;
                }
            }
        }
        lds_barrier();
    }
}

// ---------------------------------------------------------------------------
// GQA-4 Shared-KV Wave32 WMMA Paged Decode/Verify FlashAttention (8 <= T <= 16, HEAD_DIM in {64, 128})
//   - 1 workgroup (4 Wave32s) processes 4 Q heads sharing the SAME 1 KV head (4x KV cache reuse!).
//   - All 4 waves cooperatively load 1 shared K/V block via vectorized 64-bit/32-bit F16 loads
//     (26 KiB LDS -> 2 WGs/CU), ZERO cross-wave epilogue reduction, and full Split-KV saturation!
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T, uint32_t HEAD_DIM>
__launch_bounds__(kFa2Threads)
__global__ void k_paged_fa2_decode_wmma_gqa(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    float* __restrict__ scratch_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const uint32_t* __restrict__ tree_mask_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t num_splits,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    static_assert(HEAD_DIM == 64u || HEAD_DIM == 128u, "k_paged_fa2_decode_wmma_gqa requires HEAD_DIM 64 or 128");
    constexpr uint32_t kDBlocks = HEAD_DIM / 16u;
    constexpr uint32_t kNSub    = HEAD_DIM / 32u;
    constexpr uint32_t kQStride = HEAD_DIM + 8u;
    constexpr uint32_t kPStride = 40u; // 32 KV cols + 8 pad (16B aligned, bank-conflict-free)

    __shared__ uint32_t tmask_lds[16];
    union GqaDecodeSmem {
        _Float16 q_stage[kFa2Waves][16][kQStride]; // 17.4 KiB: one-time Q -> q_reg staging
        struct {
            _Float16 k_lds[32][kQStride];            //  8.7 KiB
            _Float16 vt_lds[HEAD_DIM][kPStride];     // 10.2 KiB
            _Float16 p_lds[kFa2Waves][16][kPStride]; //  5.1 KiB -> 24.0 KiB total (2 WGs/CU!)
        } main;
    };
    __shared__ GqaDecodeSmem smem;

    const uint32_t h_group  = blockIdx.x;
    const uint32_t t_base   = blockIdx.y * 16u;
    const uint32_t T_tile   = (T > t_base) ? ((T - t_base < 16u) ? (T - t_base) : 16u) : 0u;
    const uint32_t split_id = blockIdx.z;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t h_q      = h_group * kFa2Waves + wave_id;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_group * kFa2Waves) / gqa_ratio - gqa_kv_offset)
                                   : ((h_group * kFa2Waves) / gqa_ratio);

    const uint32_t  n_kv_dyn        = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t  q_base_dyn      = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const uint32_t  q_tile_base_dyn = q_base_dyn + t_base;
    const int32_t*  bt              = (block_table_override != nullptr)
                                          ? block_table_override
                                          : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const uint32_t* tmask           = (tree_mask_override != nullptr)
                                          ? tree_mask_override
                                          : ((step_params_dev != nullptr) ? step_params_dev->tree_mask_dev : nullptr);

    const bool     has_tree = (tmask != nullptr);
    const uint32_t n_prefix = (has_tree && n_kv_dyn >= T) ? (n_kv_dyn - T) : 0u;

    // 1. Each wave loads its own Q head once into q_reg[kDBlocks] via q_stage (ZERO ds_load for Q in loop!)
    if (tid < 16u) {
        tmask_lds[tid] = (has_tree && tid < T_tile) ? tmask[t_base + tid] : 0u;
    }
    for (uint32_t t = 0u; t < 16u; ++t) {
        if constexpr (HEAD_DIM == 128u) {
            uint2 val = make_uint2(0u, 0u);
            if (t < T_tile) {
                const size_t q_off = (static_cast<size_t>(t_base + t) * n_head_q + h_q) * 128u;
                val = reinterpret_cast<const uint2*>(q_f16 + q_off)[lane];
            }
            *reinterpret_cast<uint2*>(&smem.q_stage[wave_id][t][lane * 4u]) = val;
        } else {
            uint32_t val = 0u;
            if (t < T_tile) {
                const size_t q_off = (static_cast<size_t>(t_base + t) * n_head_q + h_q) * 64u;
                val = reinterpret_cast<const uint32_t*>(q_f16 + q_off)[lane];
            }
            *reinterpret_cast<uint32_t*>(&smem.q_stage[wave_id][t][lane * 2u]) = val;
        }
    }
    wave_lds_fence();
    WmmaFragAB q_reg[kDBlocks];
    #pragma unroll
    for (uint32_t db = 0u; db < kDBlocks; ++db) {
        q_reg[db] = wmma_load_frag_lds(&smem.q_stage[wave_id][0][db * 16u], kQStride, lane);
    }
    lds_barrier();

    // 2. Compute block range & interior fast-path bounds across this Q-tile
    const uint32_t tile_kv_start    = (swa_window > 0u && q_tile_base_dyn >= swa_window)
                                          ? (q_tile_base_dyn - swa_window + 1u)
                                          : 0u;
    const uint32_t q_pos_hi         = q_tile_base_dyn + ((T_tile > 0u) ? (T_tile - 1u) : 0u);
    const uint32_t tile_kv_start_hi = (swa_window > 0u && q_pos_hi >= swa_window)
                                          ? (q_pos_hi - swa_window + 1u)
                                          : 0u;
    const uint32_t tree_valid_end   = (has_tree && step_params_dev != nullptr && step_params_dev->draft_n_nodes > 0u)
                                          ? (n_prefix + step_params_dev->draft_n_nodes)
                                          : n_kv_dyn;
    const uint32_t tile_kv_end      = (!has_tree && (causal_flag != 0u))
                                          ? ((q_pos_hi + 1u < n_kv_dyn) ? (q_pos_hi + 1u) : n_kv_dyn)
                                          : ((tree_valid_end < n_kv_dyn) ? tree_valid_end : n_kv_dyn);
    const uint32_t tile_kv_end_lo   = has_tree
                                          ? n_prefix
                                          : ((causal_flag != 0u)
                                                 ? ((q_tile_base_dyn + 1u < n_kv_dyn) ? (q_tile_base_dyn + 1u) : n_kv_dyn)
                                                 : n_kv_dyn);
    const bool     tile_full_t      = (T_tile == 16u);

    const uint32_t b_min     = tile_kv_start / kKvBlockSize;
    const uint32_t b_max     = (tile_kv_end > tile_kv_start)
                                   ? ((tile_kv_end + kKvBlockSize - 1u) / kKvBlockSize)
                                   : b_min;
    const uint32_t total_blk = b_max - b_min;
    const uint32_t blk_start = b_min + (total_blk * split_id) / num_splits;
    const uint32_t blk_end   = b_min + (total_blk * (split_id + 1u)) / num_splits;

    Float8 o_acc[kDBlocks];
    #pragma unroll
    for (uint32_t db = 0u; db < kDBlocks; ++db) {
        o_acc[db] = wmma_zero_acc();
    }
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }

    const uint32_t kv_tok     = wmma_out_col(lane); // 0..15
    const float    scale_log2 = scale * 1.44269504088896340736f;
    const uint32_t blk_sel    = wave_id >> 1u;      // 0: waves 0..1 -> block b, 1: waves 2..3 -> block b+1
    const uint32_t local_t0   = (wave_id & 1u) * 8u;
    const uint32_t lds_t0     = wave_id * 8u;

    // 3. 32-token (2-block) cooperative GQA-4 shared-KV loop: ONLY 2 barriers per 32 KV tokens (4x fewer)!
    for (uint32_t b = blk_start; b < blk_end; b += 2u) {
        const bool     has_b1   = (b + 1u < blk_end);
        const bool     my_valid = (blk_sel == 0u) || has_b1;
        const uint32_t b_mine   = b + blk_sel;
        const uint32_t bt_idx   = my_valid ? ((swa_ring_blocks > 0u) ? (b_mine % swa_ring_blocks) : b_mine) : 0u;
        const uint32_t phys_blk = my_valid ? static_cast<uint32_t>(bt[bt_idx]) : 0u;
        const uint8_t* k_head_base = my_valid
            ? (k_pool + kv_head_base_offset_dev(K_T, n_head_kv, HEAD_DIM, phys_blk, h_kv))
            : nullptr;
        const uint8_t* v_head_base = my_valid
            ? (v_pool + kv_head_base_offset_dev(V_T, n_head_kv, HEAD_DIM, phys_blk, h_kv))
            : nullptr;
        const uint32_t blk_kv0  = b * kKvBlockSize;
        const uint32_t my_kv0   = b_mine * kKvBlockSize;
        const bool     interior = tile_full_t && has_b1 &&
                                  (blk_kv0 >= tile_kv_start_hi) &&
                                  (blk_kv0 + 32u <= tile_kv_end_lo);

#if defined(__GFX12__) || defined(__GFX11__)
        constexpr bool kUseFastCompactGqa = (HEAD_DIM == 128u);
#else
        constexpr bool kUseFastCompactGqa = false;
#endif
        // 3a. Cooperatively load 32 K tokens + 32 transposed V tokens (8 tokens/wave -> 1 barrier!)
        if constexpr (kUseFastCompactGqa && kFastCompactKv128<K_T>) {
            const uint32_t k_col = (lane & 7u) * 16u;
            #pragma unroll 1
            for (uint32_t g = 0u; g < 2u; ++g) {
                const uint32_t t0_blk = local_t0 + g * 4u;
                const uint32_t kv_t   = my_kv0 + t0_blk + (lane >> 3u);
                const bool     tv     = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                const auto     rk     = load_raw_kv_4tok_128<K_T>(k_head_base, t0_blk, lane, tv);
                _Float16 kh[16];
                decode_raw_kv_16_f16<K_T>(rk, kh);
                uint4 kv0{}, kv1{};
                __builtin_memcpy(&kv0, kh, 16u);
                __builtin_memcpy(&kv1, kh + 8u, 16u);
                const uint32_t k_row = lds_t0 + g * 4u + (lane >> 3u);
                *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col])      = kv0;
                *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col + 8u]) = kv1;
            }
        } else {
            #pragma unroll 1
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t ltok      = local_t0 + dt;
                const uint32_t kv_t      = my_kv0 + ltok;
                const bool     tok_valid = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                if constexpr (K_T == KvDtype::F16 && HEAD_DIM == 128u) {
                    const uint2 val = tok_valid
                        ? reinterpret_cast<const uint2*>(k_head_base + static_cast<size_t>(ltok) * 256u)[lane]
                        : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&smem.main.k_lds[lds_t0 + dt][lane * 4u]) = val;
                } else if constexpr (K_T == KvDtype::F16 && HEAD_DIM == 64u) {
                    const uint32_t val = tok_valid
                        ? reinterpret_cast<const uint32_t*>(k_head_base + static_cast<size_t>(ltok) * 128u)[lane]
                        : 0u;
                    *reinterpret_cast<uint32_t*>(&smem.main.k_lds[lds_t0 + dt][lane * 2u]) = val;
                } else {
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                        const uint32_t d = (sb << 5u) + lane;
                        smem.main.k_lds[lds_t0 + dt][d] = tok_valid
                            ? static_cast<_Float16>(kv_dequant_lane_dev<K_T>(k_head_base, HEAD_DIM, ltok, sb, lane))
                            : static_cast<_Float16>(0.0f);
                    }
                }
            }
        }

        if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 128u) {
            const uint32_t d0 = lane * 4u;
            #pragma unroll 1
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t base_dt = half * 4u;
                auto load_v_u2 = [&](uint32_t dt) -> uint2 {
                    const uint32_t ltok = local_t0 + base_dt + dt;
                    const uint32_t kv_t = my_kv0 + ltok;
                    const bool tv = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    return tv ? reinterpret_cast<const uint2*>(v_head_base + static_cast<size_t>(ltok) * 256u)[lane]
                              : make_uint2(0u, 0u);
                };
                const uint2 r0 = load_v_u2(0u);
                const uint2 r1 = load_v_u2(1u);
                const uint2 r2 = load_v_u2(2u);
                const uint2 r3 = load_v_u2(3u);
                const uint32_t lt = lds_t0 + base_dt;
                *reinterpret_cast<uint2*>(&smem.main.vt_lds[d0 + 0u][lt]) = make_uint2(
                    (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16u),
                    (r2.x & 0xFFFFu) | ((r3.x & 0xFFFFu) << 16u));
                *reinterpret_cast<uint2*>(&smem.main.vt_lds[d0 + 1u][lt]) = make_uint2(
                    (r0.x >> 16u) | (r1.x & 0xFFFF0000u),
                    (r2.x >> 16u) | (r3.x & 0xFFFF0000u));
                *reinterpret_cast<uint2*>(&smem.main.vt_lds[d0 + 2u][lt]) = make_uint2(
                    (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16u),
                    (r2.y & 0xFFFFu) | ((r3.y & 0xFFFFu) << 16u));
                *reinterpret_cast<uint2*>(&smem.main.vt_lds[d0 + 3u][lt]) = make_uint2(
                    (r0.y >> 16u) | (r1.y & 0xFFFF0000u),
                    (r2.y >> 16u) | (r3.y & 0xFFFF0000u));
            }
        } else if constexpr (kUseFastCompactGqa && kFastCompactKv128<V_T>) {
            #pragma unroll 1
            for (uint32_t g = 0u; g < 2u; ++g) {
                const uint32_t t0_blk = local_t0 + g * 4u;
                const uint32_t kv_t   = my_kv0 + t0_blk + (lane >> 3u);
                const bool     tv     = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                const auto     rv     = load_raw_kv_4tok_128<V_T>(v_head_base, t0_blk, lane, tv);
                _Float16 vh[16];
                decode_raw_kv_16_f16<V_T>(rv, vh);
                store_v_4tok_16dim_transposed_128(vh, lane, lds_t0 + g * 4u, smem.main.vt_lds);
            }
        } else {
            #pragma unroll 1
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t ltok      = local_t0 + dt;
                const uint32_t kv_t      = my_kv0 + ltok;
                const bool     tok_valid = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 64u) {
                    const uint32_t raw = tok_valid
                        ? reinterpret_cast<const uint32_t*>(v_head_base + static_cast<size_t>(ltok) * 128u)[lane]
                        : 0u;
                    _Float16 h2[2];
                    __builtin_memcpy(h2, &raw, 4u);
                    const uint32_t d0 = lane * 2u;
                    smem.main.vt_lds[d0 + 0u][lds_t0 + dt] = h2[0];
                    smem.main.vt_lds[d0 + 1u][lds_t0 + dt] = h2[1];
                } else {
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                        const uint32_t d = (sb << 5u) + lane;
                        smem.main.vt_lds[d][lds_t0 + dt] = tok_valid
                            ? static_cast<_Float16>(kv_dequant_lane_dev<V_T>(v_head_base, HEAD_DIM, ltok, sb, lane))
                            : static_cast<_Float16>(0.0f);
                    }
                }
            }
        }
        lds_barrier();

        // 3b. S0 = Q @ K[0..15]^T, S1 = Q @ K[16..31]^T (ZERO ds_load for Q; single live kf -> 0 spills!)
        Float8 s_acc0 = wmma_zero_acc();
        #pragma unroll
        for (uint32_t db = 0u; db < kDBlocks; ++db) {
            const WmmaFragAB kf = wmma_load_frag_lds(&smem.main.k_lds[0][db * 16u], kQStride, lane);
            s_acc0 = wmma_f32_16x16x16_f16(q_reg[db], kf, s_acc0);
        }
        Float8 s_acc1 = wmma_zero_acc();
        #pragma unroll
        for (uint32_t db = 0u; db < kDBlocks; ++db) {
            const WmmaFragAB kf = wmma_load_frag_lds(&smem.main.k_lds[16][db * 16u], kQStride, lane);
            s_acc1 = wmma_f32_16x16x16_f16(q_reg[db], kf, s_acc1);
        }

        // 3c. 32-token fused online softmax (direct FA2 accumulation: ZERO blk_scale[8], ZERO pv[8]!)
        const uint32_t kv_pos0 = blk_kv0 + kv_tok;
        const uint32_t kv_pos1 = blk_kv0 + 16u + kv_tok;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            float s0;
            float s1;
            if (interior) {
                s0 = s_acc0[i] * scale_log2;
                s1 = s_acc1[i] * scale_log2;
            } else {
                const uint32_t tm      = has_tree ? tmask_lds[t] : 0u;
                const uint32_t q_depth = (has_tree && tm != 0u) ? (static_cast<uint32_t>(__popc(tm)) - 1u) : t;
                const uint32_t q_pos   = q_tile_base_dyn + q_depth;
                const uint32_t r_start = (swa_window > 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
                const uint32_t r_end   = (!has_tree && (causal_flag != 0u))
                                             ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                             : n_kv_dyn;
                bool valid0 = (t < T_tile) && (kv_pos0 >= r_start) && (kv_pos0 < r_end);
                if (valid0 && has_tree && kv_pos0 >= n_prefix) {
                    const uint32_t tree_idx = kv_pos0 - n_prefix;
                    valid0 = (tree_idx < 32u) && (((tm >> tree_idx) & 1u) != 0u);
                }
                bool valid1 = (t < T_tile) && has_b1 && (kv_pos1 >= r_start) && (kv_pos1 < r_end);
                if (valid1 && has_tree && kv_pos1 >= n_prefix) {
                    const uint32_t tree_idx = kv_pos1 - n_prefix;
                    valid1 = (tree_idx < 32u) && (((tm >> tree_idx) & 1u) != 0u);
                }
                s0 = valid0 ? (s_acc0[i] * scale_log2) : -INFINITY;
                s1 = valid1 ? (s_acc1[i] * scale_log2) : -INFINITY;
            }

            const float m_blk = fa2_reduce16_max(fmaxf(s0, s1));

            float p0 = 0.0f;
            float p1 = 0.0f;
            if (interior || isfinite(m_blk)) {
                if (m_blk > m_row[i]) {
                    const float alpha = (l_row[i] > 0.0f) ? fa2_fast_exp2f(m_row[i] - m_blk) : 0.0f;
                    #pragma unroll
                    for (uint32_t db = 0u; db < kDBlocks; ++db) {
                        o_acc[db][i] *= alpha;
                    }
                    l_row[i] *= alpha;
                    m_row[i]  = m_blk;
                }
                p0 = (interior || isfinite(s0)) ? fa2_fast_exp2f(s0 - m_row[i]) : 0.0f;
                p1 = (interior || isfinite(s1)) ? fa2_fast_exp2f(s1 - m_row[i]) : 0.0f;
                l_row[i] += fa2_reduce16_sum(p0 + p1);
            }
            smem.main.p_lds[wave_id][t][kv_tok]       = static_cast<_Float16>(p0);
            smem.main.p_lds[wave_id][t][16u + kv_tok] = static_cast<_Float16>(p1);
        }
        wave_lds_fence();

        // 3d. Direct FA2 accumulation: O_w += P0 @ V0 + P1 @ V1 (single live vf -> 0 spills!)
        {
            const WmmaFragAB pf0 = wmma_load_frag_lds(&smem.main.p_lds[wave_id][0][0], kPStride, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB vf = wmma_load_frag_lds(&smem.main.vt_lds[db * 16u][0], kPStride, lane);
                o_acc[db] = wmma_f32_16x16x16_f16(pf0, vf, o_acc[db]);
            }
        }
        {
            const WmmaFragAB pf1 = wmma_load_frag_lds(&smem.main.p_lds[wave_id][0][16], kPStride, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB vf = wmma_load_frag_lds(&smem.main.vt_lds[db * 16u][16], kPStride, lane);
                o_acc[db] = wmma_f32_16x16x16_f16(pf1, vf, o_acc[db]);
            }
        }
        lds_barrier();
    }

    // 4. Direct per-wave register epilogue (unroll 1 on outer i -> low VGPRs, 0 spills!)
    const uint32_t col = wmma_out_col(lane);
    if (num_splits == 1u) {
        #pragma unroll 1
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            if (t >= T_tile) {
                continue;
            }
            const float  inv_l = (l_row[i] > 0.0f) ? fa2_fast_rcpf(l_row[i]) : 0.0f;
            const size_t q_off = (static_cast<size_t>(t_base + t) * n_head_q + h_q) * HEAD_DIM;
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const uint32_t d = db * 16u + col;
                float o_val = o_acc[db][i] * inv_l;
                if (gate_f16 != nullptr) {
                    o_val *= safe_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
                }
                if (out_f16 != nullptr) {
                    out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
                }
                if (out_f32 != nullptr) {
                    out_f32[q_off + d] = o_val;
                }
            }
        }
    } else {
        // Convert log2-scaled m_row back to natural-log units for k_paged_fa2_merge (expf)!
        constexpr float kLn2 = 0.69314718055994530942f;
        const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 4u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            if (t >= T_tile) {
                continue;
            }
            const size_t slot_idx = (static_cast<size_t>(t_base + t) * n_head_q + h_q) * num_splits + split_id;
            float*       dst      = scratch_f32 + slot_idx * slot_stride;
            if (col == 0u) {
                dst[0] = (l_row[i] > 0.0f) ? (m_row[i] * kLn2) : -INFINITY;
                dst[1] = l_row[i];
            }
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                dst[4u + db * 16u + col] = o_acc[db][i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-Occupancy GQA-8 Pipelined 8-Wave WMMA Decode/Verify FlashAttention (8 <= T <= 16, num_splits > 1)
//   - 8 Wave32s (256 threads) own 8 Q heads sharing 1 KV head (2x fewer KV reads, dequants,
//     and V-transposes vs GQA-4 on GQA-8/GQA-16 architectures like Muse-Glimmer!).
//   - Each wave loads only 4 K + 4 V tokens per 32-token iteration with software-pipelined
//     next-block global prefetch overlapped with 32 WMMAs + softmax!
//   - 128-bit vectorized F16 K loads, XOR-swizzled 8 KiB vt_lds (0-conflict WMMA reads),
//     hoisted interior branchless softmax with finite floor, 26.6 KiB LDS -> 2 WGs/CU (16 waves/CU)!
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T, uint32_t HEAD_DIM>
__launch_bounds__(256u, 2)
__global__ void k_paged_fa2_decode_wmma_gqa8(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    float* __restrict__ scratch_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const uint32_t* __restrict__ tree_mask_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t num_splits,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    static_assert(HEAD_DIM == 64u || HEAD_DIM == 128u, "k_paged_fa2_decode_wmma_gqa8 requires HEAD_DIM 64 or 128");
    constexpr uint32_t kDBlocks   = HEAD_DIM / 16u;
    constexpr uint32_t kNSub      = HEAD_DIM / 32u;
    constexpr uint32_t kQStride   = HEAD_DIM + 8u;
    constexpr uint32_t kPStride   = 40u;
    constexpr bool     kPipeComp  = (HEAD_DIM == 128u) && kFastCompactKv128<K_T> && kFastCompactKv128<V_T>;
    constexpr bool     kPipeF16   = (HEAD_DIM == 128u) && (K_T == KvDtype::F16) && (V_T == KvDtype::F16);

    __shared__ uint32_t tmask_lds[16];
    union Gqa8DecodeSmem {
        _Float16 q_stage[4][16][kQStride]; // 17.4 KiB: 2-pass staging for 8 waves
        struct {
            _Float16 k_lds[32][kQStride];       //  8.7 KiB
            uint2    vt_lds[HEAD_DIM][8];       //  8.2 KiB (XOR-swizzled, 0-conflict WMMA reads!)
            _Float16 p_lds[8][16][kPStride];    // 10.2 KiB -> 27.1 KiB total (2 WGs/CU = 16 waves/CU!)
        } main;
    };
    __shared__ Gqa8DecodeSmem smem;

    const uint32_t h_group  = blockIdx.x;
    const uint32_t t_base   = blockIdx.y * 16u;
    const uint32_t T_tile   = (T > t_base) ? ((T - t_base < 16u) ? (T - t_base) : 16u) : 0u;
    const uint32_t split_id = blockIdx.z;
    const uint32_t tid      = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id  = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5u)));
#else
    const uint32_t wave_id  = tid >> 5u; // 0..7
#endif
    const uint32_t lane     = tid & 31u;
    const uint32_t h_q      = h_group * 8u + wave_id;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_group * 8u) / gqa_ratio - gqa_kv_offset)
                                   : ((h_group * 8u) / gqa_ratio);

    const uint32_t  n_kv_dyn        = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t  q_base_dyn      = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const uint32_t  q_tile_base_dyn = q_base_dyn + t_base;
    const int32_t*  bt              = (block_table_override != nullptr)
                                          ? block_table_override
                                          : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const uint32_t* tmask           = (tree_mask_override != nullptr)
                                          ? tree_mask_override
                                          : ((step_params_dev != nullptr) ? step_params_dev->tree_mask_dev : nullptr);

    const bool     has_tree = (tmask != nullptr);
    const uint32_t n_prefix = (has_tree && n_kv_dyn >= T) ? (n_kv_dyn - T) : 0u;

    if (tid < 16u) {
        tmask_lds[tid] = (has_tree && tid < T_tile) ? tmask[t_base + tid] : 0u;
    }

    // 1. Load 8 Q heads in 2 passes (4 waves per pass) directly into per-wave q_reg[kDBlocks]
    WmmaFragAB q_reg[kDBlocks];
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const bool my_half = ((wave_id >> 2u) == half);
        if (my_half) {
            const uint32_t sub_w = wave_id & 3u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                if constexpr (HEAD_DIM == 128u) {
                    uint2 val = make_uint2(0u, 0u);
                    if (t < T_tile) {
                        const size_t q_off = (static_cast<size_t>(t_base + t) * n_head_q + h_q) * 128u;
                        val = reinterpret_cast<const uint2*>(q_f16 + q_off)[lane];
                    }
                    *reinterpret_cast<uint2*>(&smem.q_stage[sub_w][t][lane * 4u]) = val;
                } else {
                    uint32_t val = 0u;
                    if (t < T_tile) {
                        const size_t q_off = (static_cast<size_t>(t_base + t) * n_head_q + h_q) * 64u;
                        val = reinterpret_cast<const uint32_t*>(q_f16 + q_off)[lane];
                    }
                    *reinterpret_cast<uint32_t*>(&smem.q_stage[sub_w][t][lane * 2u]) = val;
                }
            }
            wave_lds_fence();
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                q_reg[db] = wmma_load_frag_lds(&smem.q_stage[sub_w][0][db * 16u], kQStride, lane);
            }
        }
        lds_barrier();
    }

    // 2. Block range & interior fast-path bounds
    const uint32_t tile_kv_start    = (swa_window > 0u && q_tile_base_dyn >= swa_window)
                                          ? (q_tile_base_dyn - swa_window + 1u)
                                          : 0u;
    const uint32_t q_pos_hi         = q_tile_base_dyn + ((T_tile > 0u) ? (T_tile - 1u) : 0u);
    const uint32_t tile_kv_start_hi = (swa_window > 0u && q_pos_hi >= swa_window)
                                          ? (q_pos_hi - swa_window + 1u)
                                          : 0u;
    const uint32_t tree_valid_end   = (has_tree && step_params_dev != nullptr && step_params_dev->draft_n_nodes > 0u)
                                          ? (n_prefix + step_params_dev->draft_n_nodes)
                                          : n_kv_dyn;
    const uint32_t tile_kv_end      = (!has_tree && (causal_flag != 0u))
                                          ? ((q_pos_hi + 1u < n_kv_dyn) ? (q_pos_hi + 1u) : n_kv_dyn)
                                          : ((tree_valid_end < n_kv_dyn) ? tree_valid_end : n_kv_dyn);
    const uint32_t tile_kv_end_lo   = has_tree
                                          ? n_prefix
                                          : ((causal_flag != 0u)
                                                 ? ((q_tile_base_dyn + 1u < n_kv_dyn) ? (q_tile_base_dyn + 1u) : n_kv_dyn)
                                                 : n_kv_dyn);
    const bool     tile_full_t      = (T_tile == 16u);

    const uint32_t b_min     = tile_kv_start / kKvBlockSize;
    const uint32_t b_max     = (tile_kv_end > tile_kv_start)
                                   ? ((tile_kv_end + kKvBlockSize - 1u) / kKvBlockSize)
                                   : b_min;
    const uint32_t total_blk = b_max - b_min;
    const uint32_t blk_start = b_min + (total_blk * split_id) / num_splits;
    const uint32_t blk_end   = b_min + (total_blk * (split_id + 1u)) / num_splits;

    Float8 o_acc[kDBlocks];
    #pragma unroll
    for (uint32_t db = 0u; db < kDBlocks; ++db) {
        o_acc[db] = wmma_zero_acc();
    }
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        m_row[i] = -1.0e30f;
        l_row[i] = 0.0f;
    }

    const uint32_t kv_tok     = wmma_out_col(lane); // 0..15
    const float    scale_log2 = scale * 1.44269504088896340736f;
    const uint32_t blk_sel    = wave_id >> 2u;      // 0: waves 0..3 -> block b, 1: waves 4..7 -> block b+1
    const uint32_t local_t0   = (wave_id & 3u) * 4u;
    const uint32_t lds_t0     = wave_id * 4u;
    const uint32_t c8_mine    = wave_id;            // 0..7 (4 tokens per wave)

    // Software-pipelined raw K/V register prefetch (overlaps GDDR6 read with 32 WMMAs + softmax!)
    RawKv4Tok128<K_T> pipe_kc{};
    RawKv4Tok128<V_T> pipe_vc{};
    uint4 pipe_kf0{}, pipe_kf1{};
    uint2 pipe_vf0{}, pipe_vf1{}, pipe_vf2{}, pipe_vf3{};

    auto prefetch_pipe_kv = [&](uint32_t pb) {
        if constexpr (kPipeComp || kPipeF16) {
            const bool     p_has_b1   = (pb + 1u < blk_end);
            const bool     p_my_valid = (blk_sel == 0u) || p_has_b1;
            const uint32_t p_b_mine   = pb + blk_sel;
            uint32_t       p_bt_idx   = p_my_valid ? ((swa_ring_blocks > 0u) ? (p_b_mine % swa_ring_blocks) : p_b_mine) : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
            p_bt_idx = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(p_bt_idx)));
#endif
            uint32_t       p_phys_blk = p_my_valid ? static_cast<uint32_t>(bt[p_bt_idx]) : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
            p_phys_blk = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(p_phys_blk)));
#endif
            const uint8_t* p_k_base   = p_my_valid
                ? (k_pool + kv_head_base_offset_dev(K_T, n_head_kv, HEAD_DIM, p_phys_blk, h_kv))
                : nullptr;
            const uint8_t* p_v_base   = p_my_valid
                ? (v_pool + kv_head_base_offset_dev(V_T, n_head_kv, HEAD_DIM, p_phys_blk, h_kv))
                : nullptr;
            const uint32_t p_kv0      = p_b_mine * kKvBlockSize + local_t0;
            if constexpr (kPipeComp) {
                const uint32_t p_kv_t = p_kv0 + (lane >> 3u);
                const bool     p_tv   = p_my_valid && (p_kv_t >= tile_kv_start) && (p_kv_t < tile_kv_end);
                pipe_kc = load_raw_kv_4tok_128<K_T>(p_k_base, local_t0, lane, p_tv);
                pipe_vc = load_raw_kv_4tok_128<V_T>(p_v_base, local_t0, lane, p_tv);
            } else if constexpr (kPipeF16) {
                const bool p_full4 = p_my_valid && (p_kv0 >= tile_kv_start) && (p_kv0 + 4u <= tile_kv_end);
                if (p_full4) {
                    const uint32_t lt_sub = lane >> 4u;      // 0 or 1
                    const uint32_t d16    = lane & 15u;      // 0..15 (16B chunks = 8 _Float16)
                    const uint8_t* kp0    = p_k_base + static_cast<size_t>(local_t0 + lt_sub) * 256u;
                    pipe_kf0 = reinterpret_cast<const uint4*>(kp0)[d16];
                    pipe_kf1 = reinterpret_cast<const uint4*>(kp0 + 512u)[d16];

                    const uint8_t* vp0 = p_v_base + static_cast<size_t>(local_t0) * 256u;
                    pipe_vf0 = reinterpret_cast<const uint2*>(vp0 +   0u)[lane];
                    pipe_vf1 = reinterpret_cast<const uint2*>(vp0 + 256u)[lane];
                    pipe_vf2 = reinterpret_cast<const uint2*>(vp0 + 512u)[lane];
                    pipe_vf3 = reinterpret_cast<const uint2*>(vp0 + 768u)[lane];
                } else {
                    const uint32_t lt_sub = lane >> 4u;
                    const uint32_t d16    = lane & 15u;
                    const bool tv_k0 = p_my_valid && (p_kv0 + lt_sub >= tile_kv_start) && (p_kv0 + lt_sub < tile_kv_end);
                    const bool tv_k1 = p_my_valid && (p_kv0 + 2u + lt_sub >= tile_kv_start) && (p_kv0 + 2u + lt_sub < tile_kv_end);
                    pipe_kf0 = tv_k0 ? reinterpret_cast<const uint4*>(p_k_base + static_cast<size_t>(local_t0 + lt_sub) * 256u)[d16]
                                     : make_uint4(0u, 0u, 0u, 0u);
                    pipe_kf1 = tv_k1 ? reinterpret_cast<const uint4*>(p_k_base + static_cast<size_t>(local_t0 + 2u + lt_sub) * 256u)[d16]
                                     : make_uint4(0u, 0u, 0u, 0u);
                    auto load_v_slow = [&](uint32_t dt) -> uint2 {
                        const bool tv = p_my_valid && (p_kv0 + dt >= tile_kv_start) && (p_kv0 + dt < tile_kv_end);
                        return tv ? reinterpret_cast<const uint2*>(p_v_base + static_cast<size_t>(local_t0 + dt) * 256u)[lane]
                                  : make_uint2(0u, 0u);
                    };
                    pipe_vf0 = load_v_slow(0u);
                    pipe_vf1 = load_v_slow(1u);
                    pipe_vf2 = load_v_slow(2u);
                    pipe_vf3 = load_v_slow(3u);
                }
            }
        }
    };

    if constexpr (kPipeComp || kPipeF16) {
        if (blk_start < blk_end) {
            prefetch_pipe_kv(blk_start);
        }
    }

    // 3. 32-token (2-block) pipelined GQA-8 loop
    for (uint32_t b = blk_start; b < blk_end; b += 2u) {
        const bool     has_b1   = (b + 1u < blk_end);
        const uint32_t blk_kv0  = b * kKvBlockSize;
        const bool     interior = tile_full_t && has_b1 &&
                                  (blk_kv0 >= tile_kv_start_hi) &&
                                  (blk_kv0 + 32u <= tile_kv_end_lo);

        // 3a. Materialize 32 K + 32 transposed V tokens into LDS (1 barrier!)
        if constexpr (kPipeF16) {
            const uint32_t lt_sub = lane >> 4u;
            const uint32_t d_off  = (lane & 15u) * 8u;
            *reinterpret_cast<uint4*>(&smem.main.k_lds[lds_t0 + lt_sub][d_off])      = pipe_kf0;
            *reinterpret_cast<uint4*>(&smem.main.k_lds[lds_t0 + 2u + lt_sub][d_off]) = pipe_kf1;

            const uint32_t d0 = lane * 4u;
            smem.main.vt_lds[d0 + 0u][vt_lds_swiz_u2(d0 + 0u, c8_mine)] = make_uint2(
                (pipe_vf0.x & 0xFFFFu) | ((pipe_vf1.x & 0xFFFFu) << 16u),
                (pipe_vf2.x & 0xFFFFu) | ((pipe_vf3.x & 0xFFFFu) << 16u));
            smem.main.vt_lds[d0 + 1u][vt_lds_swiz_u2(d0 + 1u, c8_mine)] = make_uint2(
                (pipe_vf0.x >> 16u) | (pipe_vf1.x & 0xFFFF0000u),
                (pipe_vf2.x >> 16u) | (pipe_vf3.x & 0xFFFF0000u));
            smem.main.vt_lds[d0 + 2u][vt_lds_swiz_u2(d0 + 2u, c8_mine)] = make_uint2(
                (pipe_vf0.y & 0xFFFFu) | ((pipe_vf1.y & 0xFFFFu) << 16u),
                (pipe_vf2.y & 0xFFFFu) | ((pipe_vf3.y & 0xFFFFu) << 16u));
            smem.main.vt_lds[d0 + 3u][vt_lds_swiz_u2(d0 + 3u, c8_mine)] = make_uint2(
                (pipe_vf0.y >> 16u) | (pipe_vf1.y & 0xFFFF0000u),
                (pipe_vf2.y >> 16u) | (pipe_vf3.y & 0xFFFF0000u));
        } else if constexpr (kPipeComp) {
            _Float16 kh[16];
            decode_raw_kv_16_f16<K_T>(pipe_kc, kh);
            uint4 kv0{}, kv1{};
            __builtin_memcpy(&kv0, kh, 16u);
            __builtin_memcpy(&kv1, kh + 8u, 16u);
            const uint32_t k_row = lds_t0 + (lane >> 3u);
            const uint32_t k_col = (lane & 7u) * 16u;
            *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col])      = kv0;
            *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col + 8u]) = kv1;

            _Float16 vh[16];
            decode_raw_kv_16_f16<V_T>(pipe_vc, vh);
            store_v_4tok_16dim_transposed_128_swiz(vh, lane, c8_mine, smem.main.vt_lds);
        } else {
            const bool     my_valid = (blk_sel == 0u) || has_b1;
            const uint32_t b_mine   = b + blk_sel;
            const uint32_t bt_idx   = my_valid ? ((swa_ring_blocks > 0u) ? (b_mine % swa_ring_blocks) : b_mine) : 0u;
            const uint32_t phys_blk = my_valid ? static_cast<uint32_t>(bt[bt_idx]) : 0u;
            const uint8_t* k_head_base = my_valid
                ? (k_pool + kv_head_base_offset_dev(K_T, n_head_kv, HEAD_DIM, phys_blk, h_kv))
                : nullptr;
            const uint8_t* v_head_base = my_valid
                ? (v_pool + kv_head_base_offset_dev(V_T, n_head_kv, HEAD_DIM, phys_blk, h_kv))
                : nullptr;
            const uint32_t my_kv0 = b_mine * kKvBlockSize;

            if constexpr (HEAD_DIM == 128u && kFastCompactKv128<K_T>) {
                const uint32_t kv_t = my_kv0 + local_t0 + (lane >> 3u);
                const bool     tv   = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                const auto     rk   = load_raw_kv_4tok_128<K_T>(k_head_base, local_t0, lane, tv);
                _Float16 kh[16];
                decode_raw_kv_16_f16<K_T>(rk, kh);
                uint4 kv0{}, kv1{};
                __builtin_memcpy(&kv0, kh, 16u);
                __builtin_memcpy(&kv1, kh + 8u, 16u);
                const uint32_t k_row = lds_t0 + (lane >> 3u);
                const uint32_t k_col = (lane & 7u) * 16u;
                *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col])      = kv0;
                *reinterpret_cast<uint4*>(&smem.main.k_lds[k_row][k_col + 8u]) = kv1;
            } else {
                #pragma unroll 1
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    const uint32_t ltok = local_t0 + dt;
                    const uint32_t kv_t = my_kv0 + ltok;
                    const bool     tv   = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    if constexpr (K_T == KvDtype::F16 && HEAD_DIM == 128u) {
                        const uint2 val = tv
                            ? reinterpret_cast<const uint2*>(k_head_base + static_cast<size_t>(ltok) * 256u)[lane]
                            : make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&smem.main.k_lds[lds_t0 + dt][lane * 4u]) = val;
                    } else if constexpr (K_T == KvDtype::F16 && HEAD_DIM == 64u) {
                        const uint32_t val = tv
                            ? reinterpret_cast<const uint32_t*>(k_head_base + static_cast<size_t>(ltok) * 128u)[lane]
                            : 0u;
                        *reinterpret_cast<uint32_t*>(&smem.main.k_lds[lds_t0 + dt][lane * 2u]) = val;
                    } else {
                        #pragma unroll
                        for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                            const uint32_t d = (sb << 5u) + lane;
                            smem.main.k_lds[lds_t0 + dt][d] = tv
                                ? static_cast<_Float16>(kv_dequant_lane_dev<K_T>(k_head_base, HEAD_DIM, ltok, sb, lane))
                                : static_cast<_Float16>(0.0f);
                        }
                    }
                }
            }

            if constexpr (HEAD_DIM == 128u && kFastCompactKv128<V_T>) {
                const uint32_t kv_t = my_kv0 + local_t0 + (lane >> 3u);
                const bool     tv   = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                const auto     rv   = load_raw_kv_4tok_128<V_T>(v_head_base, local_t0, lane, tv);
                _Float16 vh[16];
                decode_raw_kv_16_f16<V_T>(rv, vh);
                store_v_4tok_16dim_transposed_128_swiz(vh, lane, c8_mine, smem.main.vt_lds);
            } else if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 128u) {
                auto load_v_u2 = [&](uint32_t dt) -> uint2 {
                    const uint32_t ltok = local_t0 + dt;
                    const uint32_t kv_t = my_kv0 + ltok;
                    const bool tv = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    return tv ? reinterpret_cast<const uint2*>(v_head_base + static_cast<size_t>(ltok) * 256u)[lane]
                              : make_uint2(0u, 0u);
                };
                const uint2 r0 = load_v_u2(0u);
                const uint2 r1 = load_v_u2(1u);
                const uint2 r2 = load_v_u2(2u);
                const uint2 r3 = load_v_u2(3u);
                const uint32_t d0 = lane * 4u;
                smem.main.vt_lds[d0 + 0u][vt_lds_swiz_u2(d0 + 0u, c8_mine)] = make_uint2(
                    (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16u),
                    (r2.x & 0xFFFFu) | ((r3.x & 0xFFFFu) << 16u));
                smem.main.vt_lds[d0 + 1u][vt_lds_swiz_u2(d0 + 1u, c8_mine)] = make_uint2(
                    (r0.x >> 16u) | (r1.x & 0xFFFF0000u),
                    (r2.x >> 16u) | (r3.x & 0xFFFF0000u));
                smem.main.vt_lds[d0 + 2u][vt_lds_swiz_u2(d0 + 2u, c8_mine)] = make_uint2(
                    (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16u),
                    (r2.y & 0xFFFFu) | ((r3.y & 0xFFFFu) << 16u));
                smem.main.vt_lds[d0 + 3u][vt_lds_swiz_u2(d0 + 3u, c8_mine)] = make_uint2(
                    (r0.y >> 16u) | (r1.y & 0xFFFF0000u),
                    (r2.y >> 16u) | (r3.y & 0xFFFF0000u));
            } else {
                #pragma unroll 1
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    const uint32_t ltok = local_t0 + dt;
                    const uint32_t kv_t = my_kv0 + ltok;
                    const bool     tv   = my_valid && (interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    if constexpr (V_T == KvDtype::F16 && HEAD_DIM == 64u) {
                        const uint32_t raw = tv
                            ? reinterpret_cast<const uint32_t*>(v_head_base + static_cast<size_t>(ltok) * 128u)[lane]
                            : 0u;
                        _Float16 h2[2];
                        __builtin_memcpy(h2, &raw, 4u);
                        const uint32_t d0 = lane * 2u;
                        reinterpret_cast<_Float16*>(&smem.main.vt_lds[d0 + 0u][vt_lds_swiz_u2(d0 + 0u, c8_mine)])[dt] = h2[0];
                        reinterpret_cast<_Float16*>(&smem.main.vt_lds[d0 + 1u][vt_lds_swiz_u2(d0 + 1u, c8_mine)])[dt] = h2[1];
                    } else {
                        #pragma unroll
                        for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                            const uint32_t d = (sb << 5u) + lane;
                            const _Float16 v = tv
                                ? static_cast<_Float16>(kv_dequant_lane_dev<V_T>(v_head_base, HEAD_DIM, ltok, sb, lane))
                                : static_cast<_Float16>(0.0f);
                            reinterpret_cast<_Float16*>(&smem.main.vt_lds[d][vt_lds_swiz_u2(d, c8_mine)])[dt] = v;
                        }
                    }
                }
            }
        }
        lds_barrier();

        // 3b. S0 = Q @ K0^T, S1 = Q @ K1^T (1-deep double-buffered kf + sched_barrier caps VGPRs <= 192 -> 2 WGs/CU!)
        Float8 s_acc0 = wmma_zero_acc();
        {
            WmmaFragAB kf = wmma_load_frag_lds(&smem.main.k_lds[0][0], kQStride, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB kf_cur = kf;
                if (db + 1u < kDBlocks) {
                    kf = wmma_load_frag_lds(&smem.main.k_lds[0][(db + 1u) * 16u], kQStride, lane);
                }
                s_acc0 = wmma_f32_16x16x16_f16(q_reg[db], kf_cur, s_acc0);
#if defined(__HIP_DEVICE_COMPILE__)
                if ((db & 1u) == 1u) {
                    __builtin_amdgcn_sched_barrier(0);
                }
#endif
            }
        }
        Float8 s_acc1 = wmma_zero_acc();
        {
            WmmaFragAB kf = wmma_load_frag_lds(&smem.main.k_lds[16][0], kQStride, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB kf_cur = kf;
                if (db + 1u < kDBlocks) {
                    kf = wmma_load_frag_lds(&smem.main.k_lds[16][(db + 1u) * 16u], kQStride, lane);
                }
                s_acc1 = wmma_f32_16x16x16_f16(q_reg[db], kf_cur, s_acc1);
#if defined(__HIP_DEVICE_COMPILE__)
                if ((db & 1u) == 1u) {
                    __builtin_amdgcn_sched_barrier(0);
                }
#endif
            }
        }

        // 3c. Unified 32-token fused online softmax (ZERO v_movreld spills; boundary mask only on edge blocks!)
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            s_acc0[i] *= scale_log2;
            s_acc1[i] *= scale_log2;
        }
        if (!interior) {
            const uint32_t kv_pos0 = blk_kv0 + kv_tok;
            const uint32_t kv_pos1 = blk_kv0 + 16u + kv_tok;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t t       = wmma_out_row(lane, i);
                const uint32_t tm      = has_tree ? tmask_lds[t] : 0u;
                const uint32_t q_depth = (has_tree && tm != 0u) ? (static_cast<uint32_t>(__popc(tm)) - 1u) : t;
                const uint32_t q_pos   = q_tile_base_dyn + q_depth;
                const uint32_t r_start = (swa_window > 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
                const uint32_t r_end   = (!has_tree && (causal_flag != 0u))
                                             ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                             : n_kv_dyn;
                bool valid0 = (t < T_tile) && (kv_pos0 >= r_start) && (kv_pos0 < r_end);
                if (valid0 && has_tree && kv_pos0 >= n_prefix) {
                    const uint32_t tree_idx = kv_pos0 - n_prefix;
                    valid0 = (tree_idx < 32u) && (((tm >> tree_idx) & 1u) != 0u);
                }
                bool valid1 = (t < T_tile) && has_b1 && (kv_pos1 >= r_start) && (kv_pos1 < r_end);
                if (valid1 && has_tree && kv_pos1 >= n_prefix) {
                    const uint32_t tree_idx = kv_pos1 - n_prefix;
                    valid1 = (tree_idx < 32u) && (((tm >> tree_idx) & 1u) != 0u);
                }
                if (!valid0) { s_acc0[i] = -INFINITY; }
                if (!valid1) { s_acc1[i] = -INFINITY; }
            }
        }
        // 2x4-row horizontally interleaved DPP reductions + __any(any_upd) skip (ZERO o_acc rescale when m_blk <= m_row!)
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; g += 4u) {
            float mb[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                mb[j] = fmaxf(s_acc0[g + j], s_acc1[g + j]);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { mb[j] = fmaxf(mb[j], fa2_dpp_f32<0xB1>(mb[j])); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { mb[j] = fmaxf(mb[j], fa2_dpp_f32<0x4E>(mb[j])); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { mb[j] = fmaxf(mb[j], fa2_dpp_f32<0x141>(mb[j])); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { mb[j] = fmaxf(mb[j], fa2_dpp_f32<0x140>(mb[j])); }

            const bool any_upd = (mb[0] > m_row[g + 0u]) || (mb[1] > m_row[g + 1u]) ||
                                 (mb[2] > m_row[g + 2u]) || (mb[3] > m_row[g + 3u]);
            if (__any(any_upd)) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float m_new = fmaxf(m_row[g + j], mb[j]);
                    const float alpha = fa2_fast_exp2f(m_row[g + j] - m_new);
                    #pragma unroll
                    for (uint32_t db = 0u; db < kDBlocks; ++db) {
                        o_acc[db][g + j] *= alpha;
                    }
                    l_row[g + j] *= alpha;
                    m_row[g + j]  = m_new;
                }
            }
            float p0[4];
            float p1[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                p0[j] = fa2_fast_exp2f(s_acc0[g + j] - m_row[g + j]);
                p1[j] = fa2_fast_exp2f(s_acc1[g + j] - m_row[g + j]);
            }
            float ls[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] = p0[j] + p1[j]; }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] += fa2_dpp_f32<0xB1>(ls[j]); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] += fa2_dpp_f32<0x4E>(ls[j]); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] += fa2_dpp_f32<0x141>(ls[j]); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) { ls[j] += fa2_dpp_f32<0x140>(ls[j]); }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                l_row[g + j] += ls[j];
                const uint32_t t = wmma_out_row(lane, g + j);
                smem.main.p_lds[wave_id][t][kv_tok]       = static_cast<_Float16>(p0[j]);
                smem.main.p_lds[wave_id][t][16u + kv_tok] = static_cast<_Float16>(p1[j]);
            }
        }
        wave_lds_fence();

        // Issue next 32-token global prefetch AFTER Softmax (s_acc0/s_acc1 are now dead -> saves 16 VGPRs!)
        // while overlapping full GDDR6 latency behind all 16 P@V WMMAs!
        if constexpr (kPipeComp || kPipeF16) {
            if (b + 2u < blk_end) {
                prefetch_pipe_kv(b + 2u);
            }
        }

        // 3d. O += P0 @ V0 + P1 @ V1 (1-deep vf + sched_barrier prevents 16-load VGPR hoisting -> 2 WGs/CU!)
        {
            const WmmaFragAB pf0 = wmma_load_frag_lds(&smem.main.p_lds[wave_id][0][0], kPStride, lane);
            WmmaFragAB vf = wmma_load_vt_swiz_lds(smem.main.vt_lds, 0u, 0u, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB vf_cur = vf;
                if (db + 1u < kDBlocks) {
                    vf = wmma_load_vt_swiz_lds(smem.main.vt_lds, (db + 1u) * 16u, 0u, lane);
                }
                o_acc[db] = wmma_f32_16x16x16_f16(pf0, vf_cur, o_acc[db]);
#if defined(__HIP_DEVICE_COMPILE__)
                if ((db & 1u) == 1u) {
                    __builtin_amdgcn_sched_barrier(0);
                }
#endif
            }
        }
        {
            const WmmaFragAB pf1 = wmma_load_frag_lds(&smem.main.p_lds[wave_id][0][16], kPStride, lane);
            WmmaFragAB vf = wmma_load_vt_swiz_lds(smem.main.vt_lds, 0u, 4u, lane);
            #pragma unroll
            for (uint32_t db = 0u; db < kDBlocks; ++db) {
                const WmmaFragAB vf_cur = vf;
                if (db + 1u < kDBlocks) {
                    vf = wmma_load_vt_swiz_lds(smem.main.vt_lds, (db + 1u) * 16u, 4u, lane);
                }
                o_acc[db] = wmma_f32_16x16x16_f16(pf1, vf_cur, o_acc[db]);
#if defined(__HIP_DEVICE_COMPILE__)
                if ((db & 1u) == 1u) {
                    __builtin_amdgcn_sched_barrier(0);
                }
#endif
            }
        }
        lds_barrier();
    }

    // 4. Direct per-wave register epilogue (gqa8 is always split-KV: num_splits > 1; fully unrolled -> 0 spills!)
    (void)gate_f16;
    (void)out_f16;
    (void)out_f32;
    const uint32_t col = wmma_out_col(lane);
    {
        constexpr float kLn2 = 0.69314718055994530942f;
        const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 4u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            if (t < T_tile) {
                const size_t slot_idx = (static_cast<size_t>(t_base + t) * n_head_q + h_q) * num_splits + split_id;
                float*       dst      = scratch_f32 + slot_idx * slot_stride;
                if (col == 0u) {
                    dst[0] = (l_row[i] > 0.0f) ? (m_row[i] * kLn2) : -INFINITY;
                    dst[1] = l_row[i];
                }
                #pragma unroll
                for (uint32_t db = 0u; db < kDBlocks; ++db) {
                    dst[4u + db * 16u + col] = o_acc[db][i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// D-Split 4-Wave Short-KV Wave32 WMMA Paged Decode/Verify FlashAttention (8 <= T <= 16, HEAD_DIM == 128, num_splits == 1)
//   - 1 workgroup (4 Wave32s) per Q head -> 32 WGs on 1x (saturates CUs cleanly with 0 merge launch!).
//   - Processes 32 KV tokens (2 blocks) per iteration with overlapped K+V cooperative loads,
//     per-wave p_lds unioned with k_lds (only 3 barriers/32 tokens vs 8!), <= 120 VGPRs,
//     26.8 KiB LDS (2 WGs/CU), and direct register epilogue (ZERO cross-wave LDS reduction!).
// ---------------------------------------------------------------------------
template <KvDtype K_T, KvDtype V_T, uint32_t HEAD_DIM>
__launch_bounds__(kFa2Threads, 2)
__global__ void k_paged_fa2_decode_wmma_dsplit(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const uint32_t* __restrict__ tree_mask_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag) {
    static_assert(HEAD_DIM == 128u, "k_paged_fa2_decode_wmma_dsplit requires HEAD_DIM == 128");
    constexpr uint32_t kQStride = 136u;
    constexpr uint32_t kPStride = 40u; // 32 KV cols + 8 pad (16B aligned, bank-conflict-free)
    constexpr uint32_t kNSub    = HEAD_DIM / 32u;

    __shared__ uint32_t tmask_lds[16];
    __shared__ float    l_lds[16];
    __shared__ _Float16 vt_lds[HEAD_DIM][kPStride]; // 10.24 KiB
    __shared__ union {
        _Float16 k_lds[32][kQStride];               //  8.70 KiB
        struct {
            _Float16 p_lds[16][kPStride];           //  1.28 KiB (shared across all 4 waves!)
            float    alpha[16];                     //  0.06 KiB (per-token rescale factor!)
        } soft;
    } kp_lds;
    __shared__ float s_part[kFa2Waves][16][33];     //  8.45 KiB (padded stride 33 -> 0 bank conflicts!)

    const uint32_t h_q     = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);

    const uint32_t  n_kv_dyn   = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t  q_base_dyn = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const int32_t*  bt         = (block_table_override != nullptr)
                                     ? block_table_override
                                     : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const uint32_t* tmask      = (tree_mask_override != nullptr)
                                     ? tree_mask_override
                                     : ((step_params_dev != nullptr) ? step_params_dev->tree_mask_dev : nullptr);

    const bool     has_tree = (tmask != nullptr);
    const uint32_t n_prefix = (has_tree && n_kv_dyn >= T) ? (n_kv_dyn - T) : 0u;

    if (tid < 16u) {
        tmask_lds[tid] = (has_tree && tid < T) ? tmask[tid] : 0u;
    }
    // Stage Q once through kp_lds.k_lds into per-wave q_reg[2] (0 q_lds, 0 ds_load for Q in KV loop!)
    for (uint32_t t = wave_id; t < 16u; t += kFa2Waves) {
        const uint2 val = (t < T)
            ? reinterpret_cast<const uint2*>(q_f16 + (static_cast<size_t>(t) * n_head_q + h_q) * 128u)[lane]
            : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&kp_lds.k_lds[t][lane * 4u]) = val;
    }
    lds_barrier();
    const uint32_t db0 = wave_id * 2u;
    const WmmaFragAB q_reg[2] = {
        wmma_load_frag_lds(&kp_lds.k_lds[0][db0 * 16u], kQStride, lane),
        wmma_load_frag_lds(&kp_lds.k_lds[0][(db0 + 1u) * 16u], kQStride, lane),
    };
    lds_barrier();

    const uint32_t tile_kv_start  = (swa_window > 0u && q_base_dyn >= swa_window)
                                        ? (q_base_dyn - swa_window + 1u)
                                        : 0u;
    const uint32_t q_pos_hi       = q_base_dyn + (T - 1u);
    const uint32_t tree_valid_end = (has_tree && step_params_dev != nullptr && step_params_dev->draft_n_nodes > 0u)
                                        ? (n_prefix + step_params_dev->draft_n_nodes)
                                        : n_kv_dyn;
    const uint32_t tile_kv_end    = (!has_tree && (causal_flag != 0u))
                                        ? ((q_pos_hi + 1u < n_kv_dyn) ? (q_pos_hi + 1u) : n_kv_dyn)
                                        : ((tree_valid_end < n_kv_dyn) ? tree_valid_end : n_kv_dyn);
    const uint32_t b_min          = tile_kv_start / kKvBlockSize;
    const uint32_t b_max          = (tile_kv_end > tile_kv_start)
                                        ? ((tile_kv_end + kKvBlockSize - 1u) / kKvBlockSize)
                                        : b_min;

    // Interior block range where ALL 16 KV tokens are strictly valid for ALL T==16 query tokens!
    const bool     tile_full_t      = (T == 16u);
    const uint32_t tile_kv_start_hi = (swa_window > 0u && q_pos_hi >= swa_window)
                                          ? (q_pos_hi - swa_window + 1u)
                                          : 0u;
    const uint32_t tile_kv_end_lo   = has_tree
                                          ? n_prefix
                                          : ((causal_flag != 0u)
                                                 ? ((q_base_dyn + 1u < n_kv_dyn) ? (q_base_dyn + 1u) : n_kv_dyn)
                                                 : n_kv_dyn);

    Float8 o_acc[2] = {wmma_zero_acc(), wmma_zero_acc()};
    const uint32_t i_base = wave_id * 2u; // Each of the 4 waves owns 4 of the 16 query tokens (4x faster softmax!)
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    const uint32_t kv_tok     = wmma_out_col(lane);
    const float    scale_log2 = scale * 1.44269504088896340736f;
    const uint32_t blk_sel    = wave_id >> 1u;      // 0: waves 0..1 -> block b, 1: waves 2..3 -> block b+1
    const uint32_t local_t0   = (wave_id & 1u) * 8u;
    const uint32_t lds_t0     = wave_id * 8u;

    // Hoist per-row mask & SWA bounds for this wave's 4 owned query tokens (saves 18 VGPRs vs [8]!)
    uint32_t row_tm[2];
    uint32_t row_r_start[2];
    uint32_t row_r_end[2];
    #pragma unroll
    for (uint32_t il = 0u; il < 2u; ++il) {
        const uint32_t t       = wmma_out_row(lane, i_base + il);
        const uint32_t tm      = has_tree ? tmask_lds[t] : 0u;
        const uint32_t q_depth = (has_tree && tm != 0u) ? (static_cast<uint32_t>(__popc(tm)) - 1u) : t;
        const uint32_t q_pos   = q_base_dyn + q_depth;
        row_tm[il]      = tm;
        row_r_start[il] = (swa_window > 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
        row_r_end[il]   = (!has_tree && (causal_flag != 0u))
                              ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                              : n_kv_dyn;
    }

    for (uint32_t b = b_min; b < b_max; b += 2u) {
        const bool     has_b1      = (b + 1u < b_max);
        const bool     my_valid    = (blk_sel == 0u) || has_b1;
        const uint32_t b_mine      = b + blk_sel;
        const uint32_t bt_idx      = my_valid ? ((swa_ring_blocks > 0u) ? (b_mine % swa_ring_blocks) : b_mine) : 0u;
        const uint32_t phys_blk    = my_valid ? static_cast<uint32_t>(bt[bt_idx]) : 0u;
        const uint8_t* k_head_base = my_valid
            ? (k_pool + kv_head_base_offset_dev(K_T, n_head_kv, HEAD_DIM, phys_blk, h_kv))
            : nullptr;
        const uint8_t* v_head_base = my_valid
            ? (v_pool + kv_head_base_offset_dev(V_T, n_head_kv, HEAD_DIM, phys_blk, h_kv))
            : nullptr;
        const uint32_t blk_kv0_0   = b * kKvBlockSize;
        const uint32_t blk_kv0_1   = (b + 1u) * kKvBlockSize;
        const uint32_t my_blk_kv0  = b_mine * kKvBlockSize;
        const bool     interior_0  = tile_full_t &&
                                     (blk_kv0_0 >= tile_kv_start_hi) &&
                                     (blk_kv0_0 + kKvBlockSize <= tile_kv_end_lo);
        const bool     interior_1  = has_b1 && tile_full_t &&
                                     (blk_kv0_1 >= tile_kv_start_hi) &&
                                     (blk_kv0_1 + kKvBlockSize <= tile_kv_end_lo);
        const bool     both_interior = interior_0 && interior_1;

        // 1. Overlapped vectorized K & V cooperative loads for 2 blocks (32 KV tokens) before Barrier 1!
        if constexpr (K_T == KvDtype::F16 && V_T == KvDtype::F16) {
            uint2 k_tmp[8];
            uint2 v_tmp[8];
            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t tok_in_blk = local_t0 + dt;
                const uint32_t kv_t       = my_blk_kv0 + tok_in_blk;
                const bool     tok_valid  = my_valid && (both_interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                k_tmp[dt] = tok_valid
                    ? reinterpret_cast<const uint2*>(k_head_base + static_cast<size_t>(tok_in_blk) * 256u)[lane]
                    : make_uint2(0u, 0u);
                v_tmp[dt] = tok_valid
                    ? reinterpret_cast<const uint2*>(v_head_base + static_cast<size_t>(tok_in_blk) * 256u)[lane]
                    : make_uint2(0u, 0u);
            }
            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                *reinterpret_cast<uint2*>(&kp_lds.k_lds[lds_t0 + dt][lane * 4u]) = k_tmp[dt];
            }
            const uint32_t d0 = lane * 4u;
            #pragma unroll
            for (uint32_t g = 0u; g < 2u; ++g) {
                const uint2 r0 = v_tmp[g * 4u + 0u];
                const uint2 r1 = v_tmp[g * 4u + 1u];
                const uint2 r2 = v_tmp[g * 4u + 2u];
                const uint2 r3 = v_tmp[g * 4u + 3u];
                const uint32_t lds_tok0 = lds_t0 + g * 4u;
                *reinterpret_cast<uint2*>(&vt_lds[d0 + 0u][lds_tok0]) = make_uint2(
                    (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16u),
                    (r2.x & 0xFFFFu) | ((r3.x & 0xFFFFu) << 16u));
                *reinterpret_cast<uint2*>(&vt_lds[d0 + 1u][lds_tok0]) = make_uint2(
                    (r0.x >> 16u) | (r1.x & 0xFFFF0000u),
                    (r2.x >> 16u) | (r3.x & 0xFFFF0000u));
                *reinterpret_cast<uint2*>(&vt_lds[d0 + 2u][lds_tok0]) = make_uint2(
                    (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16u),
                    (r2.y & 0xFFFFu) | ((r3.y & 0xFFFFu) << 16u));
                *reinterpret_cast<uint2*>(&vt_lds[d0 + 3u][lds_tok0]) = make_uint2(
                    (r0.y >> 16u) | (r1.y & 0xFFFF0000u),
                    (r2.y >> 16u) | (r3.y & 0xFFFF0000u));
            }
        } else if constexpr (kFastCompactKv128<K_T> && kFastCompactKv128<V_T>) {
            const uint32_t kv_t0 = my_blk_kv0 + local_t0 + (lane >> 3u);
            const uint32_t kv_t1 = my_blk_kv0 + local_t0 + 4u + (lane >> 3u);
            const bool     tv0   = my_valid && (both_interior || ((kv_t0 >= tile_kv_start) && (kv_t0 < tile_kv_end)));
            const bool     tv1   = my_valid && (both_interior || ((kv_t1 >= tile_kv_start) && (kv_t1 < tile_kv_end)));
            const auto     rk0   = load_raw_kv_4tok_128<K_T>(k_head_base, local_t0, lane, tv0);
            const auto     rk1   = load_raw_kv_4tok_128<K_T>(k_head_base, local_t0 + 4u, lane, tv1);
            const auto     rv0   = load_raw_kv_4tok_128<V_T>(v_head_base, local_t0, lane, tv0);
            const auto     rv1   = load_raw_kv_4tok_128<V_T>(v_head_base, local_t0 + 4u, lane, tv1);
            const uint32_t k_col = (lane & 7u) * 16u;
            {
                _Float16 kh[16];
                decode_raw_kv_16_f16<K_T>(rk0, kh);
                uint4 kv0{}, kv1{};
                __builtin_memcpy(&kv0, kh, 16u);
                __builtin_memcpy(&kv1, kh + 8u, 16u);
                const uint32_t k_row = lds_t0 + (lane >> 3u);
                *reinterpret_cast<uint4*>(&kp_lds.k_lds[k_row][k_col])      = kv0;
                *reinterpret_cast<uint4*>(&kp_lds.k_lds[k_row][k_col + 8u]) = kv1;
            }
            {
                _Float16 kh[16];
                decode_raw_kv_16_f16<K_T>(rk1, kh);
                uint4 kv0{}, kv1{};
                __builtin_memcpy(&kv0, kh, 16u);
                __builtin_memcpy(&kv1, kh + 8u, 16u);
                const uint32_t k_row = lds_t0 + 4u + (lane >> 3u);
                *reinterpret_cast<uint4*>(&kp_lds.k_lds[k_row][k_col])      = kv0;
                *reinterpret_cast<uint4*>(&kp_lds.k_lds[k_row][k_col + 8u]) = kv1;
            }
            {
                _Float16 vh[16];
                decode_raw_kv_16_f16<V_T>(rv0, vh);
                store_v_4tok_16dim_transposed_128(vh, lane, lds_t0, vt_lds);
            }
            {
                _Float16 vh[16];
                decode_raw_kv_16_f16<V_T>(rv1, vh);
                store_v_4tok_16dim_transposed_128(vh, lane, lds_t0 + 4u, vt_lds);
            }
        } else {
            if constexpr (K_T == KvDtype::F16) {
                uint2 k_tmp[8];
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    const uint32_t tok_in_blk = local_t0 + dt;
                    const uint32_t kv_t       = my_blk_kv0 + tok_in_blk;
                    const bool     tok_valid  = my_valid && (both_interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    k_tmp[dt] = tok_valid
                        ? reinterpret_cast<const uint2*>(k_head_base + static_cast<size_t>(tok_in_blk) * 256u)[lane]
                        : make_uint2(0u, 0u);
                }
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    *reinterpret_cast<uint2*>(&kp_lds.k_lds[lds_t0 + dt][lane * 4u]) = k_tmp[dt];
                }
            } else if constexpr (kFastCompactKv128<K_T>) {
                const uint32_t kv_t0 = my_blk_kv0 + local_t0 + (lane >> 3u);
                const uint32_t kv_t1 = my_blk_kv0 + local_t0 + 4u + (lane >> 3u);
                const bool     tv0   = my_valid && (both_interior || ((kv_t0 >= tile_kv_start) && (kv_t0 < tile_kv_end)));
                const bool     tv1   = my_valid && (both_interior || ((kv_t1 >= tile_kv_start) && (kv_t1 < tile_kv_end)));
                const auto     rk0   = load_raw_kv_4tok_128<K_T>(k_head_base, local_t0, lane, tv0);
                const auto     rk1   = load_raw_kv_4tok_128<K_T>(k_head_base, local_t0 + 4u, lane, tv1);
                const uint32_t k_col = (lane & 7u) * 16u;
                {
                    _Float16 kh[16];
                    decode_raw_kv_16_f16<K_T>(rk0, kh);
                    uint4 kv0{}, kv1{};
                    __builtin_memcpy(&kv0, kh, 16u);
                    __builtin_memcpy(&kv1, kh + 8u, 16u);
                    const uint32_t k_row = lds_t0 + (lane >> 3u);
                    *reinterpret_cast<uint4*>(&kp_lds.k_lds[k_row][k_col])      = kv0;
                    *reinterpret_cast<uint4*>(&kp_lds.k_lds[k_row][k_col + 8u]) = kv1;
                }
                {
                    _Float16 kh[16];
                    decode_raw_kv_16_f16<K_T>(rk1, kh);
                    uint4 kv0{}, kv1{};
                    __builtin_memcpy(&kv0, kh, 16u);
                    __builtin_memcpy(&kv1, kh + 8u, 16u);
                    const uint32_t k_row = lds_t0 + 4u + (lane >> 3u);
                    *reinterpret_cast<uint4*>(&kp_lds.k_lds[k_row][k_col])      = kv0;
                    *reinterpret_cast<uint4*>(&kp_lds.k_lds[k_row][k_col + 8u]) = kv1;
                }
            } else {
                #pragma unroll 1
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    const uint32_t tok_in_blk = local_t0 + dt;
                    const uint32_t kv_t       = my_blk_kv0 + tok_in_blk;
                    const bool     tok_valid  = my_valid && (both_interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                        const uint32_t d = (sb << 5u) + lane;
                        kp_lds.k_lds[lds_t0 + dt][d] = tok_valid
                            ? static_cast<_Float16>(kv_dequant_lane_dev<K_T>(k_head_base, HEAD_DIM, tok_in_blk, sb, lane))
                            : static_cast<_Float16>(0.0f);
                    }
                }
            }
            if constexpr (V_T == KvDtype::F16) {
                uint2 v_tmp[8];
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    const uint32_t tok_in_blk = local_t0 + dt;
                    const uint32_t kv_t       = my_blk_kv0 + tok_in_blk;
                    const bool     tok_valid  = my_valid && (both_interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    v_tmp[dt] = tok_valid
                        ? reinterpret_cast<const uint2*>(v_head_base + static_cast<size_t>(tok_in_blk) * 256u)[lane]
                        : make_uint2(0u, 0u);
                }
                const uint32_t d0 = lane * 4u;
                #pragma unroll
                for (uint32_t g = 0u; g < 2u; ++g) {
                    const uint2 r0 = v_tmp[g * 4u + 0u];
                    const uint2 r1 = v_tmp[g * 4u + 1u];
                    const uint2 r2 = v_tmp[g * 4u + 2u];
                    const uint2 r3 = v_tmp[g * 4u + 3u];
                    const uint32_t lds_tok0 = lds_t0 + g * 4u;
                    *reinterpret_cast<uint2*>(&vt_lds[d0 + 0u][lds_tok0]) = make_uint2(
                        (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16u),
                        (r2.x & 0xFFFFu) | ((r3.x & 0xFFFFu) << 16u));
                    *reinterpret_cast<uint2*>(&vt_lds[d0 + 1u][lds_tok0]) = make_uint2(
                        (r0.x >> 16u) | (r1.x & 0xFFFF0000u),
                        (r2.x >> 16u) | (r3.x & 0xFFFF0000u));
                    *reinterpret_cast<uint2*>(&vt_lds[d0 + 2u][lds_tok0]) = make_uint2(
                        (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16u),
                        (r2.y & 0xFFFFu) | ((r3.y & 0xFFFFu) << 16u));
                    *reinterpret_cast<uint2*>(&vt_lds[d0 + 3u][lds_tok0]) = make_uint2(
                        (r0.y >> 16u) | (r1.y & 0xFFFF0000u),
                        (r2.y >> 16u) | (r3.y & 0xFFFF0000u));
                }
            } else if constexpr (kFastCompactKv128<V_T>) {
                const uint32_t kv_t0 = my_blk_kv0 + local_t0 + (lane >> 3u);
                const uint32_t kv_t1 = my_blk_kv0 + local_t0 + 4u + (lane >> 3u);
                const bool     tv0   = my_valid && (both_interior || ((kv_t0 >= tile_kv_start) && (kv_t0 < tile_kv_end)));
                const bool     tv1   = my_valid && (both_interior || ((kv_t1 >= tile_kv_start) && (kv_t1 < tile_kv_end)));
                const auto     rv0   = load_raw_kv_4tok_128<V_T>(v_head_base, local_t0, lane, tv0);
                const auto     rv1   = load_raw_kv_4tok_128<V_T>(v_head_base, local_t0 + 4u, lane, tv1);
                {
                    _Float16 vh[16];
                    decode_raw_kv_16_f16<V_T>(rv0, vh);
                    store_v_4tok_16dim_transposed_128(vh, lane, lds_t0, vt_lds);
                }
                {
                    _Float16 vh[16];
                    decode_raw_kv_16_f16<V_T>(rv1, vh);
                    store_v_4tok_16dim_transposed_128(vh, lane, lds_t0 + 4u, vt_lds);
                }
            } else {
                #pragma unroll 1
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    const uint32_t tok_in_blk = local_t0 + dt;
                    const uint32_t kv_t       = my_blk_kv0 + tok_in_blk;
                    const bool     tok_valid  = my_valid && (both_interior || ((kv_t >= tile_kv_start) && (kv_t < tile_kv_end)));
                    #pragma unroll
                    for (uint32_t sb = 0u; sb < kNSub; ++sb) {
                        const uint32_t d = (sb << 5u) + lane;
                        vt_lds[d][lds_t0 + dt] = tok_valid
                            ? static_cast<_Float16>(kv_dequant_lane_dev<V_T>(v_head_base, HEAD_DIM, tok_in_blk, sb, lane))
                            : static_cast<_Float16>(0.0f);
                    }
                }
            }
        }
        lds_barrier();

        // 2. Each wave computes partial S0 (block b) and S1 (block b+1) over its 32 dims
        {
            Float8 s_acc0 = wmma_zero_acc();
            s_acc0 = wmma_f32_16x16x16_f16(q_reg[0], wmma_load_frag_lds(&kp_lds.k_lds[0][(db0 + 0u) * 16u], kQStride, lane), s_acc0);
            s_acc0 = wmma_f32_16x16x16_f16(q_reg[1], wmma_load_frag_lds(&kp_lds.k_lds[0][(db0 + 1u) * 16u], kQStride, lane), s_acc0);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                s_part[wave_id][wmma_out_row(lane, i)][kv_tok] = s_acc0[i];
            }
        }
        if (has_b1) {
            Float8 s_acc1 = wmma_zero_acc();
            s_acc1 = wmma_f32_16x16x16_f16(q_reg[0], wmma_load_frag_lds(&kp_lds.k_lds[16][(db0 + 0u) * 16u], kQStride, lane), s_acc1);
            s_acc1 = wmma_f32_16x16x16_f16(q_reg[1], wmma_load_frag_lds(&kp_lds.k_lds[16][(db0 + 1u) * 16u], kQStride, lane), s_acc1);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                s_part[wave_id][wmma_out_row(lane, i)][16u + kv_tok] = s_acc1[i];
            }
        }
        lds_barrier(); // All waves finished reading kp_lds.k_lds AND writing s_part!

        // 3. 4-wave split-token 32-token online softmax (each wave owns 4 of the 16 query tokens ->
        //    4x fewer s_part LDS reads, 4x fewer DPP reductions, and 4x fewer 1/4-rate v_exp_f32!)
        if (both_interior) {
            float s0[2], s1[2], mb[2];
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) {
                const uint32_t t = wmma_out_row(lane, i_base + il);
                s0[il] = ((s_part[0][t][kv_tok] + s_part[1][t][kv_tok]) +
                          (s_part[2][t][kv_tok] + s_part[3][t][kv_tok])) * scale_log2;
                s1[il] = ((s_part[0][t][16u + kv_tok] + s_part[1][t][16u + kv_tok]) +
                          (s_part[2][t][16u + kv_tok] + s_part[3][t][16u + kv_tok])) * scale_log2;
                mb[il] = fmaxf(s0[il], s1[il]);
            }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) { mb[il] = fmaxf(mb[il], fa2_dpp_f32<0xB1>(mb[il])); }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) { mb[il] = fmaxf(mb[il], fa2_dpp_f32<0x4E>(mb[il])); }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) { mb[il] = fmaxf(mb[il], fa2_dpp_f32<0x141>(mb[il])); }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) { mb[il] = fmaxf(mb[il], fa2_dpp_f32<0x140>(mb[il])); }

            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) {
                const uint32_t t      = wmma_out_row(lane, i_base + il);
                const bool     do_upd = (mb[il] > m_row[il]);
                float          alpha  = 1.0f;
                if (do_upd) {
                    alpha     = (l_row[il] > 0.0f) ? fa2_fast_exp2f(m_row[il] - mb[il]) : 0.0f;
                    l_row[il] *= alpha;
                    m_row[il]  = mb[il];
                }
                if (kv_tok == 0u) {
                    kp_lds.soft.alpha[t] = alpha;
                }
            }
            float p0[2], p1[2], ls[2];
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) {
                p0[il] = fa2_fast_exp2f(s0[il] - m_row[il]);
                p1[il] = fa2_fast_exp2f(s1[il] - m_row[il]);
                ls[il] = p0[il] + p1[il];
            }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) { ls[il] += fa2_dpp_f32<0xB1>(ls[il]); }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) { ls[il] += fa2_dpp_f32<0x4E>(ls[il]); }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) { ls[il] += fa2_dpp_f32<0x141>(ls[il]); }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) { ls[il] += fa2_dpp_f32<0x140>(ls[il]); }
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) {
                const uint32_t t = wmma_out_row(lane, i_base + il);
                l_row[il] += ls[il];
                kp_lds.soft.p_lds[t][kv_tok]       = static_cast<_Float16>(p0[il]);
                kp_lds.soft.p_lds[t][16u + kv_tok] = static_cast<_Float16>(p1[il]);
            }
        } else {
            const uint32_t kv_pos0 = blk_kv0_0 + kv_tok;
            const uint32_t kv_pos1 = blk_kv0_1 + kv_tok;
            #pragma unroll
            for (uint32_t il = 0u; il < 2u; ++il) {
                const uint32_t t       = wmma_out_row(lane, i_base + il);
                const uint32_t tm      = row_tm[il];
                const uint32_t r_start = row_r_start[il];
                const uint32_t r_end   = row_r_end[il];
                bool valid0 = interior_0;
                if (!valid0) {
                    valid0 = (t < T) && (kv_pos0 >= r_start) && (kv_pos0 < r_end);
                    if (valid0 && has_tree && kv_pos0 >= n_prefix) {
                        const uint32_t tree_idx = kv_pos0 - n_prefix;
                        valid0 = (tree_idx < 32u) && (((tm >> tree_idx) & 1u) != 0u);
                    }
                }
                bool valid1 = interior_1;
                if (!valid1 && has_b1) {
                    valid1 = (t < T) && (kv_pos1 >= r_start) && (kv_pos1 < r_end);
                    if (valid1 && has_tree && kv_pos1 >= n_prefix) {
                        const uint32_t tree_idx = kv_pos1 - n_prefix;
                        valid1 = (tree_idx < 32u) && (((tm >> tree_idx) & 1u) != 0u);
                    }
                }
                const float s0_tot = (s_part[0][t][kv_tok] + s_part[1][t][kv_tok]) +
                                     (s_part[2][t][kv_tok] + s_part[3][t][kv_tok]);
                const float s1_tot = has_b1
                                         ? ((s_part[0][t][16u + kv_tok] + s_part[1][t][16u + kv_tok]) +
                                            (s_part[2][t][16u + kv_tok] + s_part[3][t][16u + kv_tok]))
                                         : 0.0f;
                const float s0    = valid0 ? (s0_tot * scale_log2) : -INFINITY;
                const float s1    = valid1 ? (s1_tot * scale_log2) : -INFINITY;
                const float m_blk = fa2_reduce16_max(fmaxf(s0, s1));

                float alpha = 1.0f;
                float p0    = 0.0f;
                float p1    = 0.0f;
                if (isfinite(m_blk)) {
                    const float m_new = fmaxf(m_row[il], m_blk);
                    alpha = (l_row[il] > 0.0f) ? fa2_fast_exp2f(m_row[il] - m_new) : 0.0f;
                    p0 = isfinite(s0) ? fa2_fast_exp2f(s0 - m_new) : 0.0f;
                    p1 = isfinite(s1) ? fa2_fast_exp2f(s1 - m_new) : 0.0f;
                    const float l_blk = fa2_reduce16_sum(p0 + p1);
                    l_row[il] = fmaf(l_row[il], alpha, l_blk);
                    m_row[il] = m_new;
                }
                if (kv_tok == 0u) {
                    kp_lds.soft.alpha[t] = alpha;
                }
                kp_lds.soft.p_lds[t][kv_tok]       = static_cast<_Float16>(p0);
                kp_lds.soft.p_lds[t][16u + kv_tok] = static_cast<_Float16>(p1);
            }
        }
        lds_barrier();

        // 4. Each wave rescales its O_slice and computes O_slice += P0 @ V0 + P1 @ V1 over its 32 dims!
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float alpha = kp_lds.soft.alpha[wmma_out_row(lane, i)];
            o_acc[0][i] *= alpha;
            o_acc[1][i] *= alpha;
        }
        {
            const WmmaFragAB pf0 = wmma_load_frag_lds(&kp_lds.soft.p_lds[0][0], kPStride, lane);
            o_acc[0] = wmma_f32_16x16x16_f16(pf0, wmma_load_frag_lds(&vt_lds[(db0 + 0u) * 16u][0], kPStride, lane), o_acc[0]);
            o_acc[1] = wmma_f32_16x16x16_f16(pf0, wmma_load_frag_lds(&vt_lds[(db0 + 1u) * 16u][0], kPStride, lane), o_acc[1]);
        }
        if (has_b1) {
            const WmmaFragAB pf1 = wmma_load_frag_lds(&kp_lds.soft.p_lds[0][16], kPStride, lane);
            o_acc[0] = wmma_f32_16x16x16_f16(pf1, wmma_load_frag_lds(&vt_lds[(db0 + 0u) * 16u][16], kPStride, lane), o_acc[0]);
            o_acc[1] = wmma_f32_16x16x16_f16(pf1, wmma_load_frag_lds(&vt_lds[(db0 + 1u) * 16u][16], kPStride, lane), o_acc[1]);
        }
        if (b + 2u < b_max) {
            lds_barrier();
        }
    }

    // 5. Publish per-token l_row from each owning wave -> direct per-wave register epilogue!
    if (kv_tok == 0u) {
        l_lds[wmma_out_row(lane, i_base + 0u)] = l_row[0];
        l_lds[wmma_out_row(lane, i_base + 1u)] = l_row[1];
    }
    lds_barrier();

    const uint32_t col = wmma_out_col(lane);
    #pragma unroll 1
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t t = wmma_out_row(lane, i);
        if (t >= T) {
            continue;
        }
        const float  l_val = l_lds[t];
        const float  inv_l = (l_val > 0.0f) ? fa2_fast_rcpf(l_val) : 0.0f;
        const size_t q_off = (static_cast<size_t>(t) * n_head_q + h_q) * HEAD_DIM;
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t d = (db0 + k) * 16u + col;
            float o_val = o_acc[k][i] * inv_l;
            if (gate_f16 != nullptr) {
                o_val *= safe_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
            }
            if (out_f16 != nullptr) {
                out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
            }
            if (out_f32 != nullptr) {
                out_f32[q_off + d] = o_val;
            }
        }
    }
}

template <KvDtype K_T, KvDtype V_T>
inline core::Status launch_fa2_pair(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const float eff_scale = (params.scale > 0.0f) ? params.scale : (1.0f / std::sqrt(static_cast<float>(params.head_dim)));
    const bool use_split_wmma_warm =
        (params.T > 16u && params.T <= 128u && num_splits > 1u && params.tree_mask_dev == nullptr);
    if (((params.T >= 8u && params.T <= 16u) || use_split_wmma_warm) &&
        (params.head_dim == 128u || params.head_dim == 64u)) {
        const uint32_t num_q_tiles = (params.T + 15u) / 16u;
        const uint32_t gqa_ratio = (params.gqa_ratio_override > 0u)
                                       ? params.gqa_ratio_override
                                       : (params.n_head_q / params.n_head_kv);
        // GQA-8 pipelined 8-wave 32-token/iter kernel halves KV reads, dequants, and V-transposes
        // on GQA-8/GQA-16 models whenever split count saturates CUs (>= 64 WGs, unlocking TP=2
        // 2x32=64 on gfx1201 & 2x42=84 on 84-CU gfx1100 as well as 1x 4x21=84 / 4x32=128,
        // and warm small-prefill 17 <= T <= 128 over long KV via grid.y = ceil(T/16)!).
        // GQA-4 32-token/iter kernel handles GQA-4 models and narrower shards.
        // For short KV (num_splits == 1u, head_dim == 128), D-split 4-wave launches 1 WG/Q-head
        // (32 WGs vs 8!) with 4x cooperative K/V load and ZERO epilogue reduction!
        const bool use_gqa8 = (num_splits > 1u) && (gqa_ratio >= 8u) && ((gqa_ratio % 8u) == 0u) &&
                              ((params.n_head_q % 8u) == 0u) && ((params.gqa_q_offset % 8u) == 0u) &&
                              ((params.n_head_q / 8u) * num_q_tiles * num_splits >= 64u);
        const bool use_gqa4 = (num_splits > 1u) && (gqa_ratio >= 4u) && ((gqa_ratio % 4u) == 0u) &&
                              ((params.n_head_q % 4u) == 0u) && ((params.gqa_q_offset % 4u) == 0u);
        if (use_gqa8) {
            const dim3 grid(params.n_head_q / 8u, num_q_tiles, num_splits);
            if (params.head_dim == 128u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_paged_fa2_decode_wmma_gqa8<K_T, V_T, 128u>),
                    grid,
                    dim3(256u, 1u, 1u),
                    0,
                    stream.native_handle(),
                    static_cast<const uint16_t*>(params.q_f16),
                    static_cast<const uint8_t*>(params.k_pool),
                    static_cast<const uint8_t*>(params.v_pool),
                    static_cast<const uint16_t*>(params.gate_f16_opt),
                    static_cast<uint16_t*>(params.out_f16),
                    params.out_f32,
                    static_cast<float*>(params.scratch),
                    params.step_params_dev,
                    params.block_table_dev,
                    params.tree_mask_dev,
                    params.T,
                    params.n_head_q,
                    params.n_head_kv,
                    params.n_kv,
                    params.q_pos_base,
                    params.swa_window,
                    params.swa_ring_blocks,
                    num_splits,
                    params.gqa_ratio_override,
                    params.gqa_q_offset,
                    params.gqa_kv_offset,
                    eff_scale,
                    params.causal ? 1u : 0u);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_paged_fa2_decode_wmma_gqa8<K_T, V_T, 64u>),
                    grid,
                    dim3(256u, 1u, 1u),
                    0,
                    stream.native_handle(),
                    static_cast<const uint16_t*>(params.q_f16),
                    static_cast<const uint8_t*>(params.k_pool),
                    static_cast<const uint8_t*>(params.v_pool),
                    static_cast<const uint16_t*>(params.gate_f16_opt),
                    static_cast<uint16_t*>(params.out_f16),
                    params.out_f32,
                    static_cast<float*>(params.scratch),
                    params.step_params_dev,
                    params.block_table_dev,
                    params.tree_mask_dev,
                    params.T,
                    params.n_head_q,
                    params.n_head_kv,
                    params.n_kv,
                    params.q_pos_base,
                    params.swa_window,
                    params.swa_ring_blocks,
                    num_splits,
                    params.gqa_ratio_override,
                    params.gqa_q_offset,
                    params.gqa_kv_offset,
                    eff_scale,
                    params.causal ? 1u : 0u);
            }
        } else if (use_gqa4) {
            const dim3 grid(params.n_head_q / 4u, num_q_tiles, num_splits);
            if (params.head_dim == 128u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_paged_fa2_decode_wmma_gqa<K_T, V_T, 128u>),
                    grid,
                    dim3(kFa2Threads, 1u, 1u),
                    0,
                    stream.native_handle(),
                    static_cast<const uint16_t*>(params.q_f16),
                    static_cast<const uint8_t*>(params.k_pool),
                    static_cast<const uint8_t*>(params.v_pool),
                    static_cast<const uint16_t*>(params.gate_f16_opt),
                    static_cast<uint16_t*>(params.out_f16),
                    params.out_f32,
                    static_cast<float*>(params.scratch),
                    params.step_params_dev,
                    params.block_table_dev,
                    params.tree_mask_dev,
                    params.T,
                    params.n_head_q,
                    params.n_head_kv,
                    params.n_kv,
                    params.q_pos_base,
                    params.swa_window,
                    params.swa_ring_blocks,
                    num_splits,
                    params.gqa_ratio_override,
                    params.gqa_q_offset,
                    params.gqa_kv_offset,
                    eff_scale,
                    params.causal ? 1u : 0u);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_paged_fa2_decode_wmma_gqa<K_T, V_T, 64u>),
                    grid,
                    dim3(kFa2Threads, 1u, 1u),
                    0,
                    stream.native_handle(),
                    static_cast<const uint16_t*>(params.q_f16),
                    static_cast<const uint8_t*>(params.k_pool),
                    static_cast<const uint8_t*>(params.v_pool),
                    static_cast<const uint16_t*>(params.gate_f16_opt),
                    static_cast<uint16_t*>(params.out_f16),
                    params.out_f32,
                    static_cast<float*>(params.scratch),
                    params.step_params_dev,
                    params.block_table_dev,
                    params.tree_mask_dev,
                    params.T,
                    params.n_head_q,
                    params.n_head_kv,
                    params.n_kv,
                    params.q_pos_base,
                    params.swa_window,
                    params.swa_ring_blocks,
                    num_splits,
                    params.gqa_ratio_override,
                    params.gqa_q_offset,
                    params.gqa_kv_offset,
                    eff_scale,
                    params.causal ? 1u : 0u);
            }
        } else if (num_splits == 1u && params.head_dim == 128u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_paged_fa2_decode_wmma_dsplit<K_T, V_T, 128u>),
                dim3(params.n_head_q, 1u, 1u),
                dim3(kFa2Threads, 1u, 1u),
                0,
                stream.native_handle(),
                static_cast<const uint16_t*>(params.q_f16),
                static_cast<const uint8_t*>(params.k_pool),
                static_cast<const uint8_t*>(params.v_pool),
                static_cast<const uint16_t*>(params.gate_f16_opt),
                static_cast<uint16_t*>(params.out_f16),
                params.out_f32,
                params.step_params_dev,
                params.block_table_dev,
                params.tree_mask_dev,
                params.T,
                params.n_head_q,
                params.n_head_kv,
                params.n_kv,
                params.q_pos_base,
                params.swa_window,
                params.swa_ring_blocks,
                params.gqa_ratio_override,
                params.gqa_q_offset,
                params.gqa_kv_offset,
                eff_scale,
                params.causal ? 1u : 0u);
        } else if (params.head_dim == 128u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_paged_fa2_decode_wmma<K_T, V_T, 128u>),
                dim3(params.n_head_q, num_q_tiles, num_splits),
                dim3(kFa2Threads, 1u, 1u),
                0,
                stream.native_handle(),
                static_cast<const uint16_t*>(params.q_f16),
                static_cast<const uint8_t*>(params.k_pool),
                static_cast<const uint8_t*>(params.v_pool),
                static_cast<const uint16_t*>(params.gate_f16_opt),
                static_cast<uint16_t*>(params.out_f16),
                params.out_f32,
                static_cast<float*>(params.scratch),
                params.step_params_dev,
                params.block_table_dev,
                params.tree_mask_dev,
                params.T,
                params.n_head_q,
                params.n_head_kv,
                params.n_kv,
                params.q_pos_base,
                params.swa_window,
                params.swa_ring_blocks,
                num_splits,
                params.gqa_ratio_override,
                params.gqa_q_offset,
                params.gqa_kv_offset,
                eff_scale,
                params.causal ? 1u : 0u);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_paged_fa2_decode_wmma<K_T, V_T, 64u>),
                dim3(params.n_head_q, num_q_tiles, num_splits),
                dim3(kFa2Threads, 1u, 1u),
                0,
                stream.native_handle(),
                static_cast<const uint16_t*>(params.q_f16),
                static_cast<const uint8_t*>(params.k_pool),
                static_cast<const uint8_t*>(params.v_pool),
                static_cast<const uint16_t*>(params.gate_f16_opt),
                static_cast<uint16_t*>(params.out_f16),
                params.out_f32,
                static_cast<float*>(params.scratch),
                params.step_params_dev,
                params.block_table_dev,
                params.tree_mask_dev,
                params.T,
                params.n_head_q,
                params.n_head_kv,
                params.n_kv,
                params.q_pos_base,
                params.swa_window,
                params.swa_ring_blocks,
                num_splits,
                params.gqa_ratio_override,
                params.gqa_q_offset,
                params.gqa_kv_offset,
                eff_scale,
                params.causal ? 1u : 0u);
        }
    } else if (params.T <= 16u) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_paged_fa2_decode<K_T, V_T>),
            dim3(params.n_head_q, params.T, num_splits),
            dim3(kFa2Threads, 1u, 1u),
            0,
            stream.native_handle(),
            static_cast<const uint16_t*>(params.q_f16),
            static_cast<const uint8_t*>(params.k_pool),
            static_cast<const uint8_t*>(params.v_pool),
            static_cast<const uint16_t*>(params.gate_f16_opt),
            static_cast<uint16_t*>(params.out_f16),
            params.out_f32,
            static_cast<float*>(params.scratch),
            params.step_params_dev,
            params.block_table_dev,
            params.tree_mask_dev,
            params.T,
            params.n_head_q,
            params.n_head_kv,
            params.head_dim,
            params.n_kv,
            params.q_pos_base,
            params.swa_window,
            params.swa_ring_blocks,
            num_splits,
            params.gqa_ratio_override,
            params.gqa_q_offset,
            params.gqa_kv_offset,
            eff_scale,
            params.causal ? 1u : 0u);
    } else if (params.tree_mask_dev == nullptr && (params.head_dim == 128u || params.head_dim == 64u)) {
        if (params.T >= 256u) {
            const uint32_t q_tiles = (params.T + 127u) / 128u;
            if (params.head_dim == 128u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_paged_fa2_prefill_wmma_128x32<K_T, V_T, 128u>),
                    dim3(params.n_head_q, q_tiles, 1u),
                    dim3(256u, 1u, 1u),
                    0,
                    stream.native_handle(),
                    static_cast<const uint16_t*>(params.q_f16),
                    static_cast<const uint8_t*>(params.k_pool),
                    static_cast<const uint8_t*>(params.v_pool),
                    static_cast<const uint16_t*>(params.gate_f16_opt),
                    static_cast<uint16_t*>(params.out_f16),
                    params.out_f32,
                    params.step_params_dev,
                    params.block_table_dev,
                    params.T,
                    params.n_head_q,
                    params.n_head_kv,
                    params.n_kv,
                    params.q_pos_base,
                    params.swa_window,
                    params.swa_ring_blocks,
                    params.gqa_ratio_override,
                    params.gqa_q_offset,
                    params.gqa_kv_offset,
                    eff_scale,
                    params.causal ? 1u : 0u);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_paged_fa2_prefill_wmma_128x32<K_T, V_T, 64u>),
                    dim3(params.n_head_q, q_tiles, 1u),
                    dim3(256u, 1u, 1u),
                    0,
                    stream.native_handle(),
                    static_cast<const uint16_t*>(params.q_f16),
                    static_cast<const uint8_t*>(params.k_pool),
                    static_cast<const uint8_t*>(params.v_pool),
                    static_cast<const uint16_t*>(params.gate_f16_opt),
                    static_cast<uint16_t*>(params.out_f16),
                    params.out_f32,
                    params.step_params_dev,
                    params.block_table_dev,
                    params.T,
                    params.n_head_q,
                    params.n_head_kv,
                    params.n_kv,
                    params.q_pos_base,
                    params.swa_window,
                    params.swa_ring_blocks,
                    params.gqa_ratio_override,
                    params.gqa_q_offset,
                    params.gqa_kv_offset,
                    eff_scale,
                    params.causal ? 1u : 0u);
            }
        } else {
        const uint32_t q_tiles = (params.T + 63u) / 64u;
        if (params.head_dim == 128u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_paged_fa2_prefill_wmma<K_T, V_T, 128u>),
                dim3(params.n_head_q, q_tiles, 1u),
                dim3(kFa2Threads, 1u, 1u),
                0,
                stream.native_handle(),
                static_cast<const uint16_t*>(params.q_f16),
                static_cast<const uint8_t*>(params.k_pool),
                static_cast<const uint8_t*>(params.v_pool),
                static_cast<const uint16_t*>(params.gate_f16_opt),
                static_cast<uint16_t*>(params.out_f16),
                params.out_f32,
                params.step_params_dev,
                params.block_table_dev,
                params.T,
                params.n_head_q,
                params.n_head_kv,
                params.n_kv,
                params.q_pos_base,
                params.swa_window,
                params.swa_ring_blocks,
                params.gqa_ratio_override,
                params.gqa_q_offset,
                params.gqa_kv_offset,
                eff_scale,
                params.causal ? 1u : 0u);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_paged_fa2_prefill_wmma<K_T, V_T, 64u>),
                dim3(params.n_head_q, q_tiles, 1u),
                dim3(kFa2Threads, 1u, 1u),
                0,
                stream.native_handle(),
                static_cast<const uint16_t*>(params.q_f16),
                static_cast<const uint8_t*>(params.k_pool),
                static_cast<const uint8_t*>(params.v_pool),
                static_cast<const uint16_t*>(params.gate_f16_opt),
                static_cast<uint16_t*>(params.out_f16),
                params.out_f32,
                params.step_params_dev,
                params.block_table_dev,
                params.T,
                params.n_head_q,
                params.n_head_kv,
                params.n_kv,
                params.q_pos_base,
                params.swa_window,
                params.swa_ring_blocks,
                params.gqa_ratio_override,
                params.gqa_q_offset,
                params.gqa_kv_offset,
                eff_scale,
                params.causal ? 1u : 0u);
        }
        }
    } else {
        const uint32_t q_tiles = (params.T + kFa2Waves - 1u) / kFa2Waves;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_paged_fa2_prefill<K_T, V_T>),
            dim3(params.n_head_q, q_tiles, 1u),
            dim3(kFa2Threads, 1u, 1u),
            0,
            stream.native_handle(),
            static_cast<const uint16_t*>(params.q_f16),
            static_cast<const uint8_t*>(params.k_pool),
            static_cast<const uint8_t*>(params.v_pool),
            static_cast<const uint16_t*>(params.gate_f16_opt),
            static_cast<uint16_t*>(params.out_f16),
            params.out_f32,
            params.step_params_dev,
            params.block_table_dev,
            params.tree_mask_dev,
            params.T,
            params.n_head_q,
            params.n_head_kv,
            params.head_dim,
            params.n_kv,
            params.q_pos_base,
            params.swa_window,
            params.swa_ring_blocks,
            params.gqa_ratio_override,
            params.gqa_q_offset,
            params.gqa_kv_offset,
            eff_scale,
            params.causal ? 1u : 0u);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::string msg("k_paged_fa2: ");
        msg += hipGetErrorName(err);
        return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
    }
    return core::Status::Ok();
}

template <KvDtype K_T>
inline core::Status dispatch_fa2_for_k(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits) {
    switch (params.v_dtype) {
        case KvDtype::F16: return launch_fa2_pair<K_T, KvDtype::F16>(stream, params, num_splits);
        case KvDtype::Fp8: return launch_fa2_pair<K_T, KvDtype::Fp8>(stream, params, num_splits);
        case KvDtype::Q8:  return launch_fa2_pair<K_T, KvDtype::Q8>(stream, params, num_splits);
        case KvDtype::Q6:  return launch_fa2_pair<K_T, KvDtype::Q6>(stream, params, num_splits);
        case KvDtype::Q5:  return launch_fa2_pair<K_T, KvDtype::Q5>(stream, params, num_splits);
        case KvDtype::Q4:  return launch_fa2_pair<K_T, KvDtype::Q4>(stream, params, num_splits);
        default:
            return core::Status::Error(core::ErrorCode::InvalidArgument, "paged_attention: unsupported v_dtype");
    }
}

template <KvDtype K_T, KvDtype V_T>
inline core::Status launch_fa2_batched_pair(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const float eff_scale = (params.scale > 0.0f)
                                ? params.scale
                                : (1.0f / std::sqrt(static_cast<float>(params.head_dim)));
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(k_paged_fa2_decode_batched<K_T, V_T>),
        dim3(params.n_head_q, params.B, num_splits),
        dim3(kFa2Threads, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(params.q_f16),
        static_cast<const uint8_t*>(params.k_pool),
        static_cast<const uint8_t*>(params.v_pool),
        static_cast<const uint16_t*>(params.gate_f16_opt),
        static_cast<uint16_t*>(params.out_f16),
        params.out_f32,
        static_cast<float*>(params.scratch),
        params.batch_params_dev,
        params.n_head_q,
        params.n_head_kv,
        params.head_dim,
        params.swa_window,
        params.swa_ring_blocks,
        num_splits,
        params.gqa_ratio_override,
        params.gqa_q_offset,
        params.gqa_kv_offset,
        eff_scale,
        params.causal ? 1u : 0u);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::string msg("k_paged_fa2_decode_batched: ");
        msg += hipGetErrorName(err);
        return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
    }
    return core::Status::Ok();
}

template <KvDtype K_T>
inline core::Status dispatch_fa2_batched_for_k(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits) {
    switch (params.v_dtype) {
        case KvDtype::F16: return launch_fa2_batched_pair<K_T, KvDtype::F16>(stream, params, num_splits);
        case KvDtype::Fp8: return launch_fa2_batched_pair<K_T, KvDtype::Fp8>(stream, params, num_splits);
        case KvDtype::Q8:  return launch_fa2_batched_pair<K_T, KvDtype::Q8>(stream, params, num_splits);
        case KvDtype::Q6:  return launch_fa2_batched_pair<K_T, KvDtype::Q6>(stream, params, num_splits);
        case KvDtype::Q5:  return launch_fa2_batched_pair<K_T, KvDtype::Q5>(stream, params, num_splits);
        case KvDtype::Q4:  return launch_fa2_batched_pair<K_T, KvDtype::Q4>(stream, params, num_splits);
        default:
            return core::Status::Error(core::ErrorCode::InvalidArgument, "paged_attention_batched: unsupported v_dtype");
    }
}

template <KvDtype K_T>
__launch_bounds__(32)
__global__ void k_tu_preload_fa2_nop() {}

template <KvDtype K_T>
inline core::Status preload_fa2_for_k(const runtime::HipStream& stream) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(k_tu_preload_fa2_nop<K_T>),
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle());
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::string msg("k_tu_preload_fa2_nop: ");
        msg += hipGetErrorName(err);
        return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
    }
    return core::Status::Ok();
}

} // namespace fa2_dev

} // namespace valinor::engine::kernels::detail
