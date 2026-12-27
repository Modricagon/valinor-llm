#pragma once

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

namespace fa2_dev {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kFa2Threads = 128u; // 4 Wave32s
constexpr uint32_t kFa2Waves   = 4u;
constexpr uint32_t kMaxSubBlks = 8u;   // Supports head_dim up to 256 (8 * 32)

__device__ __forceinline__ float safe_sigmoid_dev(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 1.0f;
    }
    return 1.0f / (1.0f + expf(-x));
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
    if (params.T <= 16u) {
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

} // namespace fa2_dev

} // namespace valinor::engine::kernels::detail
