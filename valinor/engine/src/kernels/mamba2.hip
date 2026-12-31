#include "valinor/engine/kernels/mamba2.hpp"
#include "kv_device_helpers.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif
#if !defined(__GFX11__) && !defined(__GFX12__)
#error "Valinor Native GPU kernels target RDNA3 (__GFX11__) and RDNA4 (__GFX12__) Wave32 only (ADR-0003)"
#endif
#endif

namespace valinor::engine::kernels::detail {

namespace {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kM2Threads256       = 256u;
constexpr uint32_t kM2Threads128       = 128u;
constexpr uint32_t kM2Waves8           = 8u;
constexpr uint32_t kM2Waves4           = 4u;
constexpr uint32_t kM2NormLdsCap       = 2048u; // Max group_size cached in LDS (8 KiB)
constexpr float    kM2ExpUnderflowCut  = -104.0f;

__device__ __forceinline__ float m2_silu_f32(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + __expf(-x));
    }
    const float ex = __expf(x);
    return (x * ex) / (1.0f + ex);
}

__device__ __forceinline__ float m2_softplus_f32(float v) {
    if (v > 20.0f) {
        return v;
    }
    if (v < -20.0f) {
        return __expf(v);
    }
    return log1pf(__expf(v));
}

__device__ __forceinline__ float m2_safe_exp_f32(float x) {
    // exp(-104) = 2^-150.04 rounds to exact 0.0f in IEEE-754 FP32 (subnormal min is 2^-149)
    // without emitting a post-transcendental cndmask.
    return __expf(fmaxf(x, kM2ExpUnderflowCut));
}

// ---------------------------------------------------------------------------
// 1. Fused Causal Depthwise Conv1D + Bias + SiLU (Linear Chain T = 1..16)
//    - Zero dynamically indexed local arrays -> 0 B VGPR spill
//    - Specializes DConv == 4 (Cascade-3) with scalar shift registers
//    - Optional K-tail FP16 capture (conv_in + dt_raw) with zero extra launch
// ---------------------------------------------------------------------------
template <uint32_t DConv>
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_conv1d_step(
    const uint16_t* __restrict__ proj_f16,
    const float* __restrict__ conv_w_f32,
    const float* __restrict__ conv_bias_f32,
    float* __restrict__ conv_state_f32,
    float* __restrict__ conv_out_f32,
    uint16_t* __restrict__ spec_tail_conv_f16,
    uint16_t* __restrict__ spec_tail_dt_f16,
    uint32_t T,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim,
    uint32_t n_heads,
    uint32_t d_conv,
    uint32_t update_state) {
    const uint32_t c = blockIdx.x * kM2Threads256 + threadIdx.x;
    if (c >= conv_dim) {
        return;
    }

    const float bias = (conv_bias_f32 != nullptr) ? conv_bias_f32[c] : 0.0f;

    if constexpr (DConv == 4u) {
        const size_t w_off = static_cast<size_t>(c) * 4u;
        const float  w0    = conv_w_f32[w_off + 0u];
        const float  w1    = conv_w_f32[w_off + 1u];
        const float  w2    = conv_w_f32[w_off + 2u];
        const float  w3    = conv_w_f32[w_off + 3u];

        float h0 = conv_state_f32[static_cast<size_t>(0u) * conv_dim + c];
        float h1 = conv_state_f32[static_cast<size_t>(1u) * conv_dim + c];
        float h2 = conv_state_f32[static_cast<size_t>(2u) * conv_dim + c];

        for (uint32_t t = 0u; t < T; ++t) {
            const size_t   p_off  = static_cast<size_t>(t) * proj_dim;
            const uint16_t raw_h  = proj_f16[p_off + d_inner + c];
            const float    x_cur  = kv_u16_f16_to_f32(raw_h);

            if (spec_tail_conv_f16 != nullptr) {
                spec_tail_conv_f16[static_cast<size_t>(t) * conv_dim + c] = raw_h;
                if (c < n_heads) {
                    spec_tail_dt_f16[static_cast<size_t>(t) * n_heads + c] =
                        proj_f16[p_off + d_inner + conv_dim + c];
                }
            }

            float acc = bias;
            acc = fmaf(w3, x_cur, acc);
            acc = fmaf(w2, h2, acc);
            acc = fmaf(w1, h1, acc);
            acc = fmaf(w0, h0, acc);

            conv_out_f32[static_cast<size_t>(t) * conv_dim + c] = m2_silu_f32(acc);

            h0 = h1;
            h1 = h2;
            h2 = x_cur;
        }

        if (update_state != 0u) {
            conv_state_f32[static_cast<size_t>(0u) * conv_dim + c] = h0;
            conv_state_f32[static_cast<size_t>(1u) * conv_dim + c] = h1;
            conv_state_f32[static_cast<size_t>(2u) * conv_dim + c] = h2;
        }
    } else {
        const uint32_t conv_hist = d_conv - 1u;
        const size_t   w_off     = static_cast<size_t>(c) * d_conv;

        for (uint32_t t = 0u; t < T; ++t) {
            const size_t p_off = static_cast<size_t>(t) * proj_dim;
            if (spec_tail_conv_f16 != nullptr) {
                spec_tail_conv_f16[static_cast<size_t>(t) * conv_dim + c] = proj_f16[p_off + d_inner + c];
                if (c < n_heads) {
                    spec_tail_dt_f16[static_cast<size_t>(t) * n_heads + c] =
                        proj_f16[p_off + d_inner + conv_dim + c];
                }
            }

            float acc = bias;
            for (int32_t k = static_cast<int32_t>(d_conv) - 1; k >= 0; --k) {
                const uint32_t lag = (d_conv - 1u) - static_cast<uint32_t>(k);
                float xk = 0.0f;
                if (lag <= t) {
                    const uint32_t src_t = t - lag;
                    xk = kv_u16_f16_to_f32(proj_f16[static_cast<size_t>(src_t) * proj_dim + d_inner + c]);
                } else {
                    const uint32_t s_idx = conv_hist - (lag - t);
                    xk = conv_state_f32[static_cast<size_t>(s_idx) * conv_dim + c];
                }
                acc = fmaf(conv_w_f32[w_off + static_cast<uint32_t>(k)], xk, acc);
            }
            conv_out_f32[static_cast<size_t>(t) * conv_dim + c] = m2_silu_f32(acc);
        }

        if (update_state != 0u) {
            // In-place increasing-k shift is race-free (k + T > k for all T >= 1).
            for (uint32_t k = 0u; k < conv_hist; ++k) {
                const int32_t pos = static_cast<int32_t>(T) - static_cast<int32_t>(conv_hist) +
                                    static_cast<int32_t>(k);
                float v = 0.0f;
                if (pos >= 0) {
                    v = kv_u16_f16_to_f32(
                        proj_f16[static_cast<size_t>(pos) * proj_dim + d_inner + c]);
                } else {
                    v = conv_state_f32[static_cast<size_t>(k + T) * conv_dim + c];
                }
                conv_state_f32[static_cast<size_t>(k) * conv_dim + c] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Causal Depthwise Conv1D + Bias + SiLU for Arbitrary DFS Trees (T <= 16)
//    - All T nodes run in parallel (read-only anchor conv_state)
//    - Zero local arrays -> 0 B VGPR spill
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_conv1d_tree(
    const uint16_t* __restrict__ proj_f16,
    const float* __restrict__ conv_w_f32,
    const float* __restrict__ conv_bias_f32,
    const float* __restrict__ conv_state_f32,
    const int32_t* __restrict__ tree_parents_dev,
    float* __restrict__ conv_out_f32,
    uint16_t* __restrict__ spec_tail_conv_f16,
    uint16_t* __restrict__ spec_tail_dt_f16,
    uint32_t T,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim,
    uint32_t n_heads,
    uint32_t d_conv) {
    __shared__ int32_t s_parents[kMamba2MaxSpecNodes];
    if (threadIdx.x < T) {
        s_parents[threadIdx.x] = tree_parents_dev[threadIdx.x];
    }
    __syncthreads();

    const uint32_t c = blockIdx.x * kM2Threads256 + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= conv_dim || t >= T) {
        return;
    }

    const size_t p_off = static_cast<size_t>(t) * proj_dim;
    if (spec_tail_conv_f16 != nullptr) {
        spec_tail_conv_f16[static_cast<size_t>(t) * conv_dim + c] = proj_f16[p_off + d_inner + c];
        if (c < n_heads) {
            spec_tail_dt_f16[static_cast<size_t>(t) * n_heads + c] =
                proj_f16[p_off + d_inner + conv_dim + c];
        }
    }

    const uint32_t conv_hist  = d_conv - 1u;
    const size_t   w_off      = static_cast<size_t>(c) * d_conv;
    float          acc        = (conv_bias_f32 != nullptr) ? conv_bias_f32[c] : 0.0f;
    int32_t        cur        = static_cast<int32_t>(t);
    uint32_t       state_back = 0u;

    for (int32_t k = static_cast<int32_t>(d_conv) - 1; k >= 0; --k) {
        float xk = 0.0f;
        if (cur >= 0) {
            xk  = kv_u16_f16_to_f32(proj_f16[static_cast<size_t>(cur) * proj_dim + d_inner + c]);
            cur = s_parents[cur];
        } else {
            const uint32_t s_idx = (conv_hist - 1u) - state_back;
            xk = conv_state_f32[static_cast<size_t>(s_idx) * conv_dim + c];
            ++state_back;
        }
        acc = fmaf(conv_w_f32[w_off + static_cast<uint32_t>(k)], xk, acc);
    }

    conv_out_f32[static_cast<size_t>(t) * conv_dim + c] = m2_silu_f32(acc);
}

// Separate race-free tree conv_state updater (used only if tree verify requests update_state=true).
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_conv_state_update_tree_end(
    const uint16_t* __restrict__ proj_f16,
    const int32_t* __restrict__ tree_parents_dev,
    float* __restrict__ conv_state_f32,
    uint32_t T,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim,
    uint32_t d_conv) {
    __shared__ int32_t s_parents[kMamba2MaxSpecNodes];
    __shared__ int32_t s_chain[kMamba2MaxConvKernel];
    if (threadIdx.x < T) {
        s_parents[threadIdx.x] = tree_parents_dev[threadIdx.x];
    }
    __syncthreads();

    const uint32_t conv_hist = d_conv - 1u;
    if (threadIdx.x == 0u) {
        int32_t cur = static_cast<int32_t>(T - 1u);
        for (uint32_t j = 0u; j < conv_hist; ++j) {
            s_chain[j] = cur;
            if (cur >= 0) {
                cur = s_parents[cur];
            }
        }
    }
    __syncthreads();

    const uint32_t c = blockIdx.x * kM2Threads256 + threadIdx.x;
    if (c >= conv_dim) {
        return;
    }

    // Count how many ancestors came from the tree (1..conv_hist) so old conv_state shifts safely.
    uint32_t n_tree_steps = 0u;
    for (uint32_t j = 0u; j < conv_hist; ++j) {
        if (s_chain[j] >= 0) {
            ++n_tree_steps;
        }
    }
    // Increasing-k in-place shift: k + n_tree_steps > k for all n_tree_steps >= 1.
    for (uint32_t k = 0u; k < conv_hist; ++k) {
        const uint32_t back = (conv_hist - 1u) - k;
        float v = 0.0f;
        if (back < n_tree_steps) {
            const uint32_t node = static_cast<uint32_t>(s_chain[back]);
            v = kv_u16_f16_to_f32(proj_f16[static_cast<size_t>(node) * proj_dim + d_inner + c]);
        } else {
            v = conv_state_f32[static_cast<size_t>(k + n_tree_steps) * conv_dim + c];
        }
        conv_state_f32[static_cast<size_t>(k) * conv_dim + c] = v;
    }
}

// ---------------------------------------------------------------------------
// 3. Fused SSM Scan Step (Linear Chain T = 1..16)
//    - 4 waves/WG (128 threads), 1 wave per (h, p) row
//    - Reads ssm_state ONCE, updates across T tokens, writes ssm_state ONCE
//    - 0 B VGPR spill, Wave32 coalesced 128B transactions over d_state
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kM2Threads128)
void k_mamba2_ssm_scan_step(
    const uint16_t* __restrict__ proj_f16,
    const float* __restrict__ conv_out_f32,
    const float* __restrict__ A_f32,
    const float* __restrict__ D_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ ssm_state_f32,
    float* __restrict__ y_pre_norm_f32,
    uint32_t T,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t d_state,
    uint32_t n_groups,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim,
    uint32_t update_state) {
    const uint32_t p_blocks = (head_dim + kM2Waves4 - 1u) / kM2Waves4;
    const uint32_t h        = blockIdx.x / p_blocks;
    const uint32_t p_base   = (blockIdx.x % p_blocks) * kM2Waves4;
    if (h >= n_heads) {
        return;
    }

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t p       = p_base + wave_id;

    __shared__ float s_dt[kMamba2MaxSpecNodes];
    __shared__ float s_dA[kMamba2MaxSpecNodes];
    __shared__ float s_y[kM2Waves4][kMamba2MaxSpecNodes];

    if (threadIdx.x < T) {
        const float dt_raw = kv_u16_f16_to_f32(
            proj_f16[static_cast<size_t>(threadIdx.x) * proj_dim + d_inner + conv_dim + h]);
        const float dt_b   = (dt_bias_f32 != nullptr) ? dt_bias_f32[h] : 0.0f;
        const float dt_v   = m2_softplus_f32(dt_raw + dt_b);
        s_dt[threadIdx.x]  = dt_v;
        s_dA[threadIdx.x]  = m2_safe_exp_f32(dt_v * A_f32[h]);
    }
    if (lane < T) {
        s_y[wave_id][lane] = 0.0f;
    }
    __syncthreads();

    if (p >= head_dim) {
        return;
    }

    const uint32_t heads_per_group = n_heads / n_groups;
    const uint32_t g               = h / heads_per_group;
    const uint32_t hp              = h * head_dim + p;
    const size_t   state_row_off   = static_cast<size_t>(hp) * d_state;
    const size_t   b_col_base      = static_cast<size_t>(d_inner) + static_cast<size_t>(g) * d_state;
    const size_t   c_col_base      = b_col_base + static_cast<size_t>(n_groups) * d_state;

    if (T == 1u) {
        const float dt_0 = s_dt[0];
        const float dA_0 = s_dA[0];
        const float x_0  = conv_out_f32[hp];
        float       y_lo = 0.0f;

        for (uint32_t n = lane; n < d_state; n += 32u) {
            const float b_n   = conv_out_f32[b_col_base + n];
            const float c_n   = conv_out_f32[c_col_base + n];
            const float s_old = ssm_state_f32[state_row_off + n];
            const float s_new = fmaf(dA_0, s_old, (dt_0 * b_n) * x_0);
            if (update_state != 0u) {
                ssm_state_f32[state_row_off + n] = s_new;
            }
            y_lo = fmaf(s_new, c_n, y_lo);
        }
        const float y_tot = wave32_sum(y_lo);
        if (lane == 0u) {
            y_pre_norm_f32[hp] = fmaf(D_f32[h], x_0, y_tot);
        }
        return;
    }

    for (uint32_t n_base = 0u; n_base < d_state; n_base += 32u) {
        const uint32_t n     = n_base + lane;
        const bool     valid = (n < d_state);
        float          s     = valid ? ssm_state_f32[state_row_off + n] : 0.0f;

        for (uint32_t t = 0u; t < T; ++t) {
            const size_t c_row = static_cast<size_t>(t) * conv_dim;
            const float  x_t   = conv_out_f32[c_row + hp];
            const float  b_tn  = valid ? conv_out_f32[c_row + b_col_base + n] : 0.0f;
            const float  c_tn  = valid ? conv_out_f32[c_row + c_col_base + n] : 0.0f;
            s = fmaf(s_dA[t], s, (s_dt[t] * b_tn) * x_t);
            const float contrib = wave32_sum(valid ? (s * c_tn) : 0.0f);
            if (lane == 0u) {
                s_y[wave_id][t] += contrib;
            }
        }

        if (update_state != 0u && valid) {
            ssm_state_f32[state_row_off + n] = s;
        }
    }

    const float D_h = D_f32[h];
    if (lane < T) {
        const float x_t = conv_out_f32[static_cast<size_t>(lane) * conv_dim + hp];
        y_pre_norm_f32[static_cast<size_t>(lane) * d_inner + hp] = fmaf(D_h, x_t, s_y[wave_id][lane]);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused SSM Scan for Arbitrary DFS Speculative Trees (T <= 16)
//    - Uses 8 KiB conflict-free LDS s_tree[4][16][32] -> ZERO extra VRAM & 0 B spill!
//    - Reads ssm_state anchor ONCE, verifies all T tree nodes in one pass!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kM2Threads128)
void k_mamba2_ssm_scan_tree(
    const uint16_t* __restrict__ proj_f16,
    const float* __restrict__ conv_out_f32,
    const float* __restrict__ A_f32,
    const float* __restrict__ D_f32,
    const float* __restrict__ dt_bias_f32,
    const int32_t* __restrict__ tree_parents_dev,
    float* __restrict__ ssm_state_f32,
    float* __restrict__ y_pre_norm_f32,
    uint32_t T,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t d_state,
    uint32_t n_groups,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim,
    uint32_t update_state) {
    const uint32_t p_blocks = (head_dim + kM2Waves4 - 1u) / kM2Waves4;
    const uint32_t h        = blockIdx.x / p_blocks;
    const uint32_t p_base   = (blockIdx.x % p_blocks) * kM2Waves4;
    if (h >= n_heads) {
        return;
    }

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t p       = p_base + wave_id;

    __shared__ int32_t s_parents[kMamba2MaxSpecNodes];
    __shared__ float   s_dt[kMamba2MaxSpecNodes];
    __shared__ float   s_dA[kMamba2MaxSpecNodes];
    __shared__ float   s_y[kM2Waves4][kMamba2MaxSpecNodes];
    __shared__ float   s_tree[kM2Waves4][kMamba2MaxSpecNodes][32];

    if (threadIdx.x < T) {
        s_parents[threadIdx.x] = tree_parents_dev[threadIdx.x];
        const float dt_raw     = kv_u16_f16_to_f32(
            proj_f16[static_cast<size_t>(threadIdx.x) * proj_dim + d_inner + conv_dim + h]);
        const float dt_b       = (dt_bias_f32 != nullptr) ? dt_bias_f32[h] : 0.0f;
        const float dt_v       = m2_softplus_f32(dt_raw + dt_b);
        s_dt[threadIdx.x]      = dt_v;
        s_dA[threadIdx.x]      = m2_safe_exp_f32(dt_v * A_f32[h]);
    }
    if (lane < T) {
        s_y[wave_id][lane] = 0.0f;
    }
    __syncthreads();

    if (p >= head_dim) {
        return;
    }

    const uint32_t heads_per_group = n_heads / n_groups;
    const uint32_t g               = h / heads_per_group;
    const uint32_t hp              = h * head_dim + p;
    const size_t   state_row_off   = static_cast<size_t>(hp) * d_state;
    const size_t   b_col_base      = static_cast<size_t>(d_inner) + static_cast<size_t>(g) * d_state;
    const size_t   c_col_base      = b_col_base + static_cast<size_t>(n_groups) * d_state;

    for (uint32_t n_base = 0u; n_base < d_state; n_base += 32u) {
        const uint32_t n        = n_base + lane;
        const bool     valid    = (n < d_state);
        const float    s_anchor = valid ? ssm_state_f32[state_row_off + n] : 0.0f;

        for (uint32_t t = 0u; t < T; ++t) {
            const int32_t par    = s_parents[t];
            const float   s_prev = (par < 0) ? s_anchor : s_tree[wave_id][par][lane];
            const size_t  c_row  = static_cast<size_t>(t) * conv_dim;
            const float   x_t    = conv_out_f32[c_row + hp];
            const float   b_tn   = valid ? conv_out_f32[c_row + b_col_base + n] : 0.0f;
            const float   c_tn   = valid ? conv_out_f32[c_row + c_col_base + n] : 0.0f;
            const float   s_cur  = fmaf(s_dA[t], s_prev, (s_dt[t] * b_tn) * x_t);
            s_tree[wave_id][t][lane] = s_cur;
            const float contrib = wave32_sum(valid ? (s_cur * c_tn) : 0.0f);
            if (lane == 0u) {
                s_y[wave_id][t] += contrib;
            }
        }

        if (update_state != 0u && valid) {
            ssm_state_f32[state_row_off + n] = s_tree[wave_id][T - 1u][lane];
        }
    }

    const float D_h = D_f32[h];
    if (lane < T) {
        const float x_t = conv_out_f32[static_cast<size_t>(lane) * conv_dim + hp];
        y_pre_norm_f32[static_cast<size_t>(lane) * d_inner + hp] = fmaf(D_h, x_t, s_y[wave_id][lane]);
    }
}

// ---------------------------------------------------------------------------
// 5. Multi-Slot Batched Decode (B = 1..32, Static HIP Graph Compatible)
// ---------------------------------------------------------------------------
template <uint32_t DConv>
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_conv1d_batched(
    const uint16_t* __restrict__ proj_f16,
    const float* __restrict__ conv_w_f32,
    const float* __restrict__ conv_bias_f32,
    float* __restrict__ conv_state_pool_f32,
    uint64_t state_seq_stride_floats,
    const uint32_t* __restrict__ seq_ids_dev,
    float* __restrict__ conv_out_f32,
    uint32_t B,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim,
    uint32_t d_conv) {
    const uint32_t c = blockIdx.x * kM2Threads256 + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (c >= conv_dim || b >= B) {
        return;
    }

    const uint32_t seq_id = seq_ids_dev[b];
    float*         cstate = conv_state_pool_f32 + static_cast<uint64_t>(seq_id) * state_seq_stride_floats;
    const float    bias   = (conv_bias_f32 != nullptr) ? conv_bias_f32[c] : 0.0f;
    const float    x_cur  = kv_u16_f16_to_f32(proj_f16[static_cast<size_t>(b) * proj_dim + d_inner + c]);

    if constexpr (DConv == 4u) {
        const size_t w_off = static_cast<size_t>(c) * 4u;
        const float  h0    = cstate[static_cast<size_t>(0u) * conv_dim + c];
        const float  h1    = cstate[static_cast<size_t>(1u) * conv_dim + c];
        const float  h2    = cstate[static_cast<size_t>(2u) * conv_dim + c];

        float acc = bias;
        acc = fmaf(conv_w_f32[w_off + 3u], x_cur, acc);
        acc = fmaf(conv_w_f32[w_off + 2u], h2, acc);
        acc = fmaf(conv_w_f32[w_off + 1u], h1, acc);
        acc = fmaf(conv_w_f32[w_off + 0u], h0, acc);

        conv_out_f32[static_cast<size_t>(b) * conv_dim + c] = m2_silu_f32(acc);
        cstate[static_cast<size_t>(0u) * conv_dim + c] = h1;
        cstate[static_cast<size_t>(1u) * conv_dim + c] = h2;
        cstate[static_cast<size_t>(2u) * conv_dim + c] = x_cur;
    } else {
        const uint32_t conv_hist = d_conv - 1u;
        const size_t   w_off     = static_cast<size_t>(c) * d_conv;
        float acc = fmaf(conv_w_f32[w_off + (d_conv - 1u)], x_cur, bias);
        for (int32_t k = static_cast<int32_t>(conv_hist) - 1; k >= 0; --k) {
            const float xk = cstate[static_cast<size_t>(k) * conv_dim + c];
            acc = fmaf(conv_w_f32[w_off + static_cast<uint32_t>(k)], xk, acc);
        }
        for (uint32_t k = 0u; k + 1u < conv_hist; ++k) {
            cstate[static_cast<size_t>(k) * conv_dim + c] =
                cstate[static_cast<size_t>(k + 1u) * conv_dim + c];
        }
        cstate[static_cast<size_t>(conv_hist - 1u) * conv_dim + c] = x_cur;
        conv_out_f32[static_cast<size_t>(b) * conv_dim + c] = m2_silu_f32(acc);
    }
}

__global__ __launch_bounds__(kM2Threads128)
void k_mamba2_ssm_scan_batched(
    const uint16_t* __restrict__ proj_f16,
    const float* __restrict__ conv_out_f32,
    const float* __restrict__ A_f32,
    const float* __restrict__ D_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ ssm_state_pool_f32,
    uint64_t state_seq_stride_floats,
    const uint32_t* __restrict__ seq_ids_dev,
    float* __restrict__ y_pre_norm_f32,
    uint32_t B,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t d_state,
    uint32_t n_groups,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim) {
    const uint32_t p_blocks = (head_dim + kM2Waves4 - 1u) / kM2Waves4;
    const uint32_t h        = blockIdx.x / p_blocks;
    const uint32_t p_base   = (blockIdx.x % p_blocks) * kM2Waves4;
    const uint32_t b        = blockIdx.y;
    if (h >= n_heads || b >= B) {
        return;
    }

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t p       = p_base + wave_id;
    if (p >= head_dim) {
        return;
    }

    const uint32_t seq_id = seq_ids_dev[b];
    float*         sstate = ssm_state_pool_f32 + static_cast<uint64_t>(seq_id) * state_seq_stride_floats;

    const float dt_raw = kv_u16_f16_to_f32(
        proj_f16[static_cast<size_t>(b) * proj_dim + d_inner + conv_dim + h]);
    const float dt_b   = (dt_bias_f32 != nullptr) ? dt_bias_f32[h] : 0.0f;
    const float dt_v   = m2_softplus_f32(dt_raw + dt_b);
    const float dA_v   = m2_safe_exp_f32(dt_v * A_f32[h]);

    const uint32_t heads_per_group = n_heads / n_groups;
    const uint32_t g               = h / heads_per_group;
    const uint32_t hp              = h * head_dim + p;
    const size_t   state_row_off   = static_cast<size_t>(hp) * d_state;
    const size_t   c_row           = static_cast<size_t>(b) * conv_dim;
    const size_t   b_col_base      = c_row + static_cast<size_t>(d_inner) + static_cast<size_t>(g) * d_state;
    const size_t   c_col_base      = b_col_base + static_cast<size_t>(n_groups) * d_state;
    const float    x_v             = conv_out_f32[c_row + hp];

    float y_lo = 0.0f;
    for (uint32_t n = lane; n < d_state; n += 32u) {
        const float b_n   = conv_out_f32[b_col_base + n];
        const float c_n   = conv_out_f32[c_col_base + n];
        const float s_old = sstate[state_row_off + n];
        const float s_new = fmaf(dA_v, s_old, (dt_v * b_n) * x_v);
        sstate[state_row_off + n] = s_new;
        y_lo = fmaf(s_new, c_n, y_lo);
    }

    const float y_tot = wave32_sum(y_lo);
    if (lane == 0u) {
        y_pre_norm_f32[static_cast<size_t>(b) * d_inner + hp] = fmaf(D_f32[h], x_v, y_tot);
    }
}

// ---------------------------------------------------------------------------
// 6. O(1) K-Tail Speculative Commit Replay Kernels (0 ULP Parity with 1-by-1)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_conv1d_commit_tail(
    const uint16_t* __restrict__ spec_tail_conv_f16,
    const int32_t* __restrict__ accepted_slots_dev,
    const float* __restrict__ conv_w_f32,
    const float* __restrict__ conv_bias_f32,
    float* __restrict__ conv_state_f32,
    float* __restrict__ conv_out_f32,
    uint32_t n_accepted,
    uint32_t conv_dim,
    uint32_t d_conv) {
    __shared__ int32_t s_slots[kMamba2MaxSpecNodes];
    if (threadIdx.x < n_accepted) {
        s_slots[threadIdx.x] = accepted_slots_dev[threadIdx.x];
    }
    __syncthreads();

    const uint32_t c = blockIdx.x * kM2Threads256 + threadIdx.x;
    if (c >= conv_dim) {
        return;
    }

    const uint32_t conv_hist = d_conv - 1u;
    const size_t   w_off     = static_cast<size_t>(c) * d_conv;
    const float    bias      = (conv_bias_f32 != nullptr) ? conv_bias_f32[c] : 0.0f;

    for (uint32_t j = 0u; j < n_accepted; ++j) {
        float acc = bias;
        for (int32_t k = static_cast<int32_t>(d_conv) - 1; k >= 0; --k) {
            const uint32_t lag = (d_conv - 1u) - static_cast<uint32_t>(k);
            float xk = 0.0f;
            if (lag <= j) {
                const uint32_t slot = static_cast<uint32_t>(s_slots[j - lag]);
                xk = kv_u16_f16_to_f32(spec_tail_conv_f16[static_cast<size_t>(slot) * conv_dim + c]);
            } else {
                const uint32_t s_idx = conv_hist - (lag - j);
                xk = conv_state_f32[static_cast<size_t>(s_idx) * conv_dim + c];
            }
            acc = fmaf(conv_w_f32[w_off + static_cast<uint32_t>(k)], xk, acc);
        }
        conv_out_f32[static_cast<size_t>(j) * conv_dim + c] = m2_silu_f32(acc);
    }

    // In-place shift of conv_state across accepted tokens (race-free increasing k).
    for (uint32_t k = 0u; k < conv_hist; ++k) {
        const int32_t pos = static_cast<int32_t>(n_accepted) - static_cast<int32_t>(conv_hist) +
                            static_cast<int32_t>(k);
        float v = 0.0f;
        if (pos >= 0) {
            const uint32_t slot = static_cast<uint32_t>(s_slots[pos]);
            v = kv_u16_f16_to_f32(spec_tail_conv_f16[static_cast<size_t>(slot) * conv_dim + c]);
        } else {
            v = conv_state_f32[static_cast<size_t>(k + n_accepted) * conv_dim + c];
        }
        conv_state_f32[static_cast<size_t>(k) * conv_dim + c] = v;
    }
}

__global__ __launch_bounds__(kM2Threads128)
void k_mamba2_ssm_scan_commit_tail(
    const uint16_t* __restrict__ spec_tail_dt_f16,
    const int32_t* __restrict__ accepted_slots_dev,
    const float* __restrict__ conv_out_f32,
    const float* __restrict__ A_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ ssm_state_f32,
    uint32_t n_accepted,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t d_state,
    uint32_t n_groups,
    uint32_t d_inner,
    uint32_t conv_dim) {
    const uint32_t p_blocks = (head_dim + kM2Waves4 - 1u) / kM2Waves4;
    const uint32_t h        = blockIdx.x / p_blocks;
    const uint32_t p_base   = (blockIdx.x % p_blocks) * kM2Waves4;
    if (h >= n_heads) {
        return;
    }

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t p       = p_base + wave_id;

    __shared__ float s_dt[kMamba2MaxSpecNodes];
    __shared__ float s_dA[kMamba2MaxSpecNodes];

    if (threadIdx.x < n_accepted) {
        const uint32_t slot   = static_cast<uint32_t>(accepted_slots_dev[threadIdx.x]);
        const float    dt_raw = kv_u16_f16_to_f32(spec_tail_dt_f16[static_cast<size_t>(slot) * n_heads + h]);
        const float    dt_b   = (dt_bias_f32 != nullptr) ? dt_bias_f32[h] : 0.0f;
        const float    dt_v   = m2_softplus_f32(dt_raw + dt_b);
        s_dt[threadIdx.x]     = dt_v;
        s_dA[threadIdx.x]     = m2_safe_exp_f32(dt_v * A_f32[h]);
    }
    __syncthreads();

    if (p >= head_dim) {
        return;
    }

    const uint32_t heads_per_group = n_heads / n_groups;
    const uint32_t g               = h / heads_per_group;
    const uint32_t hp              = h * head_dim + p;
    const size_t   state_row_off   = static_cast<size_t>(hp) * d_state;
    const size_t   b_col_base      = static_cast<size_t>(d_inner) + static_cast<size_t>(g) * d_state;

    for (uint32_t n = lane; n < d_state; n += 32u) {
        float s = ssm_state_f32[state_row_off + n];
        for (uint32_t j = 0u; j < n_accepted; ++j) {
            const size_t c_row = static_cast<size_t>(j) * conv_dim;
            const float  x_j   = conv_out_f32[c_row + hp];
            const float  b_jn  = conv_out_f32[c_row + b_col_base + n];
            s = fmaf(s_dA[j], s, (s_dt[j] * b_jn) * x_j);
        }
        ssm_state_f32[state_row_off + n] = s;
    }
}

// ---------------------------------------------------------------------------
// 7. Chunked SSD Prefill Kernels (Q = 64, Unbounded Slab Streaming)
//    - Pass 0a: k_mamba2_conv1d_prefill (read-only conv_state + dt/a compute)
//    - Pass 0b: k_mamba2_conv_state_shift (race-free conv_state shift for slab)
//    - Pass 1 : k_mamba2_ssd_chunk_state (subtraction-free suffix decay * B^T @ x)
//    - Pass 2 : k_mamba2_ssd_state_scan  (inter-chunk scan + live ssm_state update)
//    - Pass 3 : k_mamba2_ssd_chunk_output (subtraction-free segsum L ⊙ CB @ x + inter + D*x)
//    - Pass 4 : k_mamba2_gated_group_rmsnorm (shared with decode/batched!)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_conv1d_prefill(
    const uint16_t* __restrict__ proj_f16,
    const float* __restrict__ conv_w_f32,
    const float* __restrict__ conv_bias_f32,
    const float* __restrict__ conv_state_f32,
    const float* __restrict__ A_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ conv_out_f32,
    float* __restrict__ dt_f32,
    float* __restrict__ a_f32,
    uint32_t slab_T,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim,
    uint32_t n_heads,
    uint32_t d_conv) {
    const uint32_t total_cols = conv_dim + n_heads;
    const uint32_t col        = blockIdx.x * kM2Threads256 + threadIdx.x;
    const uint32_t chunk_idx  = blockIdx.y;
    const uint32_t t_start    = chunk_idx * kMamba2SsdChunkSize;
    if (col >= total_cols || t_start >= slab_T) {
        return;
    }
    const uint32_t t_end = min(t_start + kMamba2SsdChunkSize, slab_T);

    if (col >= conv_dim) {
        const uint32_t h    = col - conv_dim;
        const float    a_h  = A_f32[h];
        const float    dt_b = (dt_bias_f32 != nullptr) ? dt_bias_f32[h] : 0.0f;
        for (uint32_t t = t_start; t < t_end; ++t) {
            const float dt_raw = kv_u16_f16_to_f32(
                proj_f16[static_cast<size_t>(t) * proj_dim + d_inner + conv_dim + h]);
            const float dt_v = m2_softplus_f32(dt_raw + dt_b);
            dt_f32[static_cast<size_t>(t) * n_heads + h] = dt_v;
            a_f32[static_cast<size_t>(t) * n_heads + h]  = dt_v * a_h;
        }
        return;
    }

    const uint32_t c         = col;
    const uint32_t conv_hist = d_conv - 1u;
    const size_t   w_off     = static_cast<size_t>(c) * d_conv;
    const float    bias      = (conv_bias_f32 != nullptr) ? conv_bias_f32[c] : 0.0f;

    for (uint32_t t = t_start; t < t_end; ++t) {
        float acc = bias;
        for (int32_t k = static_cast<int32_t>(d_conv) - 1; k >= 0; --k) {
            const uint32_t lag = (d_conv - 1u) - static_cast<uint32_t>(k);
            float xk = 0.0f;
            if (lag <= t) {
                const uint32_t src_t = t - lag;
                xk = kv_u16_f16_to_f32(proj_f16[static_cast<size_t>(src_t) * proj_dim + d_inner + c]);
            } else {
                const uint32_t s_idx = conv_hist - (lag - t);
                xk = conv_state_f32[static_cast<size_t>(s_idx) * conv_dim + c];
            }
            acc = fmaf(conv_w_f32[w_off + static_cast<uint32_t>(k)], xk, acc);
        }
        conv_out_f32[static_cast<size_t>(t) * conv_dim + c] = m2_silu_f32(acc);
    }
}

__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_conv_state_shift(
    const uint16_t* __restrict__ proj_f16,
    float* __restrict__ conv_state_f32,
    uint32_t slab_T,
    uint32_t d_inner,
    uint32_t conv_dim,
    uint32_t proj_dim,
    uint32_t d_conv) {
    const uint32_t c = blockIdx.x * kM2Threads256 + threadIdx.x;
    if (c >= conv_dim) {
        return;
    }
    const uint32_t conv_hist = d_conv - 1u;
    for (uint32_t k = 0u; k < conv_hist; ++k) {
        const int32_t pos = static_cast<int32_t>(slab_T) - static_cast<int32_t>(conv_hist) +
                            static_cast<int32_t>(k);
        float v = 0.0f;
        if (pos >= 0) {
            v = kv_u16_f16_to_f32(proj_f16[static_cast<size_t>(pos) * proj_dim + d_inner + c]);
        } else {
            v = conv_state_f32[static_cast<size_t>(k + slab_T) * conv_dim + c];
        }
        conv_state_f32[static_cast<size_t>(k) * conv_dim + c] = v;
    }
}

// Pass 1: Chunk-local state H_local[c, h, p, n] = sum_{s=0}^{L-1} (decay_to_end[s] * dt[s] * B[s, n]) * x[s, p]
//   - 256 threads (8 waves, 1 wave per p-row), shares B_tile[16][33] across 8 waves
//   - Subtraction-free backward suffix sum for decay_to_end -> immune to extreme negative A
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_ssd_chunk_state(
    const float* __restrict__ conv_out_f32,
    const float* __restrict__ dt_f32,
    const float* __restrict__ a_f32,
    float* __restrict__ chunk_states_f32,
    uint32_t slab_T,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t d_state,
    uint32_t n_groups,
    uint32_t d_inner,
    uint32_t conv_dim) {
    const uint32_t p_blocks  = (head_dim + kM2Waves8 - 1u) / kM2Waves8;
    const uint32_t h         = blockIdx.x / p_blocks;
    const uint32_t p_base    = (blockIdx.x % p_blocks) * kM2Waves8;
    const uint32_t chunk_idx = blockIdx.y;
    const uint32_t t0        = chunk_idx * kMamba2SsdChunkSize;
    if (h >= n_heads || t0 >= slab_T) {
        return;
    }
    const uint32_t L       = min(kMamba2SsdChunkSize, slab_T - t0);
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    __shared__ float s_a[kMamba2SsdChunkSize];
    __shared__ float s_decay_dt[kMamba2SsdChunkSize];
    __shared__ float s_x[kM2Waves8][kMamba2SsdChunkSize + 1u]; // +1 avoids bank conflicts
    __shared__ float s_b[16u][33u];

    if (tid < L) {
        const uint32_t t = t0 + tid;
        s_a[tid]         = a_f32[static_cast<size_t>(t) * n_heads + h];
        s_decay_dt[tid]  = dt_f32[static_cast<size_t>(t) * n_heads + h];
    }
    __syncthreads();

    // Backward suffix sum: decay_to_end[s] = exp(sum_{u=s+1}^{L-1} a[u]) (0 subtraction!)
    if (tid == 0u) {
        float suf = 0.0f;
        for (int32_t s = static_cast<int32_t>(L) - 1; s >= 0; --s) {
            s_decay_dt[s] *= m2_safe_exp_f32(suf);
            suf += s_a[s];
        }
    }

    // Cooperatively load x[t0..t0+L-1, p_base..p_base+7] into s_x[8][65]
    const uint32_t p_my = p_base + wave_id;
    for (uint32_t s = lane; s < L; s += 32u) {
        float xv = 0.0f;
        if (p_my < head_dim) {
            xv = conv_out_f32[static_cast<size_t>(t0 + s) * conv_dim + h * head_dim + p_my];
        }
        s_x[wave_id][s] = xv;
    }
    __syncthreads();

    const uint32_t heads_per_group = n_heads / n_groups;
    const uint32_t g               = h / heads_per_group;
    const size_t   b_col_base      = static_cast<size_t>(d_inner) + static_cast<size_t>(g) * d_state;
    const size_t   chunk_stride    = static_cast<size_t>(n_heads) * head_dim * d_state;
    const size_t   out_row_base    = static_cast<size_t>(chunk_idx) * chunk_stride +
                                     static_cast<size_t>(h * head_dim + p_my) * d_state;

    for (uint32_t n_base = 0u; n_base < d_state; n_base += 32u) {
        const uint32_t n   = n_base + lane;
        float          acc = 0.0f;

        for (uint32_t s_base = 0u; s_base < L; s_base += 16u) {
            const uint32_t s_len = min(16u, L - s_base);
            // 256 threads cooperatively load s_len x 32 B entries (<= 512 elements -> 2 per thread)
            for (uint32_t idx = tid; idx < 16u * 32u; idx += kM2Threads256) {
                const uint32_t ls = idx >> 5u;
                const uint32_t ln = idx & 31u;
                float bv = 0.0f;
                if (ls < s_len && (n_base + ln) < d_state) {
                    const uint32_t s_idx = s_base + ls;
                    bv = conv_out_f32[static_cast<size_t>(t0 + s_idx) * conv_dim +
                                      b_col_base + n_base + ln] *
                         s_decay_dt[s_idx];
                }
                s_b[ls][ln] = bv;
            }
            __syncthreads();

            if (p_my < head_dim && n < d_state) {
                for (uint32_t ls = 0u; ls < s_len; ++ls) {
                    acc = fmaf(s_x[wave_id][s_base + ls], s_b[ls][lane], acc);
                }
            }
            __syncthreads();
        }

        if (p_my < head_dim && n < d_state) {
            chunk_states_f32[out_row_base + n] = acc;
        }
    }
}

// Pass 2: Inter-chunk prefix scan over chunks [0..n_chunks-1] in slab.
//   - Overwrites chunk_states_f32[c] IN-PLACE with H_in[c] (state entering chunk c)
//   - Updates live ssm_state_f32 with H_out[n_chunks - 1] (state leaving slab)
__global__ __launch_bounds__(kM2Threads128)
void k_mamba2_ssd_state_scan(
    const float* __restrict__ a_f32,
    float* __restrict__ chunk_states_f32,
    float* __restrict__ ssm_state_f32,
    uint32_t slab_T,
    uint32_t n_chunks,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t d_state) {
    const uint32_t p_blocks = (head_dim + kM2Waves4 - 1u) / kM2Waves4;
    const uint32_t h        = blockIdx.x / p_blocks;
    const uint32_t p_base   = (blockIdx.x % p_blocks) * kM2Waves4;
    if (h >= n_heads) {
        return;
    }

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t p       = p_base + wave_id;

    // Support up to 32 chunks per slab cleanly in LDS (128 B).
    __shared__ float s_chunk_decay[32u];
    if (threadIdx.x < n_chunks) {
        const uint32_t c     = threadIdx.x;
        const uint32_t t0    = c * kMamba2SsdChunkSize;
        const uint32_t t_end = min(t0 + kMamba2SsdChunkSize, slab_T);
        float sum_a = 0.0f;
        for (uint32_t t = t0; t < t_end; ++t) {
            sum_a += a_f32[static_cast<size_t>(t) * n_heads + h];
        }
        s_chunk_decay[c] = m2_safe_exp_f32(sum_a);
    }
    __syncthreads();

    if (p >= head_dim) {
        return;
    }

    const size_t chunk_stride = static_cast<size_t>(n_heads) * head_dim * d_state;
    const size_t row_off      = static_cast<size_t>(h * head_dim + p) * d_state;

    for (uint32_t n = lane; n < d_state; n += 32u) {
        float state = ssm_state_f32[row_off + n];
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const size_t idx     = static_cast<size_t>(c) * chunk_stride + row_off + n;
            const float  h_local = chunk_states_f32[idx];
            chunk_states_f32[idx] = state; // Save H_in[c]
            state = fmaf(s_chunk_decay[c], state, h_local);
        }
        ssm_state_f32[row_off + n] = state; // Live state leaving slab
    }
}

// Pass 3: Chunk output y_pre_norm[t0 + l, h, p] =
//   decay_from_start[l] * (C[l] @ H_in[c]^T)[p]
//   + sum_{s=0..l} (L_mat[l, s] * dt[s] * (C[l] · B[s])) * x[s, p]
//   + D[h] * x[l, p]
//   - 1 WG per (chunk, head), 256 threads (8 waves)
//   - 25.75 KiB LDS (<= 32 KiB -> 2 WGs/WGP), ZERO register arrays -> 0 B spill!
//   - Subtraction-free backward segsum for L_mat[l, s] & monotone prefix sum for decay_from_start!
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_ssd_chunk_output(
    const float* __restrict__ conv_out_f32,
    const float* __restrict__ dt_f32,
    const float* __restrict__ a_f32,
    const float* __restrict__ D_f32,
    const float* __restrict__ chunk_states_in_f32,
    float* __restrict__ y_pre_norm_f32,
    uint32_t slab_T,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t d_state,
    uint32_t n_groups,
    uint32_t d_inner,
    uint32_t conv_dim) {
    const uint32_t h         = blockIdx.x;
    const uint32_t chunk_idx = blockIdx.y;
    const uint32_t t0        = chunk_idx * kMamba2SsdChunkSize;
    if (h >= n_heads || t0 >= slab_T) {
        return;
    }
    const uint32_t L       = min(kMamba2SsdChunkSize, slab_T - t0);
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint32_t heads_per_group = n_heads / n_groups;
    const uint32_t g               = h / heads_per_group;
    const size_t   b_col_base      = static_cast<size_t>(d_inner) + static_cast<size_t>(g) * d_state;
    const size_t   c_col_base      = b_col_base + static_cast<size_t>(n_groups) * d_state;
    const size_t   chunk_stride    = static_cast<size_t>(n_heads) * head_dim * d_state;
    const float*   H_in_head       = chunk_states_in_f32 +
                                     static_cast<size_t>(chunk_idx) * chunk_stride +
                                     static_cast<size_t>(h * head_dim) * d_state;
    const float    D_h             = D_f32[h];

    // Total LDS = 16640 + 4352 + 4352 + 768 = 26112 B (25.5 KiB)
    __shared__ float s_M[kMamba2SsdChunkSize][kMamba2SsdChunkSize + 1u]; // Also aliased as s_Y[64][33] in Phase C
    __shared__ float s_C[kMamba2SsdChunkSize][17u];
    __shared__ float s_B[kMamba2SsdChunkSize][17u]; // Also aliased as s_X_lo/s_H in Phases B/C
    __shared__ float s_a[kMamba2SsdChunkSize];
    __shared__ float s_dt[kMamba2SsdChunkSize];
    __shared__ float s_prefix_decay[kMamba2SsdChunkSize];

    if (tid < L) {
        const uint32_t t = t0 + tid;
        s_a[tid]         = a_f32[static_cast<size_t>(t) * n_heads + h];
        s_dt[tid]        = dt_f32[static_cast<size_t>(t) * n_heads + h];
    }
    // Zero-init s_M lower triangle
    for (uint32_t l = wave_id; l < L; l += kM2Waves8) {
        if (lane < L) {
            s_M[l][lane] = 0.0f;
        }
        if (lane + 32u < L) {
            s_M[l][lane + 32u] = 0.0f;
        }
    }
    __syncthreads();

    // Monotone prefix decay from chunk start: exp(sum_{u=0}^{l} a[u]) (0 subtraction!)
    if (tid == 0u) {
        float pref = 0.0f;
        for (uint32_t l = 0u; l < L; ++l) {
            pref += s_a[l];
            s_prefix_decay[l] = m2_safe_exp_f32(pref);
        }
    }

    // Phase A: Accumulate CB[l, s] = sum_n C[l, n] * B[s, n] for 0 <= s <= l < L
    for (uint32_t n_base = 0u; n_base < d_state; n_base += 16u) {
        const uint32_t n_len = min(16u, d_state - n_base);
        for (uint32_t idx = tid; idx < L * 16u; idx += kM2Threads256) {
            const uint32_t row = idx >> 4u;
            const uint32_t k   = idx & 15u;
            if (k < n_len) {
                const size_t c_row = static_cast<size_t>(t0 + row) * conv_dim;
                s_C[row][k]        = conv_out_f32[c_row + c_col_base + n_base + k];
                s_B[row][k]        = conv_out_f32[c_row + b_col_base + n_base + k];
            } else {
                s_C[row][k] = 0.0f;
                s_B[row][k] = 0.0f;
            }
        }
        __syncthreads();

        for (uint32_t l = wave_id; l < L; l += kM2Waves8) {
            if (lane <= l) {
                float dot0 = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dot0 = fmaf(s_C[l][k], s_B[lane][k], dot0);
                }
                s_M[l][lane] += dot0;
            }
            const uint32_t s1 = lane + 32u;
            if (s1 <= l) {
                float dot1 = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dot1 = fmaf(s_C[l][k], s_B[s1][k], dot1);
                }
                s_M[l][s1] += dot1;
            }
        }
        __syncthreads();
    }

    // Apply causal subtraction-free segsum decay L_mat[l, s] * dt[s] in parallel (1 thread per row l!)
    if (tid < L) {
        const uint32_t l = tid;
        float acc_a = 0.0f;
        s_M[l][l] *= s_dt[l];
        for (int32_t s = static_cast<int32_t>(l) - 1; s >= 0; --s) {
            acc_a += s_a[s + 1];
            s_M[l][s] *= m2_safe_exp_f32(acc_a) * s_dt[s];
        }
    }
    __syncthreads();

    // Phase B: Intra-chunk output y_intra[l, p] = sum_{s=0..l} s_M[l][s] * x[s, p] + D_h * x[l, p]
    // Reuse s_C (cols 0..15) and s_B (cols 16..31) to hold a 64 x 32 tile of x[s, p_base..p_base+31]!
    for (uint32_t p_base = 0u; p_base < head_dim; p_base += 32u) {
        for (uint32_t idx = tid; idx < L * 32u; idx += kM2Threads256) {
            const uint32_t row = idx >> 5u;
            const uint32_t dp  = idx & 31u;
            const uint32_t p   = p_base + dp;
            const float    xv  = (p < head_dim)
                                     ? conv_out_f32[static_cast<size_t>(t0 + row) * conv_dim + h * head_dim + p]
                                     : 0.0f;
            if (dp < 16u) {
                s_C[row][dp] = xv;
            } else {
                s_B[row][dp - 16u] = xv;
            }
        }
        __syncthreads();

        const uint32_t p = p_base + lane;
        if (p < head_dim) {
            for (uint32_t l = wave_id; l < L; l += kM2Waves8) {
                const float x_l = (lane < 16u) ? s_C[l][lane] : s_B[l][lane - 16u];
                float acc       = D_h * x_l;
                if (lane < 16u) {
                    for (uint32_t s = 0u; s <= l; ++s) {
                        acc = fmaf(s_M[l][s], s_C[s][lane], acc);
                    }
                } else {
                    const uint32_t lp = lane - 16u;
                    for (uint32_t s = 0u; s <= l; ++s) {
                        acc = fmaf(s_M[l][s], s_B[s][lp], acc);
                    }
                }
                y_pre_norm_f32[static_cast<size_t>(t0 + l) * d_inner + h * head_dim + p] = acc;
            }
        }
        __syncthreads();
    }

    // Phase C: Inter-chunk contribution y_inter[l, p] = decay_from_start[l] * sum_n H_in[c, h, p, n] * C[l, n]
    // s_M is now dead -> reuse s_M[l][lane] as accumulator s_Y[l][lane] (64 x 32)!
    // Reuse s_C[64][17] for C_tile and s_B[0..31][17] for H_tile!
    for (uint32_t p_base = 0u; p_base < head_dim; p_base += 32u) {
        for (uint32_t l = wave_id; l < L; l += kM2Waves8) {
            s_M[l][lane] = 0.0f;
        }
        __syncthreads();

        for (uint32_t n_base = 0u; n_base < d_state; n_base += 16u) {
            const uint32_t n_len = min(16u, d_state - n_base);
            // Load C_tile [L, 16] into s_C
            for (uint32_t idx = tid; idx < L * 16u; idx += kM2Threads256) {
                const uint32_t row = idx >> 4u;
                const uint32_t k   = idx & 15u;
                s_C[row][k] = (k < n_len)
                                  ? conv_out_f32[static_cast<size_t>(t0 + row) * conv_dim +
                                                 c_col_base + n_base + k]
                                  : 0.0f;
            }
            // Load H_tile [32, 16] into s_B[0..31][0..15]
            for (uint32_t idx = tid; idx < 32u * 16u; idx += kM2Threads256) {
                const uint32_t dp = idx >> 4u;
                const uint32_t k  = idx & 15u;
                const uint32_t p  = p_base + dp;
                s_B[dp][k] = (p < head_dim && k < n_len)
                                 ? H_in_head[static_cast<size_t>(p) * d_state + n_base + k]
                                 : 0.0f;
            }
            __syncthreads();

            if ((p_base + lane) < head_dim) {
                for (uint32_t l = wave_id; l < L; l += kM2Waves8) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        dot = fmaf(s_B[lane][k], s_C[l][k], dot);
                    }
                    s_M[l][lane] += dot;
                }
            }
            __syncthreads();
        }

        const uint32_t p = p_base + lane;
        if (p < head_dim) {
            for (uint32_t l = wave_id; l < L; l += kM2Waves8) {
                const size_t y_idx = static_cast<size_t>(t0 + l) * d_inner + h * head_dim + p;
                y_pre_norm_f32[y_idx] = fmaf(s_prefix_decay[l], s_M[l][lane], y_pre_norm_f32[y_idx]);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 8. Fused Post-SSM Gated GroupRMSNorm -> FP16 Output
//    - Supports both norm_before_gate=false (Nemotron-H / Mamba-2 standard)
//      and norm_before_gate=true
//    - Caches gated values in 8 KiB LDS for group_size <= 2048 (Cascade-3 = 512)
//      to avoid computing silu(z) twice; clean 2-pass fallback for larger groups
//    - 0 B VGPR spill, deterministic Wave32 block reduction
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kM2Threads256)
void k_mamba2_gated_group_rmsnorm(
    const float* __restrict__ y_pre_norm_f32,
    const uint16_t* __restrict__ proj_f16,
    const float* __restrict__ norm_w_f32,
    uint16_t* __restrict__ y_norm_f16,
    uint32_t T,
    uint32_t d_inner,
    uint32_t proj_dim,
    uint32_t n_groups,
    float rms_eps,
    uint32_t norm_before_gate) {
    const uint32_t g = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (g >= n_groups || t >= T) {
        return;
    }

    const uint32_t group_size = d_inner / n_groups;
    const uint32_t g_start    = g * group_size;
    const size_t   y_row      = static_cast<size_t>(t) * d_inner + g_start;
    const size_t   z_row      = static_cast<size_t>(t) * proj_dim + g_start;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    __shared__ float s_wave[kM2Waves8];
    __shared__ float s_buf[kM2NormLdsCap];

    const bool use_lds_cache = (group_size <= kM2NormLdsCap);

    float local_sq = 0.0f;
    for (uint32_t i = tid; i < group_size; i += kM2Threads256) {
        const float yv = y_pre_norm_f32[y_row + i];
        float v = yv;
        if (norm_before_gate == 0u) {
            const float zv = kv_u16_f16_to_f32(proj_f16[z_row + i]);
            v = yv * m2_silu_f32(zv);
        }
        if (use_lds_cache) {
            s_buf[i] = v;
        }
        local_sq = fmaf(v, v, local_sq);
    }

    const float wsum = wave32_sum(local_sq);
    if (lane == 0u) {
        s_wave[wave_id] = wsum;
    }
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kM2Waves8; ++w) {
        total_sq += s_wave[w];
    }
    const float rstd = rsqrtf(total_sq / static_cast<float>(group_size) + rms_eps);

    for (uint32_t i = tid; i < group_size; i += kM2Threads256) {
        float out_v = 0.0f;
        if (norm_before_gate == 0u) {
            float gated = 0.0f;
            if (use_lds_cache) {
                gated = s_buf[i];
            } else {
                const float yv = y_pre_norm_f32[y_row + i];
                const float zv = kv_u16_f16_to_f32(proj_f16[z_row + i]);
                gated = yv * m2_silu_f32(zv);
            }
            out_v = (gated * rstd) * norm_w_f32[g_start + i];
        } else {
            const float yv = use_lds_cache ? s_buf[i] : y_pre_norm_f32[y_row + i];
            const float zv = kv_u16_f16_to_f32(proj_f16[z_row + i]);
            out_v = ((yv * rstd) * m2_silu_f32(zv)) * norm_w_f32[g_start + i];
        }
        y_norm_f16[y_row + i] = kv_f32_to_u16_f16(out_v);
    }
}

__global__ __launch_bounds__(32)
void k_mamba2_preload_noop() {}

} // namespace

core::Status hip_launch_mamba2_decode_step(
    const runtime::HipStream& stream,
    const Mamba2StepParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const auto&    cfg      = params.cfg;
    const uint32_t d_inner  = cfg.d_inner();
    const uint32_t conv_dim = cfg.conv_dim();
    const uint32_t proj_dim = cfg.proj_dim();
    const auto     layout   = compute_mamba2_step_scratch_layout(cfg, params.T);

    auto* scratch_bytes = static_cast<uint8_t*>(params.scratch);
    auto* conv_out_f32  = reinterpret_cast<float*>(scratch_bytes + layout.conv_out_off);
    auto* y_pre_f32     = reinterpret_cast<float*>(scratch_bytes + layout.y_pre_norm_off);

    const auto* proj_u16 = static_cast<const uint16_t*>(params.proj_f16);
    auto*       out_u16  = static_cast<uint16_t*>(params.y_norm_f16);
    const hipStream_t s  = stream.native_handle();

    const uint32_t conv_grid_x = (conv_dim + kM2Threads256 - 1u) / kM2Threads256;
    const uint32_t p_blocks    = (cfg.head_dim + kM2Waves4 - 1u) / kM2Waves4;
    const uint32_t ssm_grid_x  = cfg.n_heads * p_blocks;

    if (params.tree_parents_dev != nullptr) {
        hipLaunchKernelGGL(
            k_mamba2_conv1d_tree,
            dim3(conv_grid_x, params.T, 1u),
            dim3(kM2Threads256, 1u, 1u),
            0u, s,
            proj_u16, params.conv_w_f32, params.conv_bias_f32, params.conv_state_f32,
            params.tree_parents_dev, conv_out_f32,
            params.spec_tail_conv_f16, params.spec_tail_dt_f16,
            params.T, d_inner, conv_dim, proj_dim, cfg.n_heads, cfg.d_conv);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_conv1d_tree", stream.device_id());
        }

        if (params.update_state) {
            hipLaunchKernelGGL(
                k_mamba2_conv_state_update_tree_end,
                dim3(conv_grid_x, 1u, 1u),
                dim3(kM2Threads256, 1u, 1u),
                0u, s,
                proj_u16, params.tree_parents_dev, params.conv_state_f32,
                params.T, d_inner, conv_dim, proj_dim, cfg.d_conv);
            err = hipGetLastError();
            if (err != hipSuccess) {
                return runtime::hip_error_status(err, "k_mamba2_conv_state_update_tree_end", stream.device_id());
            }
        }

        hipLaunchKernelGGL(
            k_mamba2_ssm_scan_tree,
            dim3(ssm_grid_x, 1u, 1u),
            dim3(kM2Threads128, 1u, 1u),
            0u, s,
            proj_u16, conv_out_f32, params.A_f32, params.D_f32, params.dt_bias_f32,
            params.tree_parents_dev, params.ssm_state_f32, y_pre_f32,
            params.T, cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.n_groups,
            d_inner, conv_dim, proj_dim, params.update_state ? 1u : 0u);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_ssm_scan_tree", stream.device_id());
        }
    } else {
        if (cfg.d_conv == 4u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_mamba2_conv1d_step<4u>),
                dim3(conv_grid_x, 1u, 1u),
                dim3(kM2Threads256, 1u, 1u),
                0u, s,
                proj_u16, params.conv_w_f32, params.conv_bias_f32, params.conv_state_f32,
                conv_out_f32, params.spec_tail_conv_f16, params.spec_tail_dt_f16,
                params.T, d_inner, conv_dim, proj_dim, cfg.n_heads, cfg.d_conv,
                params.update_state ? 1u : 0u);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_mamba2_conv1d_step<0u>),
                dim3(conv_grid_x, 1u, 1u),
                dim3(kM2Threads256, 1u, 1u),
                0u, s,
                proj_u16, params.conv_w_f32, params.conv_bias_f32, params.conv_state_f32,
                conv_out_f32, params.spec_tail_conv_f16, params.spec_tail_dt_f16,
                params.T, d_inner, conv_dim, proj_dim, cfg.n_heads, cfg.d_conv,
                params.update_state ? 1u : 0u);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_conv1d_step", stream.device_id());
        }

        hipLaunchKernelGGL(
            k_mamba2_ssm_scan_step,
            dim3(ssm_grid_x, 1u, 1u),
            dim3(kM2Threads128, 1u, 1u),
            0u, s,
            proj_u16, conv_out_f32, params.A_f32, params.D_f32, params.dt_bias_f32,
            params.ssm_state_f32, y_pre_f32,
            params.T, cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.n_groups,
            d_inner, conv_dim, proj_dim, params.update_state ? 1u : 0u);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_ssm_scan_step", stream.device_id());
        }
    }

    hipLaunchKernelGGL(
        k_mamba2_gated_group_rmsnorm,
        dim3(cfg.n_groups, params.T, 1u),
        dim3(kM2Threads256, 1u, 1u),
        0u, s,
        y_pre_f32, proj_u16, params.norm_w_f32, out_u16,
        params.T, d_inner, proj_dim, cfg.n_groups, cfg.rms_eps,
        cfg.norm_before_gate ? 1u : 0u);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_mamba2_gated_group_rmsnorm", stream.device_id());
    }
    return core::Status::Ok();
}

core::Status hip_launch_mamba2_batched_decode(
    const runtime::HipStream& stream,
    const Mamba2BatchedDecodeParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const auto&    cfg      = params.cfg;
    const uint32_t d_inner  = cfg.d_inner();
    const uint32_t conv_dim = cfg.conv_dim();
    const uint32_t proj_dim = cfg.proj_dim();
    const auto     layout   = compute_mamba2_step_scratch_layout(cfg, params.B);

    auto* scratch_bytes = static_cast<uint8_t*>(params.scratch);
    auto* conv_out_f32  = reinterpret_cast<float*>(scratch_bytes + layout.conv_out_off);
    auto* y_pre_f32     = reinterpret_cast<float*>(scratch_bytes + layout.y_pre_norm_off);

    const auto* proj_u16 = static_cast<const uint16_t*>(params.proj_f16);
    auto*       out_u16  = static_cast<uint16_t*>(params.y_norm_f16);
    const hipStream_t s  = stream.native_handle();

    const uint32_t conv_grid_x = (conv_dim + kM2Threads256 - 1u) / kM2Threads256;
    if (cfg.d_conv == 4u) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_mamba2_conv1d_batched<4u>),
            dim3(conv_grid_x, params.B, 1u),
            dim3(kM2Threads256, 1u, 1u),
            0u, s,
            proj_u16, params.conv_w_f32, params.conv_bias_f32,
            params.conv_state_pool_f32, params.state_seq_stride_floats, params.seq_ids_dev,
            conv_out_f32, params.B, d_inner, conv_dim, proj_dim, cfg.d_conv);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_mamba2_conv1d_batched<0u>),
            dim3(conv_grid_x, params.B, 1u),
            dim3(kM2Threads256, 1u, 1u),
            0u, s,
            proj_u16, params.conv_w_f32, params.conv_bias_f32,
            params.conv_state_pool_f32, params.state_seq_stride_floats, params.seq_ids_dev,
            conv_out_f32, params.B, d_inner, conv_dim, proj_dim, cfg.d_conv);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_mamba2_conv1d_batched", stream.device_id());
    }

    const uint32_t p_blocks   = (cfg.head_dim + kM2Waves4 - 1u) / kM2Waves4;
    const uint32_t ssm_grid_x = cfg.n_heads * p_blocks;
    hipLaunchKernelGGL(
        k_mamba2_ssm_scan_batched,
        dim3(ssm_grid_x, params.B, 1u),
        dim3(kM2Threads128, 1u, 1u),
        0u, s,
        proj_u16, conv_out_f32, params.A_f32, params.D_f32, params.dt_bias_f32,
        params.ssm_state_pool_f32, params.state_seq_stride_floats, params.seq_ids_dev,
        y_pre_f32, params.B, cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.n_groups,
        d_inner, conv_dim, proj_dim);
    err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_mamba2_ssm_scan_batched", stream.device_id());
    }

    hipLaunchKernelGGL(
        k_mamba2_gated_group_rmsnorm,
        dim3(cfg.n_groups, params.B, 1u),
        dim3(kM2Threads256, 1u, 1u),
        0u, s,
        y_pre_f32, proj_u16, params.norm_w_f32, out_u16,
        params.B, d_inner, proj_dim, cfg.n_groups, cfg.rms_eps,
        cfg.norm_before_gate ? 1u : 0u);
    err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_mamba2_gated_group_rmsnorm_batched", stream.device_id());
    }
    return core::Status::Ok();
}

core::Status hip_launch_mamba2_prefill_ssd(
    const runtime::HipStream& stream,
    const Mamba2PrefillParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const auto&    cfg          = params.cfg;
    const uint32_t d_inner      = cfg.d_inner();
    const uint32_t conv_dim     = cfg.conv_dim();
    const uint32_t proj_dim     = cfg.proj_dim();
    // Cap per-slab chunks at 32 (s_chunk_decay[32] LDS bound in Pass 2).
    const uint32_t eff_cap      = std::min<uint32_t>(std::max<uint32_t>(1u, params.max_slab_chunks), 32u);
    const auto     layout       = compute_mamba2_ssd_scratch_layout(cfg, params.T, eff_cap);
    const uint32_t max_slab_tok = layout.slab_tokens;

    auto* scratch_bytes    = static_cast<uint8_t*>(params.scratch);
    auto* conv_out_f32     = reinterpret_cast<float*>(scratch_bytes + layout.conv_out_off);
    auto* dt_f32           = reinterpret_cast<float*>(scratch_bytes + layout.dt_off);
    auto* a_f32            = reinterpret_cast<float*>(scratch_bytes + layout.a_off);
    auto* chunk_states_f32 = reinterpret_cast<float*>(scratch_bytes + layout.chunk_states_off);
    auto* y_pre_f32        = reinterpret_cast<float*>(scratch_bytes + layout.y_pre_norm_off);

    const auto* proj_base = static_cast<const uint16_t*>(params.proj_f16);
    auto*       out_base  = static_cast<uint16_t*>(params.y_norm_f16);
    const hipStream_t s   = stream.native_handle();

    const uint32_t conv_dt_grid_x = (conv_dim + cfg.n_heads + kM2Threads256 - 1u) / kM2Threads256;
    const uint32_t shift_grid_x   = (conv_dim + kM2Threads256 - 1u) / kM2Threads256;
    const uint32_t p_blocks8      = (cfg.head_dim + kM2Waves8 - 1u) / kM2Waves8;
    const uint32_t p_blocks4      = (cfg.head_dim + kM2Waves4 - 1u) / kM2Waves4;

    for (uint32_t slab_start = 0u; slab_start < params.T; slab_start += max_slab_tok) {
        const uint32_t slab_T   = std::min<uint32_t>(max_slab_tok, params.T - slab_start);
        const uint32_t n_chunks = (slab_T + kMamba2SsdChunkSize - 1u) / kMamba2SsdChunkSize;
        const uint16_t* slab_proj = proj_base + static_cast<size_t>(slab_start) * proj_dim;
        uint16_t*       slab_out  = out_base  + static_cast<size_t>(slab_start) * d_inner;

        // Pass 0a: Causal conv1d + bias + SiLU + dt + a = dt * A (conv_state read-only)
        hipLaunchKernelGGL(
            k_mamba2_conv1d_prefill,
            dim3(conv_dt_grid_x, n_chunks, 1u),
            dim3(kM2Threads256, 1u, 1u),
            0u, s,
            slab_proj, params.conv_w_f32, params.conv_bias_f32, params.conv_state_f32,
            params.A_f32, params.dt_bias_f32,
            conv_out_f32, dt_f32, a_f32,
            slab_T, d_inner, conv_dim, proj_dim, cfg.n_heads, cfg.d_conv);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_conv1d_prefill", stream.device_id());
        }

        // Pass 0b: Race-free conv_state shift across slab_T tokens
        hipLaunchKernelGGL(
            k_mamba2_conv_state_shift,
            dim3(shift_grid_x, 1u, 1u),
            dim3(kM2Threads256, 1u, 1u),
            0u, s,
            slab_proj, params.conv_state_f32,
            slab_T, d_inner, conv_dim, proj_dim, cfg.d_conv);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_conv_state_shift", stream.device_id());
        }

        // Pass 1: Chunk-local state H_local[c, h, p, n]
        hipLaunchKernelGGL(
            k_mamba2_ssd_chunk_state,
            dim3(cfg.n_heads * p_blocks8, n_chunks, 1u),
            dim3(kM2Threads256, 1u, 1u),
            0u, s,
            conv_out_f32, dt_f32, a_f32, chunk_states_f32,
            slab_T, cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.n_groups,
            d_inner, conv_dim);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_ssd_chunk_state", stream.device_id());
        }

        // Pass 2: Inter-chunk prefix scan (stores H_in[c] in-place, updates live ssm_state_f32)
        hipLaunchKernelGGL(
            k_mamba2_ssd_state_scan,
            dim3(cfg.n_heads * p_blocks4, 1u, 1u),
            dim3(kM2Threads128, 1u, 1u),
            0u, s,
            a_f32, chunk_states_f32, params.ssm_state_f32,
            slab_T, n_chunks, cfg.n_heads, cfg.head_dim, cfg.d_state);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_ssd_state_scan", stream.device_id());
        }

        // Pass 3: Chunk output (intra-chunk causal SSD + inter-chunk C @ H_in + D * x)
        hipLaunchKernelGGL(
            k_mamba2_ssd_chunk_output,
            dim3(cfg.n_heads, n_chunks, 1u),
            dim3(kM2Threads256, 1u, 1u),
            0u, s,
            conv_out_f32, dt_f32, a_f32, params.D_f32, chunk_states_f32, y_pre_f32,
            slab_T, cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.n_groups,
            d_inner, conv_dim);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_ssd_chunk_output", stream.device_id());
        }

        // Pass 4: Post-SSM gated GroupRMSNorm -> FP16
        hipLaunchKernelGGL(
            k_mamba2_gated_group_rmsnorm,
            dim3(cfg.n_groups, slab_T, 1u),
            dim3(kM2Threads256, 1u, 1u),
            0u, s,
            y_pre_f32, slab_proj, params.norm_w_f32, slab_out,
            slab_T, d_inner, proj_dim, cfg.n_groups, cfg.rms_eps,
            cfg.norm_before_gate ? 1u : 0u);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_mamba2_gated_group_rmsnorm_prefill", stream.device_id());
        }
    }

    return core::Status::Ok();
}

core::Status hip_launch_mamba2_commit_tail(
    const runtime::HipStream& stream,
    const Mamba2CommitTailParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const auto&       cfg      = params.cfg;
    const uint32_t    d_inner  = cfg.d_inner();
    const uint32_t    conv_dim = cfg.conv_dim();
    auto*             conv_out = static_cast<float*>(params.scratch);
    const hipStream_t s        = stream.native_handle();

    const uint32_t conv_grid_x = (conv_dim + kM2Threads256 - 1u) / kM2Threads256;
    hipLaunchKernelGGL(
        k_mamba2_conv1d_commit_tail,
        dim3(conv_grid_x, 1u, 1u),
        dim3(kM2Threads256, 1u, 1u),
        0u, s,
        params.spec_tail_conv_f16, params.accepted_slots_dev,
        params.conv_w_f32, params.conv_bias_f32,
        params.conv_state_f32, conv_out,
        params.n_accepted, conv_dim, cfg.d_conv);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_mamba2_conv1d_commit_tail", stream.device_id());
    }

    const uint32_t p_blocks   = (cfg.head_dim + kM2Waves4 - 1u) / kM2Waves4;
    const uint32_t ssm_grid_x = cfg.n_heads * p_blocks;
    hipLaunchKernelGGL(
        k_mamba2_ssm_scan_commit_tail,
        dim3(ssm_grid_x, 1u, 1u),
        dim3(kM2Threads128, 1u, 1u),
        0u, s,
        params.spec_tail_dt_f16, params.accepted_slots_dev,
        conv_out, params.A_f32, params.dt_bias_f32,
        params.ssm_state_f32,
        params.n_accepted, cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.n_groups,
        d_inner, conv_dim);
    err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_mamba2_ssm_scan_commit_tail", stream.device_id());
    }
    return core::Status::Ok();
}

core::Status hip_preload_mamba2_module(const runtime::HipStream& stream) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_mamba2_preload_noop,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0u, stream.native_handle());
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_mamba2_preload_noop", stream.device_id());
    }
    return core::Status::Ok();
}

} // namespace valinor::engine::kernels::detail
