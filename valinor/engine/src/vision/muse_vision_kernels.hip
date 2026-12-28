#include "vision/muse_vision_kernels_internal.hpp"
#include "kernels/kv_device_helpers.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native vision kernels require Wave32 (ADR-0003)");
#endif

namespace valinor::engine::vision::detail {

namespace {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kVisThreads = 256u;
constexpr uint32_t kVisWaves   = kVisThreads / 32u;

__device__ __forceinline__ float vis_block256_sum(float val, float* s_wave) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float    wsum    = wave32_sum(val);
    if (lane == 0u) {
        s_wave[wave_id] = wsum;
    }
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kVisWaves; ++w) {
        total += s_wave[w];
    }
    __syncthreads();
    return total;
}

// 1. 2D Patch Conv + Pos Embed + Window Permutation -> out_win_f32[win_idx, D]
__launch_bounds__(kVisThreads)
__global__ void k_vision_patch_embed_f32(
    const float* __restrict__ img_chw_f32,
    const float* __restrict__ patch_w_f32,
    const float* __restrict__ patch_b_f32,
    const float* __restrict__ pos_emb_f32,
    const uint32_t* __restrict__ window_index_u32,
    float* __restrict__ out_win_f32,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t patch_size,
    uint32_t hidden_size) {
    const uint32_t win_idx  = blockIdx.x;
    const uint32_t orig_idx = (window_index_u32 != nullptr) ? window_index_u32[win_idx] : win_idx;
    const uint32_t ph       = orig_idx / grid_w;
    const uint32_t pw       = orig_idx % grid_w;
    const uint32_t img_h    = grid_h * patch_size;
    const uint32_t img_w    = grid_w * patch_size;
    const size_t   plane    = static_cast<size_t>(img_h) * static_cast<size_t>(img_w);
    const size_t   k_stride = static_cast<size_t>(3u) * patch_size * patch_size;
    const uint32_t y0       = ph * patch_size;
    const uint32_t x0       = pw * patch_size;

    for (uint32_t d = threadIdx.x; d < hidden_size; d += kVisThreads) {
        const float* w_d = patch_w_f32 + static_cast<size_t>(d) * k_stride;
        float acc = (patch_b_f32 != nullptr) ? patch_b_f32[d] : 0.0f;
        for (uint32_t c = 0u; c < 3u; ++c) {
            const float* img_c = img_chw_f32 + static_cast<size_t>(c) * plane;
            const float* w_c   = w_d + static_cast<size_t>(c) * patch_size * patch_size;
            for (uint32_t ky = 0u; ky < patch_size; ++ky) {
                const float* img_row = img_c + static_cast<size_t>(y0 + ky) * img_w + x0;
                const float* w_row   = w_c + static_cast<size_t>(ky) * patch_size;
                for (uint32_t kx = 0u; kx < patch_size; ++kx) {
                    acc = fmaf(img_row[kx], w_row[kx], acc);
                }
            }
        }
        if (pos_emb_f32 != nullptr) {
            acc += pos_emb_f32[static_cast<size_t>(orig_idx) * hidden_size + d];
        }
        out_win_f32[static_cast<size_t>(win_idx) * hidden_size + d] = acc;
    }
}

// 2. LayerNorm (mean + variance) -> FP32 and/or FP16 with optional scatter un-permute
__launch_bounds__(kVisThreads)
__global__ void k_vision_layernorm_f32(
    const float* __restrict__ x_f32,
    const float* __restrict__ w_f32,
    const float* __restrict__ b_f32,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    const uint32_t* __restrict__ scatter_idx_u32,
    uint32_t hidden_size,
    float eps) {
    __shared__ float s_wave[kVisWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t dst_t   = (scatter_idx_u32 != nullptr) ? scatter_idx_u32[t] : t;
    const uint32_t tid     = threadIdx.x;
    const float*   src_row = x_f32 + static_cast<size_t>(t) * hidden_size;
    const float    inv_h   = 1.0f / static_cast<float>(hidden_size);

    float sum = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += kVisThreads) {
        sum += src_row[d];
    }
    const float mean = vis_block256_sum(sum, s_wave) * inv_h;

    float var_sum = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += kVisThreads) {
        const float diff = src_row[d] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block256_sum(var_sum, s_wave) * inv_h + eps);

    const size_t dst_off = static_cast<size_t>(dst_t) * hidden_size;
    for (uint32_t d = tid; d < hidden_size; d += kVisThreads) {
        float y = (src_row[d] - mean) * inv_std;
        if (w_f32 != nullptr) y *= w_f32[d];
        if (b_f32 != nullptr) y += b_f32[d];
        if (out_f32 != nullptr) {
            out_f32[dst_off + d] = y;
        }
        if (out_f16 != nullptr) {
            out_f16[dst_off + d] = kv_f32_to_u16_f16(y);
        }
    }
}

// 3. In-place FP16 row-wise bias addition
__launch_bounds__(kVisThreads)
__global__ void k_vision_add_bias_f16(
    uint16_t* __restrict__ y_f16,
    const float* __restrict__ bias_f32,
    uint64_t total_elems,
    uint32_t dim) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kVisThreads + threadIdx.x;
    if (idx < total_elems) {
        const uint32_t d = static_cast<uint32_t>(idx % dim);
        const float    v = kv_u16_f16_to_f32(y_f16[idx]) + bias_f32[d];
        y_f16[idx]       = kv_f32_to_u16_f16(v);
    }
}

// 4. 2D Axial Interleaved RoPE (1 Wave32 per (token, head), zero spill):
//    dims [0 .. head_dim/2 - 1]     = (head_dim/4) interleaved pairs (2k, 2k+1) rotated by pos_x
//    dims [head_dim/2 .. head_dim-1] = (head_dim/4) interleaved pairs (2k, 2k+1) rotated by pos_y
__launch_bounds__(32)
__global__ void k_vision_rope2d_f16(
    uint16_t* __restrict__ qk_f16,
    const uint32_t* __restrict__ pos_x_u32,
    const uint32_t* __restrict__ pos_y_u32,
    uint32_t n_heads,
    uint32_t head_dim,
    float log_theta_base) {
    const uint32_t h    = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t lane = threadIdx.x;

    const uint32_t spatial_dim = head_dim >> 1u; // e.g. 48 for head_dim=96 (24 pairs per axis)
    const uint32_t half_sp     = spatial_dim >> 1u; // e.g. 24 pairs per axis
    const float    inv_sp      = -2.0f / static_cast<float>(spatial_dim);
    const float    px          = static_cast<float>(pos_x_u32[t]);
    const float    py          = static_cast<float>(pos_y_u32[t]);
    const size_t   base        = (static_cast<size_t>(t) * n_heads + h) * head_dim;

    for (uint32_t j = lane; j < spatial_dim; j += 32u) {
        const bool     is_y     = (j >= half_sp);
        const uint32_t k        = is_y ? (j - half_sp) : j;
        const float    inv_freq = expf(static_cast<float>(k) * inv_sp * log_theta_base);
        const float    angle    = (is_y ? py : px) * inv_freq;
        float          s        = 0.0f;
        float          c        = 0.0f;
        sincosf(angle, &s, &c);

        const uint32_t d0 = j << 1u;
        const float x0 = kv_u16_f16_to_f32(qk_f16[base + d0]);
        const float x1 = kv_u16_f16_to_f32(qk_f16[base + d0 + 1u]);
        qk_f16[base + d0]      = kv_f32_to_u16_f16(x0 * c - x1 * s);
        qk_f16[base + d0 + 1u] = kv_f32_to_u16_f16(x1 * c + x0 * s);
    }
}

// 5. Non-causal Windowed/Full ViT Online-Softmax Attention (1 Wave32 per (token, head), 0 VGPR spill)
__launch_bounds__(32)
__global__ void k_vision_attn_f16(
    const uint16_t* __restrict__ q_f16,
    const uint16_t* __restrict__ k_f16,
    const uint16_t* __restrict__ v_f16,
    uint16_t* __restrict__ out_f16,
    const uint32_t* __restrict__ tok_win_start_u32,
    const uint32_t* __restrict__ tok_win_end_u32,
    uint32_t full_attention_u32,
    uint32_t n_tokens,
    uint32_t n_heads,
    uint32_t head_dim,
    float scale) {
    __shared__ float s_q[256];
    __shared__ float s_o[256];

    const uint32_t h    = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t lane = threadIdx.x;

    const size_t q_base = (static_cast<size_t>(t) * n_heads + h) * head_dim;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        s_q[d] = kv_u16_f16_to_f32(q_f16[q_base + d]);
        s_o[d] = 0.0f;
    }

    const uint32_t j_begin = (full_attention_u32 != 0u || tok_win_start_u32 == nullptr) ? 0u : tok_win_start_u32[t];
    const uint32_t j_end   = (full_attention_u32 != 0u || tok_win_end_u32 == nullptr) ? n_tokens : tok_win_end_u32[t];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const size_t head_stride = static_cast<size_t>(n_heads) * head_dim;

    for (uint32_t j = j_begin; j < j_end; ++j) {
        const size_t kv_base = static_cast<size_t>(j) * head_stride + static_cast<size_t>(h) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            dot = fmaf(s_q[d], kv_u16_f16_to_f32(k_f16[kv_base + d]), dot);
        }
        const float score = wave32_sum(dot) * scale;
        const float m_new = (score > m_max) ? score : m_max;
        const float alpha = expf(m_max - m_new);
        const float p     = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            s_o[d] = fmaf(s_o[d], alpha, p * kv_u16_f16_to_f32(v_f16[kv_base + d]));
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        out_f16[q_base + d] = kv_f32_to_u16_f16(s_o[d] * inv_l);
    }
}

// 6. Optional bias + exact erf GELU in-place on FP16 tensor
__launch_bounds__(kVisThreads)
__global__ void k_vision_bias_gelu_f16(
    uint16_t* __restrict__ x_f16,
    const float* __restrict__ bias_f32,
    uint64_t total_elems,
    uint32_t dim) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kVisThreads + threadIdx.x;
    if (idx < total_elems) {
        float v = kv_u16_f16_to_f32(x_f16[idx]);
        if (bias_f32 != nullptr) {
            v += bias_f32[static_cast<uint32_t>(idx % dim)];
        }
        const float g = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
        x_f16[idx]    = kv_f32_to_u16_f16(g);
    }
}

// 7. FP32 residual addition with optional FP32 row bias
__launch_bounds__(kVisThreads)
__global__ void k_vision_residual_add_f32(
    float* __restrict__ residual_f32,
    const float* __restrict__ delta_f32,
    const float* __restrict__ bias_f32,
    uint64_t total_elems,
    uint32_t dim) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kVisThreads + threadIdx.x;
    if (idx < total_elems) {
        float d = delta_f32[idx];
        if (bias_f32 != nullptr) {
            d += bias_f32[static_cast<uint32_t>(idx % dim)];
        }
        residual_f32[idx] += d;
    }
}

// 8. Muse-1.5 2x2 Spatial Pixel Shuffle with (m^2, D) -> (D, m^2) channel-major transpose
__launch_bounds__(kVisThreads)
__global__ void k_vision_pixel_shuffle_f32_to_f16(
    const float* __restrict__ in_f32,
    uint16_t* __restrict__ out_f16,
    uint32_t grid_w,
    uint32_t merged_w,
    uint32_t merge_size,
    uint32_t hidden_size) {
    const uint32_t mb     = blockIdx.x;
    const uint32_t bh     = mb / merged_w;
    const uint32_t bw     = mb % merged_w;
    const uint32_t m2     = merge_size * merge_size;
    const uint32_t out_d  = hidden_size * m2;
    const size_t   dst_b  = static_cast<size_t>(mb) * out_d;

    for (uint32_t i = threadIdx.x; i < out_d; i += kVisThreads) {
        const uint32_t c  = i / m2;
        const uint32_t s  = i % m2;
        const uint32_t dr = s / merge_size;
        const uint32_t dc = s % merge_size;
        const uint32_t ph = bh * merge_size + dr;
        const uint32_t pw = bw * merge_size + dc;
        const float    v  = in_f32[static_cast<size_t>(ph * grid_w + pw) * hidden_size + c];
        out_f16[dst_b + i] = kv_f32_to_u16_f16(v);
    }
}

// 9. Muse-1.5 perception_emb_norm: weightless RMSNorm (FP32 -> FP16)
__launch_bounds__(kVisThreads)
__global__ void k_vision_rms_norm_noscale_f32_to_f16(
    const float* __restrict__ in_f32,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_f16,
    uint32_t dim,
    float eps) {
    __shared__ float s_wave[kVisWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const size_t   row_off = static_cast<size_t>(t) * dim;
    const float    inv_d   = 1.0f / static_cast<float>(dim);

    float ss = 0.0f;
    for (uint32_t d = tid; d < dim; d += kVisThreads) {
        float x = in_f32[row_off + d];
        if (bias_f32 != nullptr) x += bias_f32[d];
        ss = fmaf(x, x, ss);
    }
    const float inv_rms = rsqrtf(vis_block256_sum(ss, s_wave) * inv_d + eps);
    for (uint32_t d = tid; d < dim; d += kVisThreads) {
        float x = in_f32[row_off + d];
        if (bias_f32 != nullptr) x += bias_f32[d];
        out_f16[row_off + d] = kv_f32_to_u16_f16(x * inv_rms);
    }
}

core::Status check_vis_launch(const char* name) {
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

core::Status hip_vision_patch_embed_f32(
    const runtime::HipStream& stream,
    const float* img_chw_f32,
    const float* patch_w_f32,
    const float* patch_b_f32,
    const float* pos_emb_f32,
    const uint32_t* window_index_u32,
    float* out_win_f32,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t patch_size,
    uint32_t hidden_size) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    const uint32_t n_patches = grid_h * grid_w;
    hipLaunchKernelGGL(
        k_vision_patch_embed_f32,
        dim3(n_patches, 1u, 1u),
        dim3(kVisThreads, 1u, 1u),
        0,
        stream.native_handle(),
        img_chw_f32, patch_w_f32, patch_b_f32, pos_emb_f32, window_index_u32,
        out_win_f32, grid_h, grid_w, patch_size, hidden_size);
    return check_vis_launch("k_vision_patch_embed_f32");
}

core::Status hip_vision_layernorm_f32(
    const runtime::HipStream& stream,
    const float* x_f32,
    const float* w_f32,
    const float* b_f32,
    float* out_f32,
    void* out_f16,
    const uint32_t* scatter_idx_u32,
    uint32_t n_tokens,
    uint32_t hidden_size,
    float eps) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    hipLaunchKernelGGL(
        k_vision_layernorm_f32,
        dim3(n_tokens, 1u, 1u),
        dim3(kVisThreads, 1u, 1u),
        0,
        stream.native_handle(),
        x_f32, w_f32, b_f32, out_f32, static_cast<uint16_t*>(out_f16),
        scatter_idx_u32, hidden_size, eps);
    return check_vis_launch("k_vision_layernorm_f32");
}

core::Status hip_vision_add_bias_f16(
    const runtime::HipStream& stream,
    void* y_f16,
    const float* bias_f32,
    uint32_t n_tokens,
    uint32_t dim) {
    if (bias_f32 == nullptr || n_tokens == 0u || dim == 0u) {
        return core::Status::Ok();
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    const uint64_t total = static_cast<uint64_t>(n_tokens) * dim;
    const uint32_t grid  = static_cast<uint32_t>((total + kVisThreads - 1ull) / kVisThreads);
    hipLaunchKernelGGL(
        k_vision_add_bias_f16,
        dim3(grid, 1u, 1u),
        dim3(kVisThreads, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<uint16_t*>(y_f16), bias_f32, total, dim);
    return check_vis_launch("k_vision_add_bias_f16");
}

core::Status hip_vision_rope2d_f16(
    const runtime::HipStream& stream,
    void* qk_f16,
    const uint32_t* pos_x_u32,
    const uint32_t* pos_y_u32,
    uint32_t n_tokens,
    uint32_t n_heads,
    uint32_t head_dim,
    float theta_base) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    const float log_theta = std::log(theta_base);
    hipLaunchKernelGGL(
        k_vision_rope2d_f16,
        dim3(n_heads, n_tokens, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<uint16_t*>(qk_f16), pos_x_u32, pos_y_u32, n_heads, head_dim, log_theta);
    return check_vis_launch("k_vision_rope2d_f16");
}

core::Status hip_vision_attn_f16(
    const runtime::HipStream& stream,
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    void* out_f16,
    const uint32_t* tok_win_start_u32,
    const uint32_t* tok_win_end_u32,
    bool full_attention,
    uint32_t n_tokens,
    uint32_t n_heads,
    uint32_t head_dim) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    hipLaunchKernelGGL(
        k_vision_attn_f16,
        dim3(n_heads, n_tokens, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(q_f16),
        static_cast<const uint16_t*>(k_f16),
        static_cast<const uint16_t*>(v_f16),
        static_cast<uint16_t*>(out_f16),
        tok_win_start_u32, tok_win_end_u32,
        full_attention ? 1u : 0u,
        n_tokens, n_heads, head_dim, scale);
    return check_vis_launch("k_vision_attn_f16");
}

core::Status hip_vision_bias_gelu_f16(
    const runtime::HipStream& stream,
    void* x_f16,
    const float* bias_f32,
    uint32_t n_tokens,
    uint32_t dim) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    const uint64_t total = static_cast<uint64_t>(n_tokens) * dim;
    const uint32_t grid  = static_cast<uint32_t>((total + kVisThreads - 1ull) / kVisThreads);
    hipLaunchKernelGGL(
        k_vision_bias_gelu_f16,
        dim3(grid, 1u, 1u),
        dim3(kVisThreads, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<uint16_t*>(x_f16), bias_f32, total, dim);
    return check_vis_launch("k_vision_bias_gelu_f16");
}

core::Status hip_vision_residual_add_f32(
    const runtime::HipStream& stream,
    float* residual_f32,
    const float* delta_f32,
    const float* bias_f32,
    uint32_t n_tokens,
    uint32_t dim) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    const uint64_t total = static_cast<uint64_t>(n_tokens) * dim;
    const uint32_t grid  = static_cast<uint32_t>((total + kVisThreads - 1ull) / kVisThreads);
    hipLaunchKernelGGL(
        k_vision_residual_add_f32,
        dim3(grid, 1u, 1u),
        dim3(kVisThreads, 1u, 1u),
        0,
        stream.native_handle(),
        residual_f32, delta_f32, bias_f32, total, dim);
    return check_vis_launch("k_vision_residual_add_f32");
}

core::Status hip_vision_pixel_shuffle_f32_to_f16(
    const runtime::HipStream& stream,
    const float* in_f32,
    void* out_f16,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t merge_size,
    uint32_t hidden_size) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    const uint32_t merged_h = grid_h / merge_size;
    const uint32_t merged_w = grid_w / merge_size;
    hipLaunchKernelGGL(
        k_vision_pixel_shuffle_f32_to_f16,
        dim3(merged_h * merged_w, 1u, 1u),
        dim3(kVisThreads, 1u, 1u),
        0,
        stream.native_handle(),
        in_f32, static_cast<uint16_t*>(out_f16), grid_w, merged_w, merge_size, hidden_size);
    return check_vis_launch("k_vision_pixel_shuffle_f32_to_f16");
}

core::Status hip_vision_rms_norm_noscale_f32_to_f16(
    const runtime::HipStream& stream,
    const float* in_f32,
    const float* bias_f32,
    void* out_f16,
    uint32_t n_tokens,
    uint32_t dim,
    float eps) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) return guard.status();
    hipLaunchKernelGGL(
        k_vision_rms_norm_noscale_f32_to_f16,
        dim3(n_tokens, 1u, 1u),
        dim3(kVisThreads, 1u, 1u),
        0,
        stream.native_handle(),
        in_f32, bias_f32, static_cast<uint16_t*>(out_f16), dim, eps);
    return check_vis_launch("k_vision_rms_norm_noscale_f32_to_f16");
}

} // namespace valinor::engine::vision::detail
