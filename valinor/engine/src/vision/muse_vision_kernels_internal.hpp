#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <cstdint>

namespace valinor::engine::vision::detail {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP

[[nodiscard]] core::Status hip_vision_patch_embed_f32(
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
    uint32_t hidden_size);

[[nodiscard]] core::Status hip_vision_layernorm_f32(
    const runtime::HipStream& stream,
    const float* x_f32,
    const float* w_f32,
    const float* b_f32,
    float* out_f32,
    void* out_f16,
    const uint32_t* scatter_idx_u32,
    uint32_t n_tokens,
    uint32_t hidden_size,
    float eps);

[[nodiscard]] core::Status hip_vision_add_bias_f16(
    const runtime::HipStream& stream,
    void* y_f16,
    const float* bias_f32,
    uint32_t n_tokens,
    uint32_t dim);

[[nodiscard]] core::Status hip_vision_rope2d_f16(
    const runtime::HipStream& stream,
    void* qk_f16,
    const uint32_t* pos_x_u32,
    const uint32_t* pos_y_u32,
    uint32_t n_tokens,
    uint32_t n_heads,
    uint32_t head_dim,
    float theta_base);

[[nodiscard]] core::Status hip_vision_attn_f16(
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
    uint32_t head_dim);

[[nodiscard]] core::Status hip_vision_bias_gelu_f16(
    const runtime::HipStream& stream,
    void* x_f16,
    const float* bias_f32,
    uint32_t n_tokens,
    uint32_t dim);

[[nodiscard]] core::Status hip_vision_residual_add_f32(
    const runtime::HipStream& stream,
    float* residual_f32,
    const float* delta_f32,
    const float* bias_f32,
    uint32_t n_tokens,
    uint32_t dim);

[[nodiscard]] core::Status hip_vision_pixel_shuffle_f32_to_f16(
    const runtime::HipStream& stream,
    const float* in_f32,
    void* out_f16,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t merge_size,
    uint32_t hidden_size);

[[nodiscard]] core::Status hip_vision_rms_norm_noscale_f32_to_f16(
    const runtime::HipStream& stream,
    const float* in_f32,
    const float* bias_f32,
    void* out_f16,
    uint32_t n_tokens,
    uint32_t dim,
    float eps);

#endif // VALINOR_HAS_HIP

} // namespace valinor::engine::vision::detail
