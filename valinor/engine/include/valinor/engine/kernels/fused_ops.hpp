#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstdint>

namespace valinor::engine::kernels {

// ---------------------------------------------------------------------------
// k_m_turn — Single-Launch Fused Layer Boundary (ADR-0004, ADR-0006)
//
// Per token t in [0, T):
//   1. If delta_f32 != nullptr:
//        if post_norm_w_f32 != nullptr:
//          residual[t] += RMSNorm(delta[t], post_norm_w_f32, rms_eps)
//        else:
//          residual[t] += delta[t]
//   2. Tap capture (do_tap = step_params_dev ? (step_params_dev->capture_taps != 0) : capture_taps):
//        if do_tap && tap_out_f16 != nullptr: tap_out_f16[t] = fp16(residual[t])
//        if do_tap && tap_out_f32 != nullptr: tap_out_f32[t] = residual[t]
//   3. Pre-norm + compact FP16 emission (if norm_out_f16 != nullptr):
//        if pre_norm_w_f32 != nullptr:
//          norm_out_f16[t] = fp16(RMSNorm(residual[t], pre_norm_w_f32, rms_eps))
//        else:
//          norm_out_f16[t] = fp16(residual[t])
// ---------------------------------------------------------------------------
struct MTurnParams {
    float*                     residual_f32     = nullptr; // [T, H] FP32 (in/out when delta != nullptr)
    const float*               delta_f32        = nullptr; // Optional [T, H] FP32 (nullptr on layer 0 pre-norm)
    const float*               post_norm_w_f32  = nullptr; // Optional [H] FP32 (e.g. Muse post_attention_norm / post_ffw_norm)
    void*                      tap_out_f16      = nullptr; // Optional [T, H] FP16 drafter tap output
    float*                     tap_out_f32      = nullptr; // Optional [T, H] FP32 drafter tap output
    const float*               pre_norm_w_f32   = nullptr; // Optional [H] FP32 (e.g. ffn_norm / attn_norm / output_norm)
    void*                      norm_out_f16     = nullptr; // Optional [T, H] FP16 output ready for QuantTrait<Q> GEMM
    const runtime::StepParams* step_params_dev  = nullptr; // Optional: reads capture_taps dynamically (static HIP Graph)
    uint32_t                   T                = 0;
    uint32_t                   H                = 0;
    float                      rms_eps          = 1e-6f;
    bool                       capture_taps     = false;   // Used when step_params_dev == nullptr
};

[[nodiscard]] core::Status launch_m_turn(
    const runtime::HipStream& stream,
    const MTurnParams& params);

// Convenience wrapper: out_f16[t] = fp16(RMSNorm(x_f32[t], norm_w_f32, rms_eps)).
[[nodiscard]] core::Status launch_rmsnorm_f32_to_f16(
    const runtime::HipStream& stream,
    const float* x_f32,
    const float* norm_w_f32,
    void* out_f16,
    uint32_t T,
    uint32_t H,
    float rms_eps = 1e-6f);

// Logit epilogue: for each element x in [T, vocab_local]:
//   x = logit_scale * x;
//   if (softcap > 0.0f) x = softcap * tanhf(x / softcap);
[[nodiscard]] core::Status launch_logit_scale_softcap(
    const runtime::HipStream& stream,
    float* logits_f32,
    uint32_t T,
    uint32_t vocab_local,
    float logit_scale = 1.0f,
    float softcap = 0.0f);

// ---------------------------------------------------------------------------
// k_qkv_prep — 1-Launch Fused Q/K RMSNorm + RoPE + Split-Scale Planar Paged KV Write
// ---------------------------------------------------------------------------
enum class RopeMode : uint8_t {
    NeoX        = 0, // Split-half: (i, i + rope_dim / 2)
    Interleaved = 1, // Adjacent pairs: (2i, 2i + 1)
};

struct QkvPrepParams {
    const void*                q_in_f16        = nullptr; // [T, n_head_q, head_dim] FP16 (may alias q_out_f16)
    const void*                k_in_f16        = nullptr; // [T, n_head_kv, head_dim] FP16
    const void*                v_in_f16        = nullptr; // [T, n_head_kv, head_dim] FP16
    void*                      q_out_f16       = nullptr; // [T, n_head_q, head_dim] FP16
    void*                      k_pool          = nullptr; // Paged K pool (k_dtype)
    void*                      v_pool          = nullptr; // Paged V pool (v_dtype)
    const float*               q_norm_w_f32    = nullptr; // Optional [head_dim] FP32 per-head Q RMSNorm
    const float*               k_norm_w_f32    = nullptr; // Optional [head_dim] FP32 per-head K RMSNorm
    const runtime::StepParams* step_params_dev = nullptr; // Optional: reads pos, kv_block_table_dev, kv_write_slots_dev
    const int32_t*             block_table_dev = nullptr; // Fallback (or override) logical->physical block map
    const int32_t*             write_slots_dev = nullptr; // Optional [T] KV write slots (negative slot skips KV write)
    const int32_t*             positions_dev   = nullptr; // Optional [T] explicit RoPE token positions (for DFS tree depths)
    uint32_t                   T               = 0;
    uint32_t                   n_head_q        = 0;
    uint32_t                   n_head_kv       = 0;
    uint32_t                   head_dim        = 0;       // Multiple of 32, <= 512
    uint32_t                   rope_dim        = 0;       // Even, <= head_dim (0 => head_dim)
    uint32_t                   pos_base        = 0;       // Used when step_params_dev == nullptr
    uint32_t                   swa_ring_blocks = 0;       // 0 => block_table[slot/16]; >0 => block_table[(slot/16) % swa_ring_blocks]
    float                      rms_eps         = 1e-6f;
    float                      freq_base       = 10000.0f;
    float                      freq_scale      = 1.0f;
    RopeMode                   rope_mode       = RopeMode::NeoX;
    KvDtype                    k_dtype         = KvDtype::F16;
    KvDtype                    v_dtype         = KvDtype::F16;
};

[[nodiscard]] core::Status launch_qkv_prep(
    const runtime::HipStream& stream,
    const QkvPrepParams& params);

} // namespace valinor::engine::kernels
