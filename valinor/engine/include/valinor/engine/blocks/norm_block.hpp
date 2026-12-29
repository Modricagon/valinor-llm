#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstdint>

namespace valinor::engine::blocks {

// ---------------------------------------------------------------------------
// NormBlock — Composable Fused Layer-Boundary Residual + Norm + Tap Primitive
//   Wraps kernels::launch_m_turn & kernels::launch_rmsnorm_f32_to_f16 (ADR-0004, ADR-0008).
// ---------------------------------------------------------------------------
struct NormBlockConfig {
    const float* post_norm_w_f32 = nullptr; // Optional [H] post-sublayer norm (e.g. post_attention_norm / post_ffw_norm)
    const float* pre_norm_w_f32  = nullptr; // Optional [H] next-sublayer pre-norm (e.g. ffn_norm / attn_norm / output_norm)
    uint32_t     hidden_size     = 0;
    float        rms_eps         = 1e-5f;
};

class NormBlock {
public:
    NormBlock() noexcept = default;
    explicit NormBlock(const NormBlockConfig& cfg) noexcept : cfg_(cfg) {}

    [[nodiscard]] core::Status validate() const;

    // Fused M-turn:
    //   residual += RMSNorm(delta, post_norm_w) (or delta if post_norm_w == nullptr)
    //   optional drafter tap governed by StepParams.capture_taps (or capture_taps_fallback)
    //   norm_out_f16 = fp16(RMSNorm(residual, pre_norm_w))
    [[nodiscard]] core::Status forward_m_turn(
        const runtime::HipStream& stream,
        float* residual_f32,
        const float* delta_f32,
        void* norm_out_f16,
        uint32_t T,
        const runtime::StepParams* step_params_dev = nullptr,
        void* tap_out_f16 = nullptr,
        float* tap_out_f32 = nullptr,
        bool capture_taps_fallback = false,
        bool normalize_residual_in_place = false,
        const float* delta_peer_f32 = nullptr,
        bool peer_first_order = false,
        const uint64_t* wait_signal_dev = nullptr,
        uint32_t wait_phase_id = 0u,
        const void* delta_peer_f16 = nullptr,
        const int8_t* delta_local_q8 = nullptr,
        const uint16_t* delta_local_q8_scales = nullptr,
        const int8_t* delta_peer_q8 = nullptr,
        const uint16_t* delta_peer_q8_scales = nullptr,
        bool local_delta_is_f16 = false,
        uint8_t* x_fp8_out = nullptr,
        float* sx_tok_out = nullptr) const;

    // Standalone FP32 -> FP16 RMSNorm using pre_norm_w_f32.
    [[nodiscard]] core::Status forward_rmsnorm_to_f16(
        const runtime::HipStream& stream,
        const float* x_f32,
        void* out_f16,
        uint32_t T) const;

    [[nodiscard]] const NormBlockConfig& config() const noexcept { return cfg_; }

private:
    NormBlockConfig cfg_{};
};

} // namespace valinor::engine::blocks
