#include "valinor/engine/blocks/norm_block.hpp"

namespace valinor::engine::blocks {

core::Status NormBlock::validate() const {
    if (cfg_.hidden_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NormBlock: hidden_size must be > 0");
    }
    if (cfg_.rms_eps <= 0.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NormBlock: rms_eps must be > 0");
    }
    return core::Status::Ok();
}

core::Status NormBlock::forward_m_turn(
    const runtime::HipStream& stream,
    float* residual_f32,
    const float* delta_f32,
    void* norm_out_f16,
    uint32_t T,
    const runtime::StepParams* step_params_dev,
    void* tap_out_f16,
    float* tap_out_f32,
    bool capture_taps_fallback,
    bool normalize_residual_in_place,
    const float* delta_peer_f32,
    bool peer_first_order,
    const uint64_t* wait_signal_dev,
    uint32_t wait_phase_id,
    const void* delta_peer_f16,
    const int8_t* delta_local_q8,
    const uint16_t* delta_local_q8_scales,
    const int8_t* delta_peer_q8,
    const uint16_t* delta_peer_q8_scales,
    bool local_delta_is_f16,
    uint8_t* x_fp8_out,
    float* sx_tok_out) const {
    if (auto st = validate(); !st.ok()) {
        return st;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }

    kernels::MTurnParams p{};
    p.residual_f32                = residual_f32;
    p.delta_f32                   = delta_f32;
    p.delta_peer_f32              = delta_peer_f32;
    p.delta_peer_f16              = delta_peer_f16;
    p.delta_local_q8              = delta_local_q8;
    p.delta_local_q8_scales       = delta_local_q8_scales;
    p.delta_peer_q8               = delta_peer_q8;
    p.delta_peer_q8_scales        = delta_peer_q8_scales;
    p.post_norm_w_f32             = cfg_.post_norm_w_f32;
    p.tap_out_f16                 = tap_out_f16;
    p.tap_out_f32                 = tap_out_f32;
    p.pre_norm_w_f32              = cfg_.pre_norm_w_f32;
    p.norm_out_f16                = norm_out_f16;
    p.step_params_dev             = step_params_dev;
    p.T                           = T;
    p.H                           = cfg_.hidden_size;
    p.rms_eps                     = cfg_.rms_eps;
    p.capture_taps                = capture_taps_fallback;
    p.normalize_residual_in_place = normalize_residual_in_place;
    p.peer_first_order            = peer_first_order;
    p.local_delta_is_f16          = local_delta_is_f16;
    p.wait_signal_dev             = wait_signal_dev;
    p.wait_phase_id               = wait_phase_id;
    p.x_fp8_out                   = x_fp8_out;
    p.sx_tok_out                  = sx_tok_out;
    return kernels::launch_m_turn(stream, p);
}

core::Status NormBlock::forward_rmsnorm_to_f16(
    const runtime::HipStream& stream,
    const float* x_f32,
    void* out_f16,
    uint32_t T) const {
    if (auto st = validate(); !st.ok()) {
        return st;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    return kernels::launch_rmsnorm_f32_to_f16(
        stream, x_f32, cfg_.pre_norm_w_f32, out_f16, T, cfg_.hidden_size, cfg_.rms_eps);
}

} // namespace valinor::engine::blocks
