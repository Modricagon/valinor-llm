#include "valinor/engine/kernels/fused_ops.hpp"
#include "fused_ops_internal.hpp"

namespace valinor::engine::kernels {

core::Status launch_m_turn(
    const runtime::HipStream& stream,
    const MTurnParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_m_turn: invalid HipStream");
    }
    if (params.T == 0u || params.H == 0u) {
        return core::Status::Ok();
    }
    if (params.residual_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_m_turn: residual_f32 is null");
    }
    return detail::hip_launch_m_turn(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_m_turn requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_rmsnorm_f32_to_f16(
    const runtime::HipStream& stream,
    const float* x_f32,
    const float* norm_w_f32,
    void* out_f16,
    uint32_t T,
    uint32_t H,
    float rms_eps) {
    MTurnParams p{};
    p.residual_f32   = const_cast<float*>(x_f32);
    p.delta_f32      = nullptr;
    p.pre_norm_w_f32 = norm_w_f32;
    p.norm_out_f16   = out_f16;
    p.T              = T;
    p.H              = H;
    p.rms_eps        = rms_eps;
    p.capture_taps   = false;
    return launch_m_turn(stream, p);
}

core::Status launch_logit_scale_softcap(
    const runtime::HipStream& stream,
    float* logits_f32,
    uint32_t T,
    uint32_t vocab_local,
    float logit_scale,
    float softcap) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_logit_scale_softcap: invalid HipStream");
    }
    if (T == 0u || vocab_local == 0u) {
        return core::Status::Ok();
    }
    if (logits_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_logit_scale_softcap: logits_f32 is null");
    }
    return detail::hip_launch_logit_scale_softcap(stream, logits_f32, T, vocab_local, logit_scale, softcap);
#else
    (void)stream;
    (void)logits_f32;
    (void)T;
    (void)vocab_local;
    (void)logit_scale;
    (void)softcap;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_logit_scale_softcap requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_qkv_prep(
    const runtime::HipStream& stream,
    const QkvPrepParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: invalid HipStream");
    }
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    if (params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kKvSubBlock) != 0u || params.head_dim > 512u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: invalid head geometry");
    }
    if (!is_valid_kv_dtype(params.k_dtype) || !is_valid_kv_dtype(params.v_dtype)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: invalid K/V dtype");
    }
    const uint32_t rdim = (params.rope_dim == 0u) ? params.head_dim : params.rope_dim;
    if (rdim > params.head_dim || (rdim & 1u) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: invalid rope_dim");
    }
    if (params.n_head_q > 0u && (params.q_in_f16 == nullptr || params.q_out_f16 == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: null Q tensor pointer");
    }
    if (params.k_in_f16 == nullptr || params.v_in_f16 == nullptr ||
        params.k_pool == nullptr || params.v_pool == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: null KV tensor or KV pool pointer");
    }
    if (params.step_params_dev == nullptr && params.block_table_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: missing block_table");
    }
    return detail::hip_launch_qkv_prep(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_qkv_prep requires VALINOR_ENABLE_HIP=ON");
#endif
}

} // namespace valinor::engine::kernels
