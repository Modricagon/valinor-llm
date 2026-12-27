#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"

namespace valinor::engine::kernels::detail {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP

[[nodiscard]] core::Status hip_launch_m_turn(
    const runtime::HipStream& stream,
    const MTurnParams& params);

[[nodiscard]] core::Status hip_launch_logit_scale_softcap(
    const runtime::HipStream& stream,
    float* logits_f32,
    uint32_t T,
    uint32_t vocab_local,
    float logit_scale,
    float softcap);

[[nodiscard]] core::Status hip_launch_qkv_prep(
    const runtime::HipStream& stream,
    const QkvPrepParams& params);

#endif

} // namespace valinor::engine::kernels::detail
