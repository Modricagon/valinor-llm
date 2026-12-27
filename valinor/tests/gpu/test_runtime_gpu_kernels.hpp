#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstdint>

namespace valinor::test::gpu {

[[nodiscard]] core::Status launch_step_params_transform(
    const engine::runtime::StepParams* params_dev,
    const float* in_dev,
    float* out_dev,
    uint32_t count,
    const engine::runtime::HipStream& stream);

[[nodiscard]] core::Status launch_step_params_publish_mailbox(
    const engine::runtime::StepParams* params_dev,
    const engine::runtime::HipStream& stream);

[[nodiscard]] core::Status launch_compute_shard_partial_f32(
    const float* x_dev,
    uint32_t shard_start,
    uint32_t shard_end,
    uint32_t out_dim,
    float* partial_out_dev,
    const engine::runtime::HipStream& stream);

[[nodiscard]] core::Status launch_compute_shard_partial_f16(
    const float* x_dev,
    uint32_t shard_start,
    uint32_t shard_end,
    uint32_t out_dim,
    uint16_t* partial_out_dev,
    const engine::runtime::HipStream& stream);

} // namespace valinor::test::gpu
