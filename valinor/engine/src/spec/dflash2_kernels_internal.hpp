#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"

#include <cstdint>

namespace valinor::engine::spec::detail {

[[nodiscard]] core::Status hip_launch_dflash2_concat_taps(
    const runtime::HipStream& stream,
    const uint16_t* const* tap_ptrs_dev,
    const int32_t* src_slots_dev,
    uint16_t* out_concat_f16,
    uint32_t n_taps,
    uint32_t n_tokens,
    uint32_t H,
    uint32_t token_offset = 0u,
    const runtime::StepParams* step_params_dev = nullptr,
    uint32_t col_start = 0u,
    uint32_t col_count = 0u);

[[nodiscard]] core::Status hip_launch_dflash2_assemble_block_tokens(
    const runtime::HipStream& stream,
    int32_t* block_tokens_dev,
    const runtime::StepParams* step_params_dev,
    int32_t anchor_fallback,
    int32_t mask_token_id,
    uint32_t B);

[[nodiscard]] core::Status hip_launch_dflash2_dyn_conv(
    const runtime::HipStream& stream,
    const DFlash2DynConvParams& params);

[[nodiscard]] core::Status hip_launch_dflash2_selector_score(
    const runtime::HipStream& stream,
    const DFlash2SelectorScoreParams& params);

[[nodiscard]] core::Status hip_launch_dflash2_publish_ready(
    const runtime::HipStream& stream,
    runtime::CoherentMailbox* mailbox_dev,
    const runtime::StepParams* step_params_dev,
    uint64_t step_seq_fallback);

[[nodiscard]] core::Status hip_preload_dflash2_module(const runtime::HipStream& stream);

} // namespace valinor::engine::spec::detail
