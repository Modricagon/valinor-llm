#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"

namespace valinor::engine::kernels::detail {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP

[[nodiscard]] core::Status hip_launch_tp_add_peer(
    const runtime::HipStream& stream,
    const TpAddPeerParams& params);

[[nodiscard]] core::Status hip_launch_apply_grammar_bitmask(
    const runtime::HipStream& stream,
    const GrammarBitmaskParams& params);

[[nodiscard]] core::Status hip_launch_apply_grammar_bitmask_batched(
    const runtime::HipStream& stream,
    const GrammarBitmaskBatchedParams& params);

[[nodiscard]] core::Status hip_launch_tp_vtopk_local(
    const runtime::HipStream& stream,
    const VTopKLocalParams& params,
    uint32_t num_blocks);

[[nodiscard]] core::Status hip_launch_tp_vtopk_merge_ranks(
    const runtime::HipStream& stream,
    const VTopKMergeRanksParams& params);

[[nodiscard]] core::Status hip_launch_gpu_dfs_reject_sample(
    const runtime::HipStream& stream,
    const DfsSampleParams& params);

[[nodiscard]] core::Status hip_launch_gpu_batch_sample(
    const runtime::HipStream& stream,
    const BatchSampleParams& params);

[[nodiscard]] core::Status hip_preload_tp_sampler_module(const runtime::HipStream& stream);

#endif

} // namespace valinor::engine::kernels::detail
