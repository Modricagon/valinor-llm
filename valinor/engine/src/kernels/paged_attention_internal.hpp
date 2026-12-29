#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"

namespace valinor::engine::kernels::detail {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP

[[nodiscard]] core::Status hip_launch_paged_fa2_k_f16(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_k_fp8(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_k_q8(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_k_q6(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_k_q5(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_k_q4(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_merge(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_batched_k_f16(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_batched_k_fp8(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_batched_k_q8(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_batched_k_q6(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_batched_k_q5(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_batched_k_q4(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_paged_fa2_merge_batched(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_kv_compact_tail(
    const runtime::HipStream& stream,
    const KvCompactTailParams& params);

[[nodiscard]] core::Status hip_launch_kv_compact_tail_batched(
    const runtime::HipStream& stream,
    const KvCompactTailBatchedParams& params);

[[nodiscard]] core::Status hip_launch_kv_copy_block_partial(
    const runtime::HipStream& stream,
    const KvCopyBlockPartialParams& params);

[[nodiscard]] core::Status hip_preload_paged_fa2_k_f16(const runtime::HipStream& stream);
[[nodiscard]] core::Status hip_preload_paged_fa2_k_fp8(const runtime::HipStream& stream);
[[nodiscard]] core::Status hip_preload_paged_fa2_k_q8(const runtime::HipStream& stream);
[[nodiscard]] core::Status hip_preload_paged_fa2_k_q6(const runtime::HipStream& stream);
[[nodiscard]] core::Status hip_preload_paged_fa2_k_q5(const runtime::HipStream& stream);
[[nodiscard]] core::Status hip_preload_paged_fa2_k_q4(const runtime::HipStream& stream);
[[nodiscard]] core::Status hip_preload_paged_fa2_aux(const runtime::HipStream& stream);

#endif

} // namespace valinor::engine::kernels::detail
