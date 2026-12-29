#include "paged_attention_common.cuh"

namespace valinor::engine::kernels::detail {

core::Status hip_launch_paged_fa2_k_fp8(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params,
    uint32_t num_splits) {
    return fa2_dev::dispatch_fa2_for_k<KvDtype::Fp8>(stream, params, num_splits);
}

core::Status hip_launch_paged_fa2_batched_k_fp8(
    const runtime::HipStream& stream,
    const PagedAttentionBatchedParams& params,
    uint32_t num_splits) {
    return fa2_dev::dispatch_fa2_batched_for_k<KvDtype::Fp8>(stream, params, num_splits);
}

core::Status hip_preload_paged_fa2_k_fp8(const runtime::HipStream& stream) {
    return fa2_dev::preload_fa2_for_k<KvDtype::Fp8>(stream);
}

} // namespace valinor::engine::kernels::detail
