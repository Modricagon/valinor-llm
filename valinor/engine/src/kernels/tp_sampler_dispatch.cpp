#include "valinor/engine/kernels/tp_sampler.hpp"
#include "tp_sampler_internal.hpp"

#include <algorithm>
#include <cstdint>

namespace valinor::engine::kernels {

namespace {

constexpr uint32_t kVTopKMaxBlocks      = 64u;
constexpr uint32_t kVTopKChunkTarget    = 4096u;

inline uint64_t align_up_256_tp(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

} // namespace

uint32_t select_vtopk_num_blocks(uint32_t vocab_local) noexcept {
    if (vocab_local <= kVTopKChunkTarget) {
        return 1u;
    }
    const uint32_t blocks = (vocab_local + kVTopKChunkTarget - 1u) / kVTopKChunkTarget;
    return std::min<uint32_t>(std::max<uint32_t>(1u, blocks), kVTopKMaxBlocks);
}

size_t vtopk_local_required_scratch_bytes(uint32_t T, uint32_t vocab_local) noexcept {
    if (T == 0u || vocab_local == 0u) {
        return 0u;
    }
    const uint32_t num_blocks = select_vtopk_num_blocks(vocab_local);
    if (num_blocks <= 1u) {
        return 0u;
    }
    const uint64_t bytes =
        static_cast<uint64_t>(T) * static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(sizeof(VTopKRow));
    return static_cast<size_t>(align_up_256_tp(bytes));
}

core::Status launch_tp_add_peer(
    const runtime::HipStream& stream,
    const TpAddPeerParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_add_peer: invalid HipStream");
    }
    if (params.T == 0u || params.H == 0u) {
        return core::Status::Ok();
    }
    if (params.world_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_add_peer: world_size == 0");
    }
    if (params.peer_ptrs_dev == nullptr) {
        if (params.world_size != 2u || params.local_partial_dev == nullptr || params.peer_partial_dev == nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_tp_add_peer: requires peer_ptrs_dev or (world_size == 2 && local/peer partials)");
        }
    }
    if (params.residual_f32 == nullptr && params.out_f32 == nullptr && params.out_f16 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_add_peer: no output pointer provided");
    }
    return detail::hip_launch_tp_add_peer(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_tp_add_peer requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_apply_grammar_bitmask(
    const runtime::HipStream& stream,
    const GrammarBitmaskParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_apply_grammar_bitmask: invalid HipStream");
    }
    if (params.T == 0u || params.vocab_local == 0u) {
        return core::Status::Ok();
    }
    if (params.logits_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_apply_grammar_bitmask: logits_f32 is null");
    }
    if (params.bitmask_dev == nullptr && params.step_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_apply_grammar_bitmask: missing bitmask");
    }
    return detail::hip_launch_apply_grammar_bitmask(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_apply_grammar_bitmask requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_apply_grammar_bitmask_batched(
    const runtime::HipStream& stream,
    const GrammarBitmaskBatchedParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_apply_grammar_bitmask_batched: invalid HipStream");
    }
    if (params.B == 0u || params.vocab_local == 0u) {
        return core::Status::Ok();
    }
    if (params.B > runtime::kMaxParallelSlots) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_apply_grammar_bitmask_batched: B exceeds kMaxParallelSlots");
    }
    if (params.logits_f32 == nullptr || params.batch_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_apply_grammar_bitmask_batched: null pointer");
    }
    return detail::hip_launch_apply_grammar_bitmask_batched(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_apply_grammar_bitmask_batched requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_tp_vtopk_local(
    const runtime::HipStream& stream,
    const VTopKLocalParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_vtopk_local: invalid HipStream");
    }
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    if (params.vocab_local == 0u || params.k == 0u || params.k > kVTopKMaxK) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_vtopk_local: invalid vocab_local or k");
    }
    if (params.logits_f32 == nullptr || params.out_rows_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_vtopk_local: null pointer");
    }
    uint32_t num_blocks = select_vtopk_num_blocks(params.vocab_local);
    const size_t   req  = vtopk_local_required_scratch_bytes(params.T, params.vocab_local);
    if (req > 0u && (params.scratch == nullptr || params.scratch_bytes < req)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_vtopk_local: insufficient scratch");
    }
    // For multi-token speculative batches (T >= 8), 16 blocks/token yields 128..256 WGs
    // (3 full waves across 84 CUs for Pass 1) while STILL hitting the 256-slot single-sort
    // fast path on DFlash2 k=16 (16 * 16 = 256 <= 256)!
    if (params.T >= 8u && num_blocks > 16u) {
        num_blocks = 16u;
    }
    return detail::hip_launch_tp_vtopk_local(stream, params, num_blocks);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_tp_vtopk_local requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_tp_vtopk_merge_ranks(
    const runtime::HipStream& stream,
    const VTopKMergeRanksParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_vtopk_merge_ranks: invalid HipStream");
    }
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    if (params.world_size == 0u || params.k == 0u || params.k > kVTopKMaxK) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_vtopk_merge_ranks: invalid world_size or k");
    }
    if (params.rank_rows_dev == nullptr || params.out_rows_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_tp_vtopk_merge_ranks: null pointer");
    }
    return detail::hip_launch_tp_vtopk_merge_ranks(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_tp_vtopk_merge_ranks requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_gpu_dfs_reject_sample(
    const runtime::HipStream& stream,
    const DfsSampleParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_gpu_dfs_reject_sample: invalid HipStream");
    }
    if (params.T == 0u || params.T > runtime::CoherentMailbox::kMaxAcceptedTokens) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_gpu_dfs_reject_sample: T must be in [1, 16]");
    }
    if (params.vtopk_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_gpu_dfs_reject_sample: vtopk_dev is null");
    }
    if (params.mailbox_dev == nullptr && params.step_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_gpu_dfs_reject_sample: missing mailbox");
    }
    return detail::hip_launch_gpu_dfs_reject_sample(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_gpu_dfs_reject_sample requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_gpu_batch_sample(
    const runtime::HipStream& stream,
    const BatchSampleParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_gpu_batch_sample: invalid HipStream");
    }
    if (params.B == 0u || params.B > runtime::kMaxParallelSlots) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_gpu_batch_sample: B must be in [1, 32]");
    }
    if (params.vtopk_dev == nullptr || params.batch_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_gpu_batch_sample: null vtopk_dev or batch_params_dev");
    }
    return detail::hip_launch_gpu_batch_sample(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_gpu_batch_sample requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status preload_tp_sampler_module(const runtime::HipStream& stream) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "preload_tp_sampler_module: invalid HipStream");
    }
    return detail::hip_preload_tp_sampler_module(stream);
#else
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "preload_tp_sampler_module requires VALINOR_ENABLE_HIP=ON");
#endif
}

} // namespace valinor::engine::kernels
