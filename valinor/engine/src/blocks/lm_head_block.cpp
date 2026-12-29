#include "valinor/engine/blocks/lm_head_block.hpp"

#include <cmath>

namespace valinor::engine::blocks {

core::Status LmHeadBlock::validate() const {
    if (cfg_.hidden_size == 0u || cfg_.vocab_total == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LmHeadBlock: invalid hidden_size or vocab_total");
    }
    if (cfg_.vocab_offset + cfg_.vocab_local > cfg_.vocab_total) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LmHeadBlock: vocab shard out of range");
    }
    if (cfg_.topk_k == 0u || cfg_.topk_k > kernels::kVTopKMaxK) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LmHeadBlock: topk_k must be in [1, 256]");
    }
    if (has_local_work()) {
        if (!weights_.W_lm_head.valid() ||
            weights_.W_lm_head.rows != cfg_.vocab_local ||
            weights_.W_lm_head.cols != cfg_.hidden_size) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "LmHeadBlock: invalid W_lm_head");
        }
    }
    return core::Status::Ok();
}

size_t LmHeadBlock::required_gemm_scratch_bytes(uint32_t T, uint32_t split_k_override) const noexcept {
    if (!has_local_work() || T == 0u) {
        return 0u;
    }
    return kernels::gemm_required_scratch_bytes(cfg_.vocab_local, cfg_.hidden_size, T, split_k_override);
}

size_t LmHeadBlock::required_vtopk_scratch_bytes(uint32_t T) const noexcept {
    if (!has_local_work() || T == 0u) {
        return 0u;
    }
    return kernels::vtopk_local_required_scratch_bytes(T, cfg_.vocab_local);
}

core::Status LmHeadBlock::forward_local_logits_and_vtopk(
    const runtime::HipStream& stream,
    const LmHeadLocalInputs& in) const {
    if (auto st = validate(); !st.ok()) {
        return st;
    }
    if (in.T == 0u || !has_local_work()) {
        return core::Status::Ok();
    }

    // 1. Optional final RMSNorm (skipped when fused into last layer's k_m_turn)
    if (!in.skip_norm) {
        if (in.residual_f32 == nullptr || in.norm_f16_buf == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "LmHeadBlock: null residual/norm buffer");
        }
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::Norm,
            static_cast<uint64_t>(in.T) * cfg_.hidden_size * (sizeof(float) + sizeof(uint16_t)));
        if (auto st = kernels::launch_rmsnorm_f32_to_f16(
                stream,
                in.residual_f32,
                weights_.output_norm_w_f32,
                in.norm_f16_buf,
                in.T,
                cfg_.hidden_size,
                cfg_.rms_eps); !st.ok()) {
            return st;
        }
    }

    // 2. Split-row LM head GEMM -> FP32 local logits [T, vocab_local]
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::LmHead, weights_.W_lm_head.total_bytes());
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream,
                weights_.W_lm_head,
                in.norm_f16_buf,
                in.logits_local_f32,
                in.T,
                in.gemm_scratch,
                in.gemm_scratch_bytes,
                false,
                in.split_k_override); !st.ok()) {
            return st;
        }
    }

    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, 0u, ProjectionKind::LmHead,
                in.norm_f16_buf, in.logits_local_f32, true, in.T,
                cfg_.hidden_size, cfg_.vocab_local, cfg_.vocab_offset); !st.ok()) {
            return st;
        }
    }

    // 3. Logit scaling + tanh softcapping:
    //    When no grammar bitmask / caller raw-logit capture needs in-place scaled logits_local_f32,
    //    fuse scale + softcap directly into k_vtopk_block_pass (eliminates 25.8 MB DRAM pass + 17 us gap!).
    const bool has_logit_xform =
        (std::fabs(cfg_.logit_scale - 1.0f) > 1e-7f) || (cfg_.final_logit_softcap > 0.0f);
    const bool fuse_xform_into_vtopk =
        has_logit_xform &&
        !in.preserve_scaled_logits &&
        (in.vtopk_local_dev != nullptr) &&
        (in.batch_params_dev == nullptr) &&
        (in.grammar_bitmask_dev == nullptr);

    if (has_logit_xform && !fuse_xform_into_vtopk) {
        if (auto st = kernels::launch_logit_scale_softcap(
                stream,
                in.logits_local_f32,
                in.T,
                cfg_.vocab_local,
                cfg_.logit_scale,
                cfg_.final_logit_softcap); !st.ok()) {
            return st;
        }
    }

    // 4. Optional GPU grammar allowed-token bitmask (ADR-0006, split-row TP ready)
    if (in.batch_params_dev != nullptr) {
        kernels::GrammarBitmaskBatchedParams gbp{};
        gbp.logits_f32       = in.logits_local_f32;
        gbp.batch_params_dev = in.batch_params_dev;
        gbp.B                = in.T;
        gbp.vocab_local      = cfg_.vocab_local;
        gbp.vocab_offset     = cfg_.vocab_offset;
        gbp.vocab_total      = cfg_.vocab_total;
        if (auto st = kernels::launch_apply_grammar_bitmask_batched(stream, gbp); !st.ok()) {
            return st;
        }
    } else if (in.grammar_bitmask_dev != nullptr) {
        kernels::GrammarBitmaskParams gbp{};
        gbp.logits_f32           = in.logits_local_f32;
        gbp.bitmask_dev          = in.grammar_bitmask_dev;
        gbp.step_params_dev      = in.step_params_dev;
        gbp.T                    = in.T;
        gbp.vocab_local          = cfg_.vocab_local;
        gbp.vocab_offset         = cfg_.vocab_offset;
        gbp.vocab_total          = cfg_.vocab_total;
        gbp.bitmask_stride_words = in.bitmask_stride_words;
        if (auto st = kernels::launch_apply_grammar_bitmask(stream, gbp); !st.ok()) {
            return st;
        }
    }

    // 5. Local exact Top-K + exact LSE (zero full-vocab D2H!)
    if (in.vtopk_local_dev != nullptr) {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::Sample,
            static_cast<uint64_t>(in.T) * cfg_.vocab_local * sizeof(float));
        kernels::VTopKLocalParams vp{};
        vp.logits_f32    = in.logits_local_f32;
        vp.out_rows_dev  = in.vtopk_local_dev;
        vp.scratch       = in.vtopk_scratch;
        vp.scratch_bytes = in.vtopk_scratch_bytes;
        vp.T             = in.T;
        vp.vocab_local   = cfg_.vocab_local;
        vp.vocab_offset  = cfg_.vocab_offset;
        vp.k             = cfg_.topk_k;
        if (fuse_xform_into_vtopk) {
            vp.logit_scale = cfg_.logit_scale;
            vp.softcap     = cfg_.final_logit_softcap;
        }
        if (auto st = kernels::launch_tp_vtopk_local(stream, vp); !st.ok()) {
            return st;
        }
    }

    return core::Status::Ok();
}

core::Status LmHeadBlock::merge_ranks_and_sample(
    const runtime::HipStream& stream,
    const kernels::VTopKRow* const* rank_vtopk_ptrs_dev,
    uint32_t world_size,
    kernels::VTopKRow* merged_vtopk_dev,
    const kernels::DfsSampleParams& sample_params) {
    if (sample_params.T == 0u) {
        return core::Status::Ok();
    }

    kernels::DfsSampleParams eff = sample_params;
    if (world_size > 1u) {
        if (rank_vtopk_ptrs_dev == nullptr || merged_vtopk_dev == nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "LmHeadBlock::merge_ranks_and_sample: null merge pointers for world_size > 1");
        }
        kernels::VTopKMergeRanksParams mp{};
        mp.rank_rows_dev = rank_vtopk_ptrs_dev;
        mp.out_rows_dev  = merged_vtopk_dev;
        mp.world_size    = world_size;
        mp.T             = sample_params.T;
        mp.k             = kernels::kVTopKMaxK;
        if (auto st = kernels::launch_tp_vtopk_merge_ranks(stream, mp); !st.ok()) {
            return st;
        }
        eff.vtopk_dev = merged_vtopk_dev;
    }

    return kernels::launch_gpu_dfs_reject_sample(stream, eff);
}

core::Status LmHeadBlock::merge_ranks_and_sample_batch(
    const runtime::HipStream& stream,
    const kernels::VTopKRow* const* rank_vtopk_ptrs_dev,
    uint32_t world_size,
    kernels::VTopKRow* merged_vtopk_dev,
    const kernels::BatchSampleParams& sample_params) {
    if (sample_params.B == 0u) {
        return core::Status::Ok();
    }

    kernels::BatchSampleParams eff = sample_params;
    if (world_size > 1u) {
        if (rank_vtopk_ptrs_dev == nullptr || merged_vtopk_dev == nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "LmHeadBlock::merge_ranks_and_sample_batch: null merge pointers for world_size > 1");
        }
        kernels::VTopKMergeRanksParams mp{};
        mp.rank_rows_dev = rank_vtopk_ptrs_dev;
        mp.out_rows_dev  = merged_vtopk_dev;
        mp.world_size    = world_size;
        mp.T             = sample_params.B;
        mp.k             = kernels::kVTopKMaxK;
        if (auto st = kernels::launch_tp_vtopk_merge_ranks(stream, mp); !st.ok()) {
            return st;
        }
        eff.vtopk_dev = merged_vtopk_dev;
    }

    return kernels::launch_gpu_batch_sample(stream, eff);
}

} // namespace valinor::engine::blocks
