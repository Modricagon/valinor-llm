#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace valinor::engine::blocks {

// ---------------------------------------------------------------------------
// LmHeadBlock — Final Norm + Split-Row LM Head + Softcap + Grammar + VTopK + GPU Sampler
//   Zero full-vocab D2H in normal inference; optional raw logit gather ONLY for --parity-check.
// ---------------------------------------------------------------------------
struct LmHeadConfig {
    uint32_t rank                = 0;
    uint32_t hidden_size         = 0;
    uint32_t vocab_local         = 0;
    uint32_t vocab_offset        = 0;
    uint32_t vocab_total         = 0;
    float    rms_eps             = 1e-5f;
    float    logit_scale         = 1.0f;
    float    final_logit_softcap = 0.0f;
    uint32_t topk_k              = 128u;
};

struct LmHeadWeights {
    const float*          output_norm_w_f32 = nullptr; // [H] FP32
    kernels::WeightTensor W_lm_head{};                 // [vocab_local, H] repacked
};

struct LmHeadLocalInputs {
    const float*               residual_f32         = nullptr; // Optional when pre_normed_f16 already populated
    void*                      norm_f16_buf         = nullptr; // [T, H] FP16 (input if skip_norm, else output of output_norm)
    float*                     logits_local_f32     = nullptr; // [T, vocab_local] FP32
    kernels::VTopKRow*         vtopk_local_dev      = nullptr; // [T] local Top-K + LSE
    void*                      gemm_scratch         = nullptr;
    size_t                     gemm_scratch_bytes   = 0;
    void*                      vtopk_scratch        = nullptr;
    size_t                     vtopk_scratch_bytes  = 0;
    const runtime::StepParams*      step_params_dev      = nullptr;
    const runtime::BatchStepParams* batch_params_dev     = nullptr; // When non-null, applies per-slot batched grammar masks
    const uint32_t*                 grammar_bitmask_dev  = nullptr;
    uint32_t                   bitmask_stride_words = 0;
    uint32_t                   T                    = 1;
    bool                       skip_norm              = false; // True when fused with last layer's k_m_turn
    bool                       preserve_scaled_logits = false; // True when caller reads raw logits_local_f32 (e.g. --parity-check / CPU fallback)
    uint32_t                   split_k_override       = 0;
    ILoRAHook*                 lora_hook            = nullptr;
    bench::RooflineProfiler*   profiler             = nullptr;
};

class LmHeadBlock {
public:
    LmHeadBlock() noexcept = default;
    LmHeadBlock(const LmHeadConfig& cfg, const LmHeadWeights& weights) noexcept
        : cfg_(cfg), weights_(weights) {}

    [[nodiscard]] core::Status validate() const;

    [[nodiscard]] size_t required_gemm_scratch_bytes(uint32_t T, uint32_t split_k_override = 0) const noexcept;
    [[nodiscard]] size_t required_vtopk_scratch_bytes(uint32_t T) const noexcept;

    // Runs optional output_norm -> W_lm_head -> optional LoRA -> logit_scale/softcap ->
    // optional grammar bitmask -> local split-row tp_vtopk.
    [[nodiscard]] core::Status forward_local_logits_and_vtopk(
        const runtime::HipStream& stream,
        const LmHeadLocalInputs& in) const;

    // Runs rank-0 merge (when world_size > 1) and on-GPU DFS rejection + Gumbel-Max sampler
    // publishing compact ~128B result directly to CoherentMailbox.
    [[nodiscard]] static core::Status merge_ranks_and_sample(
        const runtime::HipStream& stream,
        const kernels::VTopKRow* const* rank_vtopk_ptrs_dev,
        uint32_t world_size,
        kernels::VTopKRow* merged_vtopk_dev,
        const kernels::DfsSampleParams& sample_params);

    // Runs rank-0 merge (when world_size > 1) and on-GPU batched sampler across B = 1..32 slots.
    [[nodiscard]] static core::Status merge_ranks_and_sample_batch(
        const runtime::HipStream& stream,
        const kernels::VTopKRow* const* rank_vtopk_ptrs_dev,
        uint32_t world_size,
        kernels::VTopKRow* merged_vtopk_dev,
        const kernels::BatchSampleParams& sample_params);

    [[nodiscard]] const LmHeadConfig&  config() const noexcept { return cfg_; }
    [[nodiscard]] const LmHeadWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] bool                 has_local_work() const noexcept { return cfg_.vocab_local > 0u; }

private:
    LmHeadConfig  cfg_{};
    LmHeadWeights weights_{};
};

} // namespace valinor::engine::blocks
