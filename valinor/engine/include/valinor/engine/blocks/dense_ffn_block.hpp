#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/tp_world.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace valinor::engine::blocks {

// ---------------------------------------------------------------------------
// DenseFfnBlock — Composable Fused SwiGLU + Row-Parallel W_down Block (ADR-0008)
// ---------------------------------------------------------------------------
struct DenseFfnWeights {
    kernels::WeightTensor W_gate{}; // [ffn_local, H]
    kernels::WeightTensor W_up{};   // [ffn_local, H]
    kernels::WeightTensor W_down{}; // [H, ffn_local]
};

struct DenseFfnConfig {
    uint32_t layer_idx      = 0;
    uint32_t rank           = 0;
    uint32_t hidden_size    = 0;
    uint32_t ffn_local_size = 0;
    uint32_t ffn_row_offset = 0;
};

class DenseFfnBlock {
public:
    DenseFfnBlock() noexcept = default;
    DenseFfnBlock(const DenseFfnConfig& cfg, const DenseFfnWeights& weights) noexcept
        : cfg_(cfg), weights_(weights) {}

    [[nodiscard]] core::Status validate() const;

    [[nodiscard]] size_t required_gemm_scratch_bytes(uint32_t T, uint32_t split_k_override = 0) const noexcept;

    [[nodiscard]] core::Status forward_local(
        const runtime::HipStream& stream,
        const void* x_norm_f16,
        void* ffn_hidden_f16,
        float* out_partial_f32,
        uint32_t T,
        void* gemm_scratch,
        size_t gemm_scratch_bytes,
        ILoRAHook* lora_hook = nullptr,
        uint32_t split_k_override = 0,
        bench::RooflineProfiler* profiler = nullptr,
        const kernels::GemmPeerPushF16* peer_push_f16 = nullptr,
        const kernels::GemmPeerPushQ8* peer_push_q8 = nullptr,
        void* down_gemm_scratch = nullptr,
        size_t down_gemm_scratch_bytes = 0,
        const uint8_t* x_fp8_prequant = nullptr,
        const float* sx_tok_prequant = nullptr) const;

    [[nodiscard]] core::Status forward_local_with_weights(
        const runtime::HipStream& stream,
        const DenseFfnWeights& weights_override,
        const void* x_norm_f16,
        void* ffn_hidden_f16,
        float* out_partial_f32,
        uint32_t T,
        void* gemm_scratch,
        size_t gemm_scratch_bytes,
        ILoRAHook* lora_hook = nullptr,
        uint32_t split_k_override = 0,
        bench::RooflineProfiler* profiler = nullptr,
        const kernels::GemmPeerPushF16* peer_push_f16 = nullptr,
        const kernels::GemmPeerPushQ8* peer_push_q8 = nullptr,
        void* down_gemm_scratch = nullptr,
        size_t down_gemm_scratch_bytes = 0,
        const uint8_t* x_fp8_prequant = nullptr,
        const float* sx_tok_prequant = nullptr) const;

    // Split SwiGLU / W_down entry points for sub-layer VRAM tail staging (M1C):
    // allows staging (W_gate + W_up) and W_down separately into the unused upper tail
    // of prefill_slab_dev_ without duplicating validation, dispatch, or profiler accounting.
    [[nodiscard]] core::Status forward_swiglu_with_weights(
        const runtime::HipStream& stream,
        const kernels::WeightTensor& W_gate,
        const kernels::WeightTensor& W_up,
        const void* x_norm_f16,
        void* ffn_hidden_f16,
        uint32_t T,
        void* gemm_scratch,
        size_t gemm_scratch_bytes,
        uint32_t split_k_override = 0,
        bench::RooflineProfiler* profiler = nullptr,
        const uint8_t* x_fp8_prequant = nullptr,
        const float* sx_tok_prequant = nullptr) const;

    [[nodiscard]] core::Status forward_down_with_weights(
        const runtime::HipStream& stream,
        const kernels::WeightTensor& W_down,
        const void* ffn_hidden_f16,
        float* out_partial_f32,
        uint32_t T,
        void* down_gemm_scratch,
        size_t down_gemm_scratch_bytes,
        ILoRAHook* lora_hook = nullptr,
        uint32_t split_k_override = 0,
        bench::RooflineProfiler* profiler = nullptr,
        const kernels::GemmPeerPushF16* peer_push_f16 = nullptr,
        const kernels::GemmPeerPushQ8* peer_push_q8 = nullptr) const;

    [[nodiscard]] static core::Status allreduce_output(
        runtime::TpWorld& tp_world,
        std::span<float* const> rank_partials_f32,
        uint32_t T,
        uint32_t hidden_size,
        uint32_t q8_prefill_threshold = 0u);

    [[nodiscard]] const DenseFfnConfig&  config() const noexcept { return cfg_; }
    [[nodiscard]] const DenseFfnWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] bool                   has_local_work() const noexcept { return cfg_.ffn_local_size > 0u; }

private:
    DenseFfnConfig  cfg_{};
    DenseFfnWeights weights_{};
};

} // namespace valinor::engine::blocks
