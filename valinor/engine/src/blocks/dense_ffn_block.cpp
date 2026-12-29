#include "valinor/engine/blocks/dense_ffn_block.hpp"

#include <algorithm>

namespace valinor::engine::blocks {

core::Status DenseFfnBlock::validate() const {
    if (cfg_.hidden_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: hidden_size must be > 0");
    }
    if (!has_local_work()) {
        return core::Status::Ok();
    }
    if (!weights_.W_gate.valid() || weights_.W_gate.rows != cfg_.ffn_local_size ||
        weights_.W_gate.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_gate");
    }
    if (!weights_.W_up.valid() || weights_.W_up.rows != cfg_.ffn_local_size ||
        weights_.W_up.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_up");
    }
    if (!weights_.W_down.valid() || weights_.W_down.rows != cfg_.hidden_size ||
        weights_.W_down.cols != cfg_.ffn_local_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_down");
    }
    return core::Status::Ok();
}

size_t DenseFfnBlock::required_gemm_scratch_bytes(uint32_t T, uint32_t split_k_override) const noexcept {
    if (!has_local_work() || T == 0u) {
        return 0u;
    }
    const size_t swiglu = kernels::gemm_swiglu_required_scratch_bytes(
        cfg_.ffn_local_size, cfg_.hidden_size, T, split_k_override);
    const size_t down   = kernels::gemm_required_scratch_bytes(
        cfg_.hidden_size, cfg_.ffn_local_size, T, split_k_override);
    return std::max(swiglu, down);
}

core::Status DenseFfnBlock::forward_local(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    void* ffn_hidden_f16,
    float* out_partial_f32,
    uint32_t T,
    void* gemm_scratch,
    size_t gemm_scratch_bytes,
    ILoRAHook* lora_hook,
    uint32_t split_k_override,
    bench::RooflineProfiler* profiler,
    const kernels::GemmPeerPushF16* peer_push_f16,
    const kernels::GemmPeerPushQ8* peer_push_q8,
    void* down_gemm_scratch,
    size_t down_gemm_scratch_bytes) const {
    return forward_local_with_weights(
        stream, weights_, x_norm_f16, ffn_hidden_f16, out_partial_f32,
        T, gemm_scratch, gemm_scratch_bytes, lora_hook, split_k_override, profiler,
        peer_push_f16, peer_push_q8, down_gemm_scratch, down_gemm_scratch_bytes);
}

core::Status DenseFfnBlock::forward_local_with_weights(
    const runtime::HipStream& stream,
    const DenseFfnWeights& w,
    const void* x_norm_f16,
    void* ffn_hidden_f16,
    float* out_partial_f32,
    uint32_t T,
    void* gemm_scratch,
    size_t gemm_scratch_bytes,
    ILoRAHook* lora_hook,
    uint32_t split_k_override,
    bench::RooflineProfiler* profiler,
    const kernels::GemmPeerPushF16* peer_push_f16,
    const kernels::GemmPeerPushQ8* peer_push_q8,
    void* down_gemm_scratch,
    size_t down_gemm_scratch_bytes) const {
    if (cfg_.hidden_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: hidden_size must be > 0");
    }
    if (has_local_work()) {
        if (!w.W_gate.valid() || w.W_gate.rows != cfg_.ffn_local_size || w.W_gate.cols != cfg_.hidden_size) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_gate");
        }
        if (!w.W_up.valid() || w.W_up.rows != cfg_.ffn_local_size || w.W_up.cols != cfg_.hidden_size) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_up");
        }
        if (!w.W_down.valid() || w.W_down.rows != cfg_.hidden_size || w.W_down.cols != cfg_.ffn_local_size) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_down");
        }
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (out_partial_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: null out_partial_f32");
    }

    if (!has_local_work()) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        auto guard = runtime::HipDeviceGuard::make(stream.device_id());
        if (!guard.ok()) {
            return guard.status();
        }
        const size_t bytes = static_cast<size_t>(T) * cfg_.hidden_size * sizeof(float);
        hipError_t err = hipMemsetAsync(out_partial_f32, 0, bytes, stream.native_handle());
        if (err != hipSuccess) {
            return core::Status::Error(core::ErrorCode::InternalError, hipGetErrorString(err));
        }
        return core::Status::Ok();
#else
        (void)stream;
        return core::Status::Error(core::ErrorCode::UnsupportedHardware, "DenseFfnBlock requires HIP");
#endif
    }

    // 1. Fused SwiGLU (handles homogeneous fast path + workgroup-uniform mixed-quant fusion)
    {
        const uint64_t swiglu_bytes = w.W_gate.total_bytes() + w.W_up.total_bytes();
        bench::RooflineProfiler::ScopedGpuPhase prof(profiler, stream, bench::Phase::Gemm, swiglu_bytes);
        if (auto st = kernels::gemm_swiglu_f16_in_f16_out(
                stream,
                w.W_gate,
                w.W_up,
                x_norm_f16,
                ffn_hidden_f16,
                T,
                gemm_scratch,
                gemm_scratch_bytes,
                split_k_override); !st.ok()) {
            return st;
        }
    }

    // 2. Row-parallel W_down -> FP32 partial (with optional fused BAR1 P2P epilogue!)
    {
        void*  const eff_down_gs   = (down_gemm_scratch != nullptr) ? down_gemm_scratch : gemm_scratch;
        size_t const eff_down_gs_b = (down_gemm_scratch != nullptr) ? down_gemm_scratch_bytes : gemm_scratch_bytes;
        bench::RooflineProfiler::ScopedGpuPhase prof(
            profiler, stream, bench::Phase::Gemm, w.W_down.total_bytes());
        if (lora_hook == nullptr && peer_push_f16 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                    stream,
                    w.W_down,
                    ffn_hidden_f16,
                    out_partial_f32,
                    T,
                    eff_down_gs,
                    eff_down_gs_b,
                    *peer_push_f16,
                    false,
                    split_k_override); !st.ok()) {
                return st;
            }
        } else if (lora_hook == nullptr && peer_push_q8 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_q8(
                    stream,
                    w.W_down,
                    ffn_hidden_f16,
                    out_partial_f32,
                    T,
                    eff_down_gs,
                    eff_down_gs_b,
                    *peer_push_q8,
                    false,
                    split_k_override); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream,
                    w.W_down,
                    ffn_hidden_f16,
                    out_partial_f32,
                    T,
                    eff_down_gs,
                    eff_down_gs_b,
                    false,
                    split_k_override); !st.ok()) {
                return st;
            }
        }
    }

    if (lora_hook != nullptr) {
        if (auto st = lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::FfnDown,
                ffn_hidden_f16, out_partial_f32, true, T, cfg_.ffn_local_size, cfg_.hidden_size, 0u); !st.ok()) {
            return st;
        }
    }

    return core::Status::Ok();
}

core::Status DenseFfnBlock::allreduce_output(
    runtime::TpWorld& tp_world,
    std::span<float* const> rank_partials_f32,
    uint32_t T,
    uint32_t hidden_size,
    uint32_t q8_prefill_threshold) {
    if (tp_world.world_size() <= 1u || T == 0u || hidden_size == 0u) {
        return core::Status::Ok();
    }
    const size_t count = static_cast<size_t>(T) * static_cast<size_t>(hidden_size);
    if (runtime::should_use_tp_q8_allreduce(tp_world.world_size(), T, q8_prefill_threshold)) {
        return tp_world.allreduce_sum_q8(rank_partials_f32, count, T);
    }
    return tp_world.allreduce_sum_fp32(rank_partials_f32, count, T);
}

} // namespace valinor::engine::blocks
