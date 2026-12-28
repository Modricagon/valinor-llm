#include "spec/dflash2_kernels_internal.hpp"
#include "kernels/kv_device_helpers.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif
#if !defined(__GFX11__) && !defined(__GFX12__)
#error "Valinor Native GPU kernels target RDNA3 (__GFX11__) and RDNA4 (__GFX12__) Wave32 only (ADR-0003)"
#endif
#endif

namespace valinor::engine::spec::detail {

namespace {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kDFlashThreads = 256u;

__device__ __forceinline__ float bf16_u16_to_f32_dev(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

__device__ __forceinline__ float decode_codebook_elem_dev(uint16_t bits, uint32_t is_bf16) {
    return (is_bf16 != 0u) ? bf16_u16_to_f32_dev(bits) : kv_u16_f16_to_f32(bits);
}

// ---------------------------------------------------------------------------
// 1. k_dflash2_concat_taps — Gather & concatenate target layer taps -> [T, n_taps * H] FP16
// ---------------------------------------------------------------------------
__launch_bounds__(kDFlashThreads)
__global__ void k_dflash2_concat_taps(
    const uint16_t* const* __restrict__ tap_ptrs,
    const int32_t* __restrict__ src_slots,
    uint16_t* __restrict__ out_concat_f16,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t n_taps,
    uint32_t n_tokens,
    uint32_t H,
    uint32_t token_offset) {
    const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_taps) * static_cast<uint64_t>(H);
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * kDFlashThreads + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const uint32_t h   = static_cast<uint32_t>(idx % H);
    const uint64_t rem = idx / H;
    const uint32_t tap = static_cast<uint32_t>(rem % n_taps);
    const uint32_t t   = static_cast<uint32_t>(rem / n_taps);

    const uint32_t active_n =
        (step_params_dev != nullptr && step_params_dev->n_tokens > 0u) ? step_params_dev->n_tokens : n_tokens;
    if (t >= active_n) {
        out_concat_f16[idx] = 0u;
        return;
    }
    const uint32_t src_t = (src_slots != nullptr) ? static_cast<uint32_t>(src_slots[t]) : (token_offset + t);
    const uint16_t* src  = tap_ptrs[tap];
    out_concat_f16[idx]  = src[static_cast<size_t>(src_t) * H + h];
}

// ---------------------------------------------------------------------------
// 2. k_dflash2_assemble_block_tokens — GPU-side [anchor, mask, ..., mask] assembly
// ---------------------------------------------------------------------------
__launch_bounds__(32)
__global__ void k_dflash2_assemble_block_tokens(
    int32_t* __restrict__ block_tokens,
    const runtime::StepParams* __restrict__ step_params_dev,
    int32_t anchor_fallback,
    int32_t mask_token_id,
    uint32_t B) {
    const uint32_t lane = threadIdx.x;
    if (lane < B) {
        const int32_t anchor = (step_params_dev != nullptr)
                                   ? static_cast<int32_t>(step_params_dev->seq_id)
                                   : anchor_fallback;
        block_tokens[lane] = (lane == 0u) ? anchor : mask_token_id;
    }
}

// ---------------------------------------------------------------------------
// 3. k_dflash2_dyn_conv — Clean-Room 2-Tap Grouped Dynamic Causal Convolution
//    Zero VGPR spills (private_segment_size == 0) on gfx1201 and gfx1100.
//    y_t = sum_{s in active_streams} (w_{s,t,0} * x_{s,t} + w_{s,t,1} * x_{s,t-1})
//    with x_{s,-1} = 0 at slot t == 0.
// ---------------------------------------------------------------------------
__launch_bounds__(kDFlashThreads)
__global__ void k_dflash2_dyn_conv(
    const float* __restrict__ stream0_f32,
    const uint16_t* __restrict__ stream0_f16,
    const float* __restrict__ stream1_f32,
    const float* __restrict__ conv_base_f32,
    const float* __restrict__ conv_delta_f32,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint32_t H,
    uint32_t group_size,
    uint32_t n_groups,
    uint32_t stream_mode) {
    const uint32_t c = blockIdx.x * kDFlashThreads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= H) {
        return;
    }

    const uint32_t g         = c / group_size;
    const size_t   cur_off   = static_cast<size_t>(t) * H + c;
    const size_t   prev_off  = (t > 0u) ? (static_cast<size_t>(t - 1u) * H + c) : 0u;
    const float*   delta_row = conv_delta_f32 + static_cast<size_t>(t) * (4u * n_groups);

    float y = 0.0f;

    if (stream_mode == 0u || stream_mode == 2u) {
        const float w0 = conv_base_f32[static_cast<size_t>(0u) * H + c] + delta_row[0u * n_groups + g];
        const float w1 = conv_base_f32[static_cast<size_t>(1u) * H + c] + delta_row[1u * n_groups + g];
        const float x0 = (stream0_f16 != nullptr) ? kv_u16_f16_to_f32(stream0_f16[cur_off]) : stream0_f32[cur_off];
        const float x1 = (t > 0u)
                             ? ((stream0_f16 != nullptr) ? kv_u16_f16_to_f32(stream0_f16[prev_off]) : stream0_f32[prev_off])
                             : 0.0f;
        y += fmaf(w0, x0, w1 * x1);
    }

    if (stream_mode == 1u || stream_mode == 2u) {
        const float w0 = conv_base_f32[static_cast<size_t>(2u) * H + c] + delta_row[2u * n_groups + g];
        const float w1 = conv_base_f32[static_cast<size_t>(3u) * H + c] + delta_row[3u * n_groups + g];
        const float x0 = stream1_f32[cur_off];
        const float x1 = (t > 0u) ? stream1_f32[prev_off] : 0.0f;
        y += fmaf(w0, x0, w1 * x1);
    }

    if (out_f32 != nullptr) {
        out_f32[cur_off] = y;
    }
    if (out_f16 != nullptr) {
        out_f16[cur_off] = kv_f32_to_u16_f16(y);
    }
}

// ---------------------------------------------------------------------------
// 4. k_dflash2_selector_score — Wave32 Bilinear Candidate Transition Scorer
//    Reads rows a/b directly from host-mapped BF16/F16 codebooks (0 MiB VRAM!).
//    S_t(a, b) = U_t(b) + dot(pred[tok_a] * p_t, succ[tok_b])
//    Grid: (K, K, n_slots), Block: 32 (1 Wave32 per (slot, a, b)).
// ---------------------------------------------------------------------------
__launch_bounds__(32)
__global__ void k_dflash2_selector_score(
    const kernels::VTopKRow* __restrict__ unary_vtopk,
    const float* __restrict__ selector_proj_f32,
    const uint16_t* __restrict__ pred_codebook,
    const uint16_t* __restrict__ succ_codebook,
    float* __restrict__ scores_out_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    int32_t anchor_fallback,
    uint32_t K,
    uint32_t R,
    uint32_t vocab_size,
    uint32_t codebook_is_bf16) {
    const uint32_t b    = blockIdx.x; // Successor candidate index in [0, K)
    const uint32_t a    = blockIdx.y; // Predecessor candidate index in [0, K)
    const uint32_t d    = blockIdx.z; // Draft slot index in [0, n_slots)
    const uint32_t lane = threadIdx.x;

    const size_t out_idx = (static_cast<size_t>(d) * K + a) * K + b;

    if (d == 0u && a > 0u) {
        if (lane == 0u) {
            scores_out_f32[out_idx] = -INFINITY;
        }
        return;
    }

    const kernels::VTopKRow& succ_row_vk = unary_vtopk[d];
    if (b >= succ_row_vk.k) {
        if (lane == 0u) {
            scores_out_f32[out_idx] = -INFINITY;
        }
        return;
    }
    const int32_t tok_b = succ_row_vk.ids[b];
    if (tok_b < 0 || static_cast<uint32_t>(tok_b) >= vocab_size) {
        if (lane == 0u) {
            scores_out_f32[out_idx] = -INFINITY;
        }
        return;
    }

    int32_t tok_a = -1;
    if (d == 0u) {
        tok_a = (step_params_dev != nullptr)
                    ? static_cast<int32_t>(step_params_dev->seq_id)
                    : anchor_fallback;
    } else {
        const kernels::VTopKRow& pred_row_vk = unary_vtopk[d - 1u];
        if (a >= pred_row_vk.k) {
            if (lane == 0u) {
                scores_out_f32[out_idx] = -INFINITY;
            }
            return;
        }
        tok_a = pred_row_vk.ids[a];
    }

    if (tok_a < 0 || static_cast<uint32_t>(tok_a) >= vocab_size) {
        if (lane == 0u) {
            scores_out_f32[out_idx] = -INFINITY;
        }
        return;
    }

    const uint16_t* pred_vec = pred_codebook + static_cast<size_t>(tok_a) * R;
    const uint16_t* succ_vec = succ_codebook + static_cast<size_t>(tok_b) * R;
    const float*    p_vec    = selector_proj_f32 + static_cast<size_t>(d) * R;

    float acc = 0.0f;
    for (uint32_t r = lane; r < R; r += 32u) {
        const float pv = decode_codebook_elem_dev(pred_vec[r], codebook_is_bf16);
        const float sv = decode_codebook_elem_dev(succ_vec[r], codebook_is_bf16);
        acc = fmaf(pv * p_vec[r], sv, acc);
    }

    const float dot = wave32_sum(acc);
    if (lane == 0u) {
        scores_out_f32[out_idx] = succ_row_vk.logits[b] + dot;
    }
}

// Fast LDS-cached bilinear scorer for K <= 16, R <= 256:
//   - 1 WG (256 threads = 8 waves) per draft slot d: reads each pred/succ codebook row
//     from host-mapped PCIe memory ONCE instead of 16x (16x fewer PCIe reads!),
//     and computes bit-identical fmaf(pv * p_r, sv, acc) + wave32_sum across all K x K pairs.
__launch_bounds__(256)
__global__ void k_dflash2_selector_score_lds(
    const kernels::VTopKRow* __restrict__ unary_vtopk,
    const float* __restrict__ selector_proj_f32,
    const uint16_t* __restrict__ pred_codebook,
    const uint16_t* __restrict__ succ_codebook,
    float* __restrict__ scores_out_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    int32_t anchor_fallback,
    uint32_t K,
    uint32_t R,
    uint32_t vocab_size,
    uint32_t codebook_is_bf16) {
    __shared__ float    s_p[256];
    __shared__ float    s_pred[16][256];
    __shared__ uint16_t s_succ[16][256];
    __shared__ uint8_t  s_pred_ok[16];
    __shared__ uint8_t  s_succ_ok[16];
    __shared__ float    s_succ_logit[16];

    const uint32_t d       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const float p_val = (tid < R) ? selector_proj_f32[static_cast<size_t>(d) * R + tid] : 0.0f;
    s_p[tid] = p_val;
    __syncthreads();

    const kernels::VTopKRow& succ_row_vk = unary_vtopk[d];
    // 8 waves cooperatively load up to 8 codebook rows in parallel (8x PCIe MLP for host-mapped codebooks!)
    for (uint32_t b = wave_id; b < K; b += 8u) {
        const int32_t tok_b = (b < succ_row_vk.k) ? succ_row_vk.ids[b] : -1;
        const bool    ok    = (b < succ_row_vk.k) && (tok_b >= 0) && (static_cast<uint32_t>(tok_b) < vocab_size);
        if (lane == 0u) {
            s_succ_ok[b]    = ok ? 1u : 0u;
            s_succ_logit[b] = ok ? succ_row_vk.logits[b] : -INFINITY;
        }
        if (ok) {
            const uint16_t* row_src = succ_codebook + static_cast<size_t>(tok_b) * R;
            if ((R & 7u) == 0u) {
                const uint32_t r8 = R >> 3u;
                for (uint32_t i = lane; i < r8; i += 32u) {
                    reinterpret_cast<uint4*>(&s_succ[b][0])[i] = reinterpret_cast<const uint4*>(row_src)[i];
                }
            } else {
                for (uint32_t r = lane; r < R; r += 32u) {
                    s_succ[b][r] = row_src[r];
                }
            }
        }
    }

    const uint32_t n_pred = (d == 0u) ? 1u : K;
    for (uint32_t a = wave_id; a < K; a += 8u) {
        int32_t tok_a = -1;
        bool    ok    = false;
        if (a < n_pred) {
            if (d == 0u) {
                tok_a = (step_params_dev != nullptr)
                            ? static_cast<int32_t>(step_params_dev->seq_id)
                            : anchor_fallback;
                ok = (tok_a >= 0) && (static_cast<uint32_t>(tok_a) < vocab_size);
            } else {
                const kernels::VTopKRow& pred_row_vk = unary_vtopk[d - 1u];
                if (a < pred_row_vk.k) {
                    tok_a = pred_row_vk.ids[a];
                    ok    = (tok_a >= 0) && (static_cast<uint32_t>(tok_a) < vocab_size);
                }
            }
        }
        if (lane == 0u) {
            s_pred_ok[a] = ok ? 1u : 0u;
        }
        if (ok) {
            const uint16_t* row_src = pred_codebook + static_cast<size_t>(tok_a) * R;
            if ((R & 7u) == 0u) {
                const uint32_t r8 = R >> 3u;
                for (uint32_t i = lane; i < r8; i += 32u) {
                    const uint4 raw = reinterpret_cast<const uint4*>(row_src)[i];
                    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                    const uint32_t r0 = i * 8u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float pv0 = decode_codebook_elem_dev(static_cast<uint16_t>(words[j] & 0xFFFFu), codebook_is_bf16);
                        const float pv1 = decode_codebook_elem_dev(static_cast<uint16_t>(words[j] >> 16u), codebook_is_bf16);
                        s_pred[a][r0 + j * 2u + 0u] = pv0 * s_p[r0 + j * 2u + 0u];
                        s_pred[a][r0 + j * 2u + 1u] = pv1 * s_p[r0 + j * 2u + 1u];
                    }
                }
            } else {
                for (uint32_t r = lane; r < R; r += 32u) {
                    const float pv = decode_codebook_elem_dev(row_src[r], codebook_is_bf16);
                    s_pred[a][r] = pv * s_p[r];
                }
            }
        }
    }
    __syncthreads();

    for (uint32_t a = wave_id; a < K; a += 8u) {
        const bool a_ok = (s_pred_ok[a] != 0u);
        for (uint32_t b = 0u; b < K; ++b) {
            const size_t out_idx = (static_cast<size_t>(d) * K + a) * K + b;
            if (!a_ok || s_succ_ok[b] == 0u) {
                if (lane == 0u) {
                    scores_out_f32[out_idx] = -INFINITY;
                }
                continue;
            }
            float acc = 0.0f;
            for (uint32_t r = lane; r < R; r += 32u) {
                const float sv = decode_codebook_elem_dev(s_succ[b][r], codebook_is_bf16);
                acc = fmaf(s_pred[a][r], sv, acc);
            }
            const float dot = wave32_sum(acc);
            if (lane == 0u) {
                scores_out_f32[out_idx] = s_succ_logit[b] + dot;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. k_dflash2_publish_ready — Lock-free coherent mailbox signal (zero hipStreamSynchronize)
// ---------------------------------------------------------------------------
__launch_bounds__(32)
__global__ void k_dflash2_publish_ready(
    runtime::CoherentMailbox* __restrict__ mailbox,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint64_t step_seq_fallback) {
    if (threadIdx.x == 0u && mailbox != nullptr) {
        const uint64_t seq = (step_params_dev != nullptr) ? step_params_dev->step_seq : step_seq_fallback;
        runtime::mailbox_publish_device(mailbox, seq, 0u, 0, 0u);
    }
}

core::Status check_dflash_hip(const char* name) {
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(name);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

} // namespace

core::Status hip_launch_dflash2_concat_taps(
    const runtime::HipStream& stream,
    const uint16_t* const* tap_ptrs_dev,
    const int32_t* src_slots_dev,
    uint16_t* out_concat_f16,
    uint32_t n_taps,
    uint32_t n_tokens,
    uint32_t H,
    uint32_t token_offset,
    const runtime::StepParams* step_params_dev) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_taps) * static_cast<uint64_t>(H);
    const uint32_t grid  = static_cast<uint32_t>((total + kDFlashThreads - 1ull) / kDFlashThreads);
    hipLaunchKernelGGL(
        k_dflash2_concat_taps,
        dim3(grid, 1u, 1u),
        dim3(kDFlashThreads, 1u, 1u),
        0,
        stream.native_handle(),
        tap_ptrs_dev,
        src_slots_dev,
        out_concat_f16,
        step_params_dev,
        n_taps,
        n_tokens,
        H,
        token_offset);
    return check_dflash_hip("k_dflash2_concat_taps");
}

core::Status hip_launch_dflash2_assemble_block_tokens(
    const runtime::HipStream& stream,
    int32_t* block_tokens_dev,
    const runtime::StepParams* step_params_dev,
    int32_t anchor_fallback,
    int32_t mask_token_id,
    uint32_t B) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_dflash2_assemble_block_tokens,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        block_tokens_dev,
        step_params_dev,
        anchor_fallback,
        mask_token_id,
        B);
    return check_dflash_hip("k_dflash2_assemble_block_tokens");
}

core::Status hip_launch_dflash2_dyn_conv(
    const runtime::HipStream& stream,
    const DFlash2DynConvParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t n_groups = params.H / params.group_size;
    const uint32_t grid_x   = (params.H + kDFlashThreads - 1u) / kDFlashThreads;
    hipLaunchKernelGGL(
        k_dflash2_dyn_conv,
        dim3(grid_x, params.B, 1u),
        dim3(kDFlashThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.stream0_f32,
        static_cast<const uint16_t*>(params.stream0_f16),
        params.stream1_f32,
        params.conv_base_f32,
        params.conv_delta_f32,
        params.out_f32,
        static_cast<uint16_t*>(params.out_f16),
        params.H,
        params.group_size,
        n_groups,
        params.stream_mode);
    return check_dflash_hip("k_dflash2_dyn_conv");
}

core::Status hip_launch_dflash2_selector_score(
    const runtime::HipStream& stream,
    const DFlash2SelectorScoreParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    if (params.top_k <= 16u && params.rank <= 256u) {
        hipLaunchKernelGGL(
            k_dflash2_selector_score_lds,
            dim3(params.n_slots, 1u, 1u),
            dim3(256u, 1u, 1u),
            0,
            stream.native_handle(),
            params.unary_vtopk_dev,
            params.selector_proj_f32,
            params.pred_codebook_dev,
            params.succ_codebook_dev,
            params.scores_out_f32,
            params.step_params_dev,
            params.anchor_token,
            params.top_k,
            params.rank,
            params.vocab_size,
            params.codebook_is_bf16 ? 1u : 0u);
        return check_dflash_hip("k_dflash2_selector_score_lds");
    }
    hipLaunchKernelGGL(
        k_dflash2_selector_score,
        dim3(params.top_k, params.top_k, params.n_slots),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        params.unary_vtopk_dev,
        params.selector_proj_f32,
        params.pred_codebook_dev,
        params.succ_codebook_dev,
        params.scores_out_f32,
        params.step_params_dev,
        params.anchor_token,
        params.top_k,
        params.rank,
        params.vocab_size,
        params.codebook_is_bf16 ? 1u : 0u);
    return check_dflash_hip("k_dflash2_selector_score");
}

core::Status hip_launch_dflash2_publish_ready(
    const runtime::HipStream& stream,
    runtime::CoherentMailbox* mailbox_dev,
    const runtime::StepParams* step_params_dev,
    uint64_t step_seq_fallback) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_dflash2_publish_ready,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        mailbox_dev,
        step_params_dev,
        step_seq_fallback);
    return check_dflash_hip("k_dflash2_publish_ready");
}

} // namespace valinor::engine::spec::detail
