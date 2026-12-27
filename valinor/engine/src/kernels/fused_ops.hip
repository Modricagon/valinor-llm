#include "fused_ops_internal.hpp"
#include "kv_device_helpers.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif

namespace valinor::engine::kernels::detail {

namespace {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kMTurnThreads = 256u;
constexpr uint32_t kMTurnWaves   = kMTurnThreads / 32u;

__device__ __forceinline__ float block256_sum_deterministic(float val, float* s_wave) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float    wsum    = wave32_sum(val);
    if (lane == 0u) {
        s_wave[wave_id] = wsum;
    }
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (uint32_t w = 0; w < kMTurnWaves; ++w) {
        total += s_wave[w];
    }
    __syncthreads();
    return total;
}

__launch_bounds__(kMTurnThreads)
__global__ void k_m_turn(
    float* __restrict__ residual_f32,
    const float* __restrict__ delta_f32,
    const float* __restrict__ post_norm_w_f32,
    uint16_t* __restrict__ tap_out_f16,
    float* __restrict__ tap_out_f32,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t H,
    float rms_eps,
    uint32_t capture_taps_flag) {
    __shared__ float s_wave[kMTurnWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const size_t   row_off = static_cast<size_t>(t) * static_cast<size_t>(H);
    const float    inv_h   = 1.0f / static_cast<float>(H);

    const bool do_tap = (step_params_dev != nullptr)
                            ? (step_params_dev->capture_taps != 0u)
                            : (capture_taps_flag != 0u);

    float inv_rms_post = 1.0f;
    if (delta_f32 != nullptr && post_norm_w_f32 != nullptr) {
        float ss = 0.0f;
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float d = delta_f32[row_off + h];
            ss = fmaf(d, d, ss);
        }
        const float sum_ss = block256_sum_deterministic(ss, s_wave);
        inv_rms_post = rsqrtf(sum_ss * inv_h + rms_eps);
    }

    const bool need_pre_norm = (norm_out_f16 != nullptr) && (pre_norm_w_f32 != nullptr);
    const bool direct_f16    = (norm_out_f16 != nullptr) && (pre_norm_w_f32 == nullptr);
    float      ss_pre        = 0.0f;

    for (uint32_t h = tid; h < H; h += kMTurnThreads) {
        float r = residual_f32[row_off + h];
        if (delta_f32 != nullptr) {
            float d = delta_f32[row_off + h];
            if (post_norm_w_f32 != nullptr) {
                d = (d * inv_rms_post) * post_norm_w_f32[h];
            }
            r += d;
            residual_f32[row_off + h] = r;
        }
        if (do_tap) {
            if (tap_out_f16 != nullptr) {
                tap_out_f16[row_off + h] = kv_f32_to_u16_f16(r);
            }
            if (tap_out_f32 != nullptr) {
                tap_out_f32[row_off + h] = r;
            }
        }
        if (need_pre_norm) {
            ss_pre = fmaf(r, r, ss_pre);
        } else if (direct_f16) {
            norm_out_f16[row_off + h] = kv_f32_to_u16_f16(r);
        }
    }

    if (need_pre_norm) {
        const float sum_pre     = block256_sum_deterministic(ss_pre, s_wave);
        const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float r = residual_f32[row_off + h];
            norm_out_f16[row_off + h] = kv_f32_to_u16_f16((r * inv_rms_pre) * pre_norm_w_f32[h]);
        }
    }
}

__launch_bounds__(256)
__global__ void k_logit_scale_softcap(
    float* __restrict__ logits_f32,
    uint64_t total_elems,
    float logit_scale,
    float softcap) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total_elems) {
        return;
    }
    float x = logits_f32[idx] * logit_scale;
    if (softcap > 0.0f) {
        x = softcap * tanhf(x / softcap);
    }
    logits_f32[idx] = x;
}

__launch_bounds__(32)
__global__ void k_qkv_prep(
    const uint16_t* __restrict__ q_in_f16,
    const uint16_t* __restrict__ k_in_f16,
    const uint16_t* __restrict__ v_in_f16,
    uint16_t* __restrict__ q_out_f16,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const float* __restrict__ q_norm_w_f32,
    const float* __restrict__ k_norm_w_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const int32_t* __restrict__ write_slots_override,
    const int32_t* __restrict__ positions_dev,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t pos_base_fallback,
    uint32_t swa_ring_blocks,
    float rms_eps,
    float log_freq_base,
    float freq_scale,
    uint32_t rope_mode_u32,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    __shared__ float smem[512];

    const uint32_t lane      = threadIdx.x; // 0..31 (single Wave32)
    const uint32_t head_work = blockIdx.x;
    const uint32_t t         = blockIdx.y;

    const int32_t* bt = (block_table_override != nullptr)
                            ? block_table_override
                            : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const int32_t* wslots = (write_slots_override != nullptr)
                                ? write_slots_override
                                : ((step_params_dev != nullptr) ? step_params_dev->kv_write_slots_dev : nullptr);
    const uint32_t base_pos = (step_params_dev != nullptr) ? step_params_dev->pos : pos_base_fallback;

    const int32_t slot = (wslots != nullptr) ? wslots[t] : static_cast<int32_t>(base_pos + t);
    const int32_t rpos = (positions_dev != nullptr)
                             ? positions_dev[t]
                             : ((slot >= 0) ? slot : static_cast<int32_t>(base_pos + t));

    const uint32_t n_sub  = head_dim >> 5u;
    const uint32_t half_r = rope_dim >> 1u;
    const float    inv_rd = -2.0f / static_cast<float>(rope_dim);

    auto apply_norm_and_rope_smem = [&](const float* norm_w) {
        if (norm_w != nullptr) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                const float x = smem[d];
                ss = fmaf(x, x, ss);
            }
            const float inv_rms = rsqrtf(wave32_sum(ss) / static_cast<float>(head_dim) + rms_eps);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                smem[d] = (smem[d] * inv_rms) * norm_w[d];
            }
        }
        __syncthreads();
        for (uint32_t i = lane; i < half_r; i += 32u) {
            const float inv_freq = expf(static_cast<float>(i) * inv_rd * log_freq_base);
            const float theta    = static_cast<float>(rpos) * freq_scale * inv_freq;
            float       s        = 0.0f;
            float       c        = 0.0f;
            sincosf(theta, &s, &c);
            const uint32_t idx0 = (rope_mode_u32 == 0u) ? i : (i << 1u);
            const uint32_t idx1 = (rope_mode_u32 == 0u) ? (i + half_r) : ((i << 1u) + 1u);
            const float    x0   = smem[idx0];
            const float    x1   = smem[idx1];
            smem[idx0]          = x0 * c - x1 * s;
            smem[idx1]          = x0 * s + x1 * c;
        }
        __syncthreads();
    };

    if (head_work < n_head_q) {
        // Q head: optional Q-RMSNorm + RoPE -> q_out_f16
        const uint32_t h_q  = head_work;
        const size_t   base = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            smem[d] = kv_u16_f16_to_f32(q_in_f16[base + d]);
        }
        apply_norm_and_rope_smem(q_norm_w_f32);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            q_out_f16[base + d] = kv_f32_to_u16_f16(smem[d]);
        }
        return;
    }

    if (slot < 0) {
        return; // Padded dummy slot skips KV write
    }

    const uint32_t u_slot      = static_cast<uint32_t>(slot);
    const uint32_t logical_blk = u_slot / kKvBlockSize;
    const uint32_t tok_in_blk  = u_slot % kKvBlockSize;
    const uint32_t bt_idx      = (swa_ring_blocks > 0u) ? (logical_blk % swa_ring_blocks) : logical_blk;
    const uint32_t phys_blk    = static_cast<uint32_t>(bt[bt_idx]);

    if (head_work < n_head_q + n_head_kv) {
        // K head: optional K-RMSNorm + RoPE + quantize & scatter into paged K pool
        const uint32_t h_kv  = head_work - n_head_q;
        const size_t   base  = (static_cast<size_t>(t) * n_head_kv + h_kv) * head_dim;
        const KvDtype  ktype = static_cast<KvDtype>(k_dtype_u32);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            smem[d] = kv_u16_f16_to_f32(k_in_f16[base + d]);
        }
        apply_norm_and_rope_smem(k_norm_w_f32);
        uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(ktype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            kv_quantize_subblock_wave32_dev(ktype, k_head_base, head_dim, tok_in_blk, sb, lane, smem[(sb << 5u) + lane]);
        }
    } else {
        // V head: direct quantize & scatter into paged V pool (no norm, no RoPE)
        const uint32_t h_kv  = head_work - n_head_q - n_head_kv;
        const size_t   base  = (static_cast<size_t>(t) * n_head_kv + h_kv) * head_dim;
        const KvDtype  vtype = static_cast<KvDtype>(v_dtype_u32);
        uint8_t*       v_head_base = v_pool + kv_head_base_offset_dev(vtype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const float v_val = kv_u16_f16_to_f32(v_in_f16[base + (sb << 5u) + lane]);
            kv_quantize_subblock_wave32_dev(vtype, v_head_base, head_dim, tok_in_blk, sb, lane, v_val);
        }
    }
}

core::Status check_hip_launch(const char* name) {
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

core::Status hip_launch_m_turn(
    const runtime::HipStream& stream,
    const MTurnParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_m_turn,
        dim3(params.T, 1u, 1u),
        dim3(kMTurnThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.residual_f32,
        params.delta_f32,
        params.post_norm_w_f32,
        static_cast<uint16_t*>(params.tap_out_f16),
        params.tap_out_f32,
        params.pre_norm_w_f32,
        static_cast<uint16_t*>(params.norm_out_f16),
        params.step_params_dev,
        params.H,
        params.rms_eps,
        params.capture_taps ? 1u : 0u);
    return check_hip_launch("k_m_turn");
}

core::Status hip_launch_logit_scale_softcap(
    const runtime::HipStream& stream,
    float* logits_f32,
    uint32_t T,
    uint32_t vocab_local,
    float logit_scale,
    float softcap) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint64_t total = static_cast<uint64_t>(T) * static_cast<uint64_t>(vocab_local);
    const uint32_t grid  = static_cast<uint32_t>((total + 255ull) / 256ull);
    hipLaunchKernelGGL(
        k_logit_scale_softcap,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        logits_f32,
        total,
        logit_scale,
        softcap);
    return check_hip_launch("k_logit_scale_softcap");
}

core::Status hip_launch_qkv_prep(
    const runtime::HipStream& stream,
    const QkvPrepParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t rdim          = (params.rope_dim == 0u) ? params.head_dim : params.rope_dim;
    const uint32_t total_heads   = params.n_head_q + 2u * params.n_head_kv;
    const float    log_freq_base = std::log(params.freq_base);
    hipLaunchKernelGGL(
        k_qkv_prep,
        dim3(total_heads, params.T, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(params.q_in_f16),
        static_cast<const uint16_t*>(params.k_in_f16),
        static_cast<const uint16_t*>(params.v_in_f16),
        static_cast<uint16_t*>(params.q_out_f16),
        static_cast<uint8_t*>(params.k_pool),
        static_cast<uint8_t*>(params.v_pool),
        params.q_norm_w_f32,
        params.k_norm_w_f32,
        params.step_params_dev,
        params.block_table_dev,
        params.write_slots_dev,
        params.positions_dev,
        params.n_head_q,
        params.n_head_kv,
        params.head_dim,
        rdim,
        params.pos_base,
        params.swa_ring_blocks,
        params.rms_eps,
        log_freq_base,
        params.freq_scale,
        static_cast<uint32_t>(params.rope_mode),
        static_cast<uint32_t>(params.k_dtype),
        static_cast<uint32_t>(params.v_dtype));
    return check_hip_launch("k_qkv_prep");
}

} // namespace valinor::engine::kernels::detail
