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

__device__ __forceinline__ float read_delta_elem(
    const float* __restrict__ delta_f32,
    const float* __restrict__ delta_peer_f32,
    const uint16_t* __restrict__ delta_peer_f16,
    size_t idx,
    bool peer_first) {
    const float a = delta_f32[idx];
    if (delta_peer_f16 != nullptr) {
        // Round local partial to FP16 identically to peer so Rank 0 (r0 + r1) and Rank 1 (r0 + r1)
        // produce bit-identical post-AllReduce residuals across all layers (M6).
        const float a16 = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a));
        const float b16 = kv_u16_f16_to_f32(delta_peer_f16[idx]);
        return peer_first ? (b16 + a16) : (a16 + b16);
    }
    if (delta_peer_f32 == nullptr) {
        return a;
    }
    const float b = delta_peer_f32[idx];
    return peer_first ? (b + a) : (a + b);
}

__device__ __forceinline__ float4 read_delta_f4(
    const float4* __restrict__ delta_f4,
    const float4* __restrict__ delta_peer_f4,
    const uint2* __restrict__ delta_peer_u2,
    size_t idx4,
    bool peer_first) {
    const float4 a = delta_f4[idx4];
    if (delta_peer_u2 != nullptr) {
        const float ax = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a.x));
        const float ay = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a.y));
        const float az = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a.z));
        const float aw = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a.w));
        const uint2 p  = delta_peer_u2[idx4];
        const float bx = kv_u16_f16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu));
        const float by = kv_u16_f16_to_f32(static_cast<uint16_t>(p.x >> 16u));
        const float bz = kv_u16_f16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu));
        const float bw = kv_u16_f16_to_f32(static_cast<uint16_t>(p.y >> 16u));
        if (peer_first) {
            return make_float4(bx + ax, by + ay, bz + az, bw + aw);
        }
        return make_float4(ax + bx, ay + by, az + bz, aw + bw);
    }
    if (delta_peer_f4 == nullptr) {
        return a;
    }
    const float4 b = delta_peer_f4[idx4];
    if (peer_first) {
        return make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
    }
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ uint2 pack_f32x4_to_u16x4(float a, float b, float c, float d) {
    const uint32_t lo = static_cast<uint32_t>(kv_f32_to_u16_f16(a)) |
                        (static_cast<uint32_t>(kv_f32_to_u16_f16(b)) << 16u);
    const uint32_t hi = static_cast<uint32_t>(kv_f32_to_u16_f16(c)) |
                        (static_cast<uint32_t>(kv_f32_to_u16_f16(d)) << 16u);
    return make_uint2(lo, hi);
}

// Fast vectorized LDS-cached k_m_turn for H <= 8160 && (H % 4 == 0):
//   - 128-bit float4 global loads/stores, 64-bit uint2 FP16 stores
//   - Single read of delta_f32 & optional BAR1 P2P delta_peer_f32/f16
//   - Single read + single write of residual_f32 (zero second global pass!)
//   - Deterministic rank sum order (peer_first ? peer + local : local + peer)
//   - Zero VGPR spills (~22 VGPRs, 32,672 B LDS <= 32 KiB -> 2 WGs/CU on RDNA3/4!)
constexpr uint32_t kMTurnFastMaxH = 8160u;

__launch_bounds__(kMTurnThreads)
__global__ void k_m_turn_lds8k(
    float* __restrict__ residual_f32,
    const float* __restrict__ delta_f32,
    const float* __restrict__ delta_peer_f32,
    const uint16_t* __restrict__ delta_peer_f16,
    const float* __restrict__ post_norm_w_f32,
    uint16_t* __restrict__ tap_out_f16,
    float* __restrict__ tap_out_f32,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    const runtime::StepParams* __restrict__ step_params_dev,
    const uint64_t* __restrict__ wait_signal_dev,
    uint32_t wait_phase_id,
    uint32_t H,
    float rms_eps,
    uint32_t mturn_flags) {
    __shared__ float s_buf[kMTurnFastMaxH];
    __shared__ float s_wave[kMTurnWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (wait_signal_dev != nullptr && step_params_dev != nullptr) {
        if (tid == 0u) {
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(wait_phase_id);
            while (__hip_atomic_load(
                       const_cast<uint64_t*>(wait_signal_dev),
                       __ATOMIC_ACQUIRE,
                       __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(1);
#endif
            }
        }
        __syncthreads();
    }
    const uint32_t H4      = H >> 2u;
    const size_t   row_off4 = static_cast<size_t>(t) * static_cast<size_t>(H4);
    const float    inv_h   = 1.0f / static_cast<float>(H);

    const bool do_tap = (step_params_dev != nullptr)
                            ? (step_params_dev->capture_taps != 0u)
                            : ((mturn_flags & 1u) != 0u);
    const bool norm_res_in_place = (delta_f32 == nullptr) && ((mturn_flags & 2u) != 0u);
    const bool peer_first        = ((mturn_flags & 4u) != 0u);

    auto*       res4      = reinterpret_cast<float4*>(residual_f32) + row_off4;
    const auto* del4      = (delta_f32 != nullptr) ? (reinterpret_cast<const float4*>(delta_f32) + row_off4) : nullptr;
    const auto* peer4     = (delta_peer_f32 != nullptr) ? (reinterpret_cast<const float4*>(delta_peer_f32) + row_off4) : nullptr;
    const auto* peer_u2   = (delta_peer_f16 != nullptr) ? (reinterpret_cast<const uint2*>(delta_peer_f16) + row_off4) : nullptr;
    const auto* post_w4   = reinterpret_cast<const float4*>(post_norm_w_f32);
    const auto* pre_w4    = reinterpret_cast<const float4*>(pre_norm_w_f32);
    auto*       tap16_u2  = (tap_out_f16 != nullptr) ? (reinterpret_cast<uint2*>(tap_out_f16) + row_off4) : nullptr;
    auto*       tap32_f4  = (tap_out_f32 != nullptr) ? (reinterpret_cast<float4*>(tap_out_f32) + row_off4) : nullptr;
    auto*       norm16_u2 = (norm_out_f16 != nullptr) ? (reinterpret_cast<uint2*>(norm_out_f16) + row_off4) : nullptr;
    auto*       s_buf4    = reinterpret_cast<float4*>(s_buf);

    float inv_rms_post = 1.0f;
    if (del4 != nullptr && post_w4 != nullptr) {
        float ss = 0.0f;
        for (uint32_t h4 = tid; h4 < H4; h4 += kMTurnThreads) {
            const float4 d = read_delta_f4(del4, peer4, peer_u2, h4, peer_first);
            s_buf4[h4] = d;
            ss = fmaf(d.x, d.x, ss);
            ss = fmaf(d.y, d.y, ss);
            ss = fmaf(d.z, d.z, ss);
            ss = fmaf(d.w, d.w, ss);
        }
        const float sum_ss = block256_sum_deterministic(ss, s_wave);
        inv_rms_post = rsqrtf(sum_ss * inv_h + rms_eps);
    }

    const bool need_pre_norm = (norm16_u2 != nullptr) && (pre_w4 != nullptr);
    const bool direct_f16    = (norm16_u2 != nullptr) && (pre_w4 == nullptr);
    float      ss_pre        = 0.0f;

    for (uint32_t h4 = tid; h4 < H4; h4 += kMTurnThreads) {
        float4 r = res4[h4];
        if (del4 != nullptr) {
            float4 d = (post_w4 != nullptr) ? s_buf4[h4] : read_delta_f4(del4, peer4, peer_u2, h4, peer_first);
            if (post_w4 != nullptr) {
                const float4 pw = post_w4[h4];
                d.x = (d.x * inv_rms_post) * pw.x;
                d.y = (d.y * inv_rms_post) * pw.y;
                d.z = (d.z * inv_rms_post) * pw.z;
                d.w = (d.w * inv_rms_post) * pw.w;
            }
            r.x += d.x;
            r.y += d.y;
            r.z += d.z;
            r.w += d.w;
            res4[h4] = r;
        }
        if (do_tap && !norm_res_in_place) {
            if (tap16_u2 != nullptr) {
                tap16_u2[h4] = pack_f32x4_to_u16x4(r.x, r.y, r.z, r.w);
            }
            if (tap32_f4 != nullptr) {
                tap32_f4[h4] = r;
            }
        }
        if (need_pre_norm || norm_res_in_place) {
            s_buf4[h4] = r;
            ss_pre = fmaf(r.x, r.x, ss_pre);
            ss_pre = fmaf(r.y, r.y, ss_pre);
            ss_pre = fmaf(r.z, r.z, ss_pre);
            ss_pre = fmaf(r.w, r.w, ss_pre);
        } else if (direct_f16) {
            norm16_u2[h4] = pack_f32x4_to_u16x4(r.x, r.y, r.z, r.w);
        }
    }

    if (norm_res_in_place) {
        const float mean_sq     = block256_sum_deterministic(ss_pre, s_wave) * inv_h;
        const float inv_rms_emb = rsqrtf(mean_sq + rms_eps);
        const float inv_rms_pre = rsqrtf(mean_sq * (inv_rms_emb * inv_rms_emb) + rms_eps);
        for (uint32_t h4 = tid; h4 < H4; h4 += kMTurnThreads) {
            const float4 r = s_buf4[h4];
            const float4 rn = make_float4(
                r.x * inv_rms_emb, r.y * inv_rms_emb, r.z * inv_rms_emb, r.w * inv_rms_emb);
            res4[h4] = rn;
            if (do_tap) {
                if (tap16_u2 != nullptr) {
                    tap16_u2[h4] = pack_f32x4_to_u16x4(rn.x, rn.y, rn.z, rn.w);
                }
                if (tap32_f4 != nullptr) {
                    tap32_f4[h4] = rn;
                }
            }
            if (need_pre_norm) {
                const float4 pw = pre_w4[h4];
                norm16_u2[h4] = pack_f32x4_to_u16x4(
                    (rn.x * inv_rms_pre) * pw.x,
                    (rn.y * inv_rms_pre) * pw.y,
                    (rn.z * inv_rms_pre) * pw.z,
                    (rn.w * inv_rms_pre) * pw.w);
            } else if (direct_f16) {
                norm16_u2[h4] = pack_f32x4_to_u16x4(rn.x, rn.y, rn.z, rn.w);
            }
        }
    } else if (need_pre_norm) {
        const float sum_pre     = block256_sum_deterministic(ss_pre, s_wave);
        const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
        for (uint32_t h4 = tid; h4 < H4; h4 += kMTurnThreads) {
            const float4 r  = s_buf4[h4];
            const float4 pw = pre_w4[h4];
            norm16_u2[h4] = pack_f32x4_to_u16x4(
                (r.x * inv_rms_pre) * pw.x,
                (r.y * inv_rms_pre) * pw.y,
                (r.z * inv_rms_pre) * pw.z,
                (r.w * inv_rms_pre) * pw.w);
        }
    }
}

__launch_bounds__(kMTurnThreads)
__global__ void k_m_turn(
    float* __restrict__ residual_f32,
    const float* __restrict__ delta_f32,
    const float* __restrict__ delta_peer_f32,
    const uint16_t* __restrict__ delta_peer_f16,
    const float* __restrict__ post_norm_w_f32,
    uint16_t* __restrict__ tap_out_f16,
    float* __restrict__ tap_out_f32,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    const runtime::StepParams* __restrict__ step_params_dev,
    const uint64_t* __restrict__ wait_signal_dev,
    uint32_t wait_phase_id,
    uint32_t H,
    float rms_eps,
    uint32_t mturn_flags) {
    __shared__ float s_wave[kMTurnWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (wait_signal_dev != nullptr && step_params_dev != nullptr) {
        if (tid == 0u) {
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(wait_phase_id);
            while (__hip_atomic_load(
                       const_cast<uint64_t*>(wait_signal_dev),
                       __ATOMIC_ACQUIRE,
                       __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(1);
#endif
            }
        }
        __syncthreads();
    }
    const size_t   row_off = static_cast<size_t>(t) * static_cast<size_t>(H);
    const float    inv_h   = 1.0f / static_cast<float>(H);

    const bool do_tap = (step_params_dev != nullptr)
                            ? (step_params_dev->capture_taps != 0u)
                            : ((mturn_flags & 1u) != 0u);
    const bool norm_res_in_place = (delta_f32 == nullptr) && ((mturn_flags & 2u) != 0u);
    const bool peer_first        = ((mturn_flags & 4u) != 0u);

    float inv_rms_post = 1.0f;
    if (delta_f32 != nullptr && post_norm_w_f32 != nullptr) {
        float ss = 0.0f;
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float d = read_delta_elem(delta_f32, delta_peer_f32, delta_peer_f16, row_off + h, peer_first);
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
            float d = read_delta_elem(delta_f32, delta_peer_f32, delta_peer_f16, row_off + h, peer_first);
            if (post_norm_w_f32 != nullptr) {
                d = (d * inv_rms_post) * post_norm_w_f32[h];
            }
            r += d;
            residual_f32[row_off + h] = r;
        }
        if (do_tap && !norm_res_in_place) {
            if (tap_out_f16 != nullptr) {
                tap_out_f16[row_off + h] = kv_f32_to_u16_f16(r);
            }
            if (tap_out_f32 != nullptr) {
                tap_out_f32[row_off + h] = r;
            }
        }
        if (need_pre_norm || norm_res_in_place) {
            ss_pre = fmaf(r, r, ss_pre);
        } else if (direct_f16) {
            norm_out_f16[row_off + h] = kv_f32_to_u16_f16(r);
        }
    }

    if (norm_res_in_place) {
        const float mean_sq     = block256_sum_deterministic(ss_pre, s_wave) * inv_h;
        const float inv_rms_emb = rsqrtf(mean_sq + rms_eps);
        const float inv_rms_pre = rsqrtf(mean_sq * (inv_rms_emb * inv_rms_emb) + rms_eps);
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float r_norm = residual_f32[row_off + h] * inv_rms_emb;
            residual_f32[row_off + h] = r_norm;
            if (do_tap) {
                if (tap_out_f16 != nullptr) {
                    tap_out_f16[row_off + h] = kv_f32_to_u16_f16(r_norm);
                }
                if (tap_out_f32 != nullptr) {
                    tap_out_f32[row_off + h] = r_norm;
                }
            }
            if (need_pre_norm) {
                norm_out_f16[row_off + h] = kv_f32_to_u16_f16((r_norm * inv_rms_pre) * pre_norm_w_f32[h]);
            } else if (direct_f16) {
                norm_out_f16[row_off + h] = kv_f32_to_u16_f16(r_norm);
            }
        }
    } else if (need_pre_norm) {
        const float sum_pre     = block256_sum_deterministic(ss_pre, s_wave);
        const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float r = residual_f32[row_off + h];
            norm_out_f16[row_off + h] = kv_f32_to_u16_f16((r * inv_rms_pre) * pre_norm_w_f32[h]);
        }
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_f32_vec4(
    const float4* __restrict__ src4,
    float4* __restrict__ peer_dst4,
    uint64_t n4) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n4) {
        peer_dst4[idx] = src4[idx];
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_f32_scalar(
    const float* __restrict__ src,
    float* __restrict__ peer_dst,
    uint64_t n) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n) {
        peer_dst[idx] = src[idx];
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_and_signal_f32_vec4(
    const float4* __restrict__ src4,
    float4* __restrict__ peer_dst4,
    uint64_t n4,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n4) {
        peer_dst4[idx] = src4[idx];
    }
    // Every wave flushes its posted BAR1 writes to PCIe fabric BEFORE workgroup sync!
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == gridDim.x) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_and_signal_f32_scalar(
    const float* __restrict__ src,
    float* __restrict__ peer_dst,
    uint64_t n,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n) {
        peer_dst[idx] = src[idx];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == gridDim.x) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_and_signal_f32_to_f16_vec8(
    const float4* __restrict__ src4,
    uint4* __restrict__ peer_dst_u4,
    uint64_t n8,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n8) {
        const float4 a = src4[idx * 2ull];
        const float4 b = src4[idx * 2ull + 1ull];
        const uint2  p0 = pack_f32x4_to_u16x4(a.x, a.y, a.z, a.w);
        const uint2  p1 = pack_f32x4_to_u16x4(b.x, b.y, b.z, b.w);
        peer_dst_u4[idx] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == gridDim.x) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_and_signal_f32_to_f16_scalar(
    const float* __restrict__ src,
    uint16_t* __restrict__ peer_dst,
    uint64_t n,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n) {
        peer_dst[idx] = kv_f32_to_u16_f16(src[idx]);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == gridDim.x) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__launch_bounds__(32)
__global__ void k_signal_peer_u64(
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    if (threadIdx.x == 0u) {
        const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
        __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__launch_bounds__(32)
__global__ void k_wait_peer_signal_u64(
    uint64_t* __restrict__ local_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    if (threadIdx.x == 0u) {
        const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
        while (__hip_atomic_load(local_signal_dev, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_sleep(1);
#endif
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
    const float* __restrict__ q_bias_f32,
    const float* __restrict__ k_bias_f32,
    const float* __restrict__ v_bias_f32,
    const float* __restrict__ rope_freqs_f32,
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
        if (rope_mode_u32 != 2u) {
            for (uint32_t i = lane; i < half_r; i += 32u) {
                float inv_freq = expf(static_cast<float>(i) * inv_rd * log_freq_base);
                if (rope_freqs_f32 != nullptr) {
                    inv_freq /= rope_freqs_f32[i];
                }
                const float theta = static_cast<float>(rpos) * freq_scale * inv_freq;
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
        }
    };

    if (head_work < n_head_q) {
        // Q head: optional Q bias + Q-RMSNorm + RoPE -> q_out_f16
        const uint32_t h_q       = head_work;
        const size_t   base      = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_q) * head_dim;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float val = kv_u16_f16_to_f32(q_in_f16[base + d]);
            if (q_bias_f32 != nullptr) {
                val += q_bias_f32[bias_base + d];
            }
            smem[d] = val;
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
        // K head: optional K bias + K-RMSNorm + RoPE + quantize & scatter into paged K pool
        const uint32_t h_kv      = head_work - n_head_q;
        const size_t   base      = (static_cast<size_t>(t) * n_head_kv + h_kv) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_kv) * head_dim;
        const KvDtype  ktype     = static_cast<KvDtype>(k_dtype_u32);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float val = kv_u16_f16_to_f32(k_in_f16[base + d]);
            if (k_bias_f32 != nullptr) {
                val += k_bias_f32[bias_base + d];
            }
            smem[d] = val;
        }
        apply_norm_and_rope_smem(k_norm_w_f32);
        uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(ktype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            kv_quantize_subblock_wave32_dev(ktype, k_head_base, head_dim, tok_in_blk, sb, lane, smem[(sb << 5u) + lane]);
        }
    } else {
        // V head: optional V bias + direct quantize & scatter into paged V pool (no norm, no RoPE)
        const uint32_t h_kv      = head_work - n_head_q - n_head_kv;
        const size_t   base      = (static_cast<size_t>(t) * n_head_kv + h_kv) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_kv) * head_dim;
        const KvDtype  vtype     = static_cast<KvDtype>(v_dtype_u32);
        uint8_t*       v_head_base = v_pool + kv_head_base_offset_dev(vtype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            float v_val = kv_u16_f16_to_f32(v_in_f16[base + d]);
            if (v_bias_f32 != nullptr) {
                v_val += v_bias_f32[bias_base + d];
            }
            kv_quantize_subblock_wave32_dev(vtype, v_head_base, head_dim, tok_in_blk, sb, lane, v_val);
        }
    }
}

__launch_bounds__(32)
__global__ void k_qkv_prep_batched(
    const uint16_t* __restrict__ q_in_f16,
    const uint16_t* __restrict__ k_in_f16,
    const uint16_t* __restrict__ v_in_f16,
    uint16_t* __restrict__ q_out_f16,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const float* __restrict__ q_norm_w_f32,
    const float* __restrict__ k_norm_w_f32,
    const float* __restrict__ q_bias_f32,
    const float* __restrict__ k_bias_f32,
    const float* __restrict__ v_bias_f32,
    const float* __restrict__ rope_freqs_f32,
    const runtime::BatchStepParams* __restrict__ batch_params_dev,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t is_swa_u32,
    float rms_eps,
    float log_freq_base,
    float freq_scale,
    uint32_t rope_mode_u32,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    __shared__ float smem[512];

    const uint32_t lane      = threadIdx.x; // 0..31 (single Wave32)
    const uint32_t head_work = blockIdx.x;
    const uint32_t b         = blockIdx.y;

    const uint32_t rpos   = batch_params_dev->positions[b];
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
        if (rope_mode_u32 != 2u) {
            for (uint32_t i = lane; i < half_r; i += 32u) {
                float inv_freq = expf(static_cast<float>(i) * inv_rd * log_freq_base);
                if (rope_freqs_f32 != nullptr) {
                    inv_freq /= rope_freqs_f32[i];
                }
                const float theta = static_cast<float>(rpos) * freq_scale * inv_freq;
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
        }
    };

    if (head_work < n_head_q) {
        const uint32_t h_q       = head_work;
        const size_t   base      = (static_cast<size_t>(b) * n_head_q + h_q) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_q) * head_dim;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float val = kv_u16_f16_to_f32(q_in_f16[base + d]);
            if (q_bias_f32 != nullptr) {
                val += q_bias_f32[bias_base + d];
            }
            smem[d] = val;
        }
        apply_norm_and_rope_smem(q_norm_w_f32);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            q_out_f16[base + d] = kv_f32_to_u16_f16(smem[d]);
        }
        return;
    }

    const int32_t phys_blk_i = (is_swa_u32 != 0u)
                                   ? batch_params_dev->swa_write_pages[b]
                                   : batch_params_dev->full_write_pages[b];
    if (phys_blk_i < 0) {
        return;
    }
    const uint32_t phys_blk   = static_cast<uint32_t>(phys_blk_i);
    const uint32_t tok_in_blk = batch_params_dev->kv_write_offsets[b];

    if (head_work < n_head_q + n_head_kv) {
        const uint32_t h_kv      = head_work - n_head_q;
        const size_t   base      = (static_cast<size_t>(b) * n_head_kv + h_kv) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_kv) * head_dim;
        const KvDtype  ktype     = static_cast<KvDtype>(k_dtype_u32);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float val = kv_u16_f16_to_f32(k_in_f16[base + d]);
            if (k_bias_f32 != nullptr) {
                val += k_bias_f32[bias_base + d];
            }
            smem[d] = val;
        }
        apply_norm_and_rope_smem(k_norm_w_f32);
        uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(ktype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            kv_quantize_subblock_wave32_dev(ktype, k_head_base, head_dim, tok_in_blk, sb, lane, smem[(sb << 5u) + lane]);
        }
    } else {
        const uint32_t h_kv      = head_work - n_head_q - n_head_kv;
        const size_t   base      = (static_cast<size_t>(b) * n_head_kv + h_kv) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_kv) * head_dim;
        const KvDtype  vtype     = static_cast<KvDtype>(v_dtype_u32);
        uint8_t*       v_head_base = v_pool + kv_head_base_offset_dev(vtype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            float v_val = kv_u16_f16_to_f32(v_in_f16[base + d]);
            if (v_bias_f32 != nullptr) {
                v_val += v_bias_f32[bias_base + d];
            }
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
    const uint32_t mturn_flags =
        (params.capture_taps ? 1u : 0u) |
        (params.normalize_residual_in_place ? 2u : 0u) |
        (params.peer_first_order ? 4u : 0u);

    auto aligned16 = [](const void* p) noexcept -> bool {
        return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u);
    };
    auto aligned8 = [](const void* p) noexcept -> bool {
        return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u);
    };
    const bool can_fast_lds8k =
        (params.H <= kMTurnFastMaxH) &&
        ((params.H & 3u) == 0u) &&
        aligned16(params.residual_f32) &&
        aligned16(params.delta_f32) &&
        aligned16(params.delta_peer_f32) &&
        aligned8(params.delta_peer_f16) &&
        aligned16(params.post_norm_w_f32) &&
        aligned16(params.pre_norm_w_f32) &&
        aligned16(params.tap_out_f32) &&
        aligned8(params.tap_out_f16) &&
        aligned8(params.norm_out_f16);

    if (can_fast_lds8k) {
        hipLaunchKernelGGL(
            k_m_turn_lds8k,
            dim3(params.T, 1u, 1u),
            dim3(kMTurnThreads, 1u, 1u),
            0,
            stream.native_handle(),
            params.residual_f32,
            params.delta_f32,
            params.delta_peer_f32,
            static_cast<const uint16_t*>(params.delta_peer_f16),
            params.post_norm_w_f32,
            static_cast<uint16_t*>(params.tap_out_f16),
            params.tap_out_f32,
            params.pre_norm_w_f32,
            static_cast<uint16_t*>(params.norm_out_f16),
            params.step_params_dev,
            params.wait_signal_dev,
            params.wait_phase_id,
            params.H,
            params.rms_eps,
            mturn_flags);
        return check_hip_launch("k_m_turn_lds8k");
    }

    hipLaunchKernelGGL(
        k_m_turn,
        dim3(params.T, 1u, 1u),
        dim3(kMTurnThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.residual_f32,
        params.delta_f32,
        params.delta_peer_f32,
        static_cast<const uint16_t*>(params.delta_peer_f16),
        params.post_norm_w_f32,
        static_cast<uint16_t*>(params.tap_out_f16),
        params.tap_out_f32,
        params.pre_norm_w_f32,
        static_cast<uint16_t*>(params.norm_out_f16),
        params.step_params_dev,
        params.wait_signal_dev,
        params.wait_phase_id,
        params.H,
        params.rms_eps,
        mturn_flags);
    return check_hip_launch("k_m_turn");
}

core::Status hip_launch_push_peer_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool aligned = ((count & 3ull) == 0ull) &&
                         ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(peer_dst_f32) & 15u) == 0u);
    if (aligned) {
        const uint64_t n4   = count >> 2u;
        const uint32_t grid = static_cast<uint32_t>((n4 + 255ull) / 256ull);
        hipLaunchKernelGGL(
            k_push_peer_f32_vec4,
            dim3(grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            0,
            stream.native_handle(),
            reinterpret_cast<const float4*>(src_f32),
            reinterpret_cast<float4*>(peer_dst_f32),
            n4);
        return check_hip_launch("k_push_peer_f32_vec4");
    }
    const uint32_t grid = static_cast<uint32_t>((count + 255ull) / 256ull);
    hipLaunchKernelGGL(
        k_push_peer_f32_scalar,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        src_f32,
        peer_dst_f32,
        count);
    return check_hip_launch("k_push_peer_f32_scalar");
}

core::Status hip_launch_push_peer_and_signal_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
    if (count == 0u) {
        return hip_launch_signal_peer_u64(stream, peer_signal_dev, step_params_dev, phase_id);
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool aligned = ((count & 3ull) == 0ull) &&
                         ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(peer_dst_f32) & 15u) == 0u);
    if (aligned) {
        const uint64_t n4   = count >> 2u;
        const uint32_t grid = static_cast<uint32_t>((n4 + 255ull) / 256ull);
        hipLaunchKernelGGL(
            k_push_peer_and_signal_f32_vec4,
            dim3(grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            0,
            stream.native_handle(),
            reinterpret_cast<const float4*>(src_f32),
            reinterpret_cast<float4*>(peer_dst_f32),
            n4,
            local_done_counter_dev,
            peer_signal_dev,
            step_params_dev,
            phase_id);
        return check_hip_launch("k_push_peer_and_signal_f32_vec4");
    }
    const uint32_t grid = static_cast<uint32_t>((count + 255ull) / 256ull);
    hipLaunchKernelGGL(
        k_push_peer_and_signal_f32_scalar,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        src_f32,
        peer_dst_f32,
        count,
        local_done_counter_dev,
        peer_signal_dev,
        step_params_dev,
        phase_id);
    return check_hip_launch("k_push_peer_and_signal_f32_scalar");
}

core::Status hip_launch_push_peer_and_signal_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
    if (count == 0u) {
        return hip_launch_signal_peer_u64(stream, peer_signal_dev, step_params_dev, phase_id);
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool aligned = ((count & 7ull) == 0ull) &&
                         ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(peer_dst_f16) & 15u) == 0u);
    if (aligned) {
        const uint64_t n8   = count >> 3u;
        const uint32_t grid = static_cast<uint32_t>((n8 + 255ull) / 256ull);
        hipLaunchKernelGGL(
            k_push_peer_and_signal_f32_to_f16_vec8,
            dim3(grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            0,
            stream.native_handle(),
            reinterpret_cast<const float4*>(src_f32),
            reinterpret_cast<uint4*>(peer_dst_f16),
            n8,
            local_done_counter_dev,
            peer_signal_dev,
            step_params_dev,
            phase_id);
        return check_hip_launch("k_push_peer_and_signal_f32_to_f16_vec8");
    }
    const uint32_t grid = static_cast<uint32_t>((count + 255ull) / 256ull);
    hipLaunchKernelGGL(
        k_push_peer_and_signal_f32_to_f16_scalar,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        src_f32,
        static_cast<uint16_t*>(peer_dst_f16),
        count,
        local_done_counter_dev,
        peer_signal_dev,
        step_params_dev,
        phase_id);
    return check_hip_launch("k_push_peer_and_signal_f32_to_f16_scalar");
}

core::Status hip_launch_signal_peer_u64(
    const runtime::HipStream& stream,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_signal_peer_u64,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        peer_signal_dev,
        step_params_dev,
        phase_id);
    return check_hip_launch("k_signal_peer_u64");
}

core::Status hip_launch_wait_peer_signal_u64(
    const runtime::HipStream& stream,
    const uint64_t* local_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_wait_peer_signal_u64,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        const_cast<uint64_t*>(local_signal_dev),
        step_params_dev,
        phase_id);
    return check_hip_launch("k_wait_peer_signal_u64");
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
        params.q_bias_f32,
        params.k_bias_f32,
        params.v_bias_f32,
        params.rope_freqs_f32,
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

core::Status hip_launch_qkv_prep_batched(
    const runtime::HipStream& stream,
    const QkvPrepBatchedParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t rdim          = (params.rope_dim == 0u) ? params.head_dim : params.rope_dim;
    const uint32_t total_heads   = params.n_head_q + 2u * params.n_head_kv;
    const float    log_freq_base = std::log(params.freq_base);
    hipLaunchKernelGGL(
        k_qkv_prep_batched,
        dim3(total_heads, params.B, 1u),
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
        params.q_bias_f32,
        params.k_bias_f32,
        params.v_bias_f32,
        params.rope_freqs_f32,
        params.batch_params_dev,
        params.n_head_q,
        params.n_head_kv,
        params.head_dim,
        rdim,
        params.is_swa ? 1u : 0u,
        params.rms_eps,
        log_freq_base,
        params.freq_scale,
        static_cast<uint32_t>(params.rope_mode),
        static_cast<uint32_t>(params.k_dtype),
        static_cast<uint32_t>(params.v_dtype));
    return check_hip_launch("k_qkv_prep_batched");
}

namespace {

constexpr uint32_t kLoopRankTile = 64u;

__launch_bounds__(kMTurnThreads)
__global__ void k_loop_iter_condition(
    float* __restrict__ residual_f32,
    float* __restrict__ save_entry_f32,
    const float* __restrict__ entry_f32,
    float* __restrict__ scratch_x_f32,
    const float* __restrict__ mix_vec_f32,
    float mix_scalar,
    const float* __restrict__ iter_norm_w_f32,
    const float* __restrict__ scale_vec_f32,
    float scale_scalar,
    const float* __restrict__ down_w_f32,
    const float* __restrict__ up_w_f32,
    uint32_t rank,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    uint32_t H,
    float rms_eps,
    float iter_rms_eps) {
    __shared__ float s_wave[kMTurnWaves];
    __shared__ float s_z[kLoopRankTile];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const size_t   row_off = static_cast<size_t>(t) * static_cast<size_t>(H);
    const float    inv_h   = 1.0f / static_cast<float>(H);

    // 1. Optional loop-entry snapshot before iter 0 conditioning
    if (save_entry_f32 != nullptr) {
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            save_entry_f32[row_off + h] = residual_f32[row_off + h];
        }
        __syncthreads();
    }

    // 2. Optional residual input mixing: x = (1 - a) * x + a * entry
    if (entry_f32 != nullptr && (mix_vec_f32 != nullptr || mix_scalar != 0.0f)) {
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float a = (mix_vec_f32 != nullptr) ? mix_vec_f32[h] : mix_scalar;
            const float x = residual_f32[row_off + h];
            const float e = entry_f32[row_off + h];
            residual_f32[row_off + h] = fmaf(a, e - x, x);
        }
        __syncthreads();
    }

    // 3. Optional per-iteration RMSNorm gain
    if (iter_norm_w_f32 != nullptr) {
        float ss = 0.0f;
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float x = residual_f32[row_off + h];
            ss = fmaf(x, x, ss);
        }
        const float sum_ss  = block256_sum_deterministic(ss, s_wave);
        const float inv_rms = rsqrtf(sum_ss * inv_h + iter_rms_eps);
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            residual_f32[row_off + h] = (residual_f32[row_off + h] * inv_rms) * iter_norm_w_f32[h];
        }
        __syncthreads();
    }

    // 4. Optional per-iteration residual scaling
    if (scale_vec_f32 != nullptr || scale_scalar != 1.0f) {
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float sc = (scale_vec_f32 != nullptr) ? scale_vec_f32[h] : scale_scalar;
            residual_f32[row_off + h] *= sc;
        }
        __syncthreads();
    }

    // 5. Optional per-iteration low-rank residual adapter: x += up(down(x))
    if (down_w_f32 != nullptr && up_w_f32 != nullptr && scratch_x_f32 != nullptr && rank > 0u) {
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            scratch_x_f32[row_off + h] = residual_f32[row_off + h];
        }
        __syncthreads();

        const uint32_t wave_id = tid >> 5u;
        const uint32_t lane    = tid & 31u;
        for (uint32_t r0 = 0u; r0 < rank; r0 += kLoopRankTile) {
            const uint32_t tile_r = (rank - r0 < kLoopRankTile) ? (rank - r0) : kLoopRankTile;
            for (uint32_t dr = wave_id; dr < tile_r; dr += kMTurnWaves) {
                const uint32_t r = r0 + dr;
                const float* drow = down_w_f32 + static_cast<size_t>(r) * static_cast<size_t>(H);
                float acc = 0.0f;
                for (uint32_t h = lane; h < H; h += 32u) {
                    acc = fmaf(drow[h], scratch_x_f32[row_off + h], acc);
                }
                const float sum = wave32_sum(acc);
                if (lane == 0u) {
                    s_z[dr] = sum;
                }
            }
            __syncthreads();

            for (uint32_t h = tid; h < H; h += kMTurnThreads) {
                const float* urow = up_w_f32 + static_cast<size_t>(h) * static_cast<size_t>(rank) + r0;
                float delta = 0.0f;
                for (uint32_t dr = 0u; dr < tile_r; ++dr) {
                    delta = fmaf(urow[dr], s_z[dr], delta);
                }
                residual_f32[row_off + h] += delta;
            }
            __syncthreads();
        }
    }

    // 6. Optional fused pre-attention RMSNorm -> FP16 for next looped layer
    if (norm_out_f16 != nullptr) {
        if (pre_norm_w_f32 != nullptr) {
            float ss_pre = 0.0f;
            for (uint32_t h = tid; h < H; h += kMTurnThreads) {
                const float x = residual_f32[row_off + h];
                ss_pre = fmaf(x, x, ss_pre);
            }
            const float sum_pre     = block256_sum_deterministic(ss_pre, s_wave);
            const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
            for (uint32_t h = tid; h < H; h += kMTurnThreads) {
                const float x = residual_f32[row_off + h];
                norm_out_f16[row_off + h] = kv_f32_to_u16_f16((x * inv_rms_pre) * pre_norm_w_f32[h]);
            }
        } else {
            for (uint32_t h = tid; h < H; h += kMTurnThreads) {
                norm_out_f16[row_off + h] = kv_f32_to_u16_f16(residual_f32[row_off + h]);
            }
        }
    }
}

} // namespace

core::Status hip_launch_loop_iter_condition(
    const runtime::HipStream& stream,
    const LoopIterConditionParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_loop_iter_condition,
        dim3(params.T, 1u, 1u),
        dim3(kMTurnThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.residual_f32,
        params.save_entry_f32,
        params.entry_f32,
        params.scratch_x_f32,
        params.mix_vec_f32,
        params.mix_scalar,
        params.iter_norm_w_f32,
        params.scale_vec_f32,
        params.scale_scalar,
        params.down_w_f32,
        params.up_w_f32,
        params.rank,
        params.pre_norm_w_f32,
        static_cast<uint16_t*>(params.norm_out_f16),
        params.H,
        params.rms_eps,
        params.iter_rms_eps);
    return check_hip_launch("k_loop_iter_condition");
}

} // namespace valinor::engine::kernels::detail
