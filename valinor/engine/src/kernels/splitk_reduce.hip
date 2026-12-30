#include "quant_registry.hpp"
#include "wmma_adapter.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace valinor::engine::kernels::detail {

namespace {

constexpr uint32_t kReduceThreads = 256u;

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_f32_vec4(
    const float4* __restrict__ partials4,
    float4* __restrict__ y_f4,
    uint32_t total_elems4,
    uint32_t split_k,
    bool accumulate) {
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems4) {
        return;
    }
    float4 sum = partials4[idx];
    for (uint32_t s = 1u; s < split_k; ++s) {
        const float4 p = partials4[static_cast<size_t>(s) * total_elems4 + idx];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
    }
    if (accumulate) {
        const float4 prev = y_f4[idx];
        sum.x += prev.x;
        sum.y += prev.y;
        sum.z += prev.z;
        sum.w += prev.w;
    }
    y_f4[idx] = sum;
}

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_f32(
    const float* __restrict__ partials,
    float* __restrict__ y_f32,
    uint32_t total_elems,
    uint32_t split_k,
    bool accumulate) {
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (uint32_t s = 0; s < split_k; ++s) {
        sum += partials[static_cast<size_t>(s) * total_elems + idx];
    }
    if (accumulate) {
        y_f32[idx] += sum;
    } else {
        y_f32[idx] = sum;
    }
}

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_f16(
    const float* __restrict__ partials,
    uint16_t* __restrict__ y_f16,
    uint32_t total_elems,
    uint32_t split_k,
    bool accumulate) {
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (uint32_t s = 0; s < split_k; ++s) {
        sum += partials[static_cast<size_t>(s) * total_elems + idx];
    }
    if (accumulate) {
        sum += device::u16_f16_to_f32(y_f16[idx]);
    }
    y_f16[idx] = device::f32_to_u16_f16(sum);
}

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_swiglu_f16(
    const float* __restrict__ partials_gate,
    const float* __restrict__ partials_up,
    uint16_t* __restrict__ y_f16,
    uint32_t total_elems,
    uint32_t split_k) {
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum_g = 0.0f;
    float sum_u = 0.0f;
    for (uint32_t s = 0; s < split_k; ++s) {
        const size_t off = static_cast<size_t>(s) * total_elems + idx;
        sum_g += partials_gate[off];
        sum_u += partials_up[off];
    }
    y_f16[idx] = device::f32_to_u16_f16(device::silu_f32(sum_g) * sum_u);
}

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_qkvg_f16_vec4(QkvgLaunchPack pack) {
    const uint32_t mat_id = blockIdx.y;
    if (mat_id >= pack.n_mats) {
        return;
    }
    const auto& mat = pack.mats[mat_id];
    const uint32_t total_elems4 = (pack.T * mat.rows) >> 2u;
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems4) {
        return;
    }
    const auto* partials4 = reinterpret_cast<const float4*>(mat.partials);
    float4 sum = partials4[idx];
    for (uint32_t s = 1u; s < pack.split_k; ++s) {
        const float4 p = partials4[static_cast<size_t>(s) * total_elems4 + idx];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
    }
    const uint32_t lo = static_cast<uint32_t>(device::f32_to_u16_f16(sum.x)) |
                        (static_cast<uint32_t>(device::f32_to_u16_f16(sum.y)) << 16u);
    const uint32_t hi = static_cast<uint32_t>(device::f32_to_u16_f16(sum.z)) |
                        (static_cast<uint32_t>(device::f32_to_u16_f16(sum.w)) << 16u);
    reinterpret_cast<uint2*>(mat.y_out)[idx] = make_uint2(lo, hi);
}

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_qkvg_f16(QkvgLaunchPack pack) {
    const uint32_t mat_id = blockIdx.y;
    if (mat_id >= pack.n_mats) {
        return;
    }
    const auto& mat = pack.mats[mat_id];
    const uint32_t total_elems = pack.T * mat.rows;
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (uint32_t s = 0; s < pack.split_k; ++s) {
        sum += mat.partials[static_cast<size_t>(s) * total_elems + idx];
    }
    static_cast<uint16_t*>(mat.y_out)[idx] = device::f32_to_u16_f16(sum);
}

// Deadlock-free fixed-order FP16 reduction for 2-way K-split straggler tiles emitted by
// k_qkvg_prefill_gfx12_fp8_128x128: adds split-0 partial tile [128x128] into split-1 Y_f16.
__launch_bounds__(kReduceThreads)
__global__ void k_qkvg_fp8_straggler_add_f16(QkvgLaunchPack pack) {
    const uint32_t strag_idx  = blockIdx.x;
    const uint32_t grid_m     = pack.total_pref128_tiles;
    const uint32_t grid_n     = (pack.T + 127u) >> 7u;
    const uint32_t linear_bid = pack.fp8_split_base_tile + strag_idx;
    constexpr uint32_t kGroupM = 8u;
    const uint32_t num_pid_in_group = kGroupM * grid_n;
    const uint32_t group_id         = linear_bid / num_pid_in_group;
    const uint32_t first_pid_m      = group_id * kGroupM;
    const uint32_t group_size_m     = (first_pid_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_pid_m);
    const uint32_t rem              = linear_bid - group_id * num_pid_in_group;
    const uint32_t pid_m            = first_pid_m + (rem % group_size_m);
    const uint32_t pid_n            = rem / group_size_m;

    uint32_t mat_id = 0u;
    for (uint32_t m = 1u; m < pack.n_mats; ++m) {
        if (pid_m >= pack.mats[m].tile128_offset) {
            mat_id = m;
        }
    }
    const auto&     mat     = pack.mats[mat_id];
    const uint32_t  n_block = (pid_m - mat.tile128_offset) << 7u;
    const uint32_t  t_block = pid_n << 7u;
    const uint32_t  T          = pack.T;
    const uint32_t  N          = mat.rows;
    auto*           Y_f16      = static_cast<uint16_t*>(mat.y_out);
    const uint32_t  n_partials = (pack.fp8_straggler_ways > 1u) ? (pack.fp8_straggler_ways - 1u) : 1u;
    const uint16_t* strag      = pack.fp8_straggler_buf + static_cast<size_t>(strag_idx) * n_partials * 16384u;

    const uint32_t tid = threadIdx.x;
    const bool vec16_ok =
        ((N & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(Y_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(strag) & 15u) == 0u) &&
        (n_block + 128u <= N) &&
        (t_block + 128u <= T);
    if (vec16_ok) {
        #pragma unroll 4
        for (uint32_t c = tid; c < 2048u; c += kReduceThreads) {
            const uint32_t t_l   = c >> 4u;
            const uint32_t n_l8  = (c & 15u) << 3u;
            const size_t   y_off = static_cast<size_t>(t_block + t_l) * N + n_block + n_l8;
            const uint4    b_u4  = *reinterpret_cast<const uint4*>(Y_f16 + y_off);
            uint16_t b[8], out[8];
            __builtin_memcpy(b, &b_u4, 16u);
            float acc[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[e] = device::u16_f16_to_f32(b[e]);
            }
            for (uint32_t s = 0u; s < n_partials; ++s) {
                const auto* strag_u4 = reinterpret_cast<const uint4*>(strag + static_cast<size_t>(s) * 16384u);
                const uint4 a_u4     = strag_u4[c];
                uint16_t a[8];
                __builtin_memcpy(a, &a_u4, 16u);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc[e] += device::u16_f16_to_f32(a[e]);
                }
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                out[e] = device::f32_to_u16_f16(acc[e]);
            }
            uint4 res{};
            __builtin_memcpy(&res, out, 16u);
            *reinterpret_cast<uint4*>(Y_f16 + y_off) = res;
        }
    } else {
        for (uint32_t idx = tid; idx < 16384u; idx += kReduceThreads) {
            const uint32_t t_g = t_block + (idx >> 7u);
            const uint32_t n_g = n_block + (idx & 127u);
            if (t_g < T && n_g < N) {
                const size_t y_off = static_cast<size_t>(t_g) * N + n_g;
                float sum = device::u16_f16_to_f32(Y_f16[y_off]);
                for (uint32_t s = 0u; s < n_partials; ++s) {
                    sum += device::u16_f16_to_f32(strag[static_cast<size_t>(s) * 16384u + idx]);
                }
                Y_f16[y_off] = device::f32_to_u16_f16(sum);
            }
        }
    }
}

core::Status check_err(const char* name) {
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(name);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

} // namespace

core::Status launch_splitk_reduce_f32(
    const runtime::HipStream& stream,
    const float* partials,
    float* y_f32,
    uint32_t T,
    uint32_t N,
    uint32_t split_k,
    bool accumulate) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t total = T * N;
    const bool aligned4 =
        ((total & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(partials) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u);
    if (aligned4) {
        const uint32_t total4 = total >> 2u;
        const uint32_t grid4  = (total4 + kReduceThreads - 1u) / kReduceThreads;
        hipLaunchKernelGGL(
            k_splitk_reduce_f32_vec4,
            dim3(grid4),
            dim3(kReduceThreads),
            0,
            stream.native_handle(),
            reinterpret_cast<const float4*>(partials),
            reinterpret_cast<float4*>(y_f32),
            total4, split_k, accumulate);
        return check_err("k_splitk_reduce_f32_vec4");
    }
    const uint32_t grid  = (total + kReduceThreads - 1u) / kReduceThreads;
    hipLaunchKernelGGL(
        k_splitk_reduce_f32,
        dim3(grid),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        partials, y_f32, total, split_k, accumulate);
    return check_err("k_splitk_reduce_f32");
}

core::Status launch_splitk_reduce_f16(
    const runtime::HipStream& stream,
    const float* partials,
    void* y_f16,
    uint32_t T,
    uint32_t N,
    uint32_t split_k,
    bool accumulate) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t total = T * N;
    const uint32_t grid  = (total + kReduceThreads - 1u) / kReduceThreads;
    hipLaunchKernelGGL(
        k_splitk_reduce_f16,
        dim3(grid),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        partials, static_cast<uint16_t*>(y_f16), total, split_k, accumulate);
    return check_err("k_splitk_reduce_f16");
}

core::Status launch_splitk_reduce_swiglu_f16(
    const runtime::HipStream& stream,
    const float* partials_gate,
    const float* partials_up,
    void* y_f16,
    uint32_t T,
    uint32_t N,
    uint32_t split_k) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t total = T * N;
    const uint32_t grid  = (total + kReduceThreads - 1u) / kReduceThreads;
    hipLaunchKernelGGL(
        k_splitk_reduce_swiglu_f16,
        dim3(grid),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        partials_gate, partials_up, static_cast<uint16_t*>(y_f16), total, split_k);
    return check_err("k_splitk_reduce_swiglu_f16");
}

core::Status launch_splitk_reduce_qkvg_f16(
    const runtime::HipStream& stream,
    const QkvgLaunchPack& pack) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    uint32_t max_elems = 0;
    bool all_aligned4 = true;
    for (uint32_t m = 0; m < pack.n_mats; ++m) {
        const uint32_t e = pack.T * pack.mats[m].rows;
        if (e > max_elems) {
            max_elems = e;
        }
        if (((e & 3u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(pack.mats[m].partials) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(pack.mats[m].y_out) & 7u) != 0u)) {
            all_aligned4 = false;
        }
    }
    if (all_aligned4) {
        const uint32_t max_elems4 = max_elems >> 2u;
        const uint32_t grid_x4    = (max_elems4 + kReduceThreads - 1u) / kReduceThreads;
        hipLaunchKernelGGL(
            k_splitk_reduce_qkvg_f16_vec4,
            dim3(grid_x4, pack.n_mats),
            dim3(kReduceThreads),
            0,
            stream.native_handle(),
            pack);
        return check_err("k_splitk_reduce_qkvg_f16_vec4");
    }
    const uint32_t grid_x = (max_elems + kReduceThreads - 1u) / kReduceThreads;
    hipLaunchKernelGGL(
        k_splitk_reduce_qkvg_f16,
        dim3(grid_x, pack.n_mats),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        pack);
    return check_err("k_splitk_reduce_qkvg_f16");
}

core::Status launch_qkvg_fp8_straggler_add_f16(
    const runtime::HipStream& stream,
    const QkvgLaunchPack& pack) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t grid_n  = (pack.T + 127u) >> 7u;
    const uint32_t n_total = pack.total_pref128_tiles * grid_n;
    if (pack.fp8_straggler_buf == nullptr || pack.fp8_split_base_tile >= n_total) {
        return core::Status::Ok();
    }
    const uint32_t n_strag = n_total - pack.fp8_split_base_tile;
    hipLaunchKernelGGL(
        k_qkvg_fp8_straggler_add_f16,
        dim3(n_strag),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        pack);
    return check_err("k_qkvg_fp8_straggler_add_f16");
}

namespace {

// Single-pass register-cached FP16 -> OCP FP8 E4M3FN per-token quantizer (gfx12).
// Holds `kIters` uint4 chunks in VGPRs across the amax reduction so Pass 2 never
// re-reads X from DRAM/L2 (eliminating 40% of quantizer traffic on W_qkvg/W_o/SwiGLU/W_down!).
template <uint32_t kIters, uint32_t kMinBlocks>
__launch_bounds__(256, kMinBlocks)
__global__ void k_quantize_act_fp8_tok_reg(
    const _Float16* __restrict__ X,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ sx_tok,
    uint32_t T,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t t = blockIdx.x;
    if (t >= T) {
        return;
    }
    const uint32_t tid     = threadIdx.x;
    const auto*    row_u4  = reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K);
    const uint32_t k8      = K >> 3u;

    uint4 cache[kIters];
    float amax = 0.0f;

    #pragma unroll
    for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t i = tid + it * 256u;
        if (i < k8) {
            const uint4 raw = row_u4[i];
            cache[it]       = raw;
            _Float16 h[8];
            __builtin_memcpy(h, &raw, 16u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                amax = fmaxf(amax, fabsf(static_cast<float>(h[j])));
            }
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    }
    __shared__ float s_max[8];
    if ((tid & 31u) == 0u) {
        s_max[tid >> 5u] = amax;
    }
    device::lds_barrier();
    if (tid == 0u) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, s_max[w]);
        }
        s_max[0]  = m;
        // 240.0f (0x77) is exact in OCP FP8 E4M3FN (0.0% gain bias on max outlier) with 1.87x
        // saturation headroom below 448.0f (0x7E) / 0x7F NaN.
        sx_tok[t] = (m > 1e-30f) ? (m * (1.0f / 240.0f)) : 0.0f;
    }
    device::lds_barrier();

    const float m     = s_max[0];
    const float inv_s = (m > 1e-30f) ? (240.0f / m) : 0.0f;
    auto* dst = reinterpret_cast<uint2*>(x_fp8 + static_cast<size_t>(t) * K);

    #pragma unroll
    for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t i = tid + it * 256u;
        if (i < k8) {
            _Float16 h[8];
            __builtin_memcpy(h, &cache[it], 16u);
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            p0 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[0]) * inv_s, static_cast<float>(h[1]) * inv_s, p0);
            p0 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[2]) * inv_s, static_cast<float>(h[3]) * inv_s, p0);
            p1 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[4]) * inv_s, static_cast<float>(h[5]) * inv_s, p1);
            p1 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[6]) * inv_s, static_cast<float>(h[7]) * inv_s, p1);
            dst[i] = make_uint2(p0, p1);
        }
    }
#else
    (void)X; (void)x_fp8; (void)sx_tok; (void)T; (void)K;
#endif
}

__launch_bounds__(256)
__global__ void k_quantize_act_fp8_tok(
    const _Float16* __restrict__ X,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ sx_tok,
    uint32_t T,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t t = blockIdx.x;
    if (t >= T) {
        return;
    }
    const uint32_t tid    = threadIdx.x;
    const uint32_t stride = 256u;
    const _Float16* row   = X + static_cast<size_t>(t) * K;
    const uint32_t k8     = K >> 3u;

    float amax = 0.0f;
    for (uint32_t i = tid; i < k8; i += stride) {
        const uint4 raw = reinterpret_cast<const uint4*>(row)[i];
        _Float16 h[8];
        __builtin_memcpy(h, &raw, 16u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            amax = fmaxf(amax, fabsf(static_cast<float>(h[j])));
        }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    }
    __shared__ float s_max[8];
    if ((tid & 31u) == 0u) {
        s_max[tid >> 5u] = amax;
    }
    device::lds_barrier();
    if (tid == 0u) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, s_max[w]);
        }
        s_max[0]  = m;
        // 240.0f (0x77) is exact in OCP FP8 E4M3FN (0.0% gain bias on max outlier) with 1.87x
        // saturation headroom below 448.0f (0x7E) / 0x7F NaN.
        sx_tok[t] = (m > 1e-30f) ? (m * (1.0f / 240.0f)) : 0.0f;
    }
    device::lds_barrier();

    const float m     = s_max[0];
    const float inv_s = (m > 1e-30f) ? (240.0f / m) : 0.0f;
    auto* dst = reinterpret_cast<uint2*>(x_fp8 + static_cast<size_t>(t) * K);
    for (uint32_t i = tid; i < k8; i += stride) {
        const uint4 raw = reinterpret_cast<const uint4*>(row)[i];
        _Float16 h[8];
        __builtin_memcpy(h, &raw, 16u);
        uint32_t p0 = 0u;
        uint32_t p1 = 0u;
        p0 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[0]) * inv_s, static_cast<float>(h[1]) * inv_s, p0);
        p0 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[2]) * inv_s, static_cast<float>(h[3]) * inv_s, p0);
        p1 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[4]) * inv_s, static_cast<float>(h[5]) * inv_s, p1);
        p1 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[6]) * inv_s, static_cast<float>(h[7]) * inv_s, p1);
        dst[i] = make_uint2(p0, p1);
    }
#else
    (void)X; (void)x_fp8; (void)sx_tok; (void)T; (void)K;
#endif
}

// WP 1D.2: Contiguous-tiled FP16 -> OCP FP8 E4M3FN per-token quantizer (gfx12).
// Layout: [T_pad / 128, K / 32, 128, 32] (each 4 KiB tile is 128 tokens x 32 K-cols contiguous).
//   - 1 Wave32 per token (8 tokens per 256-thread CTA, grid = T_pad / 8)
//   - Pure __shfl_xor wave amax reduction (0 LDS barriers for amax)
//   - Double-buffered bank-conflict-free LDS transpose s_fp8[2][8][36] (4.5 KiB)
//     emitting 1 contiguous 256 B wave store per superblock with branchless tail zero-padding!
template <uint32_t kMaxChunks256, uint32_t kMinBlocks>
__launch_bounds__(256, kMinBlocks)
__global__ void k_quantize_act_fp8_tok_tiled_reg(
    const _Float16* __restrict__ X,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ sx_tok,
    uint32_t T,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t tid      = threadIdx.x;
    const uint32_t wid      = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t t        = (blockIdx.x << 3u) + wid;
    const bool     valid_t  = (t < T);
    const uint32_t n_chunks = K >> 8u;
    const uint32_t total_sb = n_chunks << 3u;

    uint4 cache[kMaxChunks256];
    float amax = 0.0f;

    if (valid_t) {
        const auto* row_u4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K);
        #pragma unroll
        for (uint32_t it = 0u; it < kMaxChunks256; ++it) {
            if (it < n_chunks) {
                const uint4 raw = row_u4[(it << 5u) + lane];
                cache[it]       = raw;
                _Float16 h[8];
                __builtin_memcpy(h, &raw, 16u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    amax = fmaxf(amax, fabsf(static_cast<float>(h[j])));
                }
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, d, 32));
        }
        if (lane == 0u) {
            sx_tok[t] = (amax > 1e-30f) ? (amax * (1.0f / 240.0f)) : 0.0f;
        }
    }

    const float    inv_s      = (valid_t && amax > 1e-30f) ? (240.0f / amax) : 0.0f;
    const uint32_t t_blk      = blockIdx.x >> 4u;
    const uint32_t t_loc_base = (blockIdx.x & 15u) << 3u;
    uint8_t* const x_blk_base = x_fp8
                              + static_cast<size_t>(t_blk) * total_sb * 4096ull
                              + static_cast<size_t>(t_loc_base) * 32ull;

    __shared__ uint2 s_fp8[2][8][36];
    const uint32_t tok_in_cta = lane >> 2u;
    const uint32_t r_col      = (wid << 2u) | (lane & 3u);

    #pragma unroll
    for (uint32_t it = 0u; it < kMaxChunks256; ++it) {
        if (it < n_chunks) {
            const uint32_t buf    = it & 1u;
            uint2          packed = make_uint2(0u, 0u);
            if (valid_t) {
                _Float16 h[8];
                __builtin_memcpy(h, &cache[it], 16u);
                uint32_t p0 = 0u;
                uint32_t p1 = 0u;
                p0 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[0]) * inv_s, static_cast<float>(h[1]) * inv_s, p0);
                p0 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[2]) * inv_s, static_cast<float>(h[3]) * inv_s, p0);
                p1 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[4]) * inv_s, static_cast<float>(h[5]) * inv_s, p1);
                p1 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[6]) * inv_s, static_cast<float>(h[7]) * inv_s, p1);
                packed = make_uint2(p0, p1);
            }
            s_fp8[buf][wid][lane] = packed;
            device::lds_barrier();
            const uint2    v      = s_fp8[buf][tok_in_cta][r_col];
            const uint32_t sb_abs = (it << 3u) + wid;
            reinterpret_cast<uint2*>(x_blk_base + static_cast<size_t>(sb_abs) * 4096ull)[lane] = v;
        }
    }
#else
    (void)X; (void)x_fp8; (void)sx_tok; (void)T; (void)K;
#endif
}

// Single-pass register-cached tiled quantizer for medium-to-large K (4096 < K <= 20480,
// e.g. K=5120/6144/6656/8192/14336/16384/19968 W_down): avoids 2nd DRAM read of X (> 64 MiB MALL)
// while keeping VGPR usage <= 64 (0 spills) and high WGP occupancy so concurrent tokens write-combine
// inside L2 into contiguous 4 KiB (t_blk, sb_abs) tiles.
template <uint32_t kIters, uint32_t kMinBlocks>
__launch_bounds__(256, kMinBlocks)
__global__ void k_quantize_act_fp8_tok_tiled_1tok(
    const _Float16* __restrict__ X,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ sx_tok,
    uint32_t T,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t t         = blockIdx.x;
    const uint32_t tid       = threadIdx.x;
    const uint32_t k8        = K >> 3u;
    const uint32_t total_sb  = K >> 5u;
    const uint32_t t_blk     = t >> 7u;
    const uint32_t t_loc     = t & 127u;
    uint8_t* const x_row_blk = x_fp8
                             + static_cast<size_t>(t_blk) * total_sb * 4096ull
                             + static_cast<size_t>(t_loc) * 32ull;

    if (t >= T) {
        #pragma unroll
        for (uint32_t it = 0u; it < kIters; ++it) {
            const uint32_t i = tid + it * 256u;
            if (i < k8) {
                const uint32_t sb_abs = i >> 2u;
                const uint32_t w8     = i & 3u;
                *reinterpret_cast<uint2*>(x_row_blk + static_cast<size_t>(sb_abs) * 4096ull + w8 * 8u) =
                    make_uint2(0u, 0u);
            }
        }
        return;
    }

    const auto* row_u4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K);
    uint4 cache[kIters];
    float amax = 0.0f;

    #pragma unroll
    for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t i = tid + it * 256u;
        if (i < k8) {
            const uint4 raw = row_u4[i];
            cache[it]       = raw;
            _Float16 h[8];
            __builtin_memcpy(h, &raw, 16u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                amax = fmaxf(amax, fabsf(static_cast<float>(h[j])));
            }
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    }
    __shared__ float s_max[8];
    if ((tid & 31u) == 0u) {
        s_max[tid >> 5u] = amax;
    }
    device::lds_barrier();
    if (tid == 0u) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, s_max[w]);
        }
        s_max[0]  = m;
        sx_tok[t] = (m > 1e-30f) ? (m * (1.0f / 240.0f)) : 0.0f;
    }
    device::lds_barrier();

    const float m     = s_max[0];
    const float inv_s = (m > 1e-30f) ? (240.0f / m) : 0.0f;

    #pragma unroll
    for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t i = tid + it * 256u;
        if (i < k8) {
            _Float16 h[8];
            __builtin_memcpy(h, &cache[it], 16u);
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            p0 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[0]) * inv_s, static_cast<float>(h[1]) * inv_s, p0);
            p0 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[2]) * inv_s, static_cast<float>(h[3]) * inv_s, p0);
            p1 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[4]) * inv_s, static_cast<float>(h[5]) * inv_s, p1);
            p1 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[6]) * inv_s, static_cast<float>(h[7]) * inv_s, p1);
            const uint32_t sb_abs = i >> 2u;
            const uint32_t w8     = i & 3u;
            *reinterpret_cast<uint2*>(x_row_blk + static_cast<size_t>(sb_abs) * 4096ull + w8 * 8u) =
                make_uint2(p0, p1);
        }
    }
#else
    (void)X; (void)x_fp8; (void)sx_tok; (void)T; (void)K;
#endif
}

// Two-pass zero-spill contiguous-tiled quantizer for ultra-wide K > 20480.
__launch_bounds__(256, 4)
__global__ void k_quantize_act_fp8_tok_tiled(
    const _Float16* __restrict__ X,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ sx_tok,
    uint32_t T,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t tid      = threadIdx.x;
    const uint32_t wid      = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t t        = (blockIdx.x << 3u) + wid;
    const bool     valid_t  = (t < T);
    const uint32_t n_chunks = K >> 8u;
    const uint32_t total_sb = n_chunks << 3u;
    const auto*    row_u4   = valid_t ? reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K) : nullptr;

    float amax = 0.0f;
    if (valid_t) {
        for (uint32_t it = 0u; it < n_chunks; ++it) {
            const uint4 raw = row_u4[(it << 5u) + lane];
            _Float16 h[8];
            __builtin_memcpy(h, &raw, 16u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                amax = fmaxf(amax, fabsf(static_cast<float>(h[j])));
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, d, 32));
        }
        if (lane == 0u) {
            sx_tok[t] = (amax > 1e-30f) ? (amax * (1.0f / 240.0f)) : 0.0f;
        }
    }

    const float    inv_s      = (valid_t && amax > 1e-30f) ? (240.0f / amax) : 0.0f;
    const uint32_t t_blk      = blockIdx.x >> 4u;
    const uint32_t t_loc_base = (blockIdx.x & 15u) << 3u;
    uint8_t* const x_blk_base = x_fp8
                              + static_cast<size_t>(t_blk) * total_sb * 4096ull
                              + static_cast<size_t>(t_loc_base) * 32ull;

    __shared__ uint2 s_fp8[2][8][36];
    const uint32_t tok_in_cta = lane >> 2u;
    const uint32_t r_col      = (wid << 2u) | (lane & 3u);

    for (uint32_t it = 0u; it < n_chunks; ++it) {
        const uint32_t buf    = it & 1u;
        uint2          packed = make_uint2(0u, 0u);
        if (valid_t) {
            const uint4 raw = row_u4[(it << 5u) + lane];
            _Float16 h[8];
            __builtin_memcpy(h, &raw, 16u);
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            p0 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[0]) * inv_s, static_cast<float>(h[1]) * inv_s, p0);
            p0 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[2]) * inv_s, static_cast<float>(h[3]) * inv_s, p0);
            p1 = device::cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[4]) * inv_s, static_cast<float>(h[5]) * inv_s, p1);
            p1 = device::cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(h[6]) * inv_s, static_cast<float>(h[7]) * inv_s, p1);
            packed = make_uint2(p0, p1);
        }
        s_fp8[buf][wid][lane] = packed;
        device::lds_barrier();
        const uint2    v      = s_fp8[buf][tok_in_cta][r_col];
        const uint32_t sb_abs = (it << 3u) + wid;
        reinterpret_cast<uint2*>(x_blk_base + static_cast<size_t>(sb_abs) * 4096ull)[lane] = v;
    }
#else
    (void)X; (void)x_fp8; (void)sx_tok; (void)T; (void)K;
#endif
}

} // namespace

core::Status launch_quantize_act_fp8_tok(
    const runtime::HipStream& stream,
    const void* x_f16,
    uint8_t* x_fp8,
    float* sx_tok,
    uint32_t T,
    uint32_t K,
    bool tiled_layout) {
    if (T == 0u) {
        return core::Status::Ok();
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    if (tiled_layout) {
        if (K == 0u || (K & 255u) != 0u) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_quantize_act_fp8_tok: tiled layout requires K > 0 and K % 256 == 0");
        }
        const uint32_t t_pad    = gfx12_act_fp8_padded_tokens(T);
        const uint32_t grid     = t_pad >> 3u;
        const uint32_t n_chunks = K >> 8u;
        const uint32_t k8       = K >> 3u;
        if (n_chunks <= 8u) {
            hipLaunchKernelGGL(
                (k_quantize_act_fp8_tok_tiled_reg<8u, 4u>),
                dim3(grid),
                dim3(256u),
                0,
                stream.native_handle(),
                static_cast<const _Float16*>(x_f16),
                x_fp8,
                sx_tok,
                T,
                K);
        } else if (n_chunks <= 16u) {
            hipLaunchKernelGGL(
                (k_quantize_act_fp8_tok_tiled_reg<16u, 2u>),
                dim3(grid),
                dim3(256u),
                0,
                stream.native_handle(),
                static_cast<const _Float16*>(x_f16),
                x_fp8,
                sx_tok,
                T,
                K);
        } else if (k8 <= 1024u) {
            hipLaunchKernelGGL(
                (k_quantize_act_fp8_tok_tiled_1tok<4u, 4u>),
                dim3(t_pad),
                dim3(256u),
                0,
                stream.native_handle(),
                static_cast<const _Float16*>(x_f16),
                x_fp8,
                sx_tok,
                T,
                K);
        } else if (k8 <= 2560u) {
            hipLaunchKernelGGL(
                (k_quantize_act_fp8_tok_tiled_1tok<10u, 2u>),
                dim3(t_pad),
                dim3(256u),
                0,
                stream.native_handle(),
                static_cast<const _Float16*>(x_f16),
                x_fp8,
                sx_tok,
                T,
                K);
        } else {
            hipLaunchKernelGGL(
                k_quantize_act_fp8_tok_tiled,
                dim3(grid),
                dim3(256u),
                0,
                stream.native_handle(),
                static_cast<const _Float16*>(x_f16),
                x_fp8,
                sx_tok,
                T,
                K);
        }
        return check_err("k_quantize_act_fp8_tok_tiled");
    }
    const uint32_t k8 = K >> 3u;
    if (k8 <= 512u) {
        hipLaunchKernelGGL(
            (k_quantize_act_fp8_tok_reg<2u, 4u>),
            dim3(T),
            dim3(256u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_f16),
            x_fp8,
            sx_tok,
            T,
            K);
    } else if (k8 <= 1024u) {
        hipLaunchKernelGGL(
            (k_quantize_act_fp8_tok_reg<4u, 4u>),
            dim3(T),
            dim3(256u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_f16),
            x_fp8,
            sx_tok,
            T,
            K);
    } else if (k8 <= 2560u) {
        hipLaunchKernelGGL(
            (k_quantize_act_fp8_tok_reg<10u, 2u>),
            dim3(T),
            dim3(256u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_f16),
            x_fp8,
            sx_tok,
            T,
            K);
    } else {
        hipLaunchKernelGGL(
            k_quantize_act_fp8_tok,
            dim3(T),
            dim3(256u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_f16),
            x_fp8,
            sx_tok,
            T,
            K);
    }
    return check_err("k_quantize_act_fp8_tok");
}

namespace {
__launch_bounds__(32)
__global__ void k_splitk_reduce_preload_nop() {}
} // namespace

core::Status hip_preload_splitk_reduce_module(const runtime::HipStream& stream) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_splitk_reduce_preload_nop,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle());
    return check_err("k_splitk_reduce_preload_nop");
}

} // namespace valinor::engine::kernels::detail
