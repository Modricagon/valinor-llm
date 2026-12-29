#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif
#if !defined(__GFX11__) && !defined(__GFX12__)
#error "Valinor Native WMMA adapter supports RDNA3 (__GFX11__) and RDNA4 (__GFX12__) Wave32 targets only (ADR-0003)"
#endif
extern "C" __device__ float __ocml_native_exp2_f32(float);
#endif

namespace valinor::engine::kernels::device {

using Float8  = float __attribute__((ext_vector_type(8)));
using Half8   = _Float16 __attribute__((ext_vector_type(8)));
using Half16  = _Float16 __attribute__((ext_vector_type(16)));
using Int32x2 = int32_t __attribute__((ext_vector_type(2)));
using Int32x8 = int32_t __attribute__((ext_vector_type(8)));

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
using WmmaFragAB = Half8;
inline constexpr uint32_t kWmmaFragHalves = 8u;
#else
using WmmaFragAB = Half16;
inline constexpr uint32_t kWmmaFragHalves = 16u;
#endif

__device__ __forceinline__ Float8 wmma_zero_acc() {
    Float8 z = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    return z;
}

__device__ __forceinline__ WmmaFragAB wmma_zero_ab() {
    WmmaFragAB z{};
    return z;
}

// Workgroup-scoped LDS-only barrier (ZERO global L0/L1 cache invalidation, ZERO stall on
// read-only global prefetches!). Use ONLY when waves communicate solely via __shared__ LDS
// and all global memory inputs are read-only across the barrier.
__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Execute Wave32 16x16x16 FP16 -> FP32 WMMA: D = A * B + C.
// A is 16x16 (M x K), B is 16x16 (K x N), C/D is 16x16 (M x N).
__device__ __forceinline__ Float8 wmma_f32_16x16x16_f16(
    const WmmaFragAB& a,
    const WmmaFragAB& b,
    const Float8& c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
#else
    (void)a;
    (void)b;
    return c;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
// RDNA 4 (gfx12) native Wave32 16x16x16 OCP FP8 E4M3FN -> FP32 WMMA (2x FP16 WMMA rate).
__device__ __forceinline__ Float8 wmma_f32_16x16x16_fp8_fp8(
    const Int32x2& a,
    const Int32x2& b,
    const Float8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

// RDNA 4 (gfx12) native Wave32 16x16x16 INT8/UINT8 -> INT32 WMMA (2x FP16 WMMA rate).
template <bool kASigned, bool kBSigned>
__device__ __forceinline__ Int32x8 wmma_i32_16x16x16_iu8(
    const Int32x2& a,
    const Int32x2& b,
    const Int32x8& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(kASigned, a, kBSigned, b, c, false);
}

// RDNA 4 (gfx12) native packed FP32 -> OCP FP8 E4M3FN conversion (2 floats -> 2 bytes).
template <bool kHighHalf>
__device__ __forceinline__ uint32_t cvt_pk_fp8_f32_gfx12(
    float a,
    float b,
    uint32_t old_word) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_cvt_pk_fp8_f32(a, b, static_cast<int>(old_word), kHighHalf));
}
#endif

// Output / accumulator coordinate mapping for D[m, n] held at lane `lane` (0..31),
// VGPR element `elem_idx` (0..7):
//   - Both gfx11 and gfx12: col n = lane & 15
//   - gfx12 (RDNA4, silicon-verified on RX 9070 XT): row m = (lane >> 4) * 8 + elem_idx
//   - gfx11 (RDNA3, AMD ISA):                        row m = elem_idx * 2 + (lane >> 4)
__device__ __forceinline__ uint32_t wmma_out_row(uint32_t lane, uint32_t elem_idx) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return ((lane >> 4u) << 3u) + elem_idx;
#else
    return (elem_idx << 1u) + (lane >> 4u);
#endif
}

__device__ __forceinline__ uint32_t wmma_out_col(uint32_t lane) {
    return lane & 15u;
}

// Pack two _Float16 values into one uint32_t register.
__device__ __forceinline__ uint32_t pack_f16x2(_Float16 a, _Float16 b) {
    uint16_t ua = 0;
    uint16_t ub = 0;
    __builtin_memcpy(&ua, &a, sizeof(uint16_t));
    __builtin_memcpy(&ub, &b, sizeof(uint16_t));
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16u);
}

// Pack two floats (rounded to FP16) into one uint32_t register.
__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float a, float b) {
    const _Float16 ha = static_cast<_Float16>(a);
    const _Float16 hb = static_cast<_Float16>(b);
    return pack_f16x2(ha, hb);
}

// Convert uint16_t IEEE-754 binary16 bits to float.
__device__ __forceinline__ float u16_f16_to_f32(uint16_t bits) {
    __half h{};
    __builtin_memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

// Convert float to uint16_t IEEE-754 binary16 bits (round-to-nearest-even).
__device__ __forceinline__ uint16_t f32_to_u16_f16(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    __builtin_memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
}

// Load a 16x16 FP16 fragment (row = lane & 15, k = 0..15) from 16B-aligned LDS tile
// with row stride `lds_stride` (in _Float16 elements, must be multiple of 8).
__device__ __forceinline__ WmmaFragAB wmma_load_frag_lds(
    const _Float16* __restrict__ lds_base,
    uint32_t lds_stride,
    uint32_t lane) {
    WmmaFragAB frag{};
    const uint32_t l16 = lane & 15u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t k_off = (lane >> 4u) << 3u;
    const uint4 raw = *reinterpret_cast<const uint4*>(lds_base + l16 * lds_stride + k_off);
    __builtin_memcpy(&frag, &raw, sizeof(WmmaFragAB));
#else
    const _Float16* p = lds_base + l16 * lds_stride;
    const uint4 raw0 = *reinterpret_cast<const uint4*>(p);
    const uint4 raw1 = *reinterpret_cast<const uint4*>(p + 8u);
    uint4 tmp[2] = {raw0, raw1};
    __builtin_memcpy(&frag, tmp, sizeof(WmmaFragAB));
#endif
    return frag;
}

// Zero-branch fast 16x16 FP16 A-fragment loader when row_ptr is guaranteed valid and K % 256 == 0.
__device__ __forceinline__ WmmaFragAB wmma_load_a_row_aligned(
    const _Float16* __restrict__ row_ptr,
    uint32_t k_base,
    uint32_t lane) {
    WmmaFragAB frag{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t k0  = k_base + ((lane >> 4u) << 3u);
    const uint4    raw = *reinterpret_cast<const uint4*>(row_ptr + k0);
    __builtin_memcpy(&frag, &raw, sizeof(WmmaFragAB));
#else
    (void)lane;
    const uint4 raw0 = *reinterpret_cast<const uint4*>(row_ptr + k_base);
    const uint4 raw1 = *reinterpret_cast<const uint4*>(row_ptr + k_base + 8u);
    uint4 tmp[2] = {raw0, raw1};
    __builtin_memcpy(&frag, tmp, sizeof(WmmaFragAB));
#endif
    return frag;
}

// Fast hoisted-pointer 16x16 FP16 A-fragment loader (zero 64-bit mul & zero scalar branch explosion in hot loops!).
__device__ __forceinline__ WmmaFragAB wmma_load_a_row(
    const _Float16* __restrict__ row_ptr,
    uint32_t K,
    uint32_t k_base,
    uint32_t lane,
    bool fast_k16) {
    WmmaFragAB frag = wmma_zero_ab();
    if (row_ptr == nullptr) {
        return frag;
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t k0 = k_base + ((lane >> 4u) << 3u);
    if (fast_k16 && k0 + 8u <= K) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + k0);
        __builtin_memcpy(&frag, &raw, sizeof(WmmaFragAB));
    } else if (k0 < K) {
        const uint32_t lim = (K - k0 < 8u) ? (K - k0) : 8u;
        for (uint32_t i = 0; i < lim; ++i) {
            frag[i] = row_ptr[k0 + i];
        }
    }
#else
    (void)lane;
    if (fast_k16 && k_base + 16u <= K) {
        const uint4 raw0 = *reinterpret_cast<const uint4*>(row_ptr + k_base);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(row_ptr + k_base + 8u);
        uint4 tmp[2] = {raw0, raw1};
        __builtin_memcpy(&frag, tmp, sizeof(WmmaFragAB));
    } else if (k_base < K) {
        const uint32_t lim = (K - k_base < 16u) ? (K - k_base) : 16u;
        for (uint32_t i = 0; i < lim; ++i) {
            frag[i] = row_ptr[k_base + i];
        }
    }
#endif
    return frag;
}

// Load a 16x16 FP16 A-fragment directly from global X[T, K] at k_base..k_base+15
// (zero-padding any t >= T or k >= K).
__device__ __forceinline__ WmmaFragAB wmma_load_a_global(
    const _Float16* __restrict__ x_f16,
    uint32_t T,
    uint32_t K,
    uint32_t k_base,
    uint32_t lane) {
    const uint32_t t = lane & 15u;
    const _Float16* row_ptr = (t < T) ? (x_f16 + static_cast<size_t>(t) * K) : nullptr;
    return wmma_load_a_row(row_ptr, K, k_base, lane, ((K & 7u) == 0u));
}

// Register-direct Wave32 shuffle: given 16 decoded FP16 weights `w16[0..15]` for row `lane`
// (lane 0..31 -> rows 0..31 of a 32x256 tile), builds TWO WMMA B fragments directly in VGPRs:
//   - b_top: rows 0..15  (16x16 B fragment)
//   - b_bot: rows 16..31 (16x16 B fragment)
// Uses ZERO LDS! On gfx11, offloads 100% of lane broadcast to ds_bpermute (ZERO v_cndmask VALU!).
__device__ __forceinline__ void wmma_build_b_pair_from_reg(
    const _Float16 w16[16],
    uint32_t lane,
    WmmaFragAB& b_top,
    WmmaFragAB& b_bot) {
    uint32_t lo[4];
    uint32_t hi[4];
    __builtin_memcpy(lo, w16, 16u);
    __builtin_memcpy(hi, w16 + 8u, 16u);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    const int addr_top = static_cast<int>((lane & 15u) << 2u);
    const int addr_bot = static_cast<int>(((lane & 15u) | 16u) << 2u);
    uint32_t top_u[8];
    uint32_t bot_u[8];
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        top_u[j]      = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(addr_top, static_cast<int>(lo[j])));
        top_u[j + 4u] = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(addr_top, static_cast<int>(hi[j])));
        bot_u[j]      = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(addr_bot, static_cast<int>(lo[j])));
        bot_u[j + 4u] = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(addr_bot, static_cast<int>(hi[j])));
    }
    __builtin_memcpy(&b_top, top_u, 32u);
    __builtin_memcpy(&b_bot, bot_u, 32u);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    // Each half only needs ONE cross-half exchange: lanes 0..15 send hi[j] & receive peer lo[j];
    // lanes 16..31 send lo[j] & receive peer hi[j]. Cuts cross-half shuffles from 8 -> 4!
    const bool is_lo_half = (lane < 16u);
    uint32_t top_u[4];
    uint32_t bot_u[4];
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t send = is_lo_half ? hi[j] : lo[j];
        const uint32_t recv = __shfl_xor(send, 16);
        top_u[j] = is_lo_half ? lo[j] : recv;
        bot_u[j] = is_lo_half ? recv : hi[j];
    }
    __builtin_memcpy(&b_top, top_u, 16u);
    __builtin_memcpy(&b_bot, bot_u, 16u);
#else
    uint32_t peer_lo[4];
    uint32_t peer_hi[4];
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        peer_lo[j] = __shfl_xor(lo[j], 16);
        peer_hi[j] = __shfl_xor(hi[j], 16);
    }
    const bool is_lo_half = (lane < 16u);
    uint32_t top_u[8];
    uint32_t bot_u[8];
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        top_u[j]      = is_lo_half ? lo[j] : peer_lo[j];
        top_u[j + 4u] = is_lo_half ? hi[j] : peer_hi[j];
        bot_u[j]      = is_lo_half ? peer_lo[j] : lo[j];
        bot_u[j + 4u] = is_lo_half ? peer_hi[j] : hi[j];
    }
    __builtin_memcpy(&b_top, top_u, 32u);
    __builtin_memcpy(&b_bot, bot_u, 32u);
#endif
}

// Safe SiLU(x) = x / (1 + exp(-x)) in IEEE FP32.
__device__ __forceinline__ float silu_f32(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return x;
    }
    return x / (1.0f + expf(-x));
}

// Fast compact hardware SiLU(x) using guarded OCML native exp2 + rcpf (eliminates 70 KB unrolled
// IEEE div_scale epilogue bloat while staying within 1 ULP of FP16 output!).
__device__ __forceinline__ float silu_fast_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return x;
    }
    return x * __builtin_amdgcn_rcpf(1.0f + __ocml_native_exp2_f32(-x * 1.44269504088896340736f));
#else
    return silu_f32(x);
#endif
}

// Helper to load 8 FP16 values from wave-uniform X[0, k_base..k_base+7] into float[8],
// zero-padding when k >= K.
__device__ __forceinline__ void load_x8_f32(
    const _Float16* __restrict__ x_f16,
    uint32_t K,
    uint32_t k_base,
    float out[8]) {
    if (k_base + 8u <= K && ((K & 7u) == 0u)) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x_f16 + k_base);
        _Float16 h[8];
        __builtin_memcpy(h, &raw, 16u);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i] = static_cast<float>(h[i]);
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i] = (k_base + i < K) ? static_cast<float>(x_f16[k_base + i]) : 0.0f;
        }
    }
}

} // namespace valinor::engine::kernels::device
