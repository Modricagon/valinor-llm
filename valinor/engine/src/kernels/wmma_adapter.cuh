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
using Half2   = _Float16 __attribute__((ext_vector_type(2)));
using Half8   = _Float16 __attribute__((ext_vector_type(8)));
using Half16  = _Float16 __attribute__((ext_vector_type(16)));
using U32x2   = uint32_t __attribute__((ext_vector_type(2)));
using U32x4   = uint32_t __attribute__((ext_vector_type(4)));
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
    // Branchless clamp keeps v_exp_f32 / v_rcp_f32 in a single straight-line basic block
    // (zero exec-mask CFG splits -> LLVM GCNHazardRecognizer always emits TRANS32_DEP/depctr!).
    const float xc = fminf(fmaxf(x, -88.0f), 88.0f);
    const float y  = x * __builtin_amdgcn_rcpf(1.0f + __ocml_native_exp2_f32(-xc * 1.44269504088896340736f));
    return (x < -88.0f) ? 0.0f : ((x > 88.0f) ? x : y);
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

// ---------------------------------------------------------------------------
// Shared Non-Temporal Global Load Helpers (Equal-Citizenship Quant Parity)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 load_u4_nt_dev(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint2 load_u2_nt_dev(const uint2* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const U32x2 v = __builtin_nontemporal_load(reinterpret_cast<const U32x2*>(p));
    return make_uint2(v[0], v[1]);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t load_u32_nt_dev(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float load_f32_nt_dev(const float* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint16_t load_u16_nt_dev(const uint16_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint8_t load_u8_nt_dev(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

// Cooperative 128-bit LDS load for 16B-aligned constant grid LUTs (zero-occupancy-cost union).
__device__ __forceinline__ void coop_load_lut_u4_lds(
    uint32_t* __restrict__ lds_lut,
    const void* __restrict__ src_lut,
    uint32_t n_bytes,
    uint32_t tid,
    uint32_t n_threads) {
    const uint32_t n_u4 = n_bytes >> 4u;
    auto*          dst  = reinterpret_cast<uint4*>(lds_lut);
    const auto*    src  = reinterpret_cast<const uint4*>(src_lut);
    for (uint32_t i = tid; i < n_u4; i += n_threads) {
        dst[i] = src[i];
    }
}

// Cooperative constant-table u8 -> pre-scaled linear Half2 LDS load (run ONCE per WG!).
// Converts 4 unsigned bytes [b0, b1, b2, b3] into 2 linear Half2s: {b0*s, b1*s}, {b2*s, b3*s}
// so inner-loop IQ decode uses a single ds_load_b64/b128 + v_mul_lo_u32 sign mask + v_pk_mul_f16!
__device__ __forceinline__ void coop_load_lut_u8_to_f16_lds(
    uint32_t* __restrict__ lds_lut,
    const void* __restrict__ src_u8,
    uint32_t n_src_bytes,
    float pre_scale,
    uint32_t tid,
    uint32_t n_threads) {
    const uint32_t n_u32 = n_src_bytes >> 2u;
    auto*          dst   = reinterpret_cast<uint2*>(lds_lut);
    const auto*    src   = reinterpret_cast<const uint32_t*>(src_u8);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const _Float16 ps_h  = static_cast<_Float16>(pre_scale);
    const _Float16 neg_h = static_cast<_Float16>(-1024.0f * pre_scale);
    const Half2    ps2   = {ps_h, ps_h};
    const Half2    neg2  = {neg_h, neg_h};
    for (uint32_t i = tid; i < n_u32; i += n_threads) {
        const uint32_t w   = src[i];
        Half2 h02_in{}, h13_in{};
        const uint32_t b02 = (w & 0x00FF00FFu) | 0x64006400u;
        const uint32_t b13 = ((w >> 8u) & 0x00FF00FFu) | 0x64006400u;
        __builtin_memcpy(&h02_in, &b02, 4u);
        __builtin_memcpy(&h13_in, &b13, 4u);
        const Half2 h02 = __builtin_elementwise_fma(h02_in, ps2, neg2);
        const Half2 h13 = __builtin_elementwise_fma(h13_in, ps2, neg2);
        uint32_t u02 = 0u, u13 = 0u;
        __builtin_memcpy(&u02, &h02, 4u);
        __builtin_memcpy(&u13, &h13, 4u);
        const uint32_t p01 = __builtin_amdgcn_perm(u13, u02, 0x05040100u);
        const uint32_t p23 = __builtin_amdgcn_perm(u13, u02, 0x07060302u);
        dst[i] = make_uint2(p01, p23);
    }
#else
    for (uint32_t i = tid; i < n_u32; i += n_threads) {
        const uint32_t w = src[i];
        const Half2 h01 = {
            static_cast<_Float16>(static_cast<float>(w & 0xFFu) * pre_scale),
            static_cast<_Float16>(static_cast<float>((w >> 8u) & 0xFFu) * pre_scale),
        };
        const Half2 h23 = {
            static_cast<_Float16>(static_cast<float>((w >> 16u) & 0xFFu) * pre_scale),
            static_cast<_Float16>(static_cast<float>(w >> 24u) * pre_scale),
        };
        uint2 packed{};
        __builtin_memcpy(&packed.x, &h01, 4u);
        __builtin_memcpy(&packed.y, &h23, 4u);
        dst[i] = packed;
    }
#endif
}

// ---------------------------------------------------------------------------
// Shared Bit-Exact Vectorized Half2 + Packed FP16 Dequant Primitives (gfx11/gfx12)
// ---------------------------------------------------------------------------
__device__ __forceinline__ Half2 bits_to_half2(uint32_t bits) {
    Half2 h{};
    __builtin_memcpy(&h, &bits, 4u);
    return h;
}

__device__ __forceinline__ uint32_t half2_to_bits(Half2 h) {
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &h, 4u);
    return bits;
}

// Full-rate 1-cycle RDNA3/RDNA4 sign-mask expansion via v_mul_u32_u24 (avoids 1/4-rate v_mul_lo_u32!).
// Caller pre-shifts 4-bit/8-bit sign bits into [15:8] (<= 16 bits, fits in 24-bit operand) so each pair mask
// computes (s << 8) * coeff24 == s * (coeff24 << 8) carry-free in 1 cycle!
__device__ __forceinline__ uint32_t expand_sign_mask_u24(uint32_t signs_sh8, uint32_t coeff24) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__umul24(signs_sh8, coeff24)) & 0x80008000u;
#else
    return (signs_sh8 * coeff24) & 0x80008000u;
#endif
}

// Decode 4 pre-decoded linear Half2 weights (pre-scaled by 1/32 in LDS!) + 4 sign bits -> 4 FP16:
// Uses full-rate 1-cycle v_mul_u32_u24 sign expansion + v_and_or_b32 (LDS mags >= 0) + bit-exact FP32 v_fma_mix.
__device__ __forceinline__ void decode_half2_pair_signed_f16(
    uint2 m01_23,
    uint32_t sign4,
    float db,
    _Float16* out4) {
    const uint32_t s4_sh = (sign4 & 0x0Fu) << 8u;
    const uint32_t s01   = expand_sign_mask_u24(s4_sh, 0x00400080u);
    const uint32_t s23   = expand_sign_mask_u24(s4_sh, 0x00100020u);
    const float    db32  = db * 32.0f;
    const Half2    v01   = bits_to_half2(m01_23.x | s01);
    const Half2    v23   = bits_to_half2(m01_23.y | s23);
    out4[0] = static_cast<_Float16>(fmaf(static_cast<float>(v01[0]), db32, 0.0f));
    out4[1] = static_cast<_Float16>(fmaf(static_cast<float>(v01[1]), db32, 0.0f));
    out4[2] = static_cast<_Float16>(fmaf(static_cast<float>(v23[0]), db32, 0.0f));
    out4[3] = static_cast<_Float16>(fmaf(static_cast<float>(v23[1]), db32, 0.0f));
}

// Decode 8 pre-decoded linear Half2 weights (pre-scaled by 1/32 in LDS!, 1x ds_load_b128) + 8 sign bits -> 8 FP16:
// Single sign8<<8 setup + 4x full-rate v_mul_u32_u24 + v_and_or_b32 + bit-exact FP32 v_fma_mix.
__device__ __forceinline__ void decode_half2_quad_signed_f16(
    uint4 m07,
    uint32_t sign8,
    float db,
    _Float16* out8) {
    const uint32_t s8_sh = (sign8 & 0xFFu) << 8u;
    const uint32_t s01   = expand_sign_mask_u24(s8_sh, 0x00400080u);
    const uint32_t s23   = expand_sign_mask_u24(s8_sh, 0x00100020u);
    const uint32_t s45   = expand_sign_mask_u24(s8_sh, 0x00040008u);
    const uint32_t s67   = expand_sign_mask_u24(s8_sh, 0x00010002u);
    const float    db32  = db * 32.0f;
    const Half2    v01   = bits_to_half2(m07.x | s01);
    const Half2    v23   = bits_to_half2(m07.y | s23);
    const Half2    v45   = bits_to_half2(m07.z | s45);
    const Half2    v67   = bits_to_half2(m07.w | s67);
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(v01[0]), db32, 0.0f));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(v01[1]), db32, 0.0f));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(v23[0]), db32, 0.0f));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(v23[1]), db32, 0.0f));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(v45[0]), db32, 0.0f));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(v45[1]), db32, 0.0f));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(v67[0]), db32, 0.0f));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(v67[1]), db32, 0.0f));
}

// Decode 8 pre-decoded unscaled (1.0x) Half2 magnitudes + 8 sign bits -> 8 FP16 (for L0-cached gfx11 tables).
__device__ __forceinline__ void decode_half2_quad_signed_unit_f16(
    uint4 m07,
    uint32_t sign8,
    float db,
    _Float16* out8) {
    const uint32_t s8_sh = (sign8 & 0xFFu) << 8u;
    const uint32_t s01   = expand_sign_mask_u24(s8_sh, 0x00400080u);
    const uint32_t s23   = expand_sign_mask_u24(s8_sh, 0x00100020u);
    const uint32_t s45   = expand_sign_mask_u24(s8_sh, 0x00040008u);
    const uint32_t s67   = expand_sign_mask_u24(s8_sh, 0x00010002u);
    const Half2    v01   = bits_to_half2(m07.x | s01);
    const Half2    v23   = bits_to_half2(m07.y | s23);
    const Half2    v45   = bits_to_half2(m07.z | s45);
    const Half2    v67   = bits_to_half2(m07.w | s67);
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(v01[0]), db, 0.0f));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(v01[1]), db, 0.0f));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(v23[0]), db, 0.0f));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(v23[1]), db, 0.0f));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(v45[0]), db, 0.0f));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(v45[1]), db, 0.0f));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(v67[0]), db, 0.0f));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(v67[1]), db, 0.0f));
}

// Decode 4 pre-decoded linear Half2 weights + 4 sign bits -> 4 FP32 (for T=1 dot_tile_t1_lds).
__device__ __forceinline__ void decode_half2_pair_signed_f32(
    uint2 m01_23,
    uint32_t sign4,
    float* out4) {
    const uint32_t s4_sh = (sign4 & 0x0Fu) << 8u;
    const uint32_t s01   = expand_sign_mask_u24(s4_sh, 0x00400080u);
    const uint32_t s23   = expand_sign_mask_u24(s4_sh, 0x00100020u);
    const Half2    v01   = bits_to_half2(m01_23.x | s01);
    const Half2    v23   = bits_to_half2(m01_23.y | s23);
    out4[0] = static_cast<float>(v01[0]);
    out4[1] = static_cast<float>(v01[1]);
    out4[2] = static_cast<float>(v23[0]);
    out4[3] = static_cast<float>(v23[1]);
}

// Decode 8 pre-decoded linear Half2 weights + 8 sign bits -> 8 FP32 (for T=1 dot_tile_t1_lds).
__device__ __forceinline__ void decode_half2_quad_signed_f32(
    uint4 m07,
    uint32_t sign8,
    float* out8) {
    const uint32_t s8_sh = (sign8 & 0xFFu) << 8u;
    const uint32_t s01   = expand_sign_mask_u24(s8_sh, 0x00400080u);
    const uint32_t s23   = expand_sign_mask_u24(s8_sh, 0x00100020u);
    const uint32_t s45   = expand_sign_mask_u24(s8_sh, 0x00040008u);
    const uint32_t s67   = expand_sign_mask_u24(s8_sh, 0x00010002u);
    const Half2    v01   = bits_to_half2(m07.x | s01);
    const Half2    v23   = bits_to_half2(m07.y | s23);
    const Half2    v45   = bits_to_half2(m07.z | s45);
    const Half2    v67   = bits_to_half2(m07.w | s67);
    out8[0] = static_cast<float>(v01[0]);
    out8[1] = static_cast<float>(v01[1]);
    out8[2] = static_cast<float>(v23[0]);
    out8[3] = static_cast<float>(v23[1]);
    out8[4] = static_cast<float>(v45[0]);
    out8[5] = static_cast<float>(v45[1]);
    out8[6] = static_cast<float>(v67[0]);
    out8[7] = static_cast<float>(v67[1]);
}

// Decode 4 unsigned byte magnitudes in g4 + 4 sign bits in sign4 -> 4 FP16 weights:
// out4[j] = static_cast<_Float16>(db * ((sign4 & (1<<j)) ? -mag_j : mag_j)).
// 100% branchless, full-rate v_mul_u32_u24 sign expansion + bit-exact FP32 multiply via v_fma_mixlo/hi_f16.
__device__ __forceinline__ void decode_grid4_signed_f16(
    uint32_t g4,
    uint32_t sign4,
    float db,
    _Float16* out4) {
#if defined(__HIP_DEVICE_COMPILE__)
    const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
    const Half2 m02 = bits_to_half2((g4 & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const Half2 m13 = bits_to_half2(((g4 >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const uint32_t s4_sh = (sign4 & 0x0Fu) << 8u;
    const uint32_t s02   = expand_sign_mask_u24(s4_sh, 0x00200080u);
    const uint32_t s13   = expand_sign_mask_u24(s4_sh, 0x00100040u);
    const Half2 v02 = bits_to_half2(half2_to_bits(m02) | s02);
    const Half2 v13 = bits_to_half2(half2_to_bits(m13) | s13);
    out4[0] = static_cast<_Float16>(fmaf(static_cast<float>(v02[0]), db, 0.0f));
    out4[1] = static_cast<_Float16>(fmaf(static_cast<float>(v13[0]), db, 0.0f));
    out4[2] = static_cast<_Float16>(fmaf(static_cast<float>(v02[1]), db, 0.0f));
    out4[3] = static_cast<_Float16>(fmaf(static_cast<float>(v13[1]), db, 0.0f));
#else
    const uint32_t db_u = __float_as_uint(db);
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float mag = static_cast<float>((g4 >> (8u * j)) & 0xFFu);
        const float sdb = __uint_as_float(db_u ^ (((sign4 >> j) & 1u) << 31u));
        out4[j] = static_cast<_Float16>(mag * sdb);
    }
#endif
}

// Decode 8 unsigned byte magnitudes in (g_lo, g_hi) + 8 sign bits in sign8 -> 8 FP16 weights:
// Single sign8<<8 setup + 4x full-rate v_mul_u32_u24 + v_and_or_b32 (m >= 0) + bit-exact FP32 v_fma_mix!
__device__ __forceinline__ void decode_grid8_signed_f16(
    uint32_t g_lo,
    uint32_t g_hi,
    uint32_t sign8,
    float db,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__)
    const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
    const Half2 m02 = bits_to_half2((g_lo & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const Half2 m13 = bits_to_half2(((g_lo >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const Half2 m46 = bits_to_half2((g_hi & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const Half2 m57 = bits_to_half2(((g_hi >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const uint32_t s8_sh = (sign8 & 0xFFu) << 8u;
    const uint32_t s02   = expand_sign_mask_u24(s8_sh, 0x00200080u);
    const uint32_t s13   = expand_sign_mask_u24(s8_sh, 0x00100040u);
    const uint32_t s46   = expand_sign_mask_u24(s8_sh, 0x00020008u);
    const uint32_t s57   = expand_sign_mask_u24(s8_sh, 0x00010004u);
    const Half2 v02 = bits_to_half2(half2_to_bits(m02) | s02);
    const Half2 v13 = bits_to_half2(half2_to_bits(m13) | s13);
    const Half2 v46 = bits_to_half2(half2_to_bits(m46) | s46);
    const Half2 v57 = bits_to_half2(half2_to_bits(m57) | s57);
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(v02[0]), db, 0.0f));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(v13[0]), db, 0.0f));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(v02[1]), db, 0.0f));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(v13[1]), db, 0.0f));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(v46[0]), db, 0.0f));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(v57[0]), db, 0.0f));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(v46[1]), db, 0.0f));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(v57[1]), db, 0.0f));
#else
    decode_grid4_signed_f16(g_lo, sign8 & 0x0Fu, db, out8);
    decode_grid4_signed_f16(g_hi, sign8 >> 4u, db, out8 + 4u);
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
// Direct RDNA 4 OCP FP8 E4M3FN decode of 4 unsigned byte magnitudes + 4 sign bits (zero FP16 round-trip!).
__device__ __forceinline__ uint32_t decode_grid4_signed_fp8_gfx12(
    uint32_t g4,
    uint32_t sign4,
    float db) {
    const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
    const Half2 m02 = bits_to_half2((g4 & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const Half2 m13 = bits_to_half2(((g4 >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const uint32_t s4_sh = (sign4 & 0x0Fu) << 8u;
    const uint32_t s02   = expand_sign_mask_u24(s4_sh, 0x00200080u);
    const uint32_t s13   = expand_sign_mask_u24(s4_sh, 0x00100040u);
    const Half2 v02 = bits_to_half2(half2_to_bits(m02) | s02);
    const Half2 v13 = bits_to_half2(half2_to_bits(m13) | s13);
    uint32_t p = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(v02[0]) * db, static_cast<float>(v13[0]) * db, 0u);
    p          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(v02[1]) * db, static_cast<float>(v13[1]) * db, p);
    return p;
}

// Fused 8-weight RDNA 4 OCP FP8 E4M3FN grid decode (CAT3-R2-HIGH-1):
//   - Single sign8<<8 setup + 4x full-rate v_mul_u32_u24 + v_fma_mix_f32 (fuses f16->f32 + *db in 1 cycle
//     feeding directly into v_cvt_pk_fp8_f32; 33% fewer ops than Half2 mul + separate v_cvt_f32_f16!).
__device__ __forceinline__ uint2 decode_grid8_signed_fp8_gfx12(
    uint32_t g_lo,
    uint32_t g_hi,
    uint32_t sign8,
    float db) {
    const Half2    kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
    const uint32_t s8_sh    = (sign8 & 0xFFu) << 8u;

    const Half2    m02 = bits_to_half2((g_lo & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const Half2    m13 = bits_to_half2(((g_lo >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const uint32_t s02 = expand_sign_mask_u24(s8_sh, 0x00200080u);
    const uint32_t s13 = expand_sign_mask_u24(s8_sh, 0x00100040u);
    const Half2    v02 = bits_to_half2(half2_to_bits(m02) | s02);
    const Half2    v13 = bits_to_half2(half2_to_bits(m13) | s13);
    uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(fmaf(static_cast<float>(v02[0]), db, 0.0f), fmaf(static_cast<float>(v13[0]), db, 0.0f), 0u);
    p0          = cvt_pk_fp8_f32_gfx12<true >(fmaf(static_cast<float>(v02[1]), db, 0.0f), fmaf(static_cast<float>(v13[1]), db, 0.0f), p0);

    const Half2    m46 = bits_to_half2((g_hi & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const Half2    m57 = bits_to_half2(((g_hi >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const uint32_t s46 = expand_sign_mask_u24(s8_sh, 0x00020008u);
    const uint32_t s57 = expand_sign_mask_u24(s8_sh, 0x00010004u);
    const Half2    v46 = bits_to_half2(half2_to_bits(m46) | s46);
    const Half2    v57 = bits_to_half2(half2_to_bits(m57) | s57);
    uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(fmaf(static_cast<float>(v46[0]), db, 0.0f), fmaf(static_cast<float>(v57[0]), db, 0.0f), 0u);
    p1          = cvt_pk_fp8_f32_gfx12<true >(fmaf(static_cast<float>(v46[1]), db, 0.0f), fmaf(static_cast<float>(v57[1]), db, 0.0f), p1);
    return make_uint2(p0, p1);
}
#endif

// Branchless FP32 variant for decode_16_f32 (universal gfx12 FP8 prefill & embed lookup).
__device__ __forceinline__ void decode_grid4_signed_f32(
    uint32_t g4,
    uint32_t sign4,
    float db,
    float* out4) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
    const Half2 m02 = bits_to_half2((g4 & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const Half2 m13 = bits_to_half2(((g4 >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg1024;
    const uint32_t s4_sh = (sign4 & 0x0Fu) << 8u;
    const uint32_t s02   = expand_sign_mask_u24(s4_sh, 0x00200080u);
    const uint32_t s13   = expand_sign_mask_u24(s4_sh, 0x00100040u);
    const Half2 v02 = bits_to_half2(half2_to_bits(m02) | s02);
    const Half2 v13 = bits_to_half2(half2_to_bits(m13) | s13);
    out4[0] = static_cast<float>(v02[0]) * db;
    out4[1] = static_cast<float>(v13[0]) * db;
    out4[2] = static_cast<float>(v02[1]) * db;
    out4[3] = static_cast<float>(v13[1]) * db;
#else
    const uint32_t db_u = __float_as_uint(db);
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float mag = static_cast<float>((g4 >> (8u * j)) & 0xFFu);
        const float sdb = __uint_as_float(db_u ^ (((sign4 >> j) & 1u) << 31u));
        out4[j] = mag * sdb;
    }
#endif
}

// Packed Half2 decode of 8 x 2-bit unsigned values from low 16 bits of packed16:
// out8[j] = static_cast<_Float16>(fmaf(u_j, scale, bias)) — bit-exact FP32 FMA via v_fma_mixlo/hi_f16.
__device__ __forceinline__ void decode_u16_2bit_8_f16(
    uint32_t packed16,
    float scale,
    float bias,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f),   static_cast<_Float16>(-1024.0f)};
    const Half2 kDiv4    = {static_cast<_Float16>(0.25f),      static_cast<_Float16>(0.25f)};
    const Half2 kNeg256  = {static_cast<_Float16>(-256.0f),    static_cast<_Float16>(-256.0f)};
    const Half2 kDiv16   = {static_cast<_Float16>(0.0625f),    static_cast<_Float16>(0.0625f)};
    const Half2 kNeg64   = {static_cast<_Float16>(-64.0f),     static_cast<_Float16>(-64.0f)};
    const Half2 kDiv64   = {static_cast<_Float16>(0.015625f),  static_cast<_Float16>(0.015625f)};
    const Half2 kNeg16   = {static_cast<_Float16>(-16.0f),     static_cast<_Float16>(-16.0f)};
    const uint32_t p     = (packed16 & 0x00FFu) | ((packed16 & 0xFF00u) << 8u);
    const Half2 q04 = bits_to_half2((p & 0x00030003u) | 0x64006400u) + kNeg1024;
    const Half2 q15 = __builtin_elementwise_fma(bits_to_half2((p & 0x000C000Cu) | 0x64006400u), kDiv4,  kNeg256);
    const Half2 q26 = __builtin_elementwise_fma(bits_to_half2((p & 0x00300030u) | 0x64006400u), kDiv16, kNeg64);
    const Half2 q37 = __builtin_elementwise_fma(bits_to_half2((p & 0x00C000C0u) | 0x64006400u), kDiv64, kNeg16);
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(q04[0]), scale, bias));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(q15[0]), scale, bias));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(q26[0]), scale, bias));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(q37[0]), scale, bias));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(q04[1]), scale, bias));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(q15[1]), scale, bias));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(q26[1]), scale, bias));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(q37[1]), scale, bias));
#else
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const float u = static_cast<float>((packed16 >> (2u * j)) & 3u);
        out8[j] = static_cast<_Float16>(fmaf(u, scale, bias));
    }
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
// Direct RDNA 4 OCP FP8 E4M3FN decode of 8 x 2-bit unsigned values from low 16 bits of packed16.
// Uses single-cycle v_fma_mix_f32 (fuses f16->f32 + *scale + +bias in 1 op feeding v_cvt_pk_fp8_f32!).
__device__ __forceinline__ uint2 decode_u16_2bit_8_fp8_gfx12(
    uint32_t packed16,
    float scale,
    float bias) {
    const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f),   static_cast<_Float16>(-1024.0f)};
    const Half2 kDiv4    = {static_cast<_Float16>(0.25f),      static_cast<_Float16>(0.25f)};
    const Half2 kNeg256  = {static_cast<_Float16>(-256.0f),    static_cast<_Float16>(-256.0f)};
    const Half2 kDiv16   = {static_cast<_Float16>(0.0625f),    static_cast<_Float16>(0.0625f)};
    const Half2 kNeg64   = {static_cast<_Float16>(-64.0f),     static_cast<_Float16>(-64.0f)};
    const Half2 kDiv64   = {static_cast<_Float16>(0.015625f),  static_cast<_Float16>(0.015625f)};
    const Half2 kNeg16   = {static_cast<_Float16>(-16.0f),     static_cast<_Float16>(-16.0f)};
    const uint32_t p     = (packed16 & 0x00FFu) | ((packed16 & 0xFF00u) << 8u);
    const Half2 q04 = bits_to_half2((p & 0x00030003u) | 0x64006400u) + kNeg1024;
    const Half2 q15 = __builtin_elementwise_fma(bits_to_half2((p & 0x000C000Cu) | 0x64006400u), kDiv4,  kNeg256);
    const Half2 q26 = __builtin_elementwise_fma(bits_to_half2((p & 0x00300030u) | 0x64006400u), kDiv16, kNeg64);
    const Half2 q37 = __builtin_elementwise_fma(bits_to_half2((p & 0x00C000C0u) | 0x64006400u), kDiv64, kNeg16);
    uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(fmaf(static_cast<float>(q04[0]), scale, bias), fmaf(static_cast<float>(q15[0]), scale, bias), 0u);
    p0          = cvt_pk_fp8_f32_gfx12<true >(fmaf(static_cast<float>(q26[0]), scale, bias), fmaf(static_cast<float>(q37[0]), scale, bias), p0);
    uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(fmaf(static_cast<float>(q04[1]), scale, bias), fmaf(static_cast<float>(q15[1]), scale, bias), 0u);
    p1          = cvt_pk_fp8_f32_gfx12<true >(fmaf(static_cast<float>(q26[1]), scale, bias), fmaf(static_cast<float>(q37[1]), scale, bias), p1);
    return make_uint2(p0, p1);
}
#endif

// Bit-exact packed Half2 decode of 8 x 2-bit signed-by-1 values (q in {-1, 0, +1, +2}, Q2_0):
// Pre-scaled by 1/16 + v_pk_mul_f16 with d*16 (exact down to d = 3.8e-6, ZERO bias cancellation!).
__device__ __forceinline__ void decode_u16_2bit_m1_8_f16(
    uint32_t packed16,
    float d,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2 kDiv16   = {static_cast<_Float16>(0.0625f),      static_cast<_Float16>(0.0625f)};
    const Half2 kNeg6406 = {static_cast<_Float16>(-64.0625f),    static_cast<_Float16>(-64.0625f)};
    const Half2 kDiv64   = {static_cast<_Float16>(0.015625f),    static_cast<_Float16>(0.015625f)};
    const Half2 kNeg1606 = {static_cast<_Float16>(-16.0625f),    static_cast<_Float16>(-16.0625f)};
    const Half2 kDiv256  = {static_cast<_Float16>(0.00390625f),  static_cast<_Float16>(0.00390625f)};
    const Half2 kNeg406  = {static_cast<_Float16>(-4.0625f),     static_cast<_Float16>(-4.0625f)};
    const Half2 kDiv1024 = {static_cast<_Float16>(0.0009765625f),static_cast<_Float16>(0.0009765625f)};
    const Half2 kNeg106  = {static_cast<_Float16>(-1.0625f),     static_cast<_Float16>(-1.0625f)};
    const _Float16 d16h  = static_cast<_Float16>(d * 16.0f);
    const Half2    d16   = {d16h, d16h};
    const uint32_t p     = (packed16 & 0x00FFu) | ((packed16 & 0xFF00u) << 8u);
    const Half2 r04 = __builtin_elementwise_fma(bits_to_half2((p & 0x00030003u) | 0x64006400u), kDiv16,   kNeg6406) * d16;
    const Half2 r15 = __builtin_elementwise_fma(bits_to_half2((p & 0x000C000Cu) | 0x64006400u), kDiv64,   kNeg1606) * d16;
    const Half2 r26 = __builtin_elementwise_fma(bits_to_half2((p & 0x00300030u) | 0x64006400u), kDiv256,  kNeg406)  * d16;
    const Half2 r37 = __builtin_elementwise_fma(bits_to_half2((p & 0x00C000C0u) | 0x64006400u), kDiv1024, kNeg106)  * d16;
    out8[0] = r04[0];
    out8[1] = r15[0];
    out8[2] = r26[0];
    out8[3] = r37[0];
    out8[4] = r04[1];
    out8[5] = r15[1];
    out8[6] = r26[1];
    out8[7] = r37[1];
#else
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const int32_t q = static_cast<int32_t>((packed16 >> (2u * j)) & 3u) - 1;
        out8[j] = static_cast<_Float16>(static_cast<float>(q) * d);
    }
#endif
}

// Bit-exact packed Half2 decode of 8 x 3-bit signed values (q in [-4..+3]) from low 16 bits of ql16 + low 8 bits of qh8:
// Bit-exact FP32 multiply via v_fma_mixlo/hi_f16 (zero FP16 scale double-rounding).
__device__ __forceinline__ void decode_u16_3bit_8_f16(
    uint32_t ql16,
    uint32_t qh8,
    float ds,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2    kNeg1028 = {static_cast<_Float16>(-1028.0f), static_cast<_Float16>(-1028.0f)};
    const uint32_t p        = (ql16 & 0x00FFu) | ((ql16 & 0xFF00u) << 8u);
    const uint32_t hp       = ((qh8 & 0x0Fu) << 2u) | ((qh8 & 0xF0u) << 14u);
    const Half2 q04 = bits_to_half2(((p         & 0x00030003u) | ( hp        & 0x00040004u)) | 0x64006400u) + kNeg1028;
    const Half2 q15 = bits_to_half2((((p >> 2u) & 0x00030003u) | ((hp >> 1u) & 0x00040004u)) | 0x64006400u) + kNeg1028;
    const Half2 q26 = bits_to_half2((((p >> 4u) & 0x00030003u) | ((hp >> 2u) & 0x00040004u)) | 0x64006400u) + kNeg1028;
    const Half2 q37 = bits_to_half2((((p >> 6u) & 0x00030003u) | ((hp >> 3u) & 0x00040004u)) | 0x64006400u) + kNeg1028;
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(q04[0]), ds, 0.0f));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(q15[0]), ds, 0.0f));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(q26[0]), ds, 0.0f));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(q37[0]), ds, 0.0f));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(q04[1]), ds, 0.0f));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(q15[1]), ds, 0.0f));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(q26[1]), ds, 0.0f));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(q37[1]), ds, 0.0f));
#else
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t lo = (ql16 >> (2u * j)) & 3u;
        const uint32_t hi = ((qh8 >> j) & 1u) << 2u;
        const int32_t  q3 = static_cast<int32_t>(lo | hi) - 4;
        out8[j] = static_cast<_Float16>(static_cast<float>(q3) * ds);
    }
#endif
}

// Bit-exact Half2 decode of 8 x 4-bit unsigned nibbles from uint32_t w:
// out8[j] = static_cast<_Float16>(fmaf(nibble_j, ds, bias)).
__device__ __forceinline__ void decode_u32_4bit_8_f16(
    uint32_t w,
    float ds,
    float bias,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
    const Half2 kDiv16   = {static_cast<_Float16>(0.0625f),  static_cast<_Float16>(0.0625f)};
    const Half2 kNeg64   = {static_cast<_Float16>(-64.0f),   static_cast<_Float16>(-64.0f)};
    const uint32_t w_hi  = w >> 8u;
    const Half2 n04 = bits_to_half2((w    & 0x000F000Fu) | 0x64006400u) + kNeg1024;
    const Half2 n15 = __builtin_elementwise_fma(bits_to_half2((w    & 0x00F000F0u) | 0x64006400u), kDiv16, kNeg64);
    const Half2 n26 = bits_to_half2((w_hi & 0x000F000Fu) | 0x64006400u) + kNeg1024;
    const Half2 n37 = __builtin_elementwise_fma(bits_to_half2((w_hi & 0x00F000F0u) | 0x64006400u), kDiv16, kNeg64);
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(n04[0]), ds, bias));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(n15[0]), ds, bias));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(n26[0]), ds, bias));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(n37[0]), ds, bias));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(n04[1]), ds, bias));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(n15[1]), ds, bias));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(n26[1]), ds, bias));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(n37[1]), ds, bias));
#else
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        out8[j] = static_cast<_Float16>(fmaf(static_cast<float>((w >> (4u * j)) & 0x0Fu), ds, bias));
    }
#endif
}

// Bit-exact Half2 decode of 8 x 5-bit unsigned values from uint32_t w + low 8 bits of hm8:
// out8[j] = static_cast<_Float16>(fmaf(q5_j, ds, bias)).
__device__ __forceinline__ void decode_u32_5bit_8_f16(
    uint32_t w,
    uint32_t hm8,
    float ds,
    float bias,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
    const Half2 q04 = bits_to_half2(
        ((w        & 0x000F000Fu) | ((hm8 & 0x01u) << 4u) | ((hm8 & 0x10u) << 16u)) | 0x64006400u) + kNeg1024;
    const Half2 q15 = bits_to_half2(
        (((w >> 4u) & 0x000F000Fu) | ((hm8 & 0x02u) << 3u) | ((hm8 & 0x20u) << 15u)) | 0x64006400u) + kNeg1024;
    const Half2 q26 = bits_to_half2(
        (((w >> 8u) & 0x000F000Fu) | ((hm8 & 0x04u) << 2u) | ((hm8 & 0x40u) << 14u)) | 0x64006400u) + kNeg1024;
    const Half2 q37 = bits_to_half2(
        (((w >> 12u) & 0x000F000Fu) | ((hm8 & 0x08u) << 1u) | ((hm8 & 0x80u) << 13u)) | 0x64006400u) + kNeg1024;
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(q04[0]), ds, bias));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(q15[0]), ds, bias));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(q26[0]), ds, bias));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(q37[0]), ds, bias));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(q04[1]), ds, bias));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(q15[1]), ds, bias));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(q26[1]), ds, bias));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(q37[1]), ds, bias));
#else
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t q5 = ((w >> (4u * j)) & 0x0Fu) | (((hm8 >> j) & 1u) << 4u);
        out8[j] = static_cast<_Float16>(fmaf(static_cast<float>(q5), ds, bias));
    }
#endif
}

// Bit-exact packed Half2 decode of 8 x 5-bit signed values (q5 - 16 in [-16..+15], Q5_0):
// Pre-scaled by 1/32 + 2x-rate packed v_pk_mul_f16 (d * 32.0f, ZERO bias cancellation!).
__device__ __forceinline__ void decode_u32_5bit_m16_8_f16(
    uint32_t w,
    uint32_t hm8,
    float d,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2 kDiv32   = {static_cast<_Float16>(0.03125f), static_cast<_Float16>(0.03125f)};
    const Half2 kNeg32_5 = {static_cast<_Float16>(-32.5f),   static_cast<_Float16>(-32.5f)};
    const _Float16 d32h  = static_cast<_Float16>(d * 32.0f);
    const Half2    d32   = {d32h, d32h};
    const Half2 r04 = __builtin_elementwise_fma(bits_to_half2(
        ((w         & 0x000F000Fu) | ((hm8 & 0x01u) << 4u) | ((hm8 & 0x10u) << 16u)) | 0x64006400u), kDiv32, kNeg32_5) * d32;
    const Half2 r15 = __builtin_elementwise_fma(bits_to_half2(
        (((w >> 4u) & 0x000F000Fu) | ((hm8 & 0x02u) << 3u) | ((hm8 & 0x20u) << 15u)) | 0x64006400u), kDiv32, kNeg32_5) * d32;
    const Half2 r26 = __builtin_elementwise_fma(bits_to_half2(
        (((w >> 8u) & 0x000F000Fu) | ((hm8 & 0x04u) << 2u) | ((hm8 & 0x40u) << 14u)) | 0x64006400u), kDiv32, kNeg32_5) * d32;
    const Half2 r37 = __builtin_elementwise_fma(bits_to_half2(
        (((w >> 12u) & 0x000F000Fu) | ((hm8 & 0x08u) << 1u) | ((hm8 & 0x80u) << 13u)) | 0x64006400u), kDiv32, kNeg32_5) * d32;
    out8[0] = r04[0];
    out8[1] = r15[0];
    out8[2] = r26[0];
    out8[3] = r37[0];
    out8[4] = r04[1];
    out8[5] = r15[1];
    out8[6] = r26[1];
    out8[7] = r37[1];
#else
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const int32_t q5 = static_cast<int32_t>(((w >> (4u * j)) & 0x0Fu) | (((hm8 >> j) & 1u) << 4u)) - 16;
        out8[j] = static_cast<_Float16>(static_cast<float>(q5) * d);
    }
#endif
}

// Bit-exact packed Half2 decode of 8 x 6-bit signed values (q in [-32..+31]) from uint32_t ql + low 16 bits of qh16:
// Bit-exact FP32 multiply via v_fma_mixlo/hi_f16 (zero FP16 scale double-rounding).
__device__ __forceinline__ void decode_u32_6bit_8_f16(
    uint32_t ql,
    uint32_t qh16,
    float ds,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2 kNeg1056 = {static_cast<_Float16>(-1056.0f), static_cast<_Float16>(-1056.0f)};
    const Half2 q04 = bits_to_half2(
        ((ql         & 0x000F000Fu) | ((qh16 & 0x0003u) << 4u) | ((qh16 & 0x0300u) << 12u)) | 0x64006400u) + kNeg1056;
    const Half2 q15 = bits_to_half2(
        (((ql >> 4u) & 0x000F000Fu) | ((qh16 & 0x000Cu) << 2u) | ((qh16 & 0x0C00u) << 10u)) | 0x64006400u) + kNeg1056;
    const Half2 q26 = bits_to_half2(
        (((ql >> 8u) & 0x000F000Fu) |  (qh16 & 0x0030u)        | ((qh16 & 0x3000u) << 8u))  | 0x64006400u) + kNeg1056;
    const Half2 q37 = bits_to_half2(
        (((ql >> 12u) & 0x000F000Fu) | ((qh16 & 0x00C0u) >> 2u) | ((qh16 & 0xC000u) << 6u)) | 0x64006400u) + kNeg1056;
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(q04[0]), ds, 0.0f));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(q15[0]), ds, 0.0f));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(q26[0]), ds, 0.0f));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(q37[0]), ds, 0.0f));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(q04[1]), ds, 0.0f));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(q15[1]), ds, 0.0f));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(q26[1]), ds, 0.0f));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(q37[1]), ds, 0.0f));
#else
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const int32_t q6 = static_cast<int32_t>(((ql >> (4u * j)) & 0x0Fu) | (((qh16 >> (2u * j)) & 3u) << 4u)) - 32;
        out8[j] = static_cast<_Float16>(static_cast<float>(q6) * ds);
    }
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
// Native RDNA 4 OCP FP8 E4M3FN decode of 8 x 6-bit signed values (q6 - 32 in [-32..+31]) for Q6_K:
// Uses 4x Half2 add (-1056) + 8x single-cycle v_fma_mix_f32 (f16->f32 * ds) -> 4x v_cvt_pk_fp8_f32!
__device__ __forceinline__ uint2 decode_u32_6bit_8_fp8_gfx12(
    uint32_t ql,
    uint32_t qh16,
    float ds) {
    const Half2 kNeg1056 = {static_cast<_Float16>(-1056.0f), static_cast<_Float16>(-1056.0f)};
    const Half2 q04 = bits_to_half2(
        ((ql         & 0x000F000Fu) | ((qh16 & 0x0003u) << 4u) | ((qh16 & 0x0300u) << 12u)) | 0x64006400u) + kNeg1056;
    const Half2 q15 = bits_to_half2(
        (((ql >> 4u) & 0x000F000Fu) | ((qh16 & 0x000Cu) << 2u) | ((qh16 & 0x0C00u) << 10u)) | 0x64006400u) + kNeg1056;
    const Half2 q26 = bits_to_half2(
        (((ql >> 8u) & 0x000F000Fu) |  (qh16 & 0x0030u)        | ((qh16 & 0x3000u) << 8u))  | 0x64006400u) + kNeg1056;
    const Half2 q37 = bits_to_half2(
        (((ql >> 12u) & 0x000F000Fu) | ((qh16 & 0x00C0u) >> 2u) | ((qh16 & 0xC000u) << 6u)) | 0x64006400u) + kNeg1056;
    uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(fmaf(static_cast<float>(q04[0]), ds, 0.0f), fmaf(static_cast<float>(q15[0]), ds, 0.0f), 0u);
    p0          = cvt_pk_fp8_f32_gfx12<true >(fmaf(static_cast<float>(q26[0]), ds, 0.0f), fmaf(static_cast<float>(q37[0]), ds, 0.0f), p0);
    uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(fmaf(static_cast<float>(q04[1]), ds, 0.0f), fmaf(static_cast<float>(q15[1]), ds, 0.0f), 0u);
    p1          = cvt_pk_fp8_f32_gfx12<true >(fmaf(static_cast<float>(q26[1]), ds, 0.0f), fmaf(static_cast<float>(q37[1]), ds, 0.0f), p1);
    return make_uint2(p0, p1);
}
#endif

// Bit-exact Half2 decode of 4 signed int8_t packed in uint32_t p:
// out4[j] = static_cast<_Float16>(static_cast<float>(int8_j) * d).
// Q8_0's d is already exact FP16 -> exact power-of-2 pre-scaling + packed v_pk_mul_f16 is 100% bit-exact!
__device__ __forceinline__ void decode_u32_int8_4_f16(
    uint32_t p,
    float d,
    _Float16* out4) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const Half2 kDiv128 = {static_cast<_Float16>(0.0078125f), static_cast<_Float16>(0.0078125f)};
    const Half2 kNeg9   = {static_cast<_Float16>(-9.0f),      static_cast<_Float16>(-9.0f)};
    const uint32_t pu   = p ^ 0x80808080u;
    const Half2    q02  = __builtin_elementwise_fma(bits_to_half2((pu & 0x00FF00FFu) | 0x64006400u), kDiv128, kNeg9);
    const Half2    q13  = __builtin_elementwise_fma(bits_to_half2(((pu >> 8u) & 0x00FF00FFu) | 0x64006400u), kDiv128, kNeg9);
    const _Float16 dh   = static_cast<_Float16>(d * 128.0f);
    const Half2    dh2  = {dh, dh};
    const Half2    r02  = q02 * dh2;
    const Half2    r13  = q13 * dh2;
    out4[0] = r02[0];
    out4[1] = r13[0];
    out4[2] = r02[1];
    out4[3] = r13[1];
#else
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const int8_t q = static_cast<int8_t>((p >> (8u * j)) & 0xFFu);
        out4[j] = static_cast<_Float16>(static_cast<float>(q) * d);
    }
#endif
}

// Branchless OCP E2M1 FP4 (doubled magnitudes {0,1,2,3,4,6,8,12}) -> 8 FP16 weights via v_perm_b32 + v_pk_mul_f16.
// Every doubled E2M1 magnitude has IEEE-754 binary16 low byte 0x00 and high byte in 8 bytes -> 1 v_perm_b32 per 2 weights!
// When kDiv8 == true, table magnitudes are pre-scaled by 2^-3 (caller supplies d_half * 8.0f for full subnormal range).
template <bool kDiv8 = false>
__device__ __forceinline__ void decode_fp4_e2m1_u32_8_f16(
    uint32_t w,
    _Float16 d_scaled,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    constexpr uint32_t kLo = kDiv8 ? 0x36343000u : 0x42403C00u;
    constexpr uint32_t kHi = kDiv8 ? 0x3E3C3A38u : 0x4A484644u;
    const Half2 d2 = {d_scaled, d_scaled};
    const uint32_t p04 = __builtin_amdgcn_perm(kHi, kLo, (w << 8u) & 0x07000700u) ^ ((w << 12u) & 0x80008000u);
    const uint32_t p15 = __builtin_amdgcn_perm(kHi, kLo, (w << 4u) & 0x07000700u) ^ ((w <<  8u) & 0x80008000u);
    const uint32_t p26 = __builtin_amdgcn_perm(kHi, kLo,  w        & 0x07000700u) ^ ((w <<  4u) & 0x80008000u);
    const uint32_t p37 = __builtin_amdgcn_perm(kHi, kLo, (w >> 4u) & 0x07000700u) ^ ( w         & 0x80008000u);
    const Half2 r04 = bits_to_half2(p04) * d2;
    const Half2 r15 = bits_to_half2(p15) * d2;
    const Half2 r26 = bits_to_half2(p26) * d2;
    const Half2 r37 = bits_to_half2(p37) * d2;
    out8[0] = r04[0];
    out8[1] = r15[0];
    out8[2] = r26[0];
    out8[3] = r37[0];
    out8[4] = r04[1];
    out8[5] = r15[1];
    out8[6] = r26[1];
    out8[7] = r37[1];
#else
    static constexpr float kMag[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    const float ds = static_cast<float>(d_scaled) * (kDiv8 ? 0.125f : 1.0f);
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t nib = (w >> (4u * i)) & 0x0Fu;
        const float    m   = kMag[nib & 7u];
        const float    qv  = ((nib & 8u) != 0u) ? -m : m;
        out8[i] = static_cast<_Float16>(qv * ds);
    }
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
// Branchless OCP E2M1 FP4 -> 8 OCP FP8 E4M3FN bytes packed in uint2 (4x v_perm_b32 + 4x v_pk_mul_f16 + 4x v_cvt_pk_fp8_f32).
__device__ __forceinline__ uint2 decode_fp4_e2m1_u32_8_fp8_gfx12(
    uint32_t w,
    float dh_wscale) {
    const _Float16 dh = static_cast<_Float16>(dh_wscale);
    const Half2    d2 = {dh, dh};
    const Half2 v04 = bits_to_half2(__builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, (w << 8u) & 0x07000700u) ^ ((w << 12u) & 0x80008000u)) * d2;
    const Half2 v15 = bits_to_half2(__builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, (w << 4u) & 0x07000700u) ^ ((w <<  8u) & 0x80008000u)) * d2;
    const Half2 v26 = bits_to_half2(__builtin_amdgcn_perm(0x4A484644u, 0x42403C00u,  w        & 0x07000700u) ^ ((w <<  4u) & 0x80008000u)) * d2;
    const Half2 v37 = bits_to_half2(__builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, (w >> 4u) & 0x07000700u) ^ ( w         & 0x80008000u)) * d2;
    uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(v04[0]), static_cast<float>(v15[0]), 0u);
    p0          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(v26[0]), static_cast<float>(v37[0]), p0);
    uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(v04[1]), static_cast<float>(v15[1]), 0u);
    p1          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(v26[1]), static_cast<float>(v37[1]), p1);
    return make_uint2(p0, p1);
}

// Fast shared gfx12 FP8 pack helper: 16 FP16 weights -> 4x uint32 OCP FP8 E4M3FN (8x v_cvt_pk_fp8_f32).
__device__ __forceinline__ uint4 pack_f16_16_to_fp8_gfx12(const _Float16 h[16]) {
    uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[0]),  static_cast<float>(h[1]),  0u);
    p0          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(h[2]),  static_cast<float>(h[3]),  p0);
    uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[4]),  static_cast<float>(h[5]),  0u);
    p1          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(h[6]),  static_cast<float>(h[7]),  p1);
    uint32_t p2 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[8]),  static_cast<float>(h[9]),  0u);
    p2          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(h[10]), static_cast<float>(h[11]), p2);
    uint32_t p3 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(h[12]), static_cast<float>(h[13]), 0u);
    p3          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(h[14]), static_cast<float>(h[15]), p3);
    return make_uint4(p0, p1, p2, p3);
}
#endif

} // namespace valinor::engine::kernels::device
