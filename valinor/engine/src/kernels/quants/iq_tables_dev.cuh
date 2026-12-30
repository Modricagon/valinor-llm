// Clean-room device IQ codebook tables with per-table re-entrancy guards so any subset
// of trait_*.cuh headers can be included in any order with zero unused-variable warnings.

#include "kernels/wmma_adapter.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace valinor::engine::kernels::device::iq_dev {

#ifndef VALINOR_IQ_DEV_COMMON_DEFINED
#define VALINOR_IQ_DEV_COMMON_DEFINED

// Programmatic even-parity 7-bit -> 8-bit sign mask (zero LUT memory, 2 ALU ops).
__device__ __forceinline__ uint32_t ksigns_iq2xs_dev(uint32_t idx7) {
    const uint32_t low7 = idx7 & 0x7Fu;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t parity = static_cast<uint32_t>(__popc(low7)) & 1u;
#else
    uint32_t x = low7;
    x ^= x >> 4u;
    x ^= x >> 2u;
    x ^= x >> 1u;
    const uint32_t parity = x & 1u;
#endif
    return low7 | (parity << 7u);
}

// Expand 4x 1-bit byte flags in 0x01010101 positions -> 0x00 / 0xFF per byte (0 borrows, 0 v_mul_lo_u32!).
__device__ __forceinline__ uint32_t expand_byte_mask_u32(uint32_t xb) {
    const uint32_t t = xb << 7u;
    return (t - xb) | t;
}

#endif // VALINOR_IQ_DEV_COMMON_DEFINED

#if (defined(VALINOR_NEED_IQ4NL_LUT) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ4NL_LUT_DEFINED)
#define VALINOR_IQ4NL_LUT_DEFINED

// Register-only 16-entry non-linear IQ4 LUT via v_perm_b32 (ZERO LDS, ZERO constant loads, ZERO spills).
// Matches kvalues_iq4nl[0..15] == iq4k_values[0..15].
__device__ __forceinline__ int32_t iq4nl_val_dev(uint32_t idx4) {
    const uint32_t q = idx4 & 0x0Fu;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t lo = (q < 8u) ? 0xBFAD9881u : 0x26190D01u;
    const uint32_t hi = (q < 8u) ? 0xF6EADDCFu : 0x71594535u;
    const uint32_t b  = __builtin_amdgcn_perm(hi, lo, q & 7u) & 0xFFu;
    return static_cast<int32_t>(static_cast<int8_t>(b));
#else
    static constexpr int8_t kLut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return static_cast<int32_t>(kLut[q]);
#endif
}

// Unused placeholder retained for API compatibility.
__device__ __forceinline__ uint32_t iq4nl_lane_f16_bits(uint32_t /*tile_row*/ = 0u) {
    return 0u;
}

__device__ __forceinline__ uint32_t iq4nl_lane_f32_bits() {
    return 0u;
}

// Lookup 4 x 4-bit IQ4 nibbles packed in 4 bytes of sel (each byte in 0..15) -> 4 unsigned bytes (q_i + 128).
// Uses 2x v_perm_b32 + full-rate mask expansion + 1x v_bfi_b32 — ZERO LDS, ZERO v_mul_lo_u32, ZERO s_wait_dscnt!
__device__ __forceinline__ uint32_t iq4nl_lookup4_u8_bias128(uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t se7 = sel & 0x07070707u;
    const uint32_t p0  = __builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, se7);
    const uint32_t p1  = __builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, se7);
    const uint32_t m   = expand_byte_mask_u32((sel >> 3u) & 0x01010101u);
    return (p1 & m) | (p0 & ~m);
#else
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t b = static_cast<uint32_t>(iq4nl_val_dev((sel >> (8u * i)) & 0x0Fu) + 128);
        out |= (b & 0xFFu) << (8u * i);
    }
    return out;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
// 2 KiB (32 L0 cache lines, 6% of RDNA 3/4 32 KiB L0 Vector Cache!) packed Half2 pair LUT for IQ4NL:
// idx = (byte) | (shift_flag << 8) -> Half2(iq4nl(lo4, sh), iq4nl(hi4, sh)).
// Replaces 24 VALU ops per 8 weights with 4 L0-resident 32-bit loads + 8 bit-exact v_fma_mix (ZERO LDS!).
alignas(64) static __device__ __constant__ uint32_t kDevIq4NlPairF16[512] = {
    0xD7F0D7F0u, 0xD7F0D680u, 0xD7F0D530u, 0xD7F0D410u, 0xD7F0D220u, 0xD7F0D060u, 0xD7F0CD80u, 0xD7F0C900u,
    0xD7F03C00u, 0xD7F04A80u, 0xD7F04E40u, 0xD7F050C0u, 0xD7F052A0u, 0xD7F05450u, 0xD7F05590u, 0xD7F05710u,
    0xD680D7F0u, 0xD680D680u, 0xD680D530u, 0xD680D410u, 0xD680D220u, 0xD680D060u, 0xD680CD80u, 0xD680C900u,
    0xD6803C00u, 0xD6804A80u, 0xD6804E40u, 0xD68050C0u, 0xD68052A0u, 0xD6805450u, 0xD6805590u, 0xD6805710u,
    0xD530D7F0u, 0xD530D680u, 0xD530D530u, 0xD530D410u, 0xD530D220u, 0xD530D060u, 0xD530CD80u, 0xD530C900u,
    0xD5303C00u, 0xD5304A80u, 0xD5304E40u, 0xD53050C0u, 0xD53052A0u, 0xD5305450u, 0xD5305590u, 0xD5305710u,
    0xD410D7F0u, 0xD410D680u, 0xD410D530u, 0xD410D410u, 0xD410D220u, 0xD410D060u, 0xD410CD80u, 0xD410C900u,
    0xD4103C00u, 0xD4104A80u, 0xD4104E40u, 0xD41050C0u, 0xD41052A0u, 0xD4105450u, 0xD4105590u, 0xD4105710u,
    0xD220D7F0u, 0xD220D680u, 0xD220D530u, 0xD220D410u, 0xD220D220u, 0xD220D060u, 0xD220CD80u, 0xD220C900u,
    0xD2203C00u, 0xD2204A80u, 0xD2204E40u, 0xD22050C0u, 0xD22052A0u, 0xD2205450u, 0xD2205590u, 0xD2205710u,
    0xD060D7F0u, 0xD060D680u, 0xD060D530u, 0xD060D410u, 0xD060D220u, 0xD060D060u, 0xD060CD80u, 0xD060C900u,
    0xD0603C00u, 0xD0604A80u, 0xD0604E40u, 0xD06050C0u, 0xD06052A0u, 0xD0605450u, 0xD0605590u, 0xD0605710u,
    0xCD80D7F0u, 0xCD80D680u, 0xCD80D530u, 0xCD80D410u, 0xCD80D220u, 0xCD80D060u, 0xCD80CD80u, 0xCD80C900u,
    0xCD803C00u, 0xCD804A80u, 0xCD804E40u, 0xCD8050C0u, 0xCD8052A0u, 0xCD805450u, 0xCD805590u, 0xCD805710u,
    0xC900D7F0u, 0xC900D680u, 0xC900D530u, 0xC900D410u, 0xC900D220u, 0xC900D060u, 0xC900CD80u, 0xC900C900u,
    0xC9003C00u, 0xC9004A80u, 0xC9004E40u, 0xC90050C0u, 0xC90052A0u, 0xC9005450u, 0xC9005590u, 0xC9005710u,
    0x3C00D7F0u, 0x3C00D680u, 0x3C00D530u, 0x3C00D410u, 0x3C00D220u, 0x3C00D060u, 0x3C00CD80u, 0x3C00C900u,
    0x3C003C00u, 0x3C004A80u, 0x3C004E40u, 0x3C0050C0u, 0x3C0052A0u, 0x3C005450u, 0x3C005590u, 0x3C005710u,
    0x4A80D7F0u, 0x4A80D680u, 0x4A80D530u, 0x4A80D410u, 0x4A80D220u, 0x4A80D060u, 0x4A80CD80u, 0x4A80C900u,
    0x4A803C00u, 0x4A804A80u, 0x4A804E40u, 0x4A8050C0u, 0x4A8052A0u, 0x4A805450u, 0x4A805590u, 0x4A805710u,
    0x4E40D7F0u, 0x4E40D680u, 0x4E40D530u, 0x4E40D410u, 0x4E40D220u, 0x4E40D060u, 0x4E40CD80u, 0x4E40C900u,
    0x4E403C00u, 0x4E404A80u, 0x4E404E40u, 0x4E4050C0u, 0x4E4052A0u, 0x4E405450u, 0x4E405590u, 0x4E405710u,
    0x50C0D7F0u, 0x50C0D680u, 0x50C0D530u, 0x50C0D410u, 0x50C0D220u, 0x50C0D060u, 0x50C0CD80u, 0x50C0C900u,
    0x50C03C00u, 0x50C04A80u, 0x50C04E40u, 0x50C050C0u, 0x50C052A0u, 0x50C05450u, 0x50C05590u, 0x50C05710u,
    0x52A0D7F0u, 0x52A0D680u, 0x52A0D530u, 0x52A0D410u, 0x52A0D220u, 0x52A0D060u, 0x52A0CD80u, 0x52A0C900u,
    0x52A03C00u, 0x52A04A80u, 0x52A04E40u, 0x52A050C0u, 0x52A052A0u, 0x52A05450u, 0x52A05590u, 0x52A05710u,
    0x5450D7F0u, 0x5450D680u, 0x5450D530u, 0x5450D410u, 0x5450D220u, 0x5450D060u, 0x5450CD80u, 0x5450C900u,
    0x54503C00u, 0x54504A80u, 0x54504E40u, 0x545050C0u, 0x545052A0u, 0x54505450u, 0x54505590u, 0x54505710u,
    0x5590D7F0u, 0x5590D680u, 0x5590D530u, 0x5590D410u, 0x5590D220u, 0x5590D060u, 0x5590CD80u, 0x5590C900u,
    0x55903C00u, 0x55904A80u, 0x55904E40u, 0x559050C0u, 0x559052A0u, 0x55905450u, 0x55905590u, 0x55905710u,
    0x5710D7F0u, 0x5710D680u, 0x5710D530u, 0x5710D410u, 0x5710D220u, 0x5710D060u, 0x5710CD80u, 0x5710C900u,
    0x57103C00u, 0x57104A80u, 0x57104E40u, 0x571050C0u, 0x571052A0u, 0x57105450u, 0x57105590u, 0x57105710u,
    0xD7B0D7B0u, 0xD7B0D640u, 0xD7B0D4F0u, 0xD7B0D3A0u, 0xD7B0D1A0u, 0xD7B0CFC0u, 0xD7B0CC80u, 0xD7B0C600u,
    0xD7B04500u, 0xD7B04C40u, 0xD7B04F40u, 0xD7B05140u, 0xD7B05320u, 0xD7B05490u, 0xD7B055D0u, 0xD7B05750u,
    0xD640D7B0u, 0xD640D640u, 0xD640D4F0u, 0xD640D3A0u, 0xD640D1A0u, 0xD640CFC0u, 0xD640CC80u, 0xD640C600u,
    0xD6404500u, 0xD6404C40u, 0xD6404F40u, 0xD6405140u, 0xD6405320u, 0xD6405490u, 0xD64055D0u, 0xD6405750u,
    0xD4F0D7B0u, 0xD4F0D640u, 0xD4F0D4F0u, 0xD4F0D3A0u, 0xD4F0D1A0u, 0xD4F0CFC0u, 0xD4F0CC80u, 0xD4F0C600u,
    0xD4F04500u, 0xD4F04C40u, 0xD4F04F40u, 0xD4F05140u, 0xD4F05320u, 0xD4F05490u, 0xD4F055D0u, 0xD4F05750u,
    0xD3A0D7B0u, 0xD3A0D640u, 0xD3A0D4F0u, 0xD3A0D3A0u, 0xD3A0D1A0u, 0xD3A0CFC0u, 0xD3A0CC80u, 0xD3A0C600u,
    0xD3A04500u, 0xD3A04C40u, 0xD3A04F40u, 0xD3A05140u, 0xD3A05320u, 0xD3A05490u, 0xD3A055D0u, 0xD3A05750u,
    0xD1A0D7B0u, 0xD1A0D640u, 0xD1A0D4F0u, 0xD1A0D3A0u, 0xD1A0D1A0u, 0xD1A0CFC0u, 0xD1A0CC80u, 0xD1A0C600u,
    0xD1A04500u, 0xD1A04C40u, 0xD1A04F40u, 0xD1A05140u, 0xD1A05320u, 0xD1A05490u, 0xD1A055D0u, 0xD1A05750u,
    0xCFC0D7B0u, 0xCFC0D640u, 0xCFC0D4F0u, 0xCFC0D3A0u, 0xCFC0D1A0u, 0xCFC0CFC0u, 0xCFC0CC80u, 0xCFC0C600u,
    0xCFC04500u, 0xCFC04C40u, 0xCFC04F40u, 0xCFC05140u, 0xCFC05320u, 0xCFC05490u, 0xCFC055D0u, 0xCFC05750u,
    0xCC80D7B0u, 0xCC80D640u, 0xCC80D4F0u, 0xCC80D3A0u, 0xCC80D1A0u, 0xCC80CFC0u, 0xCC80CC80u, 0xCC80C600u,
    0xCC804500u, 0xCC804C40u, 0xCC804F40u, 0xCC805140u, 0xCC805320u, 0xCC805490u, 0xCC8055D0u, 0xCC805750u,
    0xC600D7B0u, 0xC600D640u, 0xC600D4F0u, 0xC600D3A0u, 0xC600D1A0u, 0xC600CFC0u, 0xC600CC80u, 0xC600C600u,
    0xC6004500u, 0xC6004C40u, 0xC6004F40u, 0xC6005140u, 0xC6005320u, 0xC6005490u, 0xC60055D0u, 0xC6005750u,
    0x4500D7B0u, 0x4500D640u, 0x4500D4F0u, 0x4500D3A0u, 0x4500D1A0u, 0x4500CFC0u, 0x4500CC80u, 0x4500C600u,
    0x45004500u, 0x45004C40u, 0x45004F40u, 0x45005140u, 0x45005320u, 0x45005490u, 0x450055D0u, 0x45005750u,
    0x4C40D7B0u, 0x4C40D640u, 0x4C40D4F0u, 0x4C40D3A0u, 0x4C40D1A0u, 0x4C40CFC0u, 0x4C40CC80u, 0x4C40C600u,
    0x4C404500u, 0x4C404C40u, 0x4C404F40u, 0x4C405140u, 0x4C405320u, 0x4C405490u, 0x4C4055D0u, 0x4C405750u,
    0x4F40D7B0u, 0x4F40D640u, 0x4F40D4F0u, 0x4F40D3A0u, 0x4F40D1A0u, 0x4F40CFC0u, 0x4F40CC80u, 0x4F40C600u,
    0x4F404500u, 0x4F404C40u, 0x4F404F40u, 0x4F405140u, 0x4F405320u, 0x4F405490u, 0x4F4055D0u, 0x4F405750u,
    0x5140D7B0u, 0x5140D640u, 0x5140D4F0u, 0x5140D3A0u, 0x5140D1A0u, 0x5140CFC0u, 0x5140CC80u, 0x5140C600u,
    0x51404500u, 0x51404C40u, 0x51404F40u, 0x51405140u, 0x51405320u, 0x51405490u, 0x514055D0u, 0x51405750u,
    0x5320D7B0u, 0x5320D640u, 0x5320D4F0u, 0x5320D3A0u, 0x5320D1A0u, 0x5320CFC0u, 0x5320CC80u, 0x5320C600u,
    0x53204500u, 0x53204C40u, 0x53204F40u, 0x53205140u, 0x53205320u, 0x53205490u, 0x532055D0u, 0x53205750u,
    0x5490D7B0u, 0x5490D640u, 0x5490D4F0u, 0x5490D3A0u, 0x5490D1A0u, 0x5490CFC0u, 0x5490CC80u, 0x5490C600u,
    0x54904500u, 0x54904C40u, 0x54904F40u, 0x54905140u, 0x54905320u, 0x54905490u, 0x549055D0u, 0x54905750u,
    0x55D0D7B0u, 0x55D0D640u, 0x55D0D4F0u, 0x55D0D3A0u, 0x55D0D1A0u, 0x55D0CFC0u, 0x55D0CC80u, 0x55D0C600u,
    0x55D04500u, 0x55D04C40u, 0x55D04F40u, 0x55D05140u, 0x55D05320u, 0x55D05490u, 0x55D055D0u, 0x55D05750u,
    0x5750D7B0u, 0x5750D640u, 0x5750D4F0u, 0x5750D3A0u, 0x5750D1A0u, 0x5750CFC0u, 0x5750CC80u, 0x5750C600u,
    0x57504500u, 0x57504C40u, 0x57504F40u, 0x57505140u, 0x57505320u, 0x57505490u, 0x575055D0u, 0x57505750u,
};
#endif

__device__ __forceinline__ void decode_iq4nl_shift_u32_8_f16(
    uint32_t w,
    float dl,
    uint32_t shift_flag,
    uint32_t lut_f16_bits,
    _Float16* out8) {
    (void)lut_f16_bits;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const uint32_t sh8 = shift_flag << 8u;
    const uint32_t p0  = kDevIq4NlPairF16[(w & 0xFFu) | sh8];
    const uint32_t p1  = kDevIq4NlPairF16[((w >> 8u) & 0xFFu) | sh8];
    const uint32_t p2  = kDevIq4NlPairF16[((w >> 16u) & 0xFFu) | sh8];
    const uint32_t p3  = kDevIq4NlPairF16[(w >> 24u) | sh8];
    const Half2 h0 = bits_to_half2(p0);
    const Half2 h1 = bits_to_half2(p1);
    const Half2 h2 = bits_to_half2(p2);
    const Half2 h3 = bits_to_half2(p3);
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(h0[0]), dl, 0.0f));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(h0[1]), dl, 0.0f));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(h1[0]), dl, 0.0f));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(h1[1]), dl, 0.0f));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(h2[0]), dl, 0.0f));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(h2[1]), dl, 0.0f));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(h3[0]), dl, 0.0f));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(h3[1]), dl, 0.0f));
#elif defined(__HIP_DEVICE_COMPILE__)
    // FP16(-1152.0) = 0xE480, FP16(-1148.0) = 0xE47C (exact!). Single branchless Half2 select avoids 4x f32->f16!
    const uint32_t neg_bits = shift_flag ? 0xE47CE47Cu : 0xE480E480u;
    const Half2    kNeg     = bits_to_half2(neg_bits);
    const uint32_t be    = iq4nl_lookup4_u8_bias128(w & 0x0F0F0F0Fu);
    const uint32_t bo    = iq4nl_lookup4_u8_bias128((w >> 4u) & 0x0F0F0F0Fu);
    const Half2    q04   = bits_to_half2((be & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q26   = bits_to_half2(((be >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q15   = bits_to_half2((bo & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q37   = bits_to_half2(((bo >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg;
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(q04[0]), dl, 0.0f));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(q15[0]), dl, 0.0f));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(q26[0]), dl, 0.0f));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(q37[0]), dl, 0.0f));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(q04[1]), dl, 0.0f));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(q15[1]), dl, 0.0f));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(q26[1]), dl, 0.0f));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(q37[1]), dl, 0.0f));
#else
    const int32_t delta = static_cast<int32_t>(shift_flag << 2u);
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        out8[i] = static_cast<_Float16>(static_cast<float>(iq4nl_val_dev((w >> (4u * i)) & 0x0Fu) + delta) * dl);
    }
#endif
}

__device__ __forceinline__ void decode_iq4nl_u32_8_f16(
    uint32_t w,
    float dl,
    uint32_t lut_f16_bits,
    _Float16* out8) {
    decode_iq4nl_shift_u32_8_f16(w, dl, 0u, lut_f16_bits, out8);
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
__device__ __forceinline__ uint2 decode_iq4nl_shift_u32_8_fp8_gfx12(
    uint32_t w,
    float dl_ws,
    uint32_t shift_flag,
    uint32_t lut_f32_bits) {
    (void)lut_f32_bits;
    // FP16(-1152.0) = 0xE480, FP16(-1148.0) = 0xE47C (exact!). Single branchless Half2 select avoids 4x f32->f16!
    const uint32_t neg_bits = shift_flag ? 0xE47CE47Cu : 0xE480E480u;
    const Half2    kNeg     = bits_to_half2(neg_bits);
    const uint32_t be    = iq4nl_lookup4_u8_bias128(w & 0x0F0F0F0Fu);
    const uint32_t bo    = iq4nl_lookup4_u8_bias128((w >> 4u) & 0x0F0F0F0Fu);
    const Half2    q04   = bits_to_half2((be & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q26   = bits_to_half2(((be >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q15   = bits_to_half2((bo & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q37   = bits_to_half2(((bo >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg;
    uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(q04[0]) * dl_ws, static_cast<float>(q15[0]) * dl_ws, 0u);
    p0          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(q26[0]) * dl_ws, static_cast<float>(q37[0]) * dl_ws, p0);
    uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(q04[1]) * dl_ws, static_cast<float>(q15[1]) * dl_ws, 0u);
    p1          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(q26[1]) * dl_ws, static_cast<float>(q37[1]) * dl_ws, p1);
    return make_uint2(p0, p1);
}
#endif

#endif // VALINOR_IQ4NL_LUT_DEFINED

#if (defined(VALINOR_NEED_IQ3NL_LUT) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ3NL_LUT_DEFINED)
#define VALINOR_IQ3NL_LUT_DEFINED

// Register-only 8-entry non-linear IQ3 LUT via v_perm_b32 (shifted table = unshifted + 4).
__device__ __forceinline__ int32_t iq3nl_val_dev(uint32_t idx3, uint32_t shift_flag) {
    const uint32_t q = idx3 & 7u;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t b = __builtin_amdgcn_perm(0x2F1C0D01u, 0xF6E9D8C1u, q) & 0xFFu;
    return static_cast<int32_t>(static_cast<int8_t>(b)) + static_cast<int32_t>(shift_flag << 2u);
#else
    static constexpr int8_t kLut[8] = {-63, -40, -23, -10, 1, 13, 28, 47};
    return static_cast<int32_t>(kLut[q]) + static_cast<int32_t>(shift_flag << 2u);
#endif
}

// Unused placeholder retained for API compatibility.
__device__ __forceinline__ uint32_t iq3nl_lane_f16_bits(uint32_t /*tile_row*/ = 0u) {
    return 0u;
}

__device__ __forceinline__ uint32_t iq3nl_lane_f32_bits() {
    return 0u;
}

// Lookup 4 x 3-bit IQ3 weights from 8 low bits (ql8) + 4 high bits (qh4) -> 4 unsigned bytes (q_i + 128).
// Uses 3x full-rate 1-cycle v_mul_u32_u24 + 1x v_perm_b32 — ZERO LDS, ZERO v_mul_lo_u32, ZERO s_wait_dscnt!
__device__ __forceinline__ uint32_t iq3nl_lookup4_u8_bias128(uint32_t ql8, uint32_t qh4) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t s02 = static_cast<uint32_t>(__umul24(ql8 & 0x33u, 0x00001001u)) & 0x00030003u;
    const uint32_t s13 = static_cast<uint32_t>(__umul24(ql8 & 0xCCu, 0x00040040u)) & 0x03000300u;
    const uint32_t sh4 = static_cast<uint32_t>(__umul24(qh4 & 0x0Fu, 0x00810204u)) & 0x04040404u;
    return __builtin_amdgcn_perm(0xAF9C8D81u, 0x76695841u, s02 | s13 | sh4);
#else
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t q = ((ql8 >> (2u * j)) & 3u) | (((qh4 >> j) & 1u) << 2u);
        const uint32_t b = static_cast<uint32_t>(iq3nl_val_dev(q, 0u) + 128);
        out |= (b & 0xFFu) << (8u * j);
    }
    return out;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
// 512-byte (8 L0 cache lines, 1.5% of RDNA 3 32 KiB L0 Vector Cache!) packed Half2 pair LUT for IQ3NL:
// idx = (ql4) | (qh2 << 4) | (shift_flag << 6) -> Half2(iq3nl(q0, sh), iq3nl(q1, sh)).
// Eliminates 12x v_mul_u32_u24 + 4x v_perm + 8x Half2 adds with ZERO LDS bank conflicts!
alignas(64) static __device__ __constant__ uint32_t kDevIq3NlPairF16[128] = {
    0xD3E0D3E0u, 0xD3E0D100u, 0xD3E0CDC0u, 0xD3E0C900u, 0xD100D3E0u, 0xD100D100u, 0xD100CDC0u, 0xD100C900u,
    0xCDC0D3E0u, 0xCDC0D100u, 0xCDC0CDC0u, 0xCDC0C900u, 0xC900D3E0u, 0xC900D100u, 0xC900CDC0u, 0xC900C900u,
    0xD3E03C00u, 0xD3E04A80u, 0xD3E04F00u, 0xD3E051E0u, 0xD1003C00u, 0xD1004A80u, 0xD1004F00u, 0xD10051E0u,
    0xCDC03C00u, 0xCDC04A80u, 0xCDC04F00u, 0xCDC051E0u, 0xC9003C00u, 0xC9004A80u, 0xC9004F00u, 0xC90051E0u,
    0x3C00D3E0u, 0x3C00D100u, 0x3C00CDC0u, 0x3C00C900u, 0x4A80D3E0u, 0x4A80D100u, 0x4A80CDC0u, 0x4A80C900u,
    0x4F00D3E0u, 0x4F00D100u, 0x4F00CDC0u, 0x4F00C900u, 0x51E0D3E0u, 0x51E0D100u, 0x51E0CDC0u, 0x51E0C900u,
    0x3C003C00u, 0x3C004A80u, 0x3C004F00u, 0x3C0051E0u, 0x4A803C00u, 0x4A804A80u, 0x4A804F00u, 0x4A8051E0u,
    0x4F003C00u, 0x4F004A80u, 0x4F004F00u, 0x4F0051E0u, 0x51E03C00u, 0x51E04A80u, 0x51E04F00u, 0x51E051E0u,
    0xD360D360u, 0xD360D080u, 0xD360CCC0u, 0xD360C600u, 0xD080D360u, 0xD080D080u, 0xD080CCC0u, 0xD080C600u,
    0xCCC0D360u, 0xCCC0D080u, 0xCCC0CCC0u, 0xCCC0C600u, 0xC600D360u, 0xC600D080u, 0xC600CCC0u, 0xC600C600u,
    0xD3604500u, 0xD3604C40u, 0xD3605000u, 0xD3605260u, 0xD0804500u, 0xD0804C40u, 0xD0805000u, 0xD0805260u,
    0xCCC04500u, 0xCCC04C40u, 0xCCC05000u, 0xCCC05260u, 0xC6004500u, 0xC6004C40u, 0xC6005000u, 0xC6005260u,
    0x4500D360u, 0x4500D080u, 0x4500CCC0u, 0x4500C600u, 0x4C40D360u, 0x4C40D080u, 0x4C40CCC0u, 0x4C40C600u,
    0x5000D360u, 0x5000D080u, 0x5000CCC0u, 0x5000C600u, 0x5260D360u, 0x5260D080u, 0x5260CCC0u, 0x5260C600u,
    0x45004500u, 0x45004C40u, 0x45005000u, 0x45005260u, 0x4C404500u, 0x4C404C40u, 0x4C405000u, 0x4C405260u,
    0x50004500u, 0x50004C40u, 0x50005000u, 0x50005260u, 0x52604500u, 0x52604C40u, 0x52605000u, 0x52605260u,
};
#endif

__device__ __forceinline__ void decode_iq3nl_shift_16_f16(
    uint32_t ql_w,
    uint32_t qh_16,
    float dl,
    uint32_t shift_flag,
    uint32_t lut_f16_bits,
    _Float16 out[16]) {
    (void)lut_f16_bits;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    // Issue all 8 L0-resident 512B pair-LUT loads back-to-back before bit-exact v_fma_mix scaling!
    const uint32_t sh6   = shift_flag << 6u;
    const uint32_t qh_sh = qh_16 << 4u;
    uint32_t p[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t idx = ((ql_w >> (4u * j)) & 0x0Fu) | ((qh_sh >> (2u * j)) & 0x30u) | sh6;
        p[j] = kDevIq3NlPairF16[idx];
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const Half2 h2 = bits_to_half2(p[j]);
        out[2u * j + 0u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[0]), dl, 0.0f));
        out[2u * j + 1u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[1]), dl, 0.0f));
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    // FP16(-1152.0) = 0xE480, FP16(-1148.0) = 0xE47C (exact!). Single branchless Half2 select avoids 4x f32->f16!
    const uint32_t neg_bits = shift_flag ? 0xE47CE47Cu : 0xE480E480u;
    const Half2    kNeg     = bits_to_half2(neg_bits);
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t b4  = iq3nl_lookup4_u8_bias128((ql_w >> (8u * g)) & 0xFFu, (qh_16 >> (4u * g)) & 0x0Fu);
        const Half2    q02 = bits_to_half2((b4 & 0x00FF00FFu) | 0x64006400u) + kNeg;
        const Half2    q13 = bits_to_half2(((b4 >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg;
        out[4u * g + 0u] = static_cast<_Float16>(fmaf(static_cast<float>(q02[0]), dl, 0.0f));
        out[4u * g + 1u] = static_cast<_Float16>(fmaf(static_cast<float>(q13[0]), dl, 0.0f));
        out[4u * g + 2u] = static_cast<_Float16>(fmaf(static_cast<float>(q02[1]), dl, 0.0f));
        out[4u * g + 3u] = static_cast<_Float16>(fmaf(static_cast<float>(q13[1]), dl, 0.0f));
    }
#else
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t q = ((ql_w >> (2u * i)) & 3u) | (((qh_16 >> i) & 1u) << 2u);
        out[i] = static_cast<_Float16>(dl * static_cast<float>(iq3nl_val_dev(q, shift_flag)));
    }
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
__device__ __forceinline__ uint4 decode_iq3nl_shift_16_fp8_gfx12(
    uint32_t ql_w,
    uint32_t qh_16,
    float dl_ws,
    uint32_t shift_flag,
    uint32_t lut_f32_bits) {
    (void)lut_f32_bits;
    // FP16(-1152.0) = 0xE480, FP16(-1148.0) = 0xE47C (exact!). Single branchless Half2 select avoids 4x f32->f16!
    const uint32_t neg_bits = shift_flag ? 0xE47CE47Cu : 0xE480E480u;
    const Half2    kNeg     = bits_to_half2(neg_bits);
    auto pack4 = [&](uint32_t g) __attribute__((always_inline)) -> uint32_t {
        const uint32_t b4  = iq3nl_lookup4_u8_bias128((ql_w >> (8u * g)) & 0xFFu, (qh_16 >> (4u * g)) & 0x0Fu);
        const Half2    q02 = bits_to_half2((b4 & 0x00FF00FFu) | 0x64006400u) + kNeg;
        const Half2    q13 = bits_to_half2(((b4 >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg;
        uint32_t p = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(q02[0]) * dl_ws, static_cast<float>(q13[0]) * dl_ws, 0u);
        p          = cvt_pk_fp8_f32_gfx12<true >(static_cast<float>(q02[1]) * dl_ws, static_cast<float>(q13[1]) * dl_ws, p);
        return p;
    };
    return make_uint4(pack4(0u), pack4(1u), pack4(2u), pack4(3u));
}
#endif
#endif // VALINOR_IQ3NL_LUT_DEFINED

#if (defined(VALINOR_NEED_IQ5NL_LUT) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ5NL_LUT_DEFINED)
#define VALINOR_IQ5NL_LUT_DEFINED
// Register-only 32-entry non-linear IQ5 LUT via 4x v_perm_b32 + 3x v_bfi_b32 (ZERO constant loads, ZERO LDS!).
// Lookup 4 x 5-bit IQ5 indices packed in 4 bytes of sel5 (each byte in 0..31) -> 4 unsigned bytes (q_i + 128).
__device__ __forceinline__ uint32_t iq5nl_lookup4_u8_bias128(uint32_t sel5) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t se7 = sel5 & 0x07070707u;
    const uint32_t m3  = expand_byte_mask_u32((sel5 >> 3u) & 0x01010101u);
    const uint32_t m4  = expand_byte_mask_u32((sel5 >> 4u) & 0x01010101u);
    const uint32_t p0  = __builtin_amdgcn_perm(0x473F362Du, 0x24190E02u, se7);
    const uint32_t p1  = __builtin_amdgcn_perm(0x7A746E68u, 0x625C554Eu, se7);
    const uint32_t lo  = (p1 & m3) | (p0 & ~m3);
    const uint32_t p2  = __builtin_amdgcn_perm(0xABA49D97u, 0x918B857Fu, se7);
    const uint32_t p3  = __builtin_amdgcn_perm(0xF9EDE1D7u, 0xCDC4BBB3u, se7);
    const uint32_t hi  = (p3 & m3) | (p2 & ~m3);
    return (hi & m4) | (lo & ~m4);
#else
    static constexpr int8_t kLut[32] = {
        -126, -114, -103,  -92,  -83,  -74,  -65,  -57,  -50,  -43,  -36,  -30,  -24,  -18,  -12,   -6,
          -1,    5,   11,   17,   23,   29,   36,   43,   51,   59,   68,   77,   87,   97,  109,  121,
    };
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t b = static_cast<uint32_t>(static_cast<int32_t>(kLut[(sel5 >> (8u * i)) & 31u]) + 128);
        out |= (b & 0xFFu) << (8u * i);
    }
    return out;
#endif
}

// 64-byte aligned FP16 LUT (1 single gfx11/gfx12 cache line; also copied into 64B LDS LUT for T=16 decode!)
alignas(64) static __device__ __constant__ _Float16 kDevIq5NlF16[32] = {
    static_cast<_Float16>(-126.0f), static_cast<_Float16>(-114.0f), static_cast<_Float16>(-103.0f), static_cast<_Float16>(-92.0f),
    static_cast<_Float16>(-83.0f),  static_cast<_Float16>(-74.0f),  static_cast<_Float16>(-65.0f),  static_cast<_Float16>(-57.0f),
    static_cast<_Float16>(-50.0f),  static_cast<_Float16>(-43.0f),  static_cast<_Float16>(-36.0f),  static_cast<_Float16>(-30.0f),
    static_cast<_Float16>(-24.0f),  static_cast<_Float16>(-18.0f),  static_cast<_Float16>(-12.0f),  static_cast<_Float16>(-6.0f),
    static_cast<_Float16>(-1.0f),   static_cast<_Float16>(5.0f),    static_cast<_Float16>(11.0f),   static_cast<_Float16>(17.0f),
    static_cast<_Float16>(23.0f),   static_cast<_Float16>(29.0f),   static_cast<_Float16>(36.0f),   static_cast<_Float16>(43.0f),
    static_cast<_Float16>(51.0f),   static_cast<_Float16>(59.0f),   static_cast<_Float16>(68.0f),   static_cast<_Float16>(77.0f),
    static_cast<_Float16>(87.0f),   static_cast<_Float16>(97.0f),   static_cast<_Float16>(109.0f),  static_cast<_Float16>(121.0f),
};

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
// On RDNA 4 (gfx12), 128 B = 1 single L0 vector cache line served at full speed (beating 11-op v_perm tree!).
alignas(128) static __device__ __constant__ float kDevIq5NlF32[32] = {
    -126.0f, -114.0f, -103.0f,  -92.0f,  -83.0f,  -74.0f,  -65.0f,  -57.0f,
     -50.0f,  -43.0f,  -36.0f,  -30.0f,  -24.0f,  -18.0f,  -12.0f,   -6.0f,
      -1.0f,    5.0f,   11.0f,   17.0f,   23.0f,   29.0f,   36.0f,   43.0f,
      51.0f,   59.0f,   68.0f,   77.0f,   87.0f,   97.0f,  109.0f,  121.0f,
};
#endif

__device__ __forceinline__ int32_t iq5nl_val_dev(uint32_t idx5, uint32_t shift_flag) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return static_cast<int32_t>(kDevIq5NlF32[idx5 & 31u]) + static_cast<int32_t>(shift_flag << 1u);
#else
    const uint32_t b = iq5nl_lookup4_u8_bias128(idx5 & 31u) & 0xFFu;
    return static_cast<int32_t>(b) - 128 + static_cast<int32_t>(shift_flag << 1u);
#endif
}

__device__ __forceinline__ uint32_t iq5nl_lane_f16_bits() {
    return 0u;
}

__device__ __forceinline__ uint32_t iq5nl_lane_f32_bits() {
    return 0u;
}

__device__ __forceinline__ void decode_iq5nl_shift_8_f16(
    uint32_t w,
    uint32_t hm8,
    float dl,
    uint32_t shift_flag,
    uint32_t lut_f16_bits,
    _Float16* out8) {
    (void)lut_f16_bits;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    // Zero-constant-load register LUT + bit-exact FP32 multiply via v_fma_mixlo/hi_f16!
    // FP16(-1152.0) = 0xE480, FP16(-1150.0) = 0xE47E (+2 shift).
    const uint32_t neg_bits = shift_flag ? 0xE47EE47Eu : 0xE480E480u;
    const Half2    kNeg     = bits_to_half2(neg_bits);
    const uint32_t he       = static_cast<uint32_t>(__umul24(hm8 & 0x55u, 0x00410410u)) & 0x10101010u;
    const uint32_t ho       = static_cast<uint32_t>(__umul24((hm8 >> 1u) & 0x55u, 0x00410410u)) & 0x10101010u;
    const uint32_t be       = iq5nl_lookup4_u8_bias128((w & 0x0F0F0F0Fu) | he);
    const uint32_t bo       = iq5nl_lookup4_u8_bias128(((w >> 4u) & 0x0F0F0F0Fu) | ho);
    const Half2    q04      = bits_to_half2((be & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q26      = bits_to_half2(((be >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q15      = bits_to_half2((bo & 0x00FF00FFu) | 0x64006400u) + kNeg;
    const Half2    q37      = bits_to_half2(((bo >> 8u) & 0x00FF00FFu) | 0x64006400u) + kNeg;
    out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(q04[0]), dl, 0.0f));
    out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(q15[0]), dl, 0.0f));
    out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(q26[0]), dl, 0.0f));
    out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(q37[0]), dl, 0.0f));
    out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(q04[1]), dl, 0.0f));
    out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(q15[1]), dl, 0.0f));
    out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(q26[1]), dl, 0.0f));
    out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(q37[1]), dl, 0.0f));
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const float bias = shift_flag ? (2.0f * dl) : 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t q5 = ((w >> (4u * i)) & 0x0Fu) | (((hm8 >> i) & 1u) << 4u);
        out8[i] = static_cast<_Float16>(fmaf(kDevIq5NlF32[q5], dl, bias));
    }
#else
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t q5 = ((w >> (4u * i)) & 0x0Fu) | (((hm8 >> i) & 1u) << 4u);
        out8[i] = static_cast<_Float16>(static_cast<float>(iq5nl_val_dev(q5, shift_flag)) * dl);
    }
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
__device__ __forceinline__ uint2 decode_iq5nl_shift_8_fp8_gfx12(
    uint32_t w,
    uint32_t hm8,
    float dl_ws,
    uint32_t shift_flag,
    uint32_t lut_f32_bits) {
    (void)lut_f32_bits;
    const float bias = shift_flag ? (2.0f * dl_ws) : 0.0f;
    const float t0 = kDevIq5NlF32[((w >>  0u) & 0x0Fu) | (((hm8 >> 0u) & 1u) << 4u)];
    const float t1 = kDevIq5NlF32[((w >>  4u) & 0x0Fu) | (((hm8 >> 1u) & 1u) << 4u)];
    const float t2 = kDevIq5NlF32[((w >>  8u) & 0x0Fu) | (((hm8 >> 2u) & 1u) << 4u)];
    const float t3 = kDevIq5NlF32[((w >> 12u) & 0x0Fu) | (((hm8 >> 3u) & 1u) << 4u)];
    uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(fmaf(t0, dl_ws, bias), fmaf(t1, dl_ws, bias), 0u);
    p0          = cvt_pk_fp8_f32_gfx12<true >(fmaf(t2, dl_ws, bias), fmaf(t3, dl_ws, bias), p0);
    const float t4 = kDevIq5NlF32[((w >> 16u) & 0x0Fu) | (((hm8 >> 4u) & 1u) << 4u)];
    const float t5 = kDevIq5NlF32[((w >> 20u) & 0x0Fu) | (((hm8 >> 5u) & 1u) << 4u)];
    const float t6 = kDevIq5NlF32[((w >> 24u) & 0x0Fu) | (((hm8 >> 6u) & 1u) << 4u)];
    const float t7 = kDevIq5NlF32[((w >> 28u) & 0x0Fu) | (((hm8 >> 7u) & 1u) << 4u)];
    uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(fmaf(t4, dl_ws, bias), fmaf(t5, dl_ws, bias), 0u);
    p1          = cvt_pk_fp8_f32_gfx12<true >(fmaf(t6, dl_ws, bias), fmaf(t7, dl_ws, bias), p1);
    return make_uint2(p0, p1);
}
#endif
#endif

#if (defined(VALINOR_NEED_IQ6NL_LUT) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ6NL_LUT_DEFINED)
#define VALINOR_IQ6NL_LUT_DEFINED
// Register-only 64-entry non-linear IQ6 LUT via 8x v_perm_b32 + 7x v_bfi_b32 (ZERO constant loads, ZERO LDS!).
// Lookup 4 x 6-bit IQ6 indices packed in 4 bytes of sel6 (each byte in 0..63) -> 4 unsigned bytes (q_i + 128).
__device__ __forceinline__ uint32_t iq6nl_lookup4_u8_bias128(uint32_t sel6) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t se7 = sel6 & 0x07070707u;
    const uint32_t m3  = expand_byte_mask_u32((sel6 >> 3u) & 0x01010101u);
    const uint32_t m4  = expand_byte_mask_u32((sel6 >> 4u) & 0x01010101u);
    const uint32_t m5  = expand_byte_mask_u32((sel6 >> 5u) & 0x01010101u);
    const uint32_t p0  = __builtin_amdgcn_perm(0x28231E18u, 0x130D0701u, se7);
    const uint32_t p1  = __builtin_amdgcn_perm(0x4A46423Eu, 0x3A36312Cu, se7);
    const uint32_t q01 = (p1 & m3) | (p0 & ~m3);
    const uint32_t p2  = __builtin_amdgcn_perm(0x64615E5Bu, 0x5854514Du, se7);
    const uint32_t p3  = __builtin_amdgcn_perm(0x7B787573u, 0x706D6A67u, se7);
    const uint32_t q23 = (p3 & m3) | (p2 & ~m3);
    const uint32_t lo  = (q23 & m4) | (q01 & ~m4);
    const uint32_t p4  = __builtin_amdgcn_perm(0x918E8C89u, 0x8683807Eu, se7);
    const uint32_t p5  = __builtin_amdgcn_perm(0xACA8A4A1u, 0x9E9B9794u, se7);
    const uint32_t q45 = (p5 & m3) | (p4 & ~m3);
    const uint32_t p6  = __builtin_amdgcn_perm(0xCDC8C4BFu, 0xBBB7B3AFu, se7);
    const uint32_t p7  = __builtin_amdgcn_perm(0xF9F3EDE7u, 0xE2DCD7D2u, se7);
    const uint32_t q67 = (p7 & m3) | (p6 & ~m3);
    const uint32_t hi  = (q67 & m4) | (q45 & ~m4);
    return (hi & m5) | (lo & ~m5);
#else
    static constexpr int8_t kLut[64] = {
        -127, -121, -115, -109, -104,  -98,  -93,  -88,  -84,  -79,  -74,  -70,  -66,  -62,  -58,  -54,
         -51,  -47,  -44,  -40,  -37,  -34,  -31,  -28,  -25,  -22,  -19,  -16,  -13,  -11,   -8,   -5,
          -2,    0,    3,    6,    9,   12,   14,   17,   20,   23,   27,   30,   33,   36,   40,   44,
          47,   51,   55,   59,   63,   68,   72,   77,   82,   87,   92,   98,  103,  109,  115,  121,
    };
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t b = static_cast<uint32_t>(static_cast<int32_t>(kLut[(sel6 >> (8u * i)) & 63u]) + 128);
        out |= (b & 0xFFu) << (8u * i);
    }
    return out;
#endif
}

// 128-byte aligned FP16 LUT (1 single gfx12 L0 cache line; also copied into 128B LDS LUT for T=16 decode!)
alignas(128) static __device__ __constant__ _Float16 kDevIq6NlF16[64] = {
    static_cast<_Float16>(-127.0f), static_cast<_Float16>(-121.0f), static_cast<_Float16>(-115.0f), static_cast<_Float16>(-109.0f),
    static_cast<_Float16>(-104.0f), static_cast<_Float16>(-98.0f),  static_cast<_Float16>(-93.0f),  static_cast<_Float16>(-88.0f),
    static_cast<_Float16>(-84.0f),  static_cast<_Float16>(-79.0f),  static_cast<_Float16>(-74.0f),  static_cast<_Float16>(-70.0f),
    static_cast<_Float16>(-66.0f),  static_cast<_Float16>(-62.0f),  static_cast<_Float16>(-58.0f),  static_cast<_Float16>(-54.0f),
    static_cast<_Float16>(-51.0f),  static_cast<_Float16>(-47.0f),  static_cast<_Float16>(-44.0f),  static_cast<_Float16>(-40.0f),
    static_cast<_Float16>(-37.0f),  static_cast<_Float16>(-34.0f),  static_cast<_Float16>(-31.0f),  static_cast<_Float16>(-28.0f),
    static_cast<_Float16>(-25.0f),  static_cast<_Float16>(-22.0f),  static_cast<_Float16>(-19.0f),  static_cast<_Float16>(-16.0f),
    static_cast<_Float16>(-13.0f),  static_cast<_Float16>(-11.0f),  static_cast<_Float16>(-8.0f),   static_cast<_Float16>(-5.0f),
    static_cast<_Float16>(-2.0f),   static_cast<_Float16>(0.0f),    static_cast<_Float16>(3.0f),    static_cast<_Float16>(6.0f),
    static_cast<_Float16>(9.0f),    static_cast<_Float16>(12.0f),   static_cast<_Float16>(14.0f),   static_cast<_Float16>(17.0f),
    static_cast<_Float16>(20.0f),   static_cast<_Float16>(23.0f),   static_cast<_Float16>(27.0f),   static_cast<_Float16>(30.0f),
    static_cast<_Float16>(33.0f),   static_cast<_Float16>(36.0f),   static_cast<_Float16>(40.0f),   static_cast<_Float16>(44.0f),
    static_cast<_Float16>(47.0f),   static_cast<_Float16>(51.0f),   static_cast<_Float16>(55.0f),   static_cast<_Float16>(59.0f),
    static_cast<_Float16>(63.0f),   static_cast<_Float16>(68.0f),   static_cast<_Float16>(72.0f),   static_cast<_Float16>(77.0f),
    static_cast<_Float16>(82.0f),   static_cast<_Float16>(87.0f),   static_cast<_Float16>(92.0f),   static_cast<_Float16>(98.0f),
    static_cast<_Float16>(103.0f),  static_cast<_Float16>(109.0f),  static_cast<_Float16>(115.0f),  static_cast<_Float16>(121.0f),
};

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
// On RDNA 3 (gfx11), 64 B = 1 single L0 vector cache line (hits 83%+ Q4_K TFLOPS on T=512 prefill!).
alignas(64) static __device__ __constant__ int8_t kDevIq6NlI8[64] = {
    -127, -121, -115, -109, -104,  -98,  -93,  -88,  -84,  -79,  -74,  -70,  -66,  -62,  -58,  -54,
     -51,  -47,  -44,  -40,  -37,  -34,  -31,  -28,  -25,  -22,  -19,  -16,  -13,  -11,   -8,   -5,
      -2,    0,    3,    6,    9,   12,   14,   17,   20,   23,   27,   30,   33,   36,   40,   44,
      47,   51,   55,   59,   63,   68,   72,   77,   82,   87,   92,   98,  103,  109,  115,  121,
};
#endif

__device__ __forceinline__ int32_t iq6nl_val_dev(uint32_t idx6, uint32_t shift_flag) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return static_cast<int32_t>(kDevIq6NlF16[idx6 & 63u]) + static_cast<int32_t>(shift_flag & 1u);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return static_cast<int32_t>(kDevIq6NlI8[idx6 & 63u]) + static_cast<int32_t>(shift_flag & 1u);
#else
    const uint32_t b = iq6nl_lookup4_u8_bias128(idx6 & 63u) & 0xFFu;
    return static_cast<int32_t>(b) - 128 + static_cast<int32_t>(shift_flag & 1u);
#endif
}

__device__ __forceinline__ uint32_t iq6nl_lane_h2_bits() {
    return 0u;
}

__device__ __forceinline__ void decode_iq6nl_shift_8_f16(
    uint32_t ql_w,
    uint32_t qh_16,
    float dl,
    uint32_t shift_flag,
    _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    // Single 64B L0 cache line for T=512 prefill (83%+ Q4_K TFLOPS); T=16 decode uses 128B LDS LUT!
    const float bias = (shift_flag & 1u) ? dl : 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t q6 = ((ql_w >> (4u * i)) & 0x0Fu) | (((qh_16 >> (2u * i)) & 3u) << 4u);
        out8[i] = static_cast<_Float16>(fmaf(static_cast<float>(kDevIq6NlI8[q6]), dl, bias));
    }
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const float bias = (shift_flag & 1u) ? dl : 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t q6 = ((ql_w >> (4u * i)) & 0x0Fu) | (((qh_16 >> (2u * i)) & 3u) << 4u);
        out8[i] = static_cast<_Float16>(fmaf(static_cast<float>(kDevIq6NlF16[q6]), dl, bias));
    }
#else
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t q6 = ((ql_w >> (4u * i)) & 0x0Fu) | (((qh_16 >> (2u * i)) & 3u) << 4u);
        out8[i] = static_cast<_Float16>(static_cast<float>(iq6nl_val_dev(q6, shift_flag)) * dl);
    }
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
alignas(128) static __device__ __constant__ float kDevIq6NlF32[64] = {
    -127.0f, -121.0f, -115.0f, -109.0f, -104.0f,  -98.0f,  -93.0f,  -88.0f,
     -84.0f,  -79.0f,  -74.0f,  -70.0f,  -66.0f,  -62.0f,  -58.0f,  -54.0f,
     -51.0f,  -47.0f,  -44.0f,  -40.0f,  -37.0f,  -34.0f,  -31.0f,  -28.0f,
     -25.0f,  -22.0f,  -19.0f,  -16.0f,  -13.0f,  -11.0f,   -8.0f,   -5.0f,
      -2.0f,    0.0f,    3.0f,    6.0f,    9.0f,   12.0f,   14.0f,   17.0f,
      20.0f,   23.0f,   27.0f,   30.0f,   33.0f,   36.0f,   40.0f,   44.0f,
      47.0f,   51.0f,   55.0f,   59.0f,   63.0f,   68.0f,   72.0f,   77.0f,
      82.0f,   87.0f,   92.0f,   98.0f,  103.0f,  109.0f,  115.0f,  121.0f,
};

__device__ __forceinline__ uint2 decode_iq6nl_shift_8_fp8_gfx12(
    uint32_t ql_w,
    uint32_t qh_16,
    float dl_ws,
    uint32_t shift_flag,
    uint32_t lut_h2_bits) {
    (void)lut_h2_bits;
    const float    bias  = (shift_flag & 1u) ? dl_ws : 0.0f;
    const uint32_t qh_sh = qh_16 << 4u;
    const float t0 = kDevIq6NlF32[((ql_w >>  0u) & 0x0Fu) | ((qh_sh >>  0u) & 0x30u)];
    const float t1 = kDevIq6NlF32[((ql_w >>  4u) & 0x0Fu) | ((qh_sh >>  2u) & 0x30u)];
    const float t2 = kDevIq6NlF32[((ql_w >>  8u) & 0x0Fu) | ((qh_sh >>  4u) & 0x30u)];
    const float t3 = kDevIq6NlF32[((ql_w >> 12u) & 0x0Fu) | ((qh_sh >>  6u) & 0x30u)];
    const float t4 = kDevIq6NlF32[((ql_w >> 16u) & 0x0Fu) | ((qh_sh >>  8u) & 0x30u)];
    const float t5 = kDevIq6NlF32[((ql_w >> 20u) & 0x0Fu) | ((qh_sh >> 10u) & 0x30u)];
    const float t6 = kDevIq6NlF32[((ql_w >> 24u) & 0x0Fu) | ((qh_sh >> 12u) & 0x30u)];
    const float t7 = kDevIq6NlF32[((ql_w >> 28u) & 0x0Fu) | ((qh_sh >> 14u) & 0x30u)];
    uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(fmaf(t0, dl_ws, bias), fmaf(t1, dl_ws, bias), 0u);
    p0          = cvt_pk_fp8_f32_gfx12<true >(fmaf(t2, dl_ws, bias), fmaf(t3, dl_ws, bias), p0);
    uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(fmaf(t4, dl_ws, bias), fmaf(t5, dl_ws, bias), 0u);
    p1          = cvt_pk_fp8_f32_gfx12<true >(fmaf(t6, dl_ws, bias), fmaf(t7, dl_ws, bias), p1);
    return make_uint2(p0, p1);
}
#endif
#endif

#if (defined(VALINOR_NEED_IQ2XXS_GRID) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ2XXS_GRID_DEFINED)
#define VALINOR_IQ2XXS_GRID_DEFINED
alignas(16) static __device__ __constant__ uint64_t kDevGridIq2Xxs[256] = {
    0x0808080808080808ULL, 0x080808080808082BULL, 0x0808080808081919ULL, 0x0808080808082B08ULL,
    0x0808080808082B2BULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082B0808ULL,
    0x08080808082B082BULL, 0x08080808082B2B08ULL, 0x08080808082B2B2BULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192B08ULL, 0x08080808192B0819ULL,
    0x08080808192B1908ULL, 0x080808082B080808ULL, 0x080808082B08082BULL, 0x080808082B082B2BULL,
    0x080808082B2B082BULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192B081908ULL, 0x080808192B192B08ULL,
    0x0808082B08080808ULL, 0x0808082B0808082BULL, 0x0808082B082B082BULL, 0x0808082B2B08082BULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082B0819ULL,
    0x08081908082B1908ULL, 0x0808190819080808ULL, 0x080819081908082BULL, 0x0808190819082B08ULL,
    0x08081908192B0808ULL, 0x080819082B080819ULL, 0x080819082B081908ULL, 0x080819082B190808ULL,
    0x080819082B2B1908ULL, 0x0808191908080808ULL, 0x080819190808082BULL, 0x0808191908082B08ULL,
    0x08081919082B0808ULL, 0x080819191908192BULL, 0x08081919192B2B19ULL, 0x080819192B080808ULL,
    0x080819192B190819ULL, 0x0808192B08082B19ULL, 0x0808192B08190808ULL, 0x0808192B19080808ULL,
    0x0808192B2B081908ULL, 0x0808192B2B2B1908ULL, 0x08082B0808080808ULL, 0x08082B0808081919ULL,
    0x08082B0808082B08ULL, 0x08082B0808191908ULL, 0x08082B08082B2B08ULL, 0x08082B0819080819ULL,
    0x08082B0819081908ULL, 0x08082B0819190808ULL, 0x08082B081919082BULL, 0x08082B082B082B08ULL,
    0x08082B1908081908ULL, 0x08082B1919080808ULL, 0x08082B2B0808082BULL, 0x08082B2B08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082B0819ULL,
    0x0819080819080808ULL, 0x08190808192B0808ULL, 0x081908082B081908ULL, 0x081908082B190808ULL,
    0x081908082B191919ULL, 0x0819081908080808ULL, 0x0819081908082B08ULL, 0x08190819082B0808ULL,
    0x0819081919190808ULL, 0x0819081919192B2BULL, 0x081908192B080808ULL, 0x0819082B082B1908ULL,
    0x0819082B19081919ULL, 0x0819190808080808ULL, 0x0819190808082B08ULL, 0x08191908082B0808ULL,
    0x08191908082B1919ULL, 0x0819190819082B19ULL, 0x081919082B080808ULL, 0x0819191908192B08ULL,
    0x08191919192B082BULL, 0x0819192B08080808ULL, 0x0819192B0819192BULL, 0x08192B0808080819ULL,
    0x08192B0808081908ULL, 0x08192B0808190808ULL, 0x08192B0819080808ULL, 0x08192B082B080819ULL,
    0x08192B1908080808ULL, 0x08192B1908081919ULL, 0x08192B192B2B0808ULL, 0x08192B2B19190819ULL,
    0x082B080808080808ULL, 0x082B08080808082BULL, 0x082B080808082B2BULL, 0x082B080819081908ULL,
    0x082B0808192B0819ULL, 0x082B08082B080808ULL, 0x082B08082B08082BULL, 0x082B0819082B2B19ULL,
    0x082B081919082B08ULL, 0x082B082B08080808ULL, 0x082B082B0808082BULL, 0x082B190808080819ULL,
    0x082B190808081908ULL, 0x082B190808190808ULL, 0x082B190819080808ULL, 0x082B19081919192BULL,
    0x082B191908080808ULL, 0x082B191919080819ULL, 0x082B1919192B1908ULL, 0x082B192B2B190808ULL,
    0x082B2B0808082B08ULL, 0x082B2B08082B0808ULL, 0x082B2B082B191908ULL, 0x082B2B2B19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192B08ULL,
    0x19080808082B0819ULL, 0x19080808082B1908ULL, 0x1908080819080808ULL, 0x1908080819082B08ULL,
    0x190808081919192BULL, 0x19080808192B0808ULL, 0x190808082B080819ULL, 0x190808082B081908ULL,
    0x190808082B190808ULL, 0x1908081908080808ULL, 0x19080819082B0808ULL, 0x19080819192B0819ULL,
    0x190808192B080808ULL, 0x190808192B081919ULL, 0x1908082B08080819ULL, 0x1908082B08190808ULL,
    0x1908082B19082B08ULL, 0x1908082B1919192BULL, 0x1908082B192B2B08ULL, 0x1908190808080808ULL,
    0x1908190808082B08ULL, 0x19081908082B0808ULL, 0x190819082B080808ULL, 0x190819082B192B19ULL,
    0x190819190819082BULL, 0x19081919082B1908ULL, 0x1908192B08080808ULL, 0x19082B0808080819ULL,
    0x19082B0808081908ULL, 0x19082B0808190808ULL, 0x19082B0819080808ULL, 0x19082B0819081919ULL,
    0x19082B1908080808ULL, 0x19082B1919192B08ULL, 0x19082B19192B0819ULL, 0x19082B192B08082BULL,
    0x19082B2B19081919ULL, 0x19082B2B2B190808ULL, 0x1919080808080808ULL, 0x1919080808082B08ULL,
    0x1919080808190819ULL, 0x1919080808192B19ULL, 0x19190808082B0808ULL, 0x191908082B080808ULL,
    0x191908082B082B08ULL, 0x1919081908081908ULL, 0x191908191908082BULL, 0x191908192B2B1908ULL,
    0x1919082B2B190819ULL, 0x191919082B190808ULL, 0x191919082B19082BULL, 0x1919191908082B2BULL,
    0x1919192B08080819ULL, 0x1919192B19191908ULL, 0x19192B0808080808ULL, 0x19192B0808190819ULL,
    0x19192B0808192B19ULL, 0x19192B08192B1908ULL, 0x19192B1919080808ULL, 0x19192B2B08082B08ULL,
    0x192B080808081908ULL, 0x192B080808190808ULL, 0x192B080819080808ULL, 0x192B0808192B2B08ULL,
    0x192B081908080808ULL, 0x192B081919191919ULL, 0x192B082B08192B08ULL, 0x192B082B192B0808ULL,
    0x192B190808080808ULL, 0x192B190808081919ULL, 0x192B191908190808ULL, 0x192B19190819082BULL,
    0x192B19192B081908ULL, 0x192B2B081908082BULL, 0x2B08080808080808ULL, 0x2B0808080808082BULL,
    0x2B08080808082B2BULL, 0x2B08080819080819ULL, 0x2B0808082B08082BULL, 0x2B08081908081908ULL,
    0x2B08081908192B08ULL, 0x2B08081919080808ULL, 0x2B08082B08190819ULL, 0x2B08190808080819ULL,
    0x2B08190808081908ULL, 0x2B08190808190808ULL, 0x2B08190808191919ULL, 0x2B08190819080808ULL,
    0x2B081908192B0808ULL, 0x2B08191908080808ULL, 0x2B0819191908192BULL, 0x2B0819192B191908ULL,
    0x2B08192B08082B19ULL, 0x2B08192B19080808ULL, 0x2B08192B192B0808ULL, 0x2B082B080808082BULL,
    0x2B082B1908081908ULL, 0x2B082B2B08190819ULL, 0x2B19080808081908ULL, 0x2B19080808190808ULL,
    0x2B190808082B1908ULL, 0x2B19080819080808ULL, 0x2B1908082B2B0819ULL, 0x2B1908190819192BULL,
    0x2B1908192B080808ULL, 0x2B19082B19081919ULL, 0x2B19190808080808ULL, 0x2B191908082B082BULL,
    0x2B19190819081908ULL, 0x2B19191919190819ULL, 0x2B192B082B080819ULL, 0x2B192B19082B0808ULL,
    0x2B2B08080808082BULL, 0x2B2B080819190808ULL, 0x2B2B08082B081919ULL, 0x2B2B081908082B19ULL,
    0x2B2B082B08080808ULL, 0x2B2B190808192B08ULL, 0x2B2B2B0819190808ULL, 0x2B2B2B1908081908ULL,
};
#endif

#if (defined(VALINOR_NEED_IQ2XS_GRID) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ2XS_GRID_DEFINED)
#define VALINOR_IQ2XS_GRID_DEFINED
alignas(16) static __device__ __constant__ uint64_t kDevGridIq2Xs[512] = {
    0x0808080808080808ULL, 0x080808080808082BULL, 0x0808080808081919ULL, 0x0808080808082B08ULL,
    0x0808080808082B2BULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192BULL,
    0x0808080808192B19ULL, 0x08080808082B0808ULL, 0x08080808082B082BULL, 0x08080808082B1919ULL,
    0x08080808082B2B08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192BULL,
    0x0808080819082B19ULL, 0x0808080819190808ULL, 0x080808081919082BULL, 0x0808080819191919ULL,
    0x0808080819192B08ULL, 0x08080808192B0819ULL, 0x08080808192B1908ULL, 0x080808082B080808ULL,
    0x080808082B08082BULL, 0x080808082B081919ULL, 0x080808082B082B08ULL, 0x080808082B190819ULL,
    0x080808082B191908ULL, 0x080808082B192B19ULL, 0x080808082B2B0808ULL, 0x0808081908080819ULL,
    0x0808081908081908ULL, 0x080808190808192BULL, 0x0808081908082B19ULL, 0x0808081908190808ULL,
    0x080808190819082BULL, 0x0808081908191919ULL, 0x0808081908192B08ULL, 0x0808081908192B2BULL,
    0x08080819082B0819ULL, 0x08080819082B1908ULL, 0x0808081919080808ULL, 0x080808191908082BULL,
    0x0808081919081919ULL, 0x0808081919082B08ULL, 0x0808081919190819ULL, 0x0808081919191908ULL,
    0x08080819192B0808ULL, 0x08080819192B2B08ULL, 0x080808192B080819ULL, 0x080808192B081908ULL,
    0x080808192B190808ULL, 0x0808082B08080808ULL, 0x0808082B0808082BULL, 0x0808082B08081919ULL,
    0x0808082B08082B08ULL, 0x0808082B08190819ULL, 0x0808082B08191908ULL, 0x0808082B082B0808ULL,
    0x0808082B19080819ULL, 0x0808082B19081908ULL, 0x0808082B19190808ULL, 0x0808082B19191919ULL,
    0x0808082B2B080808ULL, 0x0808082B2B082B2BULL, 0x0808190808080819ULL, 0x0808190808081908ULL,
    0x080819080808192BULL, 0x0808190808082B19ULL, 0x0808190808190808ULL, 0x080819080819082BULL,
    0x0808190808191919ULL, 0x0808190808192B08ULL, 0x08081908082B0819ULL, 0x08081908082B1908ULL,
    0x0808190819080808ULL, 0x080819081908082BULL, 0x0808190819081919ULL, 0x0808190819082B08ULL,
    0x0808190819190819ULL, 0x0808190819191908ULL, 0x080819081919192BULL, 0x08081908192B0808ULL,
    0x080819082B080819ULL, 0x080819082B081908ULL, 0x080819082B190808ULL, 0x0808191908080808ULL,
    0x080819190808082BULL, 0x0808191908081919ULL, 0x0808191908082B08ULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x08081919082B0808ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x0808191919190808ULL, 0x08081919192B0819ULL, 0x080819192B080808ULL, 0x0808192B08080819ULL,
    0x0808192B08081908ULL, 0x0808192B08190808ULL, 0x0808192B082B192BULL, 0x0808192B19080808ULL,
    0x0808192B1908082BULL, 0x0808192B2B081908ULL, 0x08082B0808080808ULL, 0x08082B080808082BULL,
    0x08082B0808081919ULL, 0x08082B0808082B08ULL, 0x08082B0808082B2BULL, 0x08082B0808190819ULL,
    0x08082B0808191908ULL, 0x08082B08082B0808ULL, 0x08082B08082B1919ULL, 0x08082B0819080819ULL,
    0x08082B0819081908ULL, 0x08082B0819190808ULL, 0x08082B0819192B08ULL, 0x08082B082B080808ULL,
    0x08082B082B2B0808ULL, 0x08082B082B2B2B2BULL, 0x08082B1908080819ULL, 0x08082B1908081908ULL,
    0x08082B1908190808ULL, 0x08082B1919080808ULL, 0x08082B192B080819ULL, 0x08082B192B082B19ULL,
    0x08082B2B08080808ULL, 0x08082B2B082B0808ULL, 0x08082B2B082B2B08ULL, 0x08082B2B2B19192BULL,
    0x08082B2B2B2B0808ULL, 0x0819080808080819ULL, 0x0819080808081908ULL, 0x081908080808192BULL,
    0x0819080808082B19ULL, 0x0819080808190808ULL, 0x081908080819082BULL, 0x0819080808191919ULL,
    0x0819080808192B08ULL, 0x08190808082B0819ULL, 0x08190808082B1908ULL, 0x0819080819080808ULL,
    0x081908081908082BULL, 0x0819080819081919ULL, 0x0819080819082B08ULL, 0x0819080819190819ULL,
    0x0819080819191908ULL, 0x08190808192B0808ULL, 0x08190808192B2B2BULL, 0x081908082B080819ULL,
    0x081908082B081908ULL, 0x081908082B190808ULL, 0x0819081908080808ULL, 0x081908190808082BULL,
    0x0819081908081919ULL, 0x0819081908082B08ULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x08190819082B0808ULL, 0x0819081919080819ULL, 0x0819081919081908ULL, 0x0819081919190808ULL,
    0x081908192B080808ULL, 0x081908192B191908ULL, 0x081908192B19192BULL, 0x0819082B08080819ULL,
    0x0819082B08081908ULL, 0x0819082B0808192BULL, 0x0819082B08190808ULL, 0x0819082B19080808ULL,
    0x0819082B192B0808ULL, 0x0819190808080808ULL, 0x081919080808082BULL, 0x0819190808081919ULL,
    0x0819190808082B08ULL, 0x0819190808190819ULL, 0x0819190808191908ULL, 0x08191908082B0808ULL,
    0x0819190819080819ULL, 0x0819190819081908ULL, 0x0819190819082B19ULL, 0x0819190819190808ULL,
    0x08191908192B1908ULL, 0x081919082B080808ULL, 0x0819191908080819ULL, 0x0819191908081908ULL,
    0x0819191908190808ULL, 0x0819191919080808ULL, 0x0819192B08080808ULL, 0x0819192B08191908ULL,
    0x0819192B19082B19ULL, 0x08192B0808080819ULL, 0x08192B0808081908ULL, 0x08192B0808190808ULL,
    0x08192B080819082BULL, 0x08192B0819080808ULL, 0x08192B0819191908ULL, 0x08192B082B08192BULL,
    0x08192B1908080808ULL, 0x08192B1908081919ULL, 0x08192B19192B192BULL, 0x08192B2B19190819ULL,
    0x08192B2B2B2B2B19ULL, 0x082B080808080808ULL, 0x082B08080808082BULL, 0x082B080808081919ULL,
    0x082B080808082B08ULL, 0x082B080808082B2BULL, 0x082B080808190819ULL, 0x082B080808191908ULL,
    0x082B0808082B0808ULL, 0x082B080819080819ULL, 0x082B080819081908ULL, 0x082B080819190808ULL,
    0x082B08082B080808ULL, 0x082B08082B2B0808ULL, 0x082B081908080819ULL, 0x082B081908081908ULL,
    0x082B081908190808ULL, 0x082B081919080808ULL, 0x082B081919082B08ULL, 0x082B0819192B1919ULL,
    0x082B082B08080808ULL, 0x082B082B082B082BULL, 0x082B082B2B080808ULL, 0x082B082B2B2B2B08ULL,
    0x082B190808080819ULL, 0x082B190808081908ULL, 0x082B190808190808ULL, 0x082B1908082B2B19ULL,
    0x082B190819080808ULL, 0x082B191908080808ULL, 0x082B191919080819ULL, 0x082B19191919082BULL,
    0x082B19192B192B19ULL, 0x082B192B08080819ULL, 0x082B192B08192B2BULL, 0x082B192B2B2B192BULL,
    0x082B2B0808080808ULL, 0x082B2B0808082B08ULL, 0x082B2B0808082B2BULL, 0x082B2B08082B0808ULL,
    0x082B2B0819191919ULL, 0x082B2B082B082B08ULL, 0x082B2B082B2B082BULL, 0x082B2B19192B2B08ULL,
    0x082B2B192B190808ULL, 0x082B2B2B08082B08ULL, 0x082B2B2B082B0808ULL, 0x082B2B2B2B08082BULL,
    0x082B2B2B2B082B08ULL, 0x082B2B2B2B082B2BULL, 0x1908080808080819ULL, 0x1908080808081908ULL,
    0x190808080808192BULL, 0x1908080808082B19ULL, 0x1908080808190808ULL, 0x190808080819082BULL,
    0x1908080808191919ULL, 0x1908080808192B08ULL, 0x19080808082B0819ULL, 0x19080808082B1908ULL,
    0x1908080819080808ULL, 0x190808081908082BULL, 0x1908080819081919ULL, 0x1908080819082B08ULL,
    0x1908080819082B2BULL, 0x1908080819190819ULL, 0x1908080819191908ULL, 0x19080808192B0808ULL,
    0x19080808192B1919ULL, 0x190808082B080819ULL, 0x190808082B081908ULL, 0x190808082B190808ULL,
    0x1908081908080808ULL, 0x190808190808082BULL, 0x1908081908081919ULL, 0x1908081908082B08ULL,
    0x1908081908190819ULL, 0x1908081908191908ULL, 0x19080819082B0808ULL, 0x1908081919080819ULL,
    0x1908081919081908ULL, 0x1908081919190808ULL, 0x190808192B080808ULL, 0x190808192B081919ULL,
    0x190808192B2B082BULL, 0x1908082B08080819ULL, 0x1908082B08081908ULL, 0x1908082B08190808ULL,
    0x1908082B0819082BULL, 0x1908082B082B2B19ULL, 0x1908082B19080808ULL, 0x1908190808080808ULL,
    0x190819080808082BULL, 0x1908190808081919ULL, 0x1908190808082B08ULL, 0x1908190808190819ULL,
    0x1908190808191908ULL, 0x1908190808192B19ULL, 0x19081908082B0808ULL, 0x1908190819080819ULL,
    0x1908190819081908ULL, 0x1908190819190808ULL, 0x190819082B080808ULL, 0x190819082B191908ULL,
    0x1908191908080819ULL, 0x1908191908081908ULL, 0x1908191908190808ULL, 0x19081919082B1908ULL,
    0x1908191919080808ULL, 0x190819192B192B2BULL, 0x1908192B08080808ULL, 0x1908192B08082B2BULL,
    0x1908192B19081908ULL, 0x1908192B19190808ULL, 0x19082B0808080819ULL, 0x19082B0808081908ULL,
    0x19082B0808190808ULL, 0x19082B0819080808ULL, 0x19082B0819081919ULL, 0x19082B0819191908ULL,
    0x19082B08192B082BULL, 0x19082B1908080808ULL, 0x19082B1908190819ULL, 0x19082B1919081908ULL,
    0x19082B1919190808ULL, 0x19082B19192B2B19ULL, 0x19082B2B08081908ULL, 0x1919080808080808ULL,
    0x191908080808082BULL, 0x1919080808081919ULL, 0x1919080808082B08ULL, 0x1919080808190819ULL,
    0x1919080808191908ULL, 0x19190808082B0808ULL, 0x19190808082B2B08ULL, 0x1919080819080819ULL,
    0x1919080819081908ULL, 0x1919080819190808ULL, 0x191908082B080808ULL, 0x1919081908080819ULL,
    0x1919081908081908ULL, 0x1919081908190808ULL, 0x1919081908191919ULL, 0x1919081919080808ULL,
    0x191908191908082BULL, 0x1919082B08080808ULL, 0x1919082B19081908ULL, 0x1919082B2B2B2B2BULL,
    0x1919190808080819ULL, 0x1919190808081908ULL, 0x1919190808190808ULL, 0x19191908082B0819ULL,
    0x1919190819080808ULL, 0x19191908192B0808ULL, 0x191919082B080819ULL, 0x191919082B2B0819ULL,
    0x1919191908080808ULL, 0x1919191908082B08ULL, 0x191919192B080808ULL, 0x191919192B082B08ULL,
    0x1919192B082B0819ULL, 0x1919192B192B2B08ULL, 0x1919192B2B2B0819ULL, 0x19192B0808080808ULL,
    0x19192B0808191908ULL, 0x19192B0819080819ULL, 0x19192B0819190808ULL, 0x19192B082B192B19ULL,
    0x19192B1908192B2BULL, 0x19192B1919080808ULL, 0x19192B191908082BULL, 0x19192B2B2B081919ULL,
    0x192B080808080819ULL, 0x192B080808081908ULL, 0x192B080808190808ULL, 0x192B080819080808ULL,
    0x192B080819191908ULL, 0x192B0808192B082BULL, 0x192B08082B08192BULL, 0x192B08082B2B2B19ULL,
    0x192B081908080808ULL, 0x192B082B082B1908ULL, 0x192B082B19082B2BULL, 0x192B082B2B19082BULL,
    0x192B190808080808ULL, 0x192B19080819192BULL, 0x192B191908190808ULL, 0x192B191919080808ULL,
    0x192B191919081919ULL, 0x192B19192B2B1908ULL, 0x192B2B0808080819ULL, 0x192B2B08192B2B2BULL,
    0x192B2B19082B1919ULL, 0x192B2B2B0808192BULL, 0x192B2B2B19191908ULL, 0x192B2B2B192B082BULL,
    0x2B08080808080808ULL, 0x2B0808080808082BULL, 0x2B08080808081919ULL, 0x2B08080808082B08ULL,
    0x2B08080808190819ULL, 0x2B08080808191908ULL, 0x2B080808082B0808ULL, 0x2B080808082B2B2BULL,
    0x2B08080819080819ULL, 0x2B08080819081908ULL, 0x2B08080819190808ULL, 0x2B0808082B080808ULL,
    0x2B0808082B08082BULL, 0x2B0808082B2B2B08ULL, 0x2B0808082B2B2B2BULL, 0x2B08081908080819ULL,
    0x2B08081908081908ULL, 0x2B0808190808192BULL, 0x2B08081908190808ULL, 0x2B08081919080808ULL,
    0x2B08081919190819ULL, 0x2B08081919192B19ULL, 0x2B08082B08080808ULL, 0x2B08082B082B0808ULL,
    0x2B08082B2B080808ULL, 0x2B08082B2B08082BULL, 0x2B08082B2B2B0808ULL, 0x2B08082B2B2B2B08ULL,
    0x2B08190808080819ULL, 0x2B08190808081908ULL, 0x2B08190808190808ULL, 0x2B0819080819082BULL,
    0x2B08190808191919ULL, 0x2B08190819080808ULL, 0x2B081908192B0808ULL, 0x2B0819082B082B19ULL,
    0x2B08191908080808ULL, 0x2B08191919081908ULL, 0x2B0819192B2B1919ULL, 0x2B08192B08192B08ULL,
    0x2B08192B192B2B2BULL, 0x2B082B0808080808ULL, 0x2B082B0808082B08ULL, 0x2B082B08082B1919ULL,
    0x2B082B0819192B2BULL, 0x2B082B082B080808ULL, 0x2B082B082B08082BULL, 0x2B082B082B2B2B08ULL,
    0x2B082B190808192BULL, 0x2B082B2B082B082BULL, 0x2B082B2B2B080808ULL, 0x2B082B2B2B082B08ULL,
    0x2B082B2B2B19192BULL, 0x2B082B2B2B2B2B08ULL, 0x2B19080808080819ULL, 0x2B19080808081908ULL,
    0x2B19080808190808ULL, 0x2B19080819080808ULL, 0x2B1908081919192BULL, 0x2B1908082B081908ULL,
    0x2B19081908080808ULL, 0x2B190819082B082BULL, 0x2B190819192B1908ULL, 0x2B19082B1919192BULL,
    0x2B19082B2B082B19ULL, 0x2B19190808080808ULL, 0x2B19190808081919ULL, 0x2B19190819081908ULL,
    0x2B19190819190808ULL, 0x2B19190819192B08ULL, 0x2B191919082B2B19ULL, 0x2B1919192B190808ULL,
    0x2B1919192B19082BULL, 0x2B19192B19080819ULL, 0x2B192B0819190819ULL, 0x2B192B082B2B192BULL,
    0x2B192B1919082B19ULL, 0x2B192B2B08191919ULL, 0x2B192B2B192B0808ULL, 0x2B2B080808080808ULL,
    0x2B2B08080808082BULL, 0x2B2B080808082B08ULL, 0x2B2B080808082B2BULL, 0x2B2B0808082B0808ULL,
    0x2B2B0808082B2B2BULL, 0x2B2B08082B2B0808ULL, 0x2B2B081919190819ULL, 0x2B2B081919192B19ULL,
    0x2B2B08192B2B192BULL, 0x2B2B082B08080808ULL, 0x2B2B082B0808082BULL, 0x2B2B082B08082B08ULL,
    0x2B2B082B082B2B2BULL, 0x2B2B082B2B080808ULL, 0x2B2B082B2B2B0808ULL, 0x2B2B190819080808ULL,
    0x2B2B19082B191919ULL, 0x2B2B192B192B1919ULL, 0x2B2B192B2B192B08ULL, 0x2B2B2B0808082B2BULL,
    0x2B2B2B08082B0808ULL, 0x2B2B2B08082B082BULL, 0x2B2B2B08082B2B08ULL, 0x2B2B2B082B2B0808ULL,
    0x2B2B2B082B2B2B08ULL, 0x2B2B2B1908081908ULL, 0x2B2B2B192B081908ULL, 0x2B2B2B192B08192BULL,
    0x2B2B2B2B082B2B08ULL, 0x2B2B2B2B082B2B2BULL, 0x2B2B2B2B2B190819ULL, 0x2B2B2B2B2B2B2B2BULL,
};
#endif

#if (defined(VALINOR_NEED_IQ2S_GRID) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ2S_GRID_DEFINED)
#define VALINOR_IQ2S_GRID_DEFINED
alignas(16) static __device__ __constant__ uint64_t kDevGridIq2S[1024] = {
    0x0808080808080808ULL, 0x080808080808082BULL, 0x0808080808081919ULL, 0x0808080808082B08ULL,
    0x0808080808082B2BULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192BULL,
    0x0808080808192B19ULL, 0x08080808082B0808ULL, 0x08080808082B082BULL, 0x08080808082B1919ULL,
    0x08080808082B2B08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192BULL,
    0x0808080819082B19ULL, 0x0808080819190808ULL, 0x080808081919082BULL, 0x0808080819191919ULL,
    0x0808080819192B08ULL, 0x08080808192B0819ULL, 0x08080808192B1908ULL, 0x08080808192B192BULL,
    0x08080808192B2B19ULL, 0x080808082B080808ULL, 0x080808082B08082BULL, 0x080808082B081919ULL,
    0x080808082B082B08ULL, 0x080808082B190819ULL, 0x080808082B191908ULL, 0x080808082B2B0808ULL,
    0x080808082B2B1919ULL, 0x080808082B2B2B2BULL, 0x0808081908080819ULL, 0x0808081908081908ULL,
    0x080808190808192BULL, 0x0808081908082B19ULL, 0x0808081908190808ULL, 0x080808190819082BULL,
    0x0808081908191919ULL, 0x0808081908192B08ULL, 0x08080819082B0819ULL, 0x08080819082B1908ULL,
    0x0808081919080808ULL, 0x080808191908082BULL, 0x0808081919081919ULL, 0x0808081919082B08ULL,
    0x0808081919190819ULL, 0x0808081919191908ULL, 0x080808191919192BULL, 0x0808081919192B19ULL,
    0x08080819192B0808ULL, 0x08080819192B1919ULL, 0x08080819192B2B08ULL, 0x080808192B080819ULL,
    0x080808192B081908ULL, 0x080808192B190808ULL, 0x080808192B19082BULL, 0x080808192B191919ULL,
    0x080808192B2B0819ULL, 0x080808192B2B1908ULL, 0x0808082B08080808ULL, 0x0808082B0808082BULL,
    0x0808082B08081919ULL, 0x0808082B08082B08ULL, 0x0808082B08190819ULL, 0x0808082B08191908ULL,
    0x0808082B082B0808ULL, 0x0808082B082B2B2BULL, 0x0808082B19080819ULL, 0x0808082B19081908ULL,
    0x0808082B1908192BULL, 0x0808082B19082B19ULL, 0x0808082B19190808ULL, 0x0808082B19191919ULL,
    0x0808082B2B080808ULL, 0x0808082B2B081919ULL, 0x0808082B2B082B2BULL, 0x0808082B2B191908ULL,
    0x0808082B2B2B082BULL, 0x0808190808080819ULL, 0x0808190808081908ULL, 0x080819080808192BULL,
    0x0808190808082B19ULL, 0x0808190808190808ULL, 0x080819080819082BULL, 0x0808190808191919ULL,
    0x0808190808192B08ULL, 0x08081908082B0819ULL, 0x08081908082B1908ULL, 0x08081908082B192BULL,
    0x08081908082B2B19ULL, 0x0808190819080808ULL, 0x080819081908082BULL, 0x0808190819081919ULL,
    0x0808190819082B08ULL, 0x0808190819082B2BULL, 0x0808190819190819ULL, 0x0808190819191908ULL,
    0x080819081919192BULL, 0x0808190819192B19ULL, 0x08081908192B0808ULL, 0x08081908192B082BULL,
    0x08081908192B1919ULL, 0x080819082B080819ULL, 0x080819082B081908ULL, 0x080819082B08192BULL,
    0x080819082B082B19ULL, 0x080819082B190808ULL, 0x080819082B191919ULL, 0x080819082B192B08ULL,
    0x080819082B2B0819ULL, 0x080819082B2B1908ULL, 0x0808191908080808ULL, 0x080819190808082BULL,
    0x0808191908081919ULL, 0x0808191908082B08ULL, 0x0808191908082B2BULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x080819190819192BULL, 0x0808191908192B19ULL, 0x08081919082B0808ULL,
    0x08081919082B1919ULL, 0x08081919082B2B08ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x080819191908192BULL, 0x0808191919082B19ULL, 0x0808191919190808ULL, 0x080819191919082BULL,
    0x0808191919191919ULL, 0x0808191919192B08ULL, 0x08081919192B0819ULL, 0x08081919192B1908ULL,
    0x080819192B080808ULL, 0x080819192B08082BULL, 0x080819192B081919ULL, 0x080819192B082B08ULL,
    0x080819192B190819ULL, 0x080819192B191908ULL, 0x080819192B2B0808ULL, 0x0808192B08080819ULL,
    0x0808192B08081908ULL, 0x0808192B0808192BULL, 0x0808192B08082B19ULL, 0x0808192B08190808ULL,
    0x0808192B08191919ULL, 0x0808192B19080808ULL, 0x0808192B19081919ULL, 0x0808192B19082B08ULL,
    0x0808192B19190819ULL, 0x0808192B19191908ULL, 0x0808192B192B0808ULL, 0x0808192B2B080819ULL,
    0x0808192B2B081908ULL, 0x0808192B2B190808ULL, 0x08082B0808080808ULL, 0x08082B080808082BULL,
    0x08082B0808081919ULL, 0x08082B0808082B08ULL, 0x08082B0808190819ULL, 0x08082B0808191908ULL,
    0x08082B080819192BULL, 0x08082B0808192B19ULL, 0x08082B08082B0808ULL, 0x08082B08082B1919ULL,
    0x08082B08082B2B2BULL, 0x08082B0819080819ULL, 0x08082B0819081908ULL, 0x08082B081908192BULL,
    0x08082B0819082B19ULL, 0x08082B0819190808ULL, 0x08082B081919082BULL, 0x08082B0819191919ULL,
    0x08082B0819192B08ULL, 0x08082B08192B0819ULL, 0x08082B08192B1908ULL, 0x08082B082B080808ULL,
    0x08082B082B081919ULL, 0x08082B082B191908ULL, 0x08082B082B2B2B2BULL, 0x08082B1908080819ULL,
    0x08082B1908081908ULL, 0x08082B1908190808ULL, 0x08082B190819082BULL, 0x08082B1908191919ULL,
    0x08082B1908192B08ULL, 0x08082B19082B0819ULL, 0x08082B1919080808ULL, 0x08082B1919081919ULL,
    0x08082B1919082B08ULL, 0x08082B1919190819ULL, 0x08082B1919191908ULL, 0x08082B19192B0808ULL,
    0x08082B192B080819ULL, 0x08082B192B190808ULL, 0x08082B2B08080808ULL, 0x08082B2B08190819ULL,
    0x08082B2B08191908ULL, 0x08082B2B082B082BULL, 0x08082B2B082B2B08ULL, 0x08082B2B082B2B2BULL,
    0x08082B2B19190808ULL, 0x08082B2B2B192B19ULL, 0x0819080808080819ULL, 0x0819080808081908ULL,
    0x081908080808192BULL, 0x0819080808082B19ULL, 0x0819080808190808ULL, 0x081908080819082BULL,
    0x0819080808191919ULL, 0x0819080808192B08ULL, 0x08190808082B0819ULL, 0x08190808082B1908ULL,
    0x08190808082B192BULL, 0x0819080819080808ULL, 0x081908081908082BULL, 0x0819080819081919ULL,
    0x0819080819082B08ULL, 0x0819080819190819ULL, 0x0819080819191908ULL, 0x081908081919192BULL,
    0x0819080819192B19ULL, 0x08190808192B0808ULL, 0x08190808192B082BULL, 0x08190808192B1919ULL,
    0x08190808192B2B08ULL, 0x081908082B080819ULL, 0x081908082B081908ULL, 0x081908082B08192BULL,
    0x081908082B190808ULL, 0x081908082B191919ULL, 0x081908082B192B08ULL, 0x081908082B2B0819ULL,
    0x081908082B2B1908ULL, 0x0819081908080808ULL, 0x081908190808082BULL, 0x0819081908081919ULL,
    0x0819081908082B08ULL, 0x0819081908082B2BULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x081908190819192BULL, 0x0819081908192B19ULL, 0x08190819082B0808ULL, 0x08190819082B082BULL,
    0x08190819082B1919ULL, 0x08190819082B2B08ULL, 0x0819081919080819ULL, 0x0819081919081908ULL,
    0x081908191908192BULL, 0x0819081919082B19ULL, 0x0819081919190808ULL, 0x081908191919082BULL,
    0x0819081919191919ULL, 0x0819081919192B08ULL, 0x08190819192B0819ULL, 0x08190819192B1908ULL,
    0x081908192B080808ULL, 0x081908192B08082BULL, 0x081908192B081919ULL, 0x081908192B082B08ULL,
    0x081908192B190819ULL, 0x081908192B191908ULL, 0x0819082B08080819ULL, 0x0819082B08081908ULL,
    0x0819082B08082B19ULL, 0x0819082B08190808ULL, 0x0819082B08191919ULL, 0x0819082B082B0819ULL,
    0x0819082B082B1908ULL, 0x0819082B19080808ULL, 0x0819082B19081919ULL, 0x0819082B19190819ULL,
    0x0819082B19191908ULL, 0x0819082B2B080819ULL, 0x0819082B2B081908ULL, 0x0819082B2B190808ULL,
    0x0819190808080808ULL, 0x081919080808082BULL, 0x0819190808081919ULL, 0x0819190808082B08ULL,
    0x0819190808190819ULL, 0x0819190808191908ULL, 0x081919080819192BULL, 0x0819190808192B19ULL,
    0x08191908082B0808ULL, 0x08191908082B1919ULL, 0x08191908082B2B08ULL, 0x0819190819080819ULL,
    0x0819190819081908ULL, 0x081919081908192BULL, 0x0819190819082B19ULL, 0x0819190819190808ULL,
    0x081919081919082BULL, 0x0819190819191919ULL, 0x0819190819192B08ULL, 0x08191908192B0819ULL,
    0x08191908192B1908ULL, 0x081919082B080808ULL, 0x081919082B08082BULL, 0x081919082B081919ULL,
    0x081919082B082B08ULL, 0x081919082B190819ULL, 0x081919082B191908ULL, 0x081919082B2B0808ULL,
    0x0819191908080819ULL, 0x0819191908081908ULL, 0x081919190808192BULL, 0x0819191908082B19ULL,
    0x0819191908190808ULL, 0x081919190819082BULL, 0x0819191908191919ULL, 0x0819191908192B08ULL,
    0x08191919082B0819ULL, 0x08191919082B1908ULL, 0x0819191919080808ULL, 0x081919191908082BULL,
    0x0819191919081919ULL, 0x0819191919082B08ULL, 0x0819191919190819ULL, 0x0819191919191908ULL,
    0x08191919192B0808ULL, 0x081919192B080819ULL, 0x081919192B081908ULL, 0x081919192B190808ULL,
    0x0819192B08080808ULL, 0x0819192B08081919ULL, 0x0819192B08082B08ULL, 0x0819192B08190819ULL,
    0x0819192B08191908ULL, 0x0819192B082B0808ULL, 0x0819192B19080819ULL, 0x0819192B19081908ULL,
    0x0819192B19190808ULL, 0x0819192B2B080808ULL, 0x0819192B2B2B2B2BULL, 0x08192B0808080819ULL,
    0x08192B0808081908ULL, 0x08192B080808192BULL, 0x08192B0808082B19ULL, 0x08192B0808190808ULL,
    0x08192B0808191919ULL, 0x08192B0808192B08ULL, 0x08192B08082B0819ULL, 0x08192B0819080808ULL,
    0x08192B081908082BULL, 0x08192B0819081919ULL, 0x08192B0819082B08ULL, 0x08192B0819190819ULL,
    0x08192B0819191908ULL, 0x08192B08192B0808ULL, 0x08192B082B080819ULL, 0x08192B082B081908ULL,
    0x08192B1908080808ULL, 0x08192B190808082BULL, 0x08192B1908081919ULL, 0x08192B1908082B08ULL,
    0x08192B1908190819ULL, 0x08192B1908191908ULL, 0x08192B19082B0808ULL, 0x08192B1919080819ULL,
    0x08192B1919081908ULL, 0x08192B1919190808ULL, 0x08192B19192B2B19ULL, 0x08192B192B2B082BULL,
    0x08192B2B08081908ULL, 0x08192B2B08190808ULL, 0x08192B2B19080808ULL, 0x08192B2B1919192BULL,
    0x082B080808080808ULL, 0x082B08080808082BULL, 0x082B080808081919ULL, 0x082B080808082B08ULL,
    0x082B080808190819ULL, 0x082B080808191908ULL, 0x082B08080819192BULL, 0x082B080808192B19ULL,
    0x082B0808082B0808ULL, 0x082B0808082B1919ULL, 0x082B0808082B2B2BULL, 0x082B080819080819ULL,
    0x082B080819081908ULL, 0x082B080819190808ULL, 0x082B08081919082BULL, 0x082B080819191919ULL,
    0x082B0808192B1908ULL, 0x082B08082B080808ULL, 0x082B08082B082B2BULL, 0x082B08082B191908ULL,
    0x082B08082B2B2B2BULL, 0x082B081908080819ULL, 0x082B081908081908ULL, 0x082B081908190808ULL,
    0x082B08190819082BULL, 0x082B081908191919ULL, 0x082B0819082B0819ULL, 0x082B081919080808ULL,
    0x082B08191908082BULL, 0x082B081919081919ULL, 0x082B081919190819ULL, 0x082B081919191908ULL,
    0x082B0819192B0808ULL, 0x082B08192B080819ULL, 0x082B08192B081908ULL, 0x082B08192B190808ULL,
    0x082B082B08080808ULL, 0x082B082B08082B2BULL, 0x082B082B082B082BULL, 0x082B082B082B2B08ULL,
    0x082B082B082B2B2BULL, 0x082B082B19081908ULL, 0x082B082B19190808ULL, 0x082B082B2B082B08ULL,
    0x082B082B2B082B2BULL, 0x082B082B2B2B2B08ULL, 0x082B190808080819ULL, 0x082B190808081908ULL,
    0x082B19080808192BULL, 0x082B190808082B19ULL, 0x082B190808190808ULL, 0x082B190808191919ULL,
    0x082B190808192B08ULL, 0x082B1908082B0819ULL, 0x082B1908082B1908ULL, 0x082B190819080808ULL,
    0x082B19081908082BULL, 0x082B190819081919ULL, 0x082B190819082B08ULL, 0x082B190819190819ULL,
    0x082B190819191908ULL, 0x082B1908192B0808ULL, 0x082B19082B080819ULL, 0x082B19082B081908ULL,
    0x082B19082B190808ULL, 0x082B191908080808ULL, 0x082B191908081919ULL, 0x082B191908082B08ULL,
    0x082B191908190819ULL, 0x082B191908191908ULL, 0x082B1919082B0808ULL, 0x082B191919080819ULL,
    0x082B191919081908ULL, 0x082B191919190808ULL, 0x082B1919192B192BULL, 0x082B19192B080808ULL,
    0x082B192B08080819ULL, 0x082B192B08081908ULL, 0x082B192B08190808ULL, 0x082B192B19080808ULL,
    0x082B192B19192B19ULL, 0x082B2B0808080808ULL, 0x082B2B0808081919ULL, 0x082B2B0808190819ULL,
    0x082B2B0808191908ULL, 0x082B2B0819080819ULL, 0x082B2B0819081908ULL, 0x082B2B0819190808ULL,
    0x082B2B082B082B2BULL, 0x082B2B082B2B2B2BULL, 0x082B2B1908080819ULL, 0x082B2B1908081908ULL,
    0x082B2B1908190808ULL, 0x082B2B192B191919ULL, 0x082B2B2B08082B2BULL, 0x082B2B2B082B082BULL,
    0x082B2B2B192B1908ULL, 0x082B2B2B2B082B08ULL, 0x082B2B2B2B082B2BULL, 0x1908080808080819ULL,
    0x1908080808081908ULL, 0x190808080808192BULL, 0x1908080808082B19ULL, 0x1908080808190808ULL,
    0x190808080819082BULL, 0x1908080808191919ULL, 0x1908080808192B08ULL, 0x1908080808192B2BULL,
    0x19080808082B0819ULL, 0x19080808082B1908ULL, 0x19080808082B192BULL, 0x1908080819080808ULL,
    0x190808081908082BULL, 0x1908080819081919ULL, 0x1908080819082B08ULL, 0x1908080819082B2BULL,
    0x1908080819190819ULL, 0x1908080819191908ULL, 0x190808081919192BULL, 0x1908080819192B19ULL,
    0x19080808192B0808ULL, 0x19080808192B082BULL, 0x19080808192B1919ULL, 0x190808082B080819ULL,
    0x190808082B081908ULL, 0x190808082B190808ULL, 0x190808082B191919ULL, 0x190808082B192B08ULL,
    0x190808082B2B0819ULL, 0x190808082B2B1908ULL, 0x1908081908080808ULL, 0x190808190808082BULL,
    0x1908081908081919ULL, 0x1908081908082B08ULL, 0x1908081908190819ULL, 0x1908081908191908ULL,
    0x190808190819192BULL, 0x1908081908192B19ULL, 0x19080819082B0808ULL, 0x19080819082B082BULL,
    0x19080819082B1919ULL, 0x1908081919080819ULL, 0x1908081919081908ULL, 0x190808191908192BULL,
    0x1908081919082B19ULL, 0x1908081919190808ULL, 0x190808191919082BULL, 0x1908081919191919ULL,
    0x1908081919192B08ULL, 0x19080819192B0819ULL, 0x19080819192B1908ULL, 0x190808192B080808ULL,
    0x190808192B08082BULL, 0x190808192B081919ULL, 0x190808192B082B08ULL, 0x190808192B190819ULL,
    0x190808192B191908ULL, 0x190808192B2B0808ULL, 0x1908082B08080819ULL, 0x1908082B08081908ULL,
    0x1908082B08190808ULL, 0x1908082B0819082BULL, 0x1908082B08191919ULL, 0x1908082B08192B08ULL,
    0x1908082B082B1908ULL, 0x1908082B19080808ULL, 0x1908082B19081919ULL, 0x1908082B19082B08ULL,
    0x1908082B19190819ULL, 0x1908082B19191908ULL, 0x1908082B192B0808ULL, 0x1908082B2B080819ULL,
    0x1908082B2B081908ULL, 0x1908190808080808ULL, 0x190819080808082BULL, 0x1908190808081919ULL,
    0x1908190808082B08ULL, 0x1908190808082B2BULL, 0x1908190808190819ULL, 0x1908190808191908ULL,
    0x190819080819192BULL, 0x1908190808192B19ULL, 0x19081908082B0808ULL, 0x19081908082B082BULL,
    0x19081908082B1919ULL, 0x19081908082B2B08ULL, 0x1908190819080819ULL, 0x1908190819081908ULL,
    0x190819081908192BULL, 0x1908190819082B19ULL, 0x1908190819190808ULL, 0x190819081919082BULL,
    0x1908190819191919ULL, 0x1908190819192B08ULL, 0x19081908192B0819ULL, 0x19081908192B1908ULL,
    0x190819082B080808ULL, 0x190819082B08082BULL, 0x190819082B081919ULL, 0x190819082B082B08ULL,
    0x190819082B190819ULL, 0x190819082B191908ULL, 0x190819082B2B0808ULL, 0x1908191908080819ULL,
    0x1908191908081908ULL, 0x190819190808192BULL, 0x1908191908082B19ULL, 0x1908191908190808ULL,
    0x190819190819082BULL, 0x1908191908191919ULL, 0x1908191908192B08ULL, 0x19081919082B0819ULL,
    0x19081919082B1908ULL, 0x1908191919080808ULL, 0x190819191908082BULL, 0x1908191919081919ULL,
    0x1908191919082B08ULL, 0x1908191919190819ULL, 0x1908191919191908ULL, 0x19081919192B0808ULL,
    0x19081919192B2B2BULL, 0x190819192B080819ULL, 0x190819192B081908ULL, 0x190819192B190808ULL,
    0x1908192B08080808ULL, 0x1908192B0808082BULL, 0x1908192B08081919ULL, 0x1908192B08082B08ULL,
    0x1908192B08190819ULL, 0x1908192B08191908ULL, 0x1908192B082B0808ULL, 0x1908192B19080819ULL,
    0x1908192B19081908ULL, 0x1908192B19190808ULL, 0x1908192B2B080808ULL, 0x1908192B2B2B1919ULL,
    0x19082B0808080819ULL, 0x19082B0808081908ULL, 0x19082B0808082B19ULL, 0x19082B0808190808ULL,
    0x19082B080819082BULL, 0x19082B0808191919ULL, 0x19082B0808192B08ULL, 0x19082B08082B0819ULL,
    0x19082B08082B1908ULL, 0x19082B0819080808ULL, 0x19082B081908082BULL, 0x19082B0819081919ULL,
    0x19082B0819082B08ULL, 0x19082B0819190819ULL, 0x19082B0819191908ULL, 0x19082B08192B0808ULL,
    0x19082B082B081908ULL, 0x19082B082B190808ULL, 0x19082B1908080808ULL, 0x19082B190808082BULL,
    0x19082B1908081919ULL, 0x19082B1908082B08ULL, 0x19082B1908190819ULL, 0x19082B1908191908ULL,
    0x19082B19082B0808ULL, 0x19082B1919080819ULL, 0x19082B1919081908ULL, 0x19082B1919190808ULL,
    0x19082B192B080808ULL, 0x19082B192B19192BULL, 0x19082B2B08080819ULL, 0x19082B2B08081908ULL,
    0x19082B2B08190808ULL, 0x19082B2B19080808ULL, 0x1919080808080808ULL, 0x191908080808082BULL,
    0x1919080808081919ULL, 0x1919080808082B08ULL, 0x1919080808190819ULL, 0x1919080808191908ULL,
    0x191908080819192BULL, 0x1919080808192B19ULL, 0x19190808082B0808ULL, 0x19190808082B082BULL,
    0x19190808082B1919ULL, 0x19190808082B2B08ULL, 0x1919080819080819ULL, 0x1919080819081908ULL,
    0x191908081908192BULL, 0x1919080819082B19ULL, 0x1919080819190808ULL, 0x191908081919082BULL,
    0x1919080819191919ULL, 0x1919080819192B08ULL, 0x19190808192B0819ULL, 0x19190808192B1908ULL,
    0x191908082B080808ULL, 0x191908082B08082BULL, 0x191908082B081919ULL, 0x191908082B082B08ULL,
    0x191908082B190819ULL, 0x191908082B191908ULL, 0x1919081908080819ULL, 0x1919081908081908ULL,
    0x191908190808192BULL, 0x1919081908082B19ULL, 0x1919081908190808ULL, 0x191908190819082BULL,
    0x1919081908191919ULL, 0x1919081908192B08ULL, 0x19190819082B0819ULL, 0x19190819082B1908ULL,
    0x1919081919080808ULL, 0x191908191908082BULL, 0x1919081919081919ULL, 0x1919081919082B08ULL,
    0x1919081919190819ULL, 0x1919081919191908ULL, 0x19190819192B0808ULL, 0x191908192B080819ULL,
    0x191908192B081908ULL, 0x191908192B190808ULL, 0x1919082B08080808ULL, 0x1919082B08081919ULL,
    0x1919082B08082B08ULL, 0x1919082B08190819ULL, 0x1919082B08191908ULL, 0x1919082B082B0808ULL,
    0x1919082B19080819ULL, 0x1919082B19081908ULL, 0x1919082B19190808ULL, 0x1919082B192B2B19ULL,
    0x1919082B2B080808ULL, 0x1919190808080819ULL, 0x1919190808081908ULL, 0x191919080808192BULL,
    0x1919190808082B19ULL, 0x1919190808190808ULL, 0x191919080819082BULL, 0x1919190808191919ULL,
    0x1919190808192B08ULL, 0x19191908082B0819ULL, 0x19191908082B1908ULL, 0x1919190819080808ULL,
    0x191919081908082BULL, 0x1919190819081919ULL, 0x1919190819082B08ULL, 0x1919190819190819ULL,
    0x1919190819191908ULL, 0x19191908192B0808ULL, 0x191919082B080819ULL, 0x191919082B081908ULL,
    0x191919082B190808ULL, 0x1919191908080808ULL, 0x191919190808082BULL, 0x1919191908081919ULL,
    0x1919191908082B08ULL, 0x1919191908190819ULL, 0x1919191908191908ULL, 0x19191919082B0808ULL,
    0x1919191919080819ULL, 0x1919191919081908ULL, 0x1919191919190808ULL, 0x191919192B080808ULL,
    0x1919192B08080819ULL, 0x1919192B08081908ULL, 0x1919192B08190808ULL, 0x1919192B082B192BULL,
    0x1919192B19080808ULL, 0x19192B0808080808ULL, 0x19192B080808082BULL, 0x19192B0808081919ULL,
    0x19192B0808082B08ULL, 0x19192B0808190819ULL, 0x19192B0808191908ULL, 0x19192B08082B0808ULL,
    0x19192B0819080819ULL, 0x19192B0819081908ULL, 0x19192B0819190808ULL, 0x19192B0819192B2BULL,
    0x19192B082B080808ULL, 0x19192B1908080819ULL, 0x19192B1908081908ULL, 0x19192B1908190808ULL,
    0x19192B1919080808ULL, 0x19192B2B08080808ULL, 0x19192B2B08192B19ULL, 0x19192B2B2B081919ULL,
    0x19192B2B2B2B2B08ULL, 0x192B080808080819ULL, 0x192B080808081908ULL, 0x192B08080808192BULL,
    0x192B080808190808ULL, 0x192B08080819082BULL, 0x192B080808191919ULL, 0x192B080808192B08ULL,
    0x192B0808082B0819ULL, 0x192B0808082B1908ULL, 0x192B080819080808ULL, 0x192B080819081919ULL,
    0x192B080819082B08ULL, 0x192B080819190819ULL, 0x192B080819191908ULL, 0x192B0808192B0808ULL,
    0x192B08082B081908ULL, 0x192B08082B190808ULL, 0x192B081908080808ULL, 0x192B08190808082BULL,
    0x192B081908081919ULL, 0x192B081908082B08ULL, 0x192B081908190819ULL, 0x192B081908191908ULL,
    0x192B0819082B0808ULL, 0x192B081919080819ULL, 0x192B081919081908ULL, 0x192B081919190808ULL,
    0x192B08192B080808ULL, 0x192B08192B192B19ULL, 0x192B082B08081908ULL, 0x192B082B08190808ULL,
    0x192B082B19080808ULL, 0x192B082B1919192BULL, 0x192B082B2B2B0819ULL, 0x192B190808080808ULL,
    0x192B190808081919ULL, 0x192B190808082B08ULL, 0x192B190808190819ULL, 0x192B190808191908ULL,
    0x192B1908082B0808ULL, 0x192B190819080819ULL, 0x192B190819081908ULL, 0x192B190819190808ULL,
    0x192B19082B080808ULL, 0x192B191908080819ULL, 0x192B191908081908ULL, 0x192B191908190808ULL,
    0x192B191919080808ULL, 0x192B191919082B2BULL, 0x192B1919192B2B08ULL, 0x192B19192B19082BULL,
    0x192B192B08080808ULL, 0x192B192B2B191908ULL, 0x192B2B0808080819ULL, 0x192B2B0808081908ULL,
    0x192B2B0808190808ULL, 0x192B2B08192B1919ULL, 0x192B2B082B192B08ULL, 0x192B2B1908080808ULL,
    0x192B2B19082B2B2BULL, 0x192B2B2B1908082BULL, 0x192B2B2B2B2B0819ULL, 0x2B08080808080808ULL,
    0x2B0808080808082BULL, 0x2B08080808081919ULL, 0x2B08080808082B08ULL, 0x2B08080808190819ULL,
    0x2B08080808191908ULL, 0x2B08080808192B19ULL, 0x2B080808082B0808ULL, 0x2B080808082B1919ULL,
    0x2B08080819080819ULL, 0x2B08080819081908ULL, 0x2B08080819190808ULL, 0x2B0808081919082BULL,
    0x2B08080819191919ULL, 0x2B08080819192B08ULL, 0x2B080808192B0819ULL, 0x2B0808082B080808ULL,
    0x2B0808082B081919ULL, 0x2B0808082B190819ULL, 0x2B0808082B191908ULL, 0x2B08081908080819ULL,
    0x2B08081908081908ULL, 0x2B08081908082B19ULL, 0x2B08081908190808ULL, 0x2B0808190819082BULL,
    0x2B08081908191919ULL, 0x2B08081908192B08ULL, 0x2B080819082B0819ULL, 0x2B080819082B1908ULL,
    0x2B08081919080808ULL, 0x2B0808191908082BULL, 0x2B08081919081919ULL, 0x2B08081919082B08ULL,
    0x2B08081919190819ULL, 0x2B08081919191908ULL, 0x2B0808192B080819ULL, 0x2B0808192B081908ULL,
    0x2B0808192B190808ULL, 0x2B0808192B2B2B19ULL, 0x2B08082B08080808ULL, 0x2B08082B08081919ULL,
    0x2B08082B08082B2BULL, 0x2B08082B08190819ULL, 0x2B08082B08191908ULL, 0x2B08082B19080819ULL,
    0x2B08082B19081908ULL, 0x2B08082B19190808ULL, 0x2B08190808080819ULL, 0x2B08190808081908ULL,
    0x2B0819080808192BULL, 0x2B08190808082B19ULL, 0x2B08190808190808ULL, 0x2B0819080819082BULL,
    0x2B08190808191919ULL, 0x2B08190808192B08ULL, 0x2B081908082B0819ULL, 0x2B08190819080808ULL,
    0x2B0819081908082BULL, 0x2B08190819081919ULL, 0x2B08190819082B08ULL, 0x2B08190819190819ULL,
    0x2B08190819191908ULL, 0x2B081908192B0808ULL, 0x2B0819082B080819ULL, 0x2B0819082B081908ULL,
    0x2B0819082B190808ULL, 0x2B08191908080808ULL, 0x2B0819190808082BULL, 0x2B08191908081919ULL,
    0x2B08191908082B08ULL, 0x2B08191908190819ULL, 0x2B08191908191908ULL, 0x2B081919082B0808ULL,
    0x2B08191919080819ULL, 0x2B08191919081908ULL, 0x2B08191919190808ULL, 0x2B0819192B080808ULL,
    0x2B0819192B082B2BULL, 0x2B08192B08080819ULL, 0x2B08192B08081908ULL, 0x2B08192B08190808ULL,
    0x2B08192B082B2B19ULL, 0x2B08192B19080808ULL, 0x2B082B0808080808ULL, 0x2B082B0808081919ULL,
    0x2B082B0808190819ULL, 0x2B082B0808191908ULL, 0x2B082B0819080819ULL, 0x2B082B0819081908ULL,
    0x2B082B0819190808ULL, 0x2B082B082B2B082BULL, 0x2B082B1908080819ULL, 0x2B082B1908081908ULL,
    0x2B082B1919080808ULL, 0x2B082B19192B1919ULL, 0x2B082B2B082B082BULL, 0x2B082B2B19192B08ULL,
    0x2B082B2B19192B2BULL, 0x2B082B2B2B08082BULL, 0x2B082B2B2B2B082BULL, 0x2B19080808080819ULL,
    0x2B19080808081908ULL, 0x2B19080808082B19ULL, 0x2B19080808190808ULL, 0x2B1908080819082BULL,
    0x2B19080808191919ULL, 0x2B19080808192B08ULL, 0x2B190808082B1908ULL, 0x2B19080819080808ULL,
    0x2B1908081908082BULL, 0x2B19080819081919ULL, 0x2B19080819082B08ULL, 0x2B19080819190819ULL,
    0x2B19080819191908ULL, 0x2B190808192B0808ULL, 0x2B1908082B080819ULL, 0x2B1908082B081908ULL,
    0x2B1908082B190808ULL, 0x2B19081908080808ULL, 0x2B19081908081919ULL, 0x2B19081908190819ULL,
    0x2B19081908191908ULL, 0x2B19081919080819ULL, 0x2B19081919081908ULL, 0x2B19081919190808ULL,
    0x2B19081919192B2BULL, 0x2B19082B08080819ULL, 0x2B19082B08081908ULL, 0x2B19082B08190808ULL,
    0x2B19082B19080808ULL, 0x2B19082B2B2B192BULL, 0x2B19190808080808ULL, 0x2B1919080808082BULL,
    0x2B19190808081919ULL, 0x2B19190808082B08ULL, 0x2B19190808190819ULL, 0x2B19190808191908ULL,
    0x2B191908082B0808ULL, 0x2B19190819080819ULL, 0x2B19190819081908ULL, 0x2B19190819190808ULL,
    0x2B1919082B080808ULL, 0x2B1919082B19192BULL, 0x2B19191908080819ULL, 0x2B19191908081908ULL,
    0x2B19191908190808ULL, 0x2B19191919080808ULL, 0x2B1919192B192B08ULL, 0x2B1919192B2B0819ULL,
    0x2B19192B08080808ULL, 0x2B19192B1908192BULL, 0x2B19192B192B1908ULL, 0x2B192B0808080819ULL,
    0x2B192B0808081908ULL, 0x2B192B0808190808ULL, 0x2B192B08082B192BULL, 0x2B192B0819080808ULL,
    0x2B192B082B2B2B19ULL, 0x2B192B1908080808ULL, 0x2B192B1919082B19ULL, 0x2B192B191919082BULL,
    0x2B192B2B2B190808ULL, 0x2B2B080808080808ULL, 0x2B2B080808081919ULL, 0x2B2B080808082B2BULL,
    0x2B2B080808191908ULL, 0x2B2B0808082B082BULL, 0x2B2B0808082B2B2BULL, 0x2B2B080819080819ULL,
    0x2B2B080819081908ULL, 0x2B2B080819190808ULL, 0x2B2B08082B2B082BULL, 0x2B2B08082B2B2B2BULL,
    0x2B2B081919080808ULL, 0x2B2B0819192B1919ULL, 0x2B2B082B0808082BULL, 0x2B2B082B08082B2BULL,
    0x2B2B082B082B082BULL, 0x2B2B082B082B2B08ULL, 0x2B2B082B082B2B2BULL, 0x2B2B082B2B08082BULL,
    0x2B2B082B2B082B08ULL, 0x2B2B082B2B082B2BULL, 0x2B2B082B2B2B2B08ULL, 0x2B2B190808080819ULL,
    0x2B2B190808081908ULL, 0x2B2B190808190808ULL, 0x2B2B190819080808ULL, 0x2B2B19082B082B19ULL,
    0x2B2B19082B2B1908ULL, 0x2B2B191908080808ULL, 0x2B2B191908192B19ULL, 0x2B2B192B19190819ULL,
    0x2B2B2B0808082B2BULL, 0x2B2B2B08082B2B08ULL, 0x2B2B2B082B2B082BULL, 0x2B2B2B1919191908ULL,
    0x2B2B2B192B08192BULL, 0x2B2B2B2B08082B08ULL, 0x2B2B2B2B08082B2BULL, 0x2B2B2B2B082B0808ULL,
    0x2B2B2B2B082B082BULL, 0x2B2B2B2B082B2B08ULL, 0x2B2B2B2B2B082B08ULL, 0x2B2B2B2B2B2B2B2BULL,
};
#endif

#if (defined(VALINOR_NEED_IQ3XXS_GRID) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ3XXS_GRID_DEFINED)
#define VALINOR_IQ3XXS_GRID_DEFINED
alignas(16) static __device__ __constant__ uint32_t kDevGridIq3Xxs[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040C0Cu, 0x04040C1Cu, 0x04040C3Eu, 0x04041404u, 0x04041414u,
    0x04041C0Cu, 0x04042414u, 0x04043E1Cu, 0x04043E2Cu, 0x040C040Cu, 0x040C041Cu, 0x040C0C04u, 0x040C0C14u,
    0x040C140Cu, 0x040C142Cu, 0x040C1C04u, 0x040C1C14u, 0x040C240Cu, 0x040C2C24u, 0x040C3E04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140C0Cu, 0x04141404u, 0x04141414u, 0x04141C0Cu, 0x04141C1Cu, 0x04141C3Eu,
    0x04142C0Cu, 0x04142C3Eu, 0x04143E2Cu, 0x041C040Cu, 0x041C043Eu, 0x041C0C04u, 0x041C0C14u, 0x041C142Cu,
    0x041C3E04u, 0x04240C1Cu, 0x04241C3Eu, 0x04242424u, 0x04242C3Eu, 0x04243E1Cu, 0x04243E2Cu, 0x042C040Cu,
    0x042C043Eu, 0x042C1C14u, 0x042C2C14u, 0x04341C2Cu, 0x04343424u, 0x043E0C04u, 0x043E0C24u, 0x043E0C34u,
    0x043E241Cu, 0x043E340Cu, 0x0C04040Cu, 0x0C04041Cu, 0x0C040C04u, 0x0C040C14u, 0x0C04140Cu, 0x0C04141Cu,
    0x0C041C04u, 0x0C041C14u, 0x0C041C24u, 0x0C04243Eu, 0x0C042C04u, 0x0C0C0404u, 0x0C0C0414u, 0x0C0C0C0Cu,
    0x0C0C1404u, 0x0C0C1414u, 0x0C14040Cu, 0x0C14041Cu, 0x0C140C04u, 0x0C140C14u, 0x0C14140Cu, 0x0C141C04u,
    0x0C143E14u, 0x0C1C0404u, 0x0C1C0414u, 0x0C1C1404u, 0x0C1C1C0Cu, 0x0C1C2434u, 0x0C1C3434u, 0x0C24040Cu,
    0x0C24042Cu, 0x0C242C04u, 0x0C2C1404u, 0x0C2C1424u, 0x0C2C2434u, 0x0C2C3E0Cu, 0x0C34042Cu, 0x0C3E1414u,
    0x0C3E2404u, 0x14040404u, 0x14040414u, 0x14040C0Cu, 0x14040C1Cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041C0Cu, 0x14042414u, 0x140C040Cu, 0x140C041Cu, 0x140C042Cu, 0x140C0C04u, 0x140C0C14u, 0x140C140Cu,
    0x140C1C04u, 0x140C341Cu, 0x140C343Eu, 0x140C3E04u, 0x14140404u, 0x14140414u, 0x14140C0Cu, 0x14140C3Eu,
    0x14141404u, 0x14141414u, 0x14141C3Eu, 0x14142404u, 0x14142C2Cu, 0x141C040Cu, 0x141C0C04u, 0x141C0C24u,
    0x141C3E04u, 0x141C3E24u, 0x14241C2Cu, 0x14242C1Cu, 0x142C041Cu, 0x142C143Eu, 0x142C240Cu, 0x142C3E24u,
    0x143E040Cu, 0x143E041Cu, 0x143E0C34u, 0x143E242Cu, 0x1C04040Cu, 0x1C040C04u, 0x1C040C14u, 0x1C04140Cu,
    0x1C04141Cu, 0x1C042C04u, 0x1C04342Cu, 0x1C043E14u, 0x1C0C0404u, 0x1C0C0414u, 0x1C0C1404u, 0x1C0C1C0Cu,
    0x1C0C2424u, 0x1C0C2434u, 0x1C14040Cu, 0x1C14041Cu, 0x1C140C04u, 0x1C14142Cu, 0x1C142C14u, 0x1C143E14u,
    0x1C1C0C0Cu, 0x1C1C1C1Cu, 0x1C241C04u, 0x1C24243Eu, 0x1C243E14u, 0x1C2C0404u, 0x1C2C0434u, 0x1C2C1414u,
    0x1C2C2C2Cu, 0x1C340C24u, 0x1C341C34u, 0x1C34341Cu, 0x1C3E1C1Cu, 0x1C3E3404u, 0x24040424u, 0x24040C3Eu,
    0x24041C2Cu, 0x24041C3Eu, 0x24042C1Cu, 0x24042C3Eu, 0x240C3E24u, 0x24141404u, 0x24141C3Eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241C043Eu, 0x241C242Cu, 0x24240424u, 0x24242C0Cu, 0x24243424u, 0x242C142Cu,
    0x242C241Cu, 0x242C3E04u, 0x243E042Cu, 0x243E0C04u, 0x243E0C14u, 0x243E1C04u, 0x2C040C14u, 0x2C04240Cu,
    0x2C043E04u, 0x2C0C0404u, 0x2C0C0434u, 0x2C0C1434u, 0x2C0C2C2Cu, 0x2C140C24u, 0x2C141C14u, 0x2C143E14u,
    0x2C1C0414u, 0x2C1C2C1Cu, 0x2C240C04u, 0x2C24141Cu, 0x2C24143Eu, 0x2C243E14u, 0x2C2C0414u, 0x2C2C1C0Cu,
    0x2C342C04u, 0x2C3E1424u, 0x2C3E2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340C140Cu,
    0x340C340Cu, 0x34140C3Eu, 0x34143424u, 0x341C1C04u, 0x341C1C34u, 0x34242424u, 0x342C042Cu, 0x342C2C14u,
    0x34341C1Cu, 0x343E041Cu, 0x343E140Cu, 0x3E04041Cu, 0x3E04042Cu, 0x3E04043Eu, 0x3E040C04u, 0x3E041C14u,
    0x3E042C14u, 0x3E0C1434u, 0x3E0C2404u, 0x3E140C14u, 0x3E14242Cu, 0x3E142C14u, 0x3E1C0404u, 0x3E1C0C2Cu,
    0x3E1C1C1Cu, 0x3E1C3404u, 0x3E24140Cu, 0x3E24240Cu, 0x3E2C0404u, 0x3E2C0414u, 0x3E2C1424u, 0x3E341C04u,
};
#endif

#if (defined(VALINOR_NEED_IQ3S_GRID) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ3S_GRID_DEFINED)
#define VALINOR_IQ3S_GRID_DEFINED
alignas(16) static __device__ __constant__ uint32_t kDevGridIq3S[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010Bu, 0x0101010Fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030Du, 0x01010501u, 0x01010503u, 0x0101050Bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090Bu, 0x0101090Fu, 0x01010B03u, 0x01010B07u, 0x01010D01u, 0x01010D05u, 0x01010F03u, 0x01010F09u,
    0x01010F0Fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030Bu,
    0x01030501u, 0x01030507u, 0x0103050Fu, 0x01030703u, 0x0103070Bu, 0x01030909u, 0x01030D03u, 0x01030D0Bu,
    0x01030F05u, 0x01050101u, 0x01050103u, 0x0105010Bu, 0x0105010Fu, 0x01050301u, 0x01050307u, 0x0105030Du,
    0x01050503u, 0x0105050Bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090Bu, 0x0105090Fu, 0x01050B03u,
    0x01050B07u, 0x01050F01u, 0x01050F07u, 0x01070107u, 0x01070303u, 0x0107030Bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070Du, 0x01070909u, 0x01070B01u, 0x01070B05u, 0x01070D0Fu, 0x01070F03u,
    0x01070F0Bu, 0x01090101u, 0x01090307u, 0x0109030Fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090B03u, 0x01090F01u, 0x010B0105u, 0x010B0109u, 0x010B0501u, 0x010B0505u, 0x010B050Du,
    0x010B0707u, 0x010B0903u, 0x010B090Bu, 0x010B090Fu, 0x010B0D0Du, 0x010B0F07u, 0x010D010Du, 0x010D0303u,
    0x010D0307u, 0x010D0703u, 0x010D0B05u, 0x010D0F03u, 0x010F0101u, 0x010F0105u, 0x010F0109u, 0x010F0501u,
    0x010F0505u, 0x010F050Du, 0x010F0707u, 0x010F0B01u, 0x010F0B09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030Bu, 0x0301030Fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070Du, 0x03010B09u, 0x03010B0Du, 0x03010D03u, 0x03010F05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010Du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030B01u, 0x03030B05u, 0x03030F01u, 0x03030F0Du, 0x03050101u, 0x03050305u, 0x0305030Bu,
    0x0305030Fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050B0Bu, 0x03050D01u,
    0x03050F05u, 0x03070103u, 0x03070109u, 0x0307010Fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050Fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070D05u, 0x03070F01u, 0x03090107u, 0x0309010Bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090Du, 0x03090B01u, 0x03090B09u, 0x030B0103u,
    0x030B0301u, 0x030B0307u, 0x030B0503u, 0x030B0701u, 0x030B0705u, 0x030B0B03u, 0x030D0501u, 0x030D0509u,
    0x030D050Fu, 0x030D0909u, 0x030D090Du, 0x030F0103u, 0x030F0107u, 0x030F0301u, 0x030F0305u, 0x030F0503u,
    0x030F070Bu, 0x030F0903u, 0x030F0D05u, 0x030F0F01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010Bu,
    0x0501010Fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030Du, 0x05010503u, 0x05010507u, 0x0501050Fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090Bu, 0x05010B01u, 0x05010B05u, 0x05010D0Fu,
    0x05010F01u, 0x05010F07u, 0x05010F0Bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030Fu,
    0x05030505u, 0x0503050Bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030B03u, 0x05050103u, 0x05050109u,
    0x0505010Fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070Fu, 0x05050903u, 0x05050B07u, 0x05050B0Fu,
    0x05050F03u, 0x05050F09u, 0x05070101u, 0x05070105u, 0x0507010Bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070B01u, 0x05070D0Du, 0x05090103u, 0x0509010Fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070Bu, 0x05090903u, 0x05090F05u, 0x05090F0Bu, 0x050B0109u, 0x050B0303u,
    0x050B0505u, 0x050B070Fu, 0x050B0901u, 0x050B0B07u, 0x050B0F01u, 0x050D0101u, 0x050D0105u, 0x050D010Fu,
    0x050D0503u, 0x050D0B0Bu, 0x050D0D03u, 0x050F010Bu, 0x050F0303u, 0x050F050Du, 0x050F0701u, 0x050F0907u,
    0x050F0B01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030Bu, 0x0701030Fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070Bu, 0x07010905u, 0x07010909u, 0x0701090Fu, 0x07010B03u, 0x07010D07u, 0x07010F03u,
    0x07030103u, 0x07030107u, 0x0703010Bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030D01u,
    0x07030F05u, 0x07030F0Du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050B01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050Fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090Fu, 0x07070B0Bu, 0x07070F07u, 0x07090107u, 0x07090303u, 0x0709030Du, 0x07090505u,
    0x07090703u, 0x07090B05u, 0x07090D01u, 0x07090D09u, 0x070B0103u, 0x070B0301u, 0x070B0305u, 0x070B050Bu,
    0x070B0705u, 0x070B0909u, 0x070B0B0Du, 0x070B0F07u, 0x070D030Du, 0x070D0903u, 0x070F0103u, 0x070F0107u,
    0x070F0501u, 0x070F0505u, 0x070F070Bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050Fu, 0x09010705u, 0x09010903u, 0x09010B01u, 0x09010F01u, 0x09030105u, 0x0903010Fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070Bu, 0x09030907u, 0x09030B03u, 0x09030B0Bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030Bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050B0Fu, 0x09050D05u,
    0x09050F01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070Bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070Fu, 0x09090901u, 0x09090F03u, 0x090B010Bu, 0x090B010Fu,
    0x090B0503u, 0x090B0D05u, 0x090D0307u, 0x090D0709u, 0x090D0D01u, 0x090F0301u, 0x090F030Bu, 0x090F0701u,
    0x090F0907u, 0x090F0B03u, 0x0B010105u, 0x0B010301u, 0x0B010309u, 0x0B010505u, 0x0B010901u, 0x0B010909u,
    0x0B01090Fu, 0x0B010B05u, 0x0B010D0Du, 0x0B010F09u, 0x0B030103u, 0x0B030107u, 0x0B03010Bu, 0x0B030305u,
    0x0B030503u, 0x0B030705u, 0x0B030F05u, 0x0B050101u, 0x0B050303u, 0x0B050507u, 0x0B050701u, 0x0B05070Du,
    0x0B050B07u, 0x0B070105u, 0x0B07010Fu, 0x0B070301u, 0x0B07050Fu, 0x0B070909u, 0x0B070B03u, 0x0B070D0Bu,
    0x0B070F07u, 0x0B090103u, 0x0B090109u, 0x0B090501u, 0x0B090705u, 0x0B09090Du, 0x0B0B0305u, 0x0B0B050Du,
    0x0B0B0B03u, 0x0B0B0B07u, 0x0B0D0905u, 0x0B0F0105u, 0x0B0F0109u, 0x0B0F0505u, 0x0D010303u, 0x0D010307u,
    0x0D01030Bu, 0x0D010703u, 0x0D010707u, 0x0D010D01u, 0x0D030101u, 0x0D030501u, 0x0D03050Fu, 0x0D030D09u,
    0x0D050305u, 0x0D050709u, 0x0D050905u, 0x0D050B0Bu, 0x0D050D05u, 0x0D050F01u, 0x0D070101u, 0x0D070309u,
    0x0D070503u, 0x0D070901u, 0x0D09050Bu, 0x0D090907u, 0x0D090D05u, 0x0D0B0101u, 0x0D0B0107u, 0x0D0B0709u,
    0x0D0B0D01u, 0x0D0D010Bu, 0x0D0D0901u, 0x0D0F0303u, 0x0D0F0307u, 0x0F010101u, 0x0F010109u, 0x0F01010Fu,
    0x0F010501u, 0x0F010505u, 0x0F01070Du, 0x0F010901u, 0x0F010B09u, 0x0F010D05u, 0x0F030105u, 0x0F030303u,
    0x0F030509u, 0x0F030907u, 0x0F03090Bu, 0x0F050103u, 0x0F050109u, 0x0F050301u, 0x0F05030Du, 0x0F050503u,
    0x0F050701u, 0x0F050B03u, 0x0F070105u, 0x0F070705u, 0x0F07070Bu, 0x0F070B07u, 0x0F090103u, 0x0F09010Bu,
    0x0F090307u, 0x0F090501u, 0x0F090B01u, 0x0F0B0505u, 0x0F0B0905u, 0x0F0D0105u, 0x0F0D0703u, 0x0F0F0101u,
};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
// 4 KiB (64 L0 cache lines, 12.5% of RDNA 3 32 KiB L0 Vector Cache!) pre-decoded Half2 IQ3_S codebook:
// eliminates 20 byte->Half2 VALU ops per 16 weights with ZERO LDS bank conflicts!
alignas(64) static __device__ __constant__ uint2 kDevGridIq3SF16[512] = {
    {0x3C003C00u, 0x3C003C00u}, {0x3C004200u, 0x3C003C00u}, {0x3C004500u, 0x3C003C00u}, {0x3C004980u, 0x3C003C00u},
    {0x3C004B80u, 0x3C003C00u}, {0x42003C00u, 0x3C003C00u}, {0x42004200u, 0x3C003C00u}, {0x42004500u, 0x3C003C00u},
    {0x42004880u, 0x3C003C00u}, {0x42004A80u, 0x3C003C00u}, {0x45003C00u, 0x3C003C00u}, {0x45004200u, 0x3C003C00u},
    {0x45004980u, 0x3C003C00u}, {0x47004700u, 0x3C003C00u}, {0x48803C00u, 0x3C003C00u}, {0x48804500u, 0x3C003C00u},
    {0x48804980u, 0x3C003C00u}, {0x48804B80u, 0x3C003C00u}, {0x49804200u, 0x3C003C00u}, {0x49804700u, 0x3C003C00u},
    {0x4A803C00u, 0x3C003C00u}, {0x4A804500u, 0x3C003C00u}, {0x4B804200u, 0x3C003C00u}, {0x4B804880u, 0x3C003C00u},
    {0x4B804B80u, 0x3C003C00u}, {0x3C003C00u, 0x3C004200u}, {0x3C004200u, 0x3C004200u}, {0x3C004500u, 0x3C004200u},
    {0x3C004880u, 0x3C004200u}, {0x42003C00u, 0x3C004200u}, {0x42004200u, 0x3C004200u}, {0x42004980u, 0x3C004200u},
    {0x45003C00u, 0x3C004200u}, {0x45004700u, 0x3C004200u}, {0x45004B80u, 0x3C004200u}, {0x47004200u, 0x3C004200u},
    {0x47004980u, 0x3C004200u}, {0x48804880u, 0x3C004200u}, {0x4A804200u, 0x3C004200u}, {0x4A804980u, 0x3C004200u},
    {0x4B804500u, 0x3C004200u}, {0x3C003C00u, 0x3C004500u}, {0x3C004200u, 0x3C004500u}, {0x3C004980u, 0x3C004500u},
    {0x3C004B80u, 0x3C004500u}, {0x42003C00u, 0x3C004500u}, {0x42004700u, 0x3C004500u}, {0x42004A80u, 0x3C004500u},
    {0x45004200u, 0x3C004500u}, {0x45004980u, 0x3C004500u}, {0x47003C00u, 0x3C004500u}, {0x47004880u, 0x3C004500u},
    {0x48804500u, 0x3C004500u}, {0x48804980u, 0x3C004500u}, {0x48804B80u, 0x3C004500u}, {0x49804200u, 0x3C004500u},
    {0x49804700u, 0x3C004500u}, {0x4B803C00u, 0x3C004500u}, {0x4B804700u, 0x3C004500u}, {0x3C004700u, 0x3C004700u},
    {0x42004200u, 0x3C004700u}, {0x42004980u, 0x3C004700u}, {0x45003C00u, 0x3C004700u}, {0x45004500u, 0x3C004700u},
    {0x47004200u, 0x3C004700u}, {0x47004700u, 0x3C004700u}, {0x47004A80u, 0x3C004700u}, {0x48804880u, 0x3C004700u},
    {0x49803C00u, 0x3C004700u}, {0x49804500u, 0x3C004700u}, {0x4A804B80u, 0x3C004700u}, {0x4B804200u, 0x3C004700u},
    {0x4B804980u, 0x3C004700u}, {0x3C003C00u, 0x3C004880u}, {0x42004700u, 0x3C004880u}, {0x42004B80u, 0x3C004880u},
    {0x45004200u, 0x3C004880u}, {0x45004880u, 0x3C004880u}, {0x47004500u, 0x3C004880u}, {0x48803C00u, 0x3C004880u},
    {0x48804700u, 0x3C004880u}, {0x49804200u, 0x3C004880u}, {0x4B803C00u, 0x3C004880u}, {0x3C004500u, 0x3C004980u},
    {0x3C004880u, 0x3C004980u}, {0x45003C00u, 0x3C004980u}, {0x45004500u, 0x3C004980u}, {0x45004A80u, 0x3C004980u},
    {0x47004700u, 0x3C004980u}, {0x48804200u, 0x3C004980u}, {0x48804980u, 0x3C004980u}, {0x48804B80u, 0x3C004980u},
    {0x4A804A80u, 0x3C004980u}, {0x4B804700u, 0x3C004980u}, {0x3C004A80u, 0x3C004A80u}, {0x42004200u, 0x3C004A80u},
    {0x42004700u, 0x3C004A80u}, {0x47004200u, 0x3C004A80u}, {0x49804500u, 0x3C004A80u}, {0x4B804200u, 0x3C004A80u},
    {0x3C003C00u, 0x3C004B80u}, {0x3C004500u, 0x3C004B80u}, {0x3C004880u, 0x3C004B80u}, {0x45003C00u, 0x3C004B80u},
    {0x45004500u, 0x3C004B80u}, {0x45004A80u, 0x3C004B80u}, {0x47004700u, 0x3C004B80u}, {0x49803C00u, 0x3C004B80u},
    {0x49804880u, 0x3C004B80u}, {0x3C003C00u, 0x42003C00u}, {0x3C004200u, 0x42003C00u}, {0x3C004500u, 0x42003C00u},
    {0x3C004880u, 0x42003C00u}, {0x42003C00u, 0x42003C00u}, {0x42004200u, 0x42003C00u}, {0x42004700u, 0x42003C00u},
    {0x42004980u, 0x42003C00u}, {0x42004B80u, 0x42003C00u}, {0x45003C00u, 0x42003C00u}, {0x45004500u, 0x42003C00u},
    {0x47004200u, 0x42003C00u}, {0x47004880u, 0x42003C00u}, {0x47004A80u, 0x42003C00u}, {0x49804880u, 0x42003C00u},
    {0x49804A80u, 0x42003C00u}, {0x4A804200u, 0x42003C00u}, {0x4B804500u, 0x42003C00u}, {0x3C003C00u, 0x42004200u},
    {0x3C004200u, 0x42004200u}, {0x3C004700u, 0x42004200u}, {0x3C004A80u, 0x42004200u}, {0x42003C00u, 0x42004200u},
    {0x42004880u, 0x42004200u}, {0x45004200u, 0x42004200u}, {0x47003C00u, 0x42004200u}, {0x47004700u, 0x42004200u},
    {0x48804200u, 0x42004200u}, {0x49803C00u, 0x42004200u}, {0x49804500u, 0x42004200u}, {0x4B803C00u, 0x42004200u},
    {0x4B804A80u, 0x42004200u}, {0x3C003C00u, 0x42004500u}, {0x42004500u, 0x42004500u}, {0x42004980u, 0x42004500u},
    {0x42004B80u, 0x42004500u}, {0x45003C00u, 0x42004500u}, {0x45004880u, 0x42004500u}, {0x47004500u, 0x42004500u},
    {0x48803C00u, 0x42004500u}, {0x48804700u, 0x42004500u}, {0x49804980u, 0x42004500u}, {0x4A803C00u, 0x42004500u},
    {0x4B804500u, 0x42004500u}, {0x3C004200u, 0x42004700u}, {0x3C004880u, 0x42004700u}, {0x3C004B80u, 0x42004700u},
    {0x42003C00u, 0x42004700u}, {0x42004700u, 0x42004700u}, {0x45004200u, 0x42004700u}, {0x45004B80u, 0x42004700u},
    {0x47003C00u, 0x42004700u}, {0x47004880u, 0x42004700u}, {0x48804200u, 0x42004700u}, {0x4A804500u, 0x42004700u},
    {0x4B803C00u, 0x42004700u}, {0x3C004700u, 0x42004880u}, {0x3C004980u, 0x42004880u}, {0x42004500u, 0x42004880u},
    {0x42004880u, 0x42004880u}, {0x47004200u, 0x42004880u}, {0x47004700u, 0x42004880u}, {0x48804500u, 0x42004880u},
    {0x48804A80u, 0x42004880u}, {0x49803C00u, 0x42004880u}, {0x49804880u, 0x42004880u}, {0x3C004200u, 0x42004980u},
    {0x42003C00u, 0x42004980u}, {0x42004700u, 0x42004980u}, {0x45004200u, 0x42004980u}, {0x47003C00u, 0x42004980u},
    {0x47004500u, 0x42004980u}, {0x49804200u, 0x42004980u}, {0x45003C00u, 0x42004A80u}, {0x45004880u, 0x42004A80u},
    {0x45004B80u, 0x42004A80u}, {0x48804880u, 0x42004A80u}, {0x48804A80u, 0x42004A80u}, {0x3C004200u, 0x42004B80u},
    {0x3C004700u, 0x42004B80u}, {0x42003C00u, 0x42004B80u}, {0x42004500u, 0x42004B80u}, {0x45004200u, 0x42004B80u},
    {0x47004980u, 0x42004B80u}, {0x48804200u, 0x42004B80u}, {0x4A804500u, 0x42004B80u}, {0x4B803C00u, 0x42004B80u},
    {0x3C003C00u, 0x45003C00u}, {0x3C004200u, 0x45003C00u}, {0x3C004700u, 0x45003C00u}, {0x3C004980u, 0x45003C00u},
    {0x3C004B80u, 0x45003C00u}, {0x42003C00u, 0x45003C00u}, {0x42004500u, 0x45003C00u}, {0x42004880u, 0x45003C00u},
    {0x42004A80u, 0x45003C00u}, {0x45004200u, 0x45003C00u}, {0x45004700u, 0x45003C00u}, {0x45004B80u, 0x45003C00u},
    {0x47003C00u, 0x45003C00u}, {0x47004500u, 0x45003C00u}, {0x48804200u, 0x45003C00u}, {0x48804700u, 0x45003C00u},
    {0x48804980u, 0x45003C00u}, {0x49803C00u, 0x45003C00u}, {0x49804500u, 0x45003C00u}, {0x4A804B80u, 0x45003C00u},
    {0x4B803C00u, 0x45003C00u}, {0x4B804700u, 0x45003C00u}, {0x4B804980u, 0x45003C00u}, {0x3C003C00u, 0x45004200u},
    {0x3C004500u, 0x45004200u}, {0x42003C00u, 0x45004200u}, {0x42004700u, 0x45004200u}, {0x42004B80u, 0x45004200u},
    {0x45004500u, 0x45004200u}, {0x45004980u, 0x45004200u}, {0x47004200u, 0x45004200u}, {0x47004880u, 0x45004200u},
    {0x48804500u, 0x45004200u}, {0x49804200u, 0x45004200u}, {0x3C004200u, 0x45004500u}, {0x3C004880u, 0x45004500u},
    {0x3C004B80u, 0x45004500u}, {0x45004200u, 0x45004500u}, {0x45004700u, 0x45004500u}, {0x47003C00u, 0x45004500u},
    {0x47004B80u, 0x45004500u}, {0x48804200u, 0x45004500u}, {0x49804700u, 0x45004500u}, {0x49804B80u, 0x45004500u},
    {0x4B804200u, 0x45004500u}, {0x4B804880u, 0x45004500u}, {0x3C003C00u, 0x45004700u}, {0x3C004500u, 0x45004700u},
    {0x3C004980u, 0x45004700u}, {0x42004200u, 0x45004700u}, {0x45004500u, 0x45004700u}, {0x45004880u, 0x45004700u},
    {0x47004200u, 0x45004700u}, {0x47004700u, 0x45004700u}, {0x48804500u, 0x45004700u}, {0x49803C00u, 0x45004700u},
    {0x4A804A80u, 0x45004700u}, {0x3C004200u, 0x45004880u}, {0x3C004B80u, 0x45004880u}, {0x45003C00u, 0x45004880u},
    {0x45004700u, 0x45004880u}, {0x47004500u, 0x45004880u}, {0x47004980u, 0x45004880u}, {0x48804200u, 0x45004880u},
    {0x4B804500u, 0x45004880u}, {0x4B804980u, 0x45004880u}, {0x3C004880u, 0x45004980u}, {0x42004200u, 0x45004980u},
    {0x45004500u, 0x45004980u}, {0x47004B80u, 0x45004980u}, {0x48803C00u, 0x45004980u}, {0x49804700u, 0x45004980u},
    {0x4B803C00u, 0x45004980u}, {0x3C003C00u, 0x45004A80u}, {0x3C004500u, 0x45004A80u}, {0x3C004B80u, 0x45004A80u},
    {0x45004200u, 0x45004A80u}, {0x49804980u, 0x45004A80u}, {0x4A804200u, 0x45004A80u}, {0x3C004980u, 0x45004B80u},
    {0x42004200u, 0x45004B80u}, {0x45004A80u, 0x45004B80u}, {0x47003C00u, 0x45004B80u}, {0x48804700u, 0x45004B80u},
    {0x49803C00u, 0x45004B80u}, {0x3C004500u, 0x47003C00u}, {0x42004200u, 0x47003C00u}, {0x42004700u, 0x47003C00u},
    {0x42004980u, 0x47003C00u}, {0x42004B80u, 0x47003C00u}, {0x45004500u, 0x47003C00u}, {0x47004200u, 0x47003C00u},
    {0x47004700u, 0x47003C00u}, {0x47004980u, 0x47003C00u}, {0x48804500u, 0x47003C00u}, {0x48804880u, 0x47003C00u},
    {0x48804B80u, 0x47003C00u}, {0x49804200u, 0x47003C00u}, {0x4A804700u, 0x47003C00u}, {0x4B804200u, 0x47003C00u},
    {0x3C004200u, 0x47004200u}, {0x3C004700u, 0x47004200u}, {0x3C004980u, 0x47004200u}, {0x42004880u, 0x47004200u},
    {0x45004200u, 0x47004200u}, {0x45004700u, 0x47004200u}, {0x48803C00u, 0x47004200u}, {0x4A803C00u, 0x47004200u},
    {0x4B804500u, 0x47004200u}, {0x4B804A80u, 0x47004200u}, {0x3C003C00u, 0x47004500u}, {0x42004500u, 0x47004500u},
    {0x45003C00u, 0x47004500u}, {0x47004500u, 0x47004500u}, {0x47004880u, 0x47004500u}, {0x49803C00u, 0x47004500u},
    {0x3C004200u, 0x47004700u}, {0x42003C00u, 0x47004700u}, {0x42004880u, 0x47004700u}, {0x45004200u, 0x47004700u},
    {0x45004700u, 0x47004700u}, {0x45004B80u, 0x47004700u}, {0x47003C00u, 0x47004700u}, {0x48804200u, 0x47004700u},
    {0x48804700u, 0x47004700u}, {0x48804B80u, 0x47004700u}, {0x49804980u, 0x47004700u}, {0x4B804700u, 0x47004700u},
    {0x3C004700u, 0x47004880u}, {0x42004200u, 0x47004880u}, {0x42004A80u, 0x47004880u}, {0x45004500u, 0x47004880u},
    {0x47004200u, 0x47004880u}, {0x49804500u, 0x47004880u}, {0x4A803C00u, 0x47004880u}, {0x4A804880u, 0x47004880u},
    {0x3C004200u, 0x47004980u}, {0x42003C00u, 0x47004980u}, {0x42004500u, 0x47004980u}, {0x45004980u, 0x47004980u},
    {0x47004500u, 0x47004980u}, {0x48804880u, 0x47004980u}, {0x49804A80u, 0x47004980u}, {0x4B804700u, 0x47004980u},
    {0x42004A80u, 0x47004A80u}, {0x48804200u, 0x47004A80u}, {0x3C004200u, 0x47004B80u}, {0x3C004700u, 0x47004B80u},
    {0x45003C00u, 0x47004B80u}, {0x45004500u, 0x47004B80u}, {0x47004980u, 0x47004B80u}, {0x3C003C00u, 0x48803C00u},
    {0x3C004880u, 0x48803C00u}, {0x42004500u, 0x48803C00u}, {0x45003C00u, 0x48803C00u}, {0x45004880u, 0x48803C00u},
    {0x45004B80u, 0x48803C00u}, {0x47004500u, 0x48803C00u}, {0x48804200u, 0x48803C00u}, {0x49803C00u, 0x48803C00u},
    {0x4B803C00u, 0x48803C00u}, {0x3C004500u, 0x48804200u}, {0x3C004B80u, 0x48804200u}, {0x42004200u, 0x48804200u},
    {0x42004700u, 0x48804200u}, {0x45004500u, 0x48804200u}, {0x47003C00u, 0x48804200u}, {0x47004980u, 0x48804200u},
    {0x48804700u, 0x48804200u}, {0x49804200u, 0x48804200u}, {0x49804980u, 0x48804200u}, {0x3C004200u, 0x48804500u},
    {0x3C004700u, 0x48804500u}, {0x42003C00u, 0x48804500u}, {0x42004980u, 0x48804500u}, {0x45004200u, 0x48804500u},
    {0x47004700u, 0x48804500u}, {0x48803C00u, 0x48804500u}, {0x49804B80u, 0x48804500u}, {0x4A804500u, 0x48804500u},
    {0x4B803C00u, 0x48804500u}, {0x3C004880u, 0x48804700u}, {0x42004200u, 0x48804700u}, {0x42004700u, 0x48804700u},
    {0x45003C00u, 0x48804700u}, {0x45004500u, 0x48804700u}, {0x47004200u, 0x48804700u}, {0x47004980u, 0x48804700u},
    {0x3C003C00u, 0x48804880u}, {0x3C004500u, 0x48804880u}, {0x45004880u, 0x48804880u}, {0x47004B80u, 0x48804880u},
    {0x48803C00u, 0x48804880u}, {0x4B804200u, 0x48804880u}, {0x3C004980u, 0x48804980u}, {0x3C004B80u, 0x48804980u},
    {0x45004200u, 0x48804980u}, {0x4A804500u, 0x48804980u}, {0x42004700u, 0x48804A80u}, {0x47004880u, 0x48804A80u},
    {0x4A803C00u, 0x48804A80u}, {0x42003C00u, 0x48804B80u}, {0x42004980u, 0x48804B80u}, {0x47003C00u, 0x48804B80u},
    {0x48804700u, 0x48804B80u}, {0x49804200u, 0x48804B80u}, {0x3C004500u, 0x49803C00u}, {0x42003C00u, 0x49803C00u},
    {0x42004880u, 0x49803C00u}, {0x45004500u, 0x49803C00u}, {0x48803C00u, 0x49803C00u}, {0x48804880u, 0x49803C00u},
    {0x48804B80u, 0x49803C00u}, {0x49804500u, 0x49803C00u}, {0x4A804A80u, 0x49803C00u}, {0x4B804880u, 0x49803C00u},
    {0x3C004200u, 0x49804200u}, {0x3C004700u, 0x49804200u}, {0x3C004980u, 0x49804200u}, {0x42004500u, 0x49804200u},
    {0x45004200u, 0x49804200u}, {0x47004500u, 0x49804200u}, {0x4B804500u, 0x49804200u}, {0x3C003C00u, 0x49804500u},
    {0x42004200u, 0x49804500u}, {0x45004700u, 0x49804500u}, {0x47003C00u, 0x49804500u}, {0x47004A80u, 0x49804500u},
    {0x49804700u, 0x49804500u}, {0x3C004500u, 0x49804700u}, {0x3C004B80u, 0x49804700u}, {0x42003C00u, 0x49804700u},
    {0x45004B80u, 0x49804700u}, {0x48804880u, 0x49804700u}, {0x49804200u, 0x49804700u}, {0x4A804980u, 0x49804700u},
    {0x4B804700u, 0x49804700u}, {0x3C004200u, 0x49804880u}, {0x3C004880u, 0x49804880u}, {0x45003C00u, 0x49804880u},
    {0x47004500u, 0x49804880u}, {0x48804A80u, 0x49804880u}, {0x42004500u, 0x49804980u}, {0x45004A80u, 0x49804980u},
    {0x49804200u, 0x49804980u}, {0x49804700u, 0x49804980u}, {0x48804500u, 0x49804A80u}, {0x3C004500u, 0x49804B80u},
    {0x3C004880u, 0x49804B80u}, {0x45004500u, 0x49804B80u}, {0x42004200u, 0x4A803C00u}, {0x42004700u, 0x4A803C00u},
    {0x42004980u, 0x4A803C00u}, {0x47004200u, 0x4A803C00u}, {0x47004700u, 0x4A803C00u}, {0x4A803C00u, 0x4A803C00u},
    {0x3C003C00u, 0x4A804200u}, {0x45003C00u, 0x4A804200u}, {0x45004B80u, 0x4A804200u}, {0x4A804880u, 0x4A804200u},
    {0x42004500u, 0x4A804500u}, {0x47004880u, 0x4A804500u}, {0x48804500u, 0x4A804500u}, {0x49804980u, 0x4A804500u},
    {0x4A804500u, 0x4A804500u}, {0x4B803C00u, 0x4A804500u}, {0x3C003C00u, 0x4A804700u}, {0x42004880u, 0x4A804700u},
    {0x45004200u, 0x4A804700u}, {0x48803C00u, 0x4A804700u}, {0x45004980u, 0x4A804880u}, {0x48804700u, 0x4A804880u},
    {0x4A804500u, 0x4A804880u}, {0x3C003C00u, 0x4A804980u}, {0x3C004700u, 0x4A804980u}, {0x47004880u, 0x4A804980u},
    {0x4A803C00u, 0x4A804980u}, {0x3C004980u, 0x4A804A80u}, {0x48803C00u, 0x4A804A80u}, {0x42004200u, 0x4A804B80u},
    {0x42004700u, 0x4A804B80u}, {0x3C003C00u, 0x4B803C00u}, {0x3C004880u, 0x4B803C00u}, {0x3C004B80u, 0x4B803C00u},
    {0x45003C00u, 0x4B803C00u}, {0x45004500u, 0x4B803C00u}, {0x47004A80u, 0x4B803C00u}, {0x48803C00u, 0x4B803C00u},
    {0x49804880u, 0x4B803C00u}, {0x4A804500u, 0x4B803C00u}, {0x3C004500u, 0x4B804200u}, {0x42004200u, 0x4B804200u},
    {0x45004880u, 0x4B804200u}, {0x48804700u, 0x4B804200u}, {0x48804980u, 0x4B804200u}, {0x3C004200u, 0x4B804500u},
    {0x3C004880u, 0x4B804500u}, {0x42003C00u, 0x4B804500u}, {0x42004A80u, 0x4B804500u}, {0x45004200u, 0x4B804500u},
    {0x47003C00u, 0x4B804500u}, {0x49804200u, 0x4B804500u}, {0x3C004500u, 0x4B804700u}, {0x47004500u, 0x4B804700u},
    {0x47004980u, 0x4B804700u}, {0x49804700u, 0x4B804700u}, {0x3C004200u, 0x4B804880u}, {0x3C004980u, 0x4B804880u},
    {0x42004700u, 0x4B804880u}, {0x45003C00u, 0x4B804880u}, {0x49803C00u, 0x4B804880u}, {0x45004500u, 0x4B804980u},
    {0x48804500u, 0x4B804980u}, {0x3C004500u, 0x4B804A80u}, {0x47004200u, 0x4B804A80u}, {0x3C003C00u, 0x4B804B80u},
};
#endif
#endif

#if (defined(VALINOR_NEED_IQ1S_GRID) || defined(VALINOR_NEED_ALL_IQ_TABLES)) && !defined(VALINOR_IQ1S_GRID_DEFINED)
#define VALINOR_IQ1S_GRID_DEFINED
alignas(16) static __device__ __constant__ uint16_t kDevGridIq1S[2048] = {
    0x0000u, 0x0002u, 0x0005u, 0x0008u, 0x000Au, 0x0011u, 0x0015u, 0x0020u, 0x0022u, 0x0028u, 0x002Au, 0x0045u,
    0x0051u, 0x0054u, 0x0056u, 0x0065u, 0x0080u, 0x0082u, 0x0088u, 0x008Au, 0x0095u, 0x00A0u, 0x00A2u, 0x00A8u,
    0x00AAu, 0x0104u, 0x0105u, 0x0111u, 0x0114u, 0x0116u, 0x0119u, 0x011Au, 0x0125u, 0x0141u, 0x0146u, 0x0149u,
    0x0152u, 0x0155u, 0x015Au, 0x0161u, 0x0164u, 0x0166u, 0x0168u, 0x0185u, 0x0191u, 0x0194u, 0x0196u, 0x01A5u,
    0x0200u, 0x0202u, 0x0208u, 0x020Au, 0x0215u, 0x0220u, 0x0222u, 0x0228u, 0x022Au, 0x0245u, 0x0251u, 0x0259u,
    0x0264u, 0x0269u, 0x0280u, 0x0282u, 0x0288u, 0x028Au, 0x0291u, 0x0295u, 0x0299u, 0x02A0u, 0x02A2u, 0x02A8u,
    0x02AAu, 0x0411u, 0x0414u, 0x0416u, 0x0425u, 0x0441u, 0x0449u, 0x0455u, 0x045Au, 0x0464u, 0x0465u, 0x0491u,
    0x0499u, 0x04A5u, 0x0501u, 0x0504u, 0x0505u, 0x0506u, 0x0515u, 0x0518u, 0x051Au, 0x0529u, 0x0540u, 0x0545u,
    0x054Au, 0x0550u, 0x0551u, 0x0554u, 0x0555u, 0x0556u, 0x0559u, 0x0560u, 0x0562u, 0x0565u, 0x0568u, 0x056Au,
    0x0581u, 0x0591u, 0x0595u, 0x0598u, 0x059Au, 0x05A1u, 0x05A4u, 0x05A5u, 0x05A6u, 0x05A9u, 0x0614u, 0x0619u,
    0x0641u, 0x0644u, 0x0650u, 0x0652u, 0x0655u, 0x0658u, 0x0660u, 0x0661u, 0x0666u, 0x0669u, 0x0685u, 0x0691u,
    0x0694u, 0x0699u, 0x0800u, 0x0802u, 0x0808u, 0x080Au, 0x0815u, 0x0820u, 0x0822u, 0x0828u, 0x082Au, 0x0845u,
    0x0851u, 0x0856u, 0x0865u, 0x0880u, 0x0882u, 0x0888u, 0x088Au, 0x0895u, 0x08A0u, 0x08A2u, 0x08A8u, 0x08AAu,
    0x0905u, 0x0911u, 0x0914u, 0x0919u, 0x0924u, 0x0925u, 0x0941u, 0x0950u, 0x0951u, 0x0955u, 0x0961u, 0x0964u,
    0x0969u, 0x0991u, 0x0994u, 0x0996u, 0x0999u, 0x09A5u, 0x0A00u, 0x0A02u, 0x0A08u, 0x0A0Au, 0x0A15u, 0x0A20u,
    0x0A22u, 0x0A28u, 0x0A2Au, 0x0A45u, 0x0A51u, 0x0A59u, 0x0A61u, 0x0A65u, 0x0A80u, 0x0A82u, 0x0A85u, 0x0A88u,
    0x0A8Au, 0x0A95u, 0x0AA0u, 0x0AA2u, 0x0AA8u, 0x0AAAu, 0x1010u, 0x1011u, 0x1014u, 0x1019u, 0x1024u, 0x1025u,
    0x1041u, 0x1044u, 0x1050u, 0x1055u, 0x1058u, 0x1061u, 0x1064u, 0x1065u, 0x1069u, 0x1091u, 0x1094u, 0x1096u,
    0x10A1u, 0x10A5u, 0x1101u, 0x1104u, 0x1106u, 0x1109u, 0x1110u, 0x1112u, 0x1115u, 0x1118u, 0x1121u, 0x1124u,
    0x1129u, 0x1145u, 0x114Au, 0x1150u, 0x1151u, 0x1152u, 0x1154u, 0x1155u, 0x1156u, 0x1159u, 0x1160u, 0x1165u,
    0x1184u, 0x1192u, 0x1195u, 0x11A1u, 0x11A4u, 0x1211u, 0x1214u, 0x1216u, 0x1225u, 0x1240u, 0x1246u, 0x1249u,
    0x1252u, 0x1255u, 0x1258u, 0x125Au, 0x1264u, 0x1266u, 0x1285u, 0x1291u, 0x1294u, 0x1296u, 0x12A5u, 0x1401u,
    0x1406u, 0x1409u, 0x1414u, 0x1415u, 0x1418u, 0x1419u, 0x1421u, 0x1426u, 0x1441u, 0x1445u, 0x1446u, 0x1448u,
    0x144Au, 0x1451u, 0x1454u, 0x1455u, 0x1456u, 0x1459u, 0x1462u, 0x1465u, 0x1468u, 0x1484u, 0x1489u, 0x1490u,
    0x1494u, 0x1495u, 0x1498u, 0x1499u, 0x149Au, 0x14A1u, 0x14A4u, 0x14A5u, 0x14A9u, 0x1502u, 0x1505u, 0x150Au,
    0x1511u, 0x1514u, 0x1515u, 0x1516u, 0x1519u, 0x1520u, 0x1522u, 0x1525u, 0x1528u, 0x152Au, 0x1541u, 0x1544u,
    0x1545u, 0x1546u, 0x1551u, 0x1552u, 0x1554u, 0x1555u, 0x1556u, 0x1559u, 0x155Au, 0x1561u, 0x1564u, 0x1565u,
    0x1566u, 0x1569u, 0x1580u, 0x1582u, 0x1584u, 0x1585u, 0x1588u, 0x158Au, 0x1590u, 0x1591u, 0x1594u, 0x1595u,
    0x1596u, 0x1599u, 0x159Au, 0x15A0u, 0x15A2u, 0x15A5u, 0x1601u, 0x1604u, 0x1605u, 0x1606u, 0x1615u, 0x1616u,
    0x1618u, 0x161Au, 0x1621u, 0x1626u, 0x1640u, 0x1642u, 0x1644u, 0x1645u, 0x1648u, 0x164Au, 0x1651u, 0x1655u,
    0x1656u, 0x1658u, 0x1659u, 0x1661u, 0x1664u, 0x1665u, 0x1668u, 0x1669u, 0x166Au, 0x1686u, 0x168Au, 0x1692u,
    0x1695u, 0x16A4u, 0x16A9u, 0x1811u, 0x1816u, 0x1825u, 0x1841u, 0x1844u, 0x1846u, 0x1849u, 0x1850u, 0x1855u,
    0x1858u, 0x185Au, 0x1860u, 0x1861u, 0x1864u, 0x1866u, 0x1869u, 0x1885u, 0x1891u, 0x1894u, 0x18A5u, 0x1910u,
    0x1912u, 0x1915u, 0x191Au, 0x1921u, 0x1925u, 0x1942u, 0x1944u, 0x1945u, 0x1948u, 0x1951u, 0x1954u, 0x1955u,
    0x1956u, 0x1959u, 0x195Au, 0x1960u, 0x1965u, 0x196Au, 0x1989u, 0x1991u, 0x1992u, 0x1995u, 0x1998u, 0x19A1u,
    0x19A6u, 0x19A9u, 0x1A09u, 0x1A16u, 0x1A24u, 0x1A26u, 0x1A44u, 0x1A46u, 0x1A49u, 0x1A50u, 0x1A52u, 0x1A55u,
    0x1A58u, 0x1A61u, 0x1A66u, 0x1A69u, 0x1A85u, 0x1A91u, 0x1A96u, 0x1A9Au, 0x2000u, 0x2002u, 0x2008u, 0x200Au,
    0x2015u, 0x2020u, 0x2022u, 0x2025u, 0x2028u, 0x202Au, 0x2045u, 0x2051u, 0x2059u, 0x2061u, 0x2065u, 0x2080u,
    0x2082u, 0x2088u, 0x208Au, 0x2095u, 0x20A0u, 0x20A2u, 0x20A5u, 0x20A8u, 0x20AAu, 0x2105u, 0x2111u, 0x2114u,
    0x2119u, 0x2125u, 0x2142u, 0x2144u, 0x2149u, 0x2155u, 0x2158u, 0x215Au, 0x2161u, 0x2164u, 0x2165u, 0x2166u,
    0x2185u, 0x2190u, 0x2196u, 0x2199u, 0x21A5u, 0x2201u, 0x2208u, 0x220Au, 0x2211u, 0x2215u, 0x2220u, 0x2222u,
    0x2228u, 0x222Au, 0x2245u, 0x2251u, 0x2256u, 0x2259u, 0x2265u, 0x2281u, 0x2288u, 0x228Au, 0x2291u, 0x2295u,
    0x22A0u, 0x22A2u, 0x22A8u, 0x22AAu, 0x2405u, 0x2414u, 0x2416u, 0x2419u, 0x2425u, 0x2444u, 0x2445u, 0x2446u,
    0x2449u, 0x2452u, 0x2455u, 0x2458u, 0x245Au, 0x2466u, 0x2485u, 0x2491u, 0x2494u, 0x2499u, 0x24A1u, 0x24A5u,
    0x2509u, 0x2515u, 0x2521u, 0x2529u, 0x2540u, 0x2545u, 0x2548u, 0x2551u, 0x2554u, 0x2555u, 0x2559u, 0x2562u,
    0x2565u, 0x2568u, 0x2589u, 0x2590u, 0x2594u, 0x2595u, 0x2598u, 0x259Au, 0x25A1u, 0x25A4u, 0x25A6u, 0x25A9u,
    0x2605u, 0x2610u, 0x2612u, 0x2619u, 0x2625u, 0x2641u, 0x2649u, 0x2655u, 0x2660u, 0x2661u, 0x2669u, 0x2684u,
    0x2686u, 0x2690u, 0x269Au, 0x2800u, 0x2802u, 0x2808u, 0x280Au, 0x2815u, 0x2820u, 0x2822u, 0x2828u, 0x282Au,
    0x2845u, 0x2851u, 0x2854u, 0x2865u, 0x2880u, 0x2882u, 0x2888u, 0x288Au, 0x28A0u, 0x28A2u, 0x28A8u, 0x28AAu,
    0x2909u, 0x2911u, 0x2914u, 0x2919u, 0x2925u, 0x2946u, 0x2949u, 0x2952u, 0x2955u, 0x2961u, 0x2964u, 0x2966u,
    0x2969u, 0x2985u, 0x2990u, 0x2996u, 0x2999u, 0x29A4u, 0x29A5u, 0x2A00u, 0x2A02u, 0x2A08u, 0x2A0Au, 0x2A20u,
    0x2A22u, 0x2A28u, 0x2A2Au, 0x2A45u, 0x2A51u, 0x2A56u, 0x2A59u, 0x2A65u, 0x2A80u, 0x2A82u, 0x2A88u, 0x2A8Au,
    0x2A95u, 0x2AA0u, 0x2AA2u, 0x2AA8u, 0x2AAAu, 0x4005u, 0x4011u, 0x4016u, 0x4025u, 0x4049u, 0x4052u, 0x4055u,
    0x4058u, 0x405Au, 0x4061u, 0x4064u, 0x4066u, 0x4094u, 0x4099u, 0x40A1u, 0x40A6u, 0x4100u, 0x4101u, 0x4104u,
    0x4106u, 0x4109u, 0x4112u, 0x4115u, 0x4116u, 0x4118u, 0x411Au, 0x4121u, 0x4126u, 0x4129u, 0x4145u, 0x4148u,
    0x414Au, 0x4151u, 0x4154u, 0x4155u, 0x4156u, 0x4159u, 0x415Au, 0x4165u, 0x4168u, 0x416Au, 0x4181u, 0x4184u,
    0x4186u, 0x4190u, 0x4192u, 0x4195u, 0x41A0u, 0x41A1u, 0x41A2u, 0x4205u, 0x4211u, 0x4214u, 0x4216u, 0x4225u,
    0x4241u, 0x4252u, 0x4255u, 0x425Au, 0x4264u, 0x4269u, 0x4289u, 0x4294u, 0x42A5u, 0x4401u, 0x4415u, 0x4419u,
    0x4429u, 0x4445u, 0x4448u, 0x444Au, 0x4451u, 0x4454u, 0x4455u, 0x4456u, 0x4461u, 0x4462u, 0x4465u, 0x4468u,
    0x446Au, 0x4481u, 0x4486u, 0x4489u, 0x4490u, 0x4492u, 0x4495u, 0x44A0u, 0x44A1u, 0x44A9u, 0x4501u, 0x4502u,
    0x4505u, 0x450Au, 0x4511u, 0x4514u, 0x4515u, 0x4516u, 0x4519u, 0x4520u, 0x4525u, 0x452Au, 0x4541u, 0x4544u,
    0x4545u, 0x4546u, 0x4549u, 0x4550u, 0x4551u, 0x4554u, 0x4555u, 0x4556u, 0x4558u, 0x4559u, 0x4561u, 0x4564u,
    0x4565u, 0x4566u, 0x4569u, 0x4582u, 0x4584u, 0x4585u, 0x4588u, 0x4591u, 0x4594u, 0x4595u, 0x4596u, 0x4599u,
    0x459Au, 0x45A5u, 0x45A8u, 0x45AAu, 0x4601u, 0x4605u, 0x4609u, 0x4614u, 0x4615u, 0x4618u, 0x461Au, 0x4621u,
    0x4624u, 0x4629u, 0x4640u, 0x4642u, 0x4645u, 0x4648u, 0x4650u, 0x4651u, 0x4652u, 0x4655u, 0x4656u, 0x4659u,
    0x4662u, 0x4665u, 0x4668u, 0x4681u, 0x4685u, 0x468Au, 0x4694u, 0x4695u, 0x46A1u, 0x46A4u, 0x46A6u, 0x4805u,
    0x4811u, 0x4815u, 0x481Au, 0x4825u, 0x4842u, 0x4849u, 0x4850u, 0x4855u, 0x4858u, 0x4861u, 0x4864u, 0x4866u,
    0x4869u, 0x4885u, 0x4891u, 0x4894u, 0x4896u, 0x4899u, 0x48A5u, 0x4901u, 0x4905u, 0x4906u, 0x490Au, 0x4910u,
    0x4914u, 0x4915u, 0x4918u, 0x4921u, 0x4924u, 0x4926u, 0x4940u, 0x4945u, 0x494Au, 0x4951u, 0x4952u, 0x4954u,
    0x4955u, 0x4956u, 0x4959u, 0x4960u, 0x4962u, 0x4965u, 0x4966u, 0x496Au, 0x4986u, 0x4989u, 0x4992u, 0x4995u,
    0x4996u, 0x4998u, 0x49A1u, 0x49A4u, 0x49A6u, 0x49A9u, 0x4A16u, 0x4A44u, 0x4A46u, 0x4A49u, 0x4A55u, 0x4A58u,
    0x4A5Au, 0x4A64u, 0x4A69u, 0x4A94u, 0x4AA5u, 0x5001u, 0x5004u, 0x5005u, 0x5006u, 0x5009u, 0x5012u, 0x5015u,
    0x501Au, 0x5021u, 0x5024u, 0x5029u, 0x5040u, 0x5045u, 0x5048u, 0x5051u, 0x5054u, 0x5055u, 0x5056u, 0x5059u,
    0x5065u, 0x5068u, 0x5086u, 0x5089u, 0x5095u, 0x5098u, 0x50A0u, 0x50A1u, 0x50A6u, 0x50A9u, 0x5105u, 0x5108u,
    0x5109u, 0x510Au, 0x5111u, 0x5114u, 0x5115u, 0x5116u, 0x5118u, 0x5119u, 0x5120u, 0x5125u, 0x5126u, 0x5128u,
    0x512Au, 0x5141u, 0x5144u, 0x5145u, 0x5146u, 0x5149u, 0x5150u, 0x5151u, 0x5152u, 0x5154u, 0x5155u, 0x5156u,
    0x5158u, 0x5159u, 0x515Au, 0x5161u, 0x5164u, 0x5165u, 0x5166u, 0x5169u, 0x5182u, 0x5185u, 0x5191u, 0x5194u,
    0x5195u, 0x5196u, 0x5199u, 0x51A0u, 0x51A5u, 0x51AAu, 0x5201u, 0x5206u, 0x5212u, 0x5215u, 0x521Au, 0x5221u,
    0x5224u, 0x5242u, 0x5245u, 0x524Au, 0x5251u, 0x5254u, 0x5255u, 0x5256u, 0x5259u, 0x5262u, 0x5265u, 0x5285u,
    0x5290u, 0x5292u, 0x5295u, 0x5299u, 0x529Au, 0x52A4u, 0x5404u, 0x5405u, 0x5411u, 0x5414u, 0x5415u, 0x5416u,
    0x5418u, 0x5419u, 0x5421u, 0x5425u, 0x5428u, 0x542Au, 0x5441u, 0x5444u, 0x5445u, 0x5446u, 0x5449u, 0x544Au,
    0x5450u, 0x5451u, 0x5454u, 0x5455u, 0x5456u, 0x5458u, 0x5459u, 0x545Au, 0x5461u, 0x5462u, 0x5464u, 0x5465u,
    0x5466u, 0x5469u, 0x5480u, 0x5488u, 0x548Au, 0x5491u, 0x5494u, 0x5495u, 0x5496u, 0x5499u, 0x54A1u, 0x54A4u,
    0x54A5u, 0x54AAu, 0x5501u, 0x5502u, 0x5504u, 0x5505u, 0x5506u, 0x5509u, 0x5510u, 0x5511u, 0x5512u, 0x5514u,
    0x5515u, 0x5516u, 0x5519u, 0x551Au, 0x5521u, 0x5524u, 0x5525u, 0x5526u, 0x5529u, 0x5540u, 0x5541u, 0x5542u,
    0x5544u, 0x5545u, 0x5546u, 0x5548u, 0x5549u, 0x5550u, 0x5551u, 0x5552u, 0x5554u, 0x5555u, 0x5556u, 0x5558u,
    0x5559u, 0x555Au, 0x5560u, 0x5561u, 0x5564u, 0x5565u, 0x5566u, 0x5568u, 0x5569u, 0x556Au, 0x5581u, 0x5584u,
    0x5585u, 0x5589u, 0x558Au, 0x5590u, 0x5591u, 0x5594u, 0x5595u, 0x5596u, 0x5598u, 0x5599u, 0x55A1u, 0x55A4u,
    0x55A5u, 0x55A6u, 0x55A9u, 0x5600u, 0x5601u, 0x5602u, 0x5604u, 0x5606u, 0x5608u, 0x5609u, 0x5611u, 0x5614u,
    0x5615u, 0x5618u, 0x5619u, 0x5620u, 0x5621u, 0x5622u, 0x5624u, 0x5625u, 0x5626u, 0x5628u, 0x5629u, 0x5641u,
    0x5645u, 0x5646u, 0x5648u, 0x5649u, 0x564Au, 0x5650u, 0x5651u, 0x5652u, 0x5654u, 0x5655u, 0x5656u, 0x5658u,
    0x5659u, 0x565Au, 0x5661u, 0x5664u, 0x5665u, 0x5669u, 0x5682u, 0x5685u, 0x5686u, 0x5688u, 0x5689u, 0x568Au,
    0x5691u, 0x5695u, 0x569Au, 0x56A2u, 0x56A5u, 0x56A6u, 0x56A8u, 0x56A9u, 0x5804u, 0x5805u, 0x5806u, 0x5809u,
    0x5810u, 0x5815u, 0x5818u, 0x5821u, 0x582Au, 0x5845u, 0x5848u, 0x584Au, 0x5851u, 0x5854u, 0x5855u, 0x5856u,
    0x5858u, 0x5859u, 0x5860u, 0x5862u, 0x5864u, 0x5865u, 0x5882u, 0x5889u, 0x5890u, 0x5892u, 0x5895u, 0x5898u,
    0x58A1u, 0x58A9u, 0x5901u, 0x5902u, 0x5905u, 0x590Au, 0x5911u, 0x5914u, 0x5915u, 0x5916u, 0x5919u, 0x5925u,
    0x5941u, 0x5944u, 0x5945u, 0x5946u, 0x5949u, 0x5950u, 0x5951u, 0x5952u, 0x5954u, 0x5955u, 0x5956u, 0x5958u,
    0x5959u, 0x595Au, 0x5961u, 0x5964u, 0x5965u, 0x5966u, 0x5969u, 0x5981u, 0x5985u, 0x5989u, 0x5991u, 0x5994u,
    0x5995u, 0x5996u, 0x5998u, 0x5999u, 0x59A5u, 0x5A04u, 0x5A08u, 0x5A15u, 0x5A1Au, 0x5A20u, 0x5A25u, 0x5A26u,
    0x5A29u, 0x5A45u, 0x5A48u, 0x5A49u, 0x5A51u, 0x5A55u, 0x5A56u, 0x5A58u, 0x5A59u, 0x5A62u, 0x5A65u, 0x5A68u,
    0x5A6Au, 0x5A81u, 0x5A8Au, 0x5A92u, 0x5A95u, 0x5A96u, 0x5A98u, 0x5A9Au, 0x5AA1u, 0x6005u, 0x6014u, 0x6016u,
    0x6019u, 0x6025u, 0x6044u, 0x6050u, 0x6055u, 0x6056u, 0x6058u, 0x605Au, 0x6061u, 0x6064u, 0x6066u, 0x6069u,
    0x6081u, 0x6096u, 0x60A5u, 0x6101u, 0x6104u, 0x6106u, 0x6109u, 0x6112u, 0x6115u, 0x6121u, 0x6122u, 0x6126u,
    0x6129u, 0x6145u, 0x6149u, 0x6151u, 0x6155u, 0x6156u, 0x6159u, 0x6165u, 0x6166u, 0x616Au, 0x6184u, 0x618Au,
    0x6192u, 0x6195u, 0x61A1u, 0x61A6u, 0x61A9u, 0x6211u, 0x6216u, 0x6219u, 0x6240u, 0x6241u, 0x6246u, 0x6255u,
    0x6256u, 0x6258u, 0x6260u, 0x6285u, 0x6291u, 0x6296u, 0x62A5u, 0x6411u, 0x6412u, 0x6415u, 0x6416u, 0x641Au,
    0x6421u, 0x6426u, 0x6429u, 0x6440u, 0x6442u, 0x6445u, 0x6448u, 0x644Au, 0x6451u, 0x6454u, 0x6455u, 0x6456u,
    0x6459u, 0x645Au, 0x6460u, 0x6462u, 0x6465u, 0x6484u, 0x6485u, 0x6489u, 0x6490u, 0x6492u, 0x6494u, 0x6495u,
    0x6496u, 0x6498u, 0x649Au, 0x64A1u, 0x64A4u, 0x64A9u, 0x6505u, 0x6508u, 0x650Au, 0x6511u, 0x6515u, 0x6516u,
    0x6519u, 0x6544u, 0x6545u, 0x6546u, 0x6549u, 0x6550u, 0x6551u, 0x6554u, 0x6555u, 0x6556u, 0x6559u, 0x6561u,
    0x6564u, 0x6565u, 0x6566u, 0x6569u, 0x6586u, 0x6589u, 0x658Au, 0x6591u, 0x6595u, 0x6596u, 0x6599u, 0x659Au,
    0x65A2u, 0x65A5u, 0x65A6u, 0x65A8u, 0x6602u, 0x6609u, 0x6615u, 0x6620u, 0x6626u, 0x6628u, 0x6629u, 0x6640u,
    0x6645u, 0x6648u, 0x664Au, 0x6651u, 0x6654u, 0x6655u, 0x6656u, 0x6658u, 0x665Au, 0x6660u, 0x6665u, 0x6668u,
    0x6680u, 0x6682u, 0x6685u, 0x668Au, 0x6694u, 0x6696u, 0x6698u, 0x6699u, 0x66A0u, 0x66A4u, 0x66A6u, 0x66AAu,
    0x6816u, 0x6819u, 0x6825u, 0x6841u, 0x6852u, 0x6855u, 0x685Au, 0x6861u, 0x6869u, 0x6885u, 0x6891u, 0x6898u,
    0x68A6u, 0x6901u, 0x6904u, 0x6910u, 0x6915u, 0x6921u, 0x6924u, 0x6926u, 0x6929u, 0x6940u, 0x6941u, 0x6945u,
    0x6946u, 0x6948u, 0x6951u, 0x6954u, 0x6955u, 0x6956u, 0x6959u, 0x6960u, 0x6965u, 0x696Au, 0x6982u, 0x6984u,
    0x698Au, 0x6995u, 0x69A1u, 0x69A4u, 0x69A5u, 0x69A9u, 0x6A11u, 0x6A16u, 0x6A18u, 0x6A41u, 0x6A44u, 0x6A49u,
    0x6A50u, 0x6A55u, 0x6A58u, 0x6A5Au, 0x6A64u, 0x6A65u, 0x6A69u, 0x6A86u, 0x6A94u, 0x6A98u, 0x6A9Au, 0x6AA6u,
    0x8000u, 0x8002u, 0x8008u, 0x800Au, 0x8020u, 0x8022u, 0x8028u, 0x802Au, 0x8045u, 0x8050u, 0x8051u, 0x8054u,
    0x8056u, 0x8059u, 0x8065u, 0x8080u, 0x8082u, 0x8088u, 0x808Au, 0x8095u, 0x80A0u, 0x80A2u, 0x80A8u, 0x80AAu,
    0x8105u, 0x8111u, 0x8114u, 0x8116u, 0x8119u, 0x8125u, 0x8141u, 0x8144u, 0x8149u, 0x8150u, 0x8152u, 0x8155u,
    0x8156u, 0x8158u, 0x8159u, 0x8164u, 0x8166u, 0x8169u, 0x8185u, 0x8189u, 0x8194u, 0x8196u, 0x8199u, 0x81A5u,
    0x8200u, 0x8202u, 0x8208u, 0x820Au, 0x8215u, 0x8220u, 0x8222u, 0x8228u, 0x822Au, 0x8251u, 0x8254u, 0x8259u,
    0x8265u, 0x8280u, 0x8282u, 0x8288u, 0x828Au, 0x8295u, 0x82A0u, 0x82A2u, 0x82A8u, 0x82AAu, 0x8414u, 0x8419u,
    0x8441u, 0x8444u, 0x8451u, 0x8455u, 0x845Au, 0x8461u, 0x8464u, 0x8469u, 0x8494u, 0x8499u, 0x8501u, 0x8509u,
    0x8512u, 0x8515u, 0x851Au, 0x8526u, 0x8529u, 0x8540u, 0x8541u, 0x8545u, 0x8548u, 0x8551u, 0x8554u, 0x8555u,
    0x8556u, 0x8559u, 0x855Au, 0x8565u, 0x8566u, 0x8568u, 0x856Au, 0x8581u, 0x8584u, 0x8586u, 0x8589u, 0x8590u,
    0x8592u, 0x8595u, 0x8598u, 0x85A6u, 0x8611u, 0x8616u, 0x8619u, 0x8625u, 0x8641u, 0x8644u, 0x8649u, 0x864Au,
    0x8650u, 0x8655u, 0x8659u, 0x865Au, 0x8661u, 0x8666u, 0x866Au, 0x8685u, 0x8691u, 0x869Au, 0x86A4u, 0x8800u,
    0x8802u, 0x8808u, 0x880Au, 0x8815u, 0x8820u, 0x8822u, 0x8828u, 0x882Au, 0x8841u, 0x8845u, 0x8851u, 0x8854u,
    0x8859u, 0x8865u, 0x8869u, 0x8880u, 0x8882u, 0x8888u, 0x888Au, 0x8895u, 0x88A0u, 0x88A2u, 0x88A8u, 0x88AAu,
    0x8905u, 0x8906u, 0x8911u, 0x8914u, 0x8916u, 0x8925u, 0x8941u, 0x8944u, 0x8946u, 0x8949u, 0x8950u, 0x8952u,
    0x8955u, 0x895Au, 0x8961u, 0x8964u, 0x8985u, 0x8996u, 0x8999u, 0x89A5u, 0x8A00u, 0x8A02u, 0x8A08u, 0x8A0Au,
    0x8A15u, 0x8A20u, 0x8A22u, 0x8A28u, 0x8A2Au, 0x8A45u, 0x8A51u, 0x8A54u, 0x8A56u, 0x8A80u, 0x8A82u, 0x8A88u,
    0x8A8Au, 0x8A95u, 0x8AA0u, 0x8AA2u, 0x8AA8u, 0x8AAAu, 0x9005u, 0x9011u, 0x9016u, 0x9018u, 0x9019u, 0x9025u,
    0x9041u, 0x9046u, 0x9049u, 0x9055u, 0x9058u, 0x905Au, 0x9069u, 0x906Au, 0x9085u, 0x9091u, 0x9094u, 0x9096u,
    0x9099u, 0x90A5u, 0x9101u, 0x9104u, 0x9106u, 0x9109u, 0x9110u, 0x9115u, 0x9118u, 0x911Au, 0x9121u, 0x9124u,
    0x9126u, 0x9129u, 0x9140u, 0x9145u, 0x9150u, 0x9151u, 0x9154u, 0x9155u, 0x9156u, 0x9159u, 0x9162u, 0x9165u,
    0x9184u, 0x9186u, 0x9192u, 0x9195u, 0x9198u, 0x91A1u, 0x91A4u, 0x91A6u, 0x91A9u, 0x9205u, 0x9211u, 0x9214u,
    0x9219u, 0x9225u, 0x9244u, 0x9246u, 0x9249u, 0x9250u, 0x9252u, 0x9255u, 0x9258u, 0x9266u, 0x9269u, 0x9285u,
    0x9294u, 0x9296u, 0x92A9u, 0x9401u, 0x9404u, 0x9406u, 0x9410u, 0x9415u, 0x9418u, 0x9426u, 0x9440u, 0x944Au,
    0x9451u, 0x9454u, 0x9455u, 0x9456u, 0x9458u, 0x9459u, 0x9460u, 0x9461u, 0x9462u, 0x9465u, 0x9484u, 0x9486u,
    0x9492u, 0x9494u, 0x9495u, 0x9498u, 0x94A1u, 0x94A9u, 0x9500u, 0x9505u, 0x9508u, 0x950Au, 0x9510u, 0x9511u,
    0x9514u, 0x9515u, 0x9516u, 0x9519u, 0x9521u, 0x9525u, 0x9529u, 0x952Au, 0x9541u, 0x9544u, 0x9545u, 0x9546u,
    0x9549u, 0x9550u, 0x9551u, 0x9552u, 0x9554u, 0x9555u, 0x9556u, 0x9558u, 0x9559u, 0x955Au, 0x9561u, 0x9564u,
    0x9565u, 0x9566u, 0x9569u, 0x9581u, 0x9585u, 0x9588u, 0x9591u, 0x9592u, 0x9594u, 0x9595u, 0x9596u, 0x9599u,
    0x959Au, 0x95A0u, 0x95A2u, 0x95A5u, 0x95A8u, 0x95AAu, 0x9601u, 0x9604u, 0x9610u, 0x9615u, 0x9619u, 0x9620u,
    0x9626u, 0x9629u, 0x9645u, 0x9648u, 0x9649u, 0x9651u, 0x9652u, 0x9655u, 0x9656u, 0x9659u, 0x9665u, 0x9668u,
    0x9682u, 0x9684u, 0x9689u, 0x968Au, 0x9692u, 0x9694u, 0x9695u, 0x96A4u, 0x96A6u, 0x96A9u, 0x9805u, 0x9816u,
    0x9819u, 0x9825u, 0x9841u, 0x9846u, 0x9850u, 0x9852u, 0x9855u, 0x9856u, 0x985Au, 0x9864u, 0x9865u, 0x9885u,
    0x9891u, 0x9896u, 0x9899u, 0x98A5u, 0x9904u, 0x9906u, 0x9909u, 0x9910u, 0x9912u, 0x9915u, 0x9918u, 0x991Au,
    0x9920u, 0x9921u, 0x9924u, 0x9926u, 0x9940u, 0x9942u, 0x9945u, 0x9948u, 0x994Au, 0x9951u, 0x9954u, 0x9955u,
    0x9956u, 0x9959u, 0x9962u, 0x9965u, 0x9966u, 0x996Au, 0x9981u, 0x9984u, 0x9990u, 0x9992u, 0x9995u, 0x999Au,
    0x99A1u, 0x99A6u, 0x9A05u, 0x9A15u, 0x9A25u, 0x9A44u, 0x9A46u, 0x9A49u, 0x9A50u, 0x9A55u, 0x9A58u, 0x9A61u,
    0x9A85u, 0x9A91u, 0x9A94u, 0x9A95u, 0x9A96u, 0xA000u, 0xA002u, 0xA008u, 0xA00Au, 0xA015u, 0xA020u, 0xA022u,
    0xA028u, 0xA02Au, 0xA045u, 0xA051u, 0xA054u, 0xA056u, 0xA059u, 0xA080u, 0xA082u, 0xA088u, 0xA08Au, 0xA095u,
    0xA0A0u, 0xA0A2u, 0xA0A8u, 0xA0AAu, 0xA105u, 0xA109u, 0xA111u, 0xA114u, 0xA116u, 0xA119u, 0xA11Au, 0xA146u,
    0xA149u, 0xA151u, 0xA155u, 0xA158u, 0xA15Au, 0xA161u, 0xA164u, 0xA185u, 0xA190u, 0xA192u, 0xA196u, 0xA199u,
    0xA202u, 0xA208u, 0xA20Au, 0xA210u, 0xA219u, 0xA222u, 0xA228u, 0xA22Au, 0xA245u, 0xA251u, 0xA256u, 0xA259u,
    0xA265u, 0xA280u, 0xA282u, 0xA288u, 0xA28Au, 0xA295u, 0xA2A0u, 0xA2A2u, 0xA2A8u, 0xA2AAu, 0xA419u, 0xA425u,
    0xA441u, 0xA444u, 0xA450u, 0xA454u, 0xA455u, 0xA458u, 0xA45Au, 0xA461u, 0xA465u, 0xA466u, 0xA468u, 0xA469u,
    0xA485u, 0xA506u, 0xA509u, 0xA510u, 0xA512u, 0xA515u, 0xA518u, 0xA526u, 0xA529u, 0xA542u, 0xA545u, 0xA551u,
    0xA554u, 0xA555u, 0xA556u, 0xA559u, 0xA565u, 0xA56Au, 0xA581u, 0xA584u, 0xA585u, 0xA586u, 0xA589u, 0xA592u,
    0xA595u, 0xA598u, 0xA605u, 0xA611u, 0xA616u, 0xA61Au, 0xA621u, 0xA625u, 0xA644u, 0xA646u, 0xA64Au, 0xA652u,
    0xA655u, 0xA656u, 0xA658u, 0xA660u, 0xA662u, 0xA686u, 0xA690u, 0xA695u, 0xA696u, 0xA699u, 0xA6A1u, 0xA6A4u,
    0xA6A6u, 0xA800u, 0xA802u, 0xA808u, 0xA80Au, 0xA820u, 0xA822u, 0xA828u, 0xA82Au, 0xA851u, 0xA854u, 0xA856u,
    0xA859u, 0xA880u, 0xA882u, 0xA888u, 0xA88Au, 0xA895u, 0xA8A0u, 0xA8A2u, 0xA8A8u, 0xA8AAu, 0xA905u, 0xA914u,
    0xA919u, 0xA921u, 0xA925u, 0xA941u, 0xA950u, 0xA955u, 0xA95Au, 0xA961u, 0xA966u, 0xA969u, 0xA990u, 0xA996u,
    0xAA00u, 0xAA02u, 0xAA08u, 0xAA0Au, 0xAA20u, 0xAA22u, 0xAA28u, 0xAA2Au, 0xAA51u, 0xAA54u, 0xAA56u, 0xAA80u,
    0xAA82u, 0xAA88u, 0xAA8Au, 0xAA95u, 0xAAA0u, 0xAAA2u, 0xAAA8u, 0xAAAAu,
};
#endif

} // namespace valinor::engine::kernels::device::iq_dev
