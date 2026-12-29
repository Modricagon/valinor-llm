#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ4K {
    static constexpr QuantId  kQuantId          = QuantId::Q4_K;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kPayloadBytes     = 4096u;
    static constexpr uint32_t kTileBytes        = 4608u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d;
        float    neg_dmin;
        uint32_t sc_lo; // 4 x uint8 scales[0..3]
        uint32_t sc_hi; // 4 x uint8 scales[4..7]
        uint32_t m_lo;  // 4 x uint8 mins[0..3]
        uint32_t m_hi;  // 4 x uint8 mins[4..7]
    };

    using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));

    struct Chunk32 {
        uint4 qs;
        float ds;
        float neg_dm;
    };

    __device__ static __forceinline__ uint4 load_u4_nt(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
        const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *p;
#endif
    }

    __device__ static __forceinline__ uint4 load_raw_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return load_u4_nt(reinterpret_cast<const uint4*>(tile_ptr) + lane);
    }

    __device__ static __forceinline__ uint4 load_raw_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t sb) {
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        return load_u4_nt(payload + sb * 32u + lane);
    }

    __device__ static __forceinline__ Chunk32 make_chunk32(
        const uint4& qs,
        const TileHeader& h,
        uint32_t sb) {
        Chunk32 c{};
        c.qs = qs;
        get_sb_scale_min(h, sb, c.ds, c.neg_dm);
        return c;
    }

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.neg_dmin = -u16_f16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
        const uint32_t w1 = raw.y;
        const uint32_t w2 = raw.z;
        const uint32_t w3 = raw.w;
        h.sc_lo = w1 & 0x3F3F3F3Fu;
        h.m_lo  = w2 & 0x3F3F3F3Fu;
        h.sc_hi = (w3 & 0x0F0F0F0Fu) | ((w1 >> 2u) & 0x30303030u);
        h.m_hi  = ((w3 >> 4u) & 0x0F0F0F0Fu) | ((w2 >> 2u) & 0x30303030u);
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(reinterpret_cast<const uint4*>(tile_ptr)[lane]);
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(load_u4_nt(reinterpret_cast<const uint4*>(tile_ptr) + lane));
    }

    __device__ static __forceinline__ void get_sb_scale_min(
        const TileHeader& h,
        uint32_t sb,
        float& ds,
        float& neg_dm) {
        const uint32_t sc_word = (sb < 4u) ? h.sc_lo : h.sc_hi;
        const uint32_t m_word  = (sb < 4u) ? h.m_lo : h.m_hi;
        const uint32_t shift   = (sb & 3u) * 8u;
        const uint32_t sc      = (sc_word >> shift) & 0xFFu;
        const uint32_t mn      = (m_word >> shift) & 0xFFu;
        ds     = h.d * static_cast<float>(sc);
        neg_dm = h.neg_dmin * static_cast<float>(mn);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        Chunk32 c{};
        c.qs = payload[sb * 32u + lane];
        get_sb_scale_min(h, sb, c.ds, c.neg_dm);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        Chunk32 c{};
        c.qs = load_u4_nt(payload + sb * 32u + lane);
        get_sb_scale_min(h, sb, c.ds, c.neg_dm);
        return c;
    }

    struct Raw16 {
        uint2 q{};
    };

    __device__ static __forceinline__ Raw16 prefetch_raw_16(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        return Raw16{payload_u2[(sb * 32u + lane) * 2u + half_idx]};
    }

    // Bit-exact FP32-dequant -> packed FP16 conversion for 8 4-bit nibbles from one uint32_t.
    // On gfx11/gfx12: packs nibble pairs into exact IEEE-754 FP16 via v_and_or_b32 (0x64006400u),
    // extracts exact integer [0..15] pairs via v_pk_add_f16 / v_pk_fma_f16 (0.0 ULP error!),
    // then executes native FP32-precision v_fma_mixlo_f16 / v_fma_mixhi_f16(n, ds, neg_dm).
    // 100% bit-identical to scalar FP32 fmaf() (zero tolerance drift) while eliminating all
    // 8x v_bfe_u32 + 8x v_cvt_f32_u32 instructions!
    __device__ static __forceinline__ void decode_u32_8_f16(
        uint32_t w,
        float ds,
        float neg_dm,
        _Float16* out8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
        auto to_h2 = [](uint32_t bits) __attribute__((always_inline)) -> Half2 {
            Half2 h{};
            __builtin_memcpy(&h, &bits, 4u);
            return h;
        };
        const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
        const Half2 kDiv16   = {static_cast<_Float16>(0.0625f),  static_cast<_Float16>(0.0625f)};
        const Half2 kNeg64   = {static_cast<_Float16>(-64.0f),   static_cast<_Float16>(-64.0f)};
        const uint32_t w_hi  = w >> 8u;
        const Half2 n04 = to_h2((w    & 0x000F000Fu) | 0x64006400u) + kNeg1024;
        const Half2 n15 = __builtin_elementwise_fma(to_h2((w    & 0x00F000F0u) | 0x64006400u), kDiv16, kNeg64);
        const Half2 n26 = to_h2((w_hi & 0x000F000Fu) | 0x64006400u) + kNeg1024;
        const Half2 n37 = __builtin_elementwise_fma(to_h2((w_hi & 0x00F000F0u) | 0x64006400u), kDiv16, kNeg64);
        out8[0] = static_cast<_Float16>(fmaf(static_cast<float>(n04[0]), ds, neg_dm));
        out8[1] = static_cast<_Float16>(fmaf(static_cast<float>(n15[0]), ds, neg_dm));
        out8[2] = static_cast<_Float16>(fmaf(static_cast<float>(n26[0]), ds, neg_dm));
        out8[3] = static_cast<_Float16>(fmaf(static_cast<float>(n37[0]), ds, neg_dm));
        out8[4] = static_cast<_Float16>(fmaf(static_cast<float>(n04[1]), ds, neg_dm));
        out8[5] = static_cast<_Float16>(fmaf(static_cast<float>(n15[1]), ds, neg_dm));
        out8[6] = static_cast<_Float16>(fmaf(static_cast<float>(n26[1]), ds, neg_dm));
        out8[7] = static_cast<_Float16>(fmaf(static_cast<float>(n37[1]), ds, neg_dm));
#else
        const float v0 = fmaf(static_cast<float>(w & 0x0Fu), ds, neg_dm);
        const float v1 = fmaf(static_cast<float>((w >> 4u) & 0x0Fu), ds, neg_dm);
        const float v2 = fmaf(static_cast<float>((w >> 8u) & 0x0Fu), ds, neg_dm);
        const float v3 = fmaf(static_cast<float>((w >> 12u) & 0x0Fu), ds, neg_dm);
        const float v4 = fmaf(static_cast<float>((w >> 16u) & 0x0Fu), ds, neg_dm);
        const float v5 = fmaf(static_cast<float>((w >> 20u) & 0x0Fu), ds, neg_dm);
        const float v6 = fmaf(static_cast<float>((w >> 24u) & 0x0Fu), ds, neg_dm);
        const float v7 = fmaf(static_cast<float>((w >> 28u) & 0x0Fu), ds, neg_dm);
        out8[0] = static_cast<_Float16>(v0);
        out8[1] = static_cast<_Float16>(v1);
        out8[2] = static_cast<_Float16>(v2);
        out8[3] = static_cast<_Float16>(v3);
        out8[4] = static_cast<_Float16>(v4);
        out8[5] = static_cast<_Float16>(v5);
        out8[6] = static_cast<_Float16>(v6);
        out8[7] = static_cast<_Float16>(v7);
#endif
    }

    __device__ static __forceinline__ void decode_raw_16_f16(
        const Raw16& raw,
        const TileHeader& h,
        uint32_t chunk16,
        _Float16 out[16]) {
        float ds     = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, chunk16 >> 1u, ds, neg_dm);
        decode_u32_8_f16(raw.q.x, ds, neg_dm, out);
        decode_u32_8_f16(raw.q.y, ds, neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        decode_u32_8_f16(w0, c.ds, c.neg_dm, out);
        decode_u32_8_f16(w1, c.ds, c.neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2 = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2 q = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        float ds = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, sb, ds, neg_dm);
        decode_u32_8_f16(q.x, ds, neg_dm, out);
        decode_u32_8_f16(q.y, ds, neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2 = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2 q = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        float ds = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, sb, ds, neg_dm);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t q0 = (q.x >> (4u * i)) & 0x0Fu;
            const uint32_t q1 = (q.y >> (4u * i)) & 0x0Fu;
            out[i]      = fmaf(static_cast<float>(q0), ds, neg_dm);
            out[i + 8u] = fmaf(static_cast<float>(q1), ds, neg_dm);
        }
    }

    // Ultra-fast T=1 dot product across 256 cols using algebraic factorization:
    //   sum_i (ds * q_i + neg_dm) * x_i = ds * sum_i (q_i * x_i) + neg_dm * sum_i x_i
    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint4 qs = payload[sb * 32u + lane];
            float ds = 0.0f;
            float neg_dm = 0.0f;
            get_sb_scale_min(h, sb, ds, neg_dm);

            const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
            float sum_qx = 0.0f;
            float sum_x  = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + w * 8u, xv);
                const uint32_t pack = words[w];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float qf = static_cast<float>((pack >> (4u * i)) & 0x0Fu);
                    sum_qx = fmaf(qf, xv[i], sum_qx);
                    sum_x += xv[i];
                }
            }
            acc = fmaf(ds, sum_qx, acc);
            acc = fmaf(neg_dm, sum_x, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint4;
    using Raw16Fp8  = uint2;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint4*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h = unpack_header(raw);
        h.d        *= w_scale;
        h.neg_dmin *= w_scale;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        return payload_u2[(sb * 32u + lane) * 2u + half_idx];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        float ds     = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, chunk16 >> 1u, ds, neg_dm);
        const Half2 ds_h2  = {static_cast<_Float16>(ds),     static_cast<_Float16>(ds)};
        const Half2 ndm_h2 = {static_cast<_Float16>(neg_dm), static_cast<_Float16>(neg_dm)};
        auto to_h2 = [](uint32_t bits) __attribute__((always_inline)) -> Half2 {
            Half2 out{};
            __builtin_memcpy(&out, &bits, 4u);
            return out;
        };
        const Half2 kNeg1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
        const Half2 kDiv16   = {static_cast<_Float16>(0.0625f),  static_cast<_Float16>(0.0625f)};
        const Half2 kNeg64   = {static_cast<_Float16>(-64.0f),   static_cast<_Float16>(-64.0f)};

        auto pack8 = [&](uint32_t w) __attribute__((always_inline)) -> uint2 {
            const uint32_t w_hi = w >> 8u;
            const Half2 v04 = __builtin_elementwise_fma(
                to_h2((w & 0x000F000Fu) | 0x64006400u) + kNeg1024, ds_h2, ndm_h2);
            const Half2 v15 = __builtin_elementwise_fma(
                __builtin_elementwise_fma(to_h2((w & 0x00F000F0u) | 0x64006400u), kDiv16, kNeg64), ds_h2, ndm_h2);
            const Half2 v26 = __builtin_elementwise_fma(
                to_h2((w_hi & 0x000F000Fu) | 0x64006400u) + kNeg1024, ds_h2, ndm_h2);
            const Half2 v37 = __builtin_elementwise_fma(
                __builtin_elementwise_fma(to_h2((w_hi & 0x00F000F0u) | 0x64006400u), kDiv16, kNeg64), ds_h2, ndm_h2);
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            p0 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(v04[0]), static_cast<float>(v15[0]), p0);
            p0 = cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(v26[0]), static_cast<float>(v37[0]), p0);
            p1 = cvt_pk_fp8_f32_gfx12<false>(static_cast<float>(v04[1]), static_cast<float>(v15[1]), p1);
            p1 = cvt_pk_fp8_f32_gfx12<true>(static_cast<float>(v26[1]), static_cast<float>(v37[1]), p1);
            return make_uint2(p0, p1);
        };
        const uint2 lo = pack8(raw.x);
        const uint2 hi = pack8(raw.y);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
