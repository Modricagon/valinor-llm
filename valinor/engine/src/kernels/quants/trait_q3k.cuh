#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
// 256-byte (4 L0 cache lines, 0.8% of RDNA 3 32 KiB L0 Vector Cache!) packed Half2 pair LUT for Q3_K:
// idx = (ql4) | (qh2 << 4) -> Half2(q0 - 4, q1 - 4). Eliminates 48 VALU ops per 16 weights!
alignas(64) static __device__ __constant__ uint32_t kDevQ3PairF16[64] = {
    0xC400C400u, 0xC400C200u, 0xC400C000u, 0xC400BC00u, 0xC200C400u, 0xC200C200u, 0xC200C000u, 0xC200BC00u,
    0xC000C400u, 0xC000C200u, 0xC000C000u, 0xC000BC00u, 0xBC00C400u, 0xBC00C200u, 0xBC00C000u, 0xBC00BC00u,
    0xC4000000u, 0xC4003C00u, 0xC4004000u, 0xC4004200u, 0xC2000000u, 0xC2003C00u, 0xC2004000u, 0xC2004200u,
    0xC0000000u, 0xC0003C00u, 0xC0004000u, 0xC0004200u, 0xBC000000u, 0xBC003C00u, 0xBC004000u, 0xBC004200u,
    0x0000C400u, 0x0000C200u, 0x0000C000u, 0x0000BC00u, 0x3C00C400u, 0x3C00C200u, 0x3C00C000u, 0x3C00BC00u,
    0x4000C400u, 0x4000C200u, 0x4000C000u, 0x4000BC00u, 0x4200C400u, 0x4200C200u, 0x4200C000u, 0x4200BC00u,
    0x00000000u, 0x00003C00u, 0x00004000u, 0x00004200u, 0x3C000000u, 0x3C003C00u, 0x3C004000u, 0x3C004200u,
    0x40000000u, 0x40003C00u, 0x40004000u, 0x40004200u, 0x42000000u, 0x42003C00u, 0x42004000u, 0x42004200u,
};
#endif

struct TraitQ3K {
    static constexpr QuantId  kQuantId          = QuantId::Q3_K;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kQlOffset         = 512u;
    static constexpr uint32_t kQhOffset         = 512u + 2048u;
    static constexpr uint32_t kPayloadBytes     = 3072u;
    static constexpr uint32_t kTileBytes        = 3584u;
    static constexpr uint32_t kLutBytes         = 256u;
    static constexpr bool     kLdsLutGfx11Only  = true;
    static constexpr bool     kNoLdsLutSwiglu   = true;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d;
        uint32_t s0, s1, s2, s3; // 16 x uint8_t unbiased 6-bit scales (4B aligned -> 20B total, unlocks shared-X SwiGLU!)
    };

    struct Chunk32 {
        uint2    ql;
        uint32_t qh;
        float    ds0;
        float    ds1;
    };

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        h.d = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        const uint32_t w0 = raw.y;
        const uint32_t w1 = raw.z;
        const uint32_t w2 = raw.w;
        h.s0 = (w0 & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4u);
        h.s1 = (w1 & 0x0F0F0F0Fu) | (((w2 >> 2u) & 0x03030303u) << 4u);
        h.s2 = ((w0 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 4u) & 0x03030303u) << 4u);
        h.s3 = ((w1 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 6u) & 0x03030303u) << 4u);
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
        return unpack_header(load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane));
    }

    __device__ static __forceinline__ float get_sb16_scale(
        const TileHeader& h,
        uint32_t sb16) {
        const uint32_t word_idx = sb16 >> 2u;
        const uint32_t byte_idx = sb16 & 3u;
        uint32_t w = h.s0;
        if (word_idx == 1u) {
            w = h.s1;
        } else if (word_idx == 2u) {
            w = h.s2;
        } else if (word_idx == 3u) {
            w = h.s3;
        }
        const int32_t sc = static_cast<int32_t>((w >> (byte_idx * 8u)) & 0x3Fu) - 32;
        return h.d * static_cast<float>(sc);
    }

    __device__ static __forceinline__ float2 get_sb_scales_pair(
        const TileHeader& h,
        uint32_t sb) {
        // Explicit 2-level bit-select prevents AMDGPU LLVM from lowering {s0..s3}[sb>>1] to private scratch.
        const uint32_t w01 = ((sb & 2u) != 0u) ? h.s1 : h.s0;
        const uint32_t w23 = ((sb & 2u) != 0u) ? h.s3 : h.s2;
        const uint32_t w   = ((sb & 4u) != 0u) ? w23  : w01;
        const uint32_t p16 = w >> ((sb & 1u) * 16u);
        return make_float2(
            h.d * static_cast<float>(static_cast<int32_t>(p16 & 0x3Fu) - 32),
            h.d * static_cast<float>(static_cast<int32_t>((p16 >> 8u) & 0x3Fu) - 32));
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* ql_slab = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const float2 ds     = get_sb_scales_pair(h, sb);
        c.ql  = ql_slab[sb * 32u + lane];
        c.qh  = qh_slab[sb * 32u + lane];
        c.ds0 = ds.x;
        c.ds1 = ds.y;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* ql_slab = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const float2 ds     = get_sb_scales_pair(h, sb);
        c.ql  = load_u2_nt_dev(ql_slab + sb * 32u + lane);
        c.qh  = load_u32_nt_dev(qh_slab + sb * 32u + lane);
        c.ds0 = ds.x;
        c.ds1 = ds.y;
        return c;
    }

    __device__ static __forceinline__ void decode_16_q3_f16(
        uint32_t ql_w,
        uint32_t qh_16,
        float ds,
        _Float16 out[16]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        const uint32_t qh_sh = qh_16 << 4u;
        uint32_t p[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t idx = ((ql_w >> (4u * j)) & 0x0Fu) | ((qh_sh >> (2u * j)) & 0x30u);
            p[j] = kDevQ3PairF16[idx];
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const Half2 h2 = bits_to_half2(p[j]);
            out[2u * j + 0u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[0]), ds, 0.0f));
            out[2u * j + 1u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[1]), ds, 0.0f));
        }
#else
        decode_u16_3bit_8_f16(ql_w & 0xFFFFu, qh_16 & 0xFFu, ds, out);
        decode_u16_3bit_8_f16(ql_w >> 16u, (qh_16 >> 8u) & 0xFFu, ds, out + 8u);
#endif
    }

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        for (uint32_t i = tid; i < 64u; i += n_threads) {
            lds_lut[i] = kDevQ3PairF16[i];
        }
#else
        (void)lds_lut;
        (void)tid;
        (void)n_threads;
#endif
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        const uint32_t ql_w  = (half_idx == 0u) ? c.ql.x : c.ql.y;
        const uint32_t qh_16 = c.qh >> (half_idx * 16u);
        const float    ds    = (half_idx == 0u) ? c.ds0 : c.ds1;
        const uint32_t qh_sh = qh_16 << 4u;
        uint32_t p[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t idx = ((ql_w >> (4u * j)) & 0x0Fu) | ((qh_sh >> (2u * j)) & 0x30u);
            p[j] = lds_lut[idx];
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const Half2 h2 = bits_to_half2(p[j]);
            out[2u * j + 0u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[0]), ds, 0.0f));
            out[2u * j + 1u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[1]), ds, 0.0f));
        }
#else
        (void)lds_lut;
        decode_half16_f16(c, half_idx, out);
#endif
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t ql_w  = (half_idx == 0u) ? c.ql.x : c.ql.y;
        const uint32_t qh_16 = c.qh >> (half_idx * 16u);
        const float    ds    = (half_idx == 0u) ? c.ds0 : c.ds1;
        decode_16_q3_f16(ql_w, qh_16, ds, out);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* ql_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset);
        const auto* qh_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint32_t ql_w  = ql_u32[(sb * 32u + lane) * 2u + half_idx];
        const uint32_t qh_16 = qh_u32[sb * 32u + lane] >> (half_idx * 16u);
        const float    ds    = get_sb16_scale(h, chunk16);
        decode_16_q3_f16(ql_w, qh_16, ds, out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* ql_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset);
        const auto* qh_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint32_t ql_w  = ql_u32[(sb * 32u + lane) * 2u + half_idx];
        const uint32_t qh_16 = qh_u32[sb * 32u + lane] >> (half_idx * 16u);
        const float    ds    = get_sb16_scale(h, chunk16);
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint32_t lo = (ql_w >> (2u * i)) & 3u;
            const uint32_t hi = ((qh_16 >> i) & 1u) << 2u;
            const int32_t  q3 = static_cast<int32_t>(lo | hi) - 4;
            out[i] = static_cast<float>(q3) * ds;
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* ql_slab = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint2    ql = ql_slab[sb * 32u + lane];
            const uint32_t qh = qh_slab[sb * 32u + lane];
            const uint32_t ql_w[2] = {ql.x, ql.y};
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const float    ds    = get_sb16_scale(h, sb * 2u + half);
                const uint32_t w     = ql_w[half];
                const uint32_t hm16  = qh >> (half * 16u);
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + 8u, xv1);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const int32_t q0 = static_cast<int32_t>(((w >> (2u * i)) & 3u) |
                                                            (((hm16 >> i) & 1u) << 2u)) - 4;
                    const int32_t q1 = static_cast<int32_t>(((w >> (2u * (i + 8u))) & 3u) |
                                                            (((hm16 >> (i + 8u)) & 1u) << 2u)) - 4;
                    sum_qx = fmaf(static_cast<float>(q0), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(q1), xv1[i], sum_qx);
                }
                acc = fmaf(ds, sum_qx, acc);
            }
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
        h.d *= w_scale;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const uint32_t ql_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        return make_uint2(ql_w, qh_w);
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t qh_16 = raw.y >> ((chunk16 & 1u) * 16u);
        const float    ds    = get_sb16_scale(h, chunk16);
        _Float16 h16[16];
        decode_16_q3_f16(raw.x, qh_16, ds, h16);
        return pack_f16_16_to_fp8_gfx12(h16);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
