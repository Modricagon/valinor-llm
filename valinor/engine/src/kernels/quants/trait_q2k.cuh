#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ2K {
    static constexpr QuantId  kQuantId          = QuantId::Q2_K;
    static constexpr uint32_t kHeaderBytes      = 640u;
    static constexpr uint32_t kPayloadBytes     = 2048u;
    static constexpr uint32_t kTileBytes        = 2688u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d;
        float    neg_dmin;
        uint32_t s0, s1, s2, s3; // 16 x uint8_t (4B aligned -> 24B total, unlocks shared-X SwiGLU!)
    };

    struct Chunk32 {
        uint2 qs; // qs.x = cols 0..15 (16 x 2-bit), qs.y = cols 16..31 (16 x 2-bit)
        float ds0;
        float neg_dm0;
        float ds1;
        float neg_dm1;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        const uint32_t dm = reinterpret_cast<const uint32_t*>(tile_ptr)[lane];
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        h.neg_dmin = -u16_f16_to_f32(static_cast<uint16_t>(dm >> 16u));
        const uint4 su = reinterpret_cast<const uint4*>(tile_ptr + 128u)[lane];
        h.s0 = su.x; h.s1 = su.y; h.s2 = su.z; h.s3 = su.w;
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        const uint32_t dm = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr) + lane);
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        h.neg_dmin = -u16_f16_to_f32(static_cast<uint16_t>(dm >> 16u));
        const uint4 su = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr + 128u) + lane);
        h.s0 = su.x; h.s1 = su.y; h.s2 = su.z; h.s3 = su.w;
        return h;
    }

    __device__ static __forceinline__ void get_sb16_scale_min(
        const TileHeader& h,
        uint32_t sb16,
        float& ds,
        float& neg_dm) {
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
        const uint32_t sc_byte = (w >> (byte_idx * 8u)) & 0xFFu;
        ds     = h.d * static_cast<float>(sc_byte & 0x0Fu);
        neg_dm = h.neg_dmin * static_cast<float>(sc_byte >> 4u);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        c.qs = payload[sb * 32u + lane];
        get_sb16_scale_min(h, sb * 2u, c.ds0, c.neg_dm0);
        get_sb16_scale_min(h, sb * 2u + 1u, c.ds1, c.neg_dm1);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        c.qs = load_u2_nt_dev(payload + sb * 32u + lane);
        get_sb16_scale_min(h, sb * 2u, c.ds0, c.neg_dm0);
        get_sb16_scale_min(h, sb * 2u + 1u, c.ds1, c.neg_dm1);
        return c;
    }

    __device__ static __forceinline__ void decode_u32_16_f16(
        uint32_t w,
        float ds,
        float neg_dm,
        _Float16 out[16]) {
        decode_u16_2bit_8_f16(w & 0xFFFFu, ds, neg_dm, out);
        decode_u16_2bit_8_f16(w >> 16u, ds, neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w      = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const float    ds     = (half_idx == 0u) ? c.ds0 : c.ds1;
        const float    neg_dm = (half_idx == 0u) ? c.neg_dm0 : c.neg_dm1;
        decode_u32_16_f16(w, ds, neg_dm, out);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kHeaderBytes);
        const uint32_t w        = payload_u32[(sb * 32u + lane) * 2u + half_idx];
        float ds = 0.0f;
        float neg_dm = 0.0f;
        get_sb16_scale_min(h, chunk16, ds, neg_dm);
        decode_u32_16_f16(w, ds, neg_dm, out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kHeaderBytes);
        const uint32_t w        = payload_u32[(sb * 32u + lane) * 2u + half_idx];
        float ds = 0.0f;
        float neg_dm = 0.0f;
        get_sb16_scale_min(h, chunk16, ds, neg_dm);
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint32_t q = (w >> (2u * i)) & 3u;
            out[i] = fmaf(static_cast<float>(q), ds, neg_dm);
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint2 qs = payload[sb * 32u + lane];
            const uint32_t words[2] = {qs.x, qs.y};
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                float ds = 0.0f;
                float neg_dm = 0.0f;
                get_sb16_scale_min(h, sb * 2u + half, ds, neg_dm);
                const uint32_t w = words[half];
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + 8u, xv1);
                float sum_qx = 0.0f;
                float sum_x  = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float q0 = static_cast<float>((w >> (2u * i)) & 3u);
                    const float q1 = static_cast<float>((w >> (2u * (i + 8u))) & 3u);
                    sum_qx = fmaf(q0, xv0[i], sum_qx);
                    sum_x += xv0[i];
                    sum_qx = fmaf(q1, xv1[i], sum_qx);
                    sum_x += xv1[i];
                }
                acc = fmaf(ds, sum_qx, acc);
                acc = fmaf(neg_dm, sum_x, acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    struct RawHdrFp8 {
        uint32_t dm;
        uint4    su;
    };
    using Raw16Fp8 = uint32_t;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        RawHdrFp8 r{};
        r.dm = reinterpret_cast<const uint32_t*>(tile_ptr)[lane];
        r.su = reinterpret_cast<const uint4*>(tile_ptr + 128u)[lane];
        return r;
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.dm & 0xFFFFu)) * w_scale;
        h.neg_dmin = -u16_f16_to_f32(static_cast<uint16_t>(raw.dm >> 16u)) * w_scale;
        h.s0 = raw.su.x; h.s1 = raw.su.y; h.s2 = raw.su.z; h.s3 = raw.su.w;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        return reinterpret_cast<const uint32_t*>(tile_ptr + kHeaderBytes)[(sb * 32u + lane) * 2u + half_idx];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        float ds     = 0.0f;
        float neg_dm = 0.0f;
        get_sb16_scale_min(h, chunk16, ds, neg_dm);
        _Float16 h16[16];
        decode_u32_16_f16(raw, ds, neg_dm, h16);
        return pack_f16_16_to_fp8_gfx12(h16);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
