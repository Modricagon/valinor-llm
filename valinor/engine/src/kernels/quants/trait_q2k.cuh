#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ2K {
    static constexpr QuantId  kQuantId      = QuantId::Q2_K;
    static constexpr uint32_t kHeaderBytes  = 640u;
    static constexpr uint32_t kPayloadBytes = 2048u;
    static constexpr uint32_t kTileBytes    = 2688u;

    struct TileHeader {
        float d;
        float neg_dmin;
        uint4 scales_u4; // 16 x uint8_t: low4 = sc, high4 = m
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
        h.d         = u16_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        h.neg_dmin  = -u16_f16_to_f32(static_cast<uint16_t>(dm >> 16u));
        h.scales_u4 = reinterpret_cast<const uint4*>(tile_ptr + 128u)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        const uint32_t dm = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr) + lane);
        h.d         = u16_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        h.neg_dmin  = -u16_f16_to_f32(static_cast<uint16_t>(dm >> 16u));
        h.scales_u4 = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr + 128u) + lane);
        return h;
    }

    __device__ static __forceinline__ void get_sb16_scale_min(
        const TileHeader& h,
        uint32_t sb16,
        float& ds,
        float& neg_dm) {
        const uint32_t word_idx = sb16 >> 2u;
        const uint32_t byte_idx = sb16 & 3u;
        uint32_t w = h.scales_u4.x;
        if (word_idx == 1u) {
            w = h.scales_u4.y;
        } else if (word_idx == 2u) {
            w = h.scales_u4.z;
        } else if (word_idx == 3u) {
            w = h.scales_u4.w;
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
};

} // namespace valinor::engine::kernels::device
