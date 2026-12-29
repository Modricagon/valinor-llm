#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ3K {
    static constexpr QuantId  kQuantId      = QuantId::Q3_K;
    static constexpr uint32_t kHeaderBytes  = 512u;
    static constexpr uint32_t kQlOffset     = 512u;
    static constexpr uint32_t kQhOffset     = 512u + 2048u;
    static constexpr uint32_t kPayloadBytes = 3072u;
    static constexpr uint32_t kTileBytes    = 3584u;

    struct TileHeader {
        float d;
        uint4 scales_u4; // 16 x uint8_t unbiased 6-bit scales (subtract 32 when used)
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
        h.scales_u4.x = (w0 & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4u);
        h.scales_u4.y = (w1 & 0x0F0F0F0Fu) | (((w2 >> 2u) & 0x03030303u) << 4u);
        h.scales_u4.z = ((w0 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 4u) & 0x03030303u) << 4u);
        h.scales_u4.w = ((w1 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 6u) & 0x03030303u) << 4u);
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
        uint32_t w = h.scales_u4.x;
        if (word_idx == 1u) {
            w = h.scales_u4.y;
        } else if (word_idx == 2u) {
            w = h.scales_u4.z;
        } else if (word_idx == 3u) {
            w = h.scales_u4.w;
        }
        const int32_t sc = static_cast<int32_t>((w >> (byte_idx * 8u)) & 0x3Fu) - 32;
        return h.d * static_cast<float>(sc);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* ql_slab = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        c.ql  = ql_slab[sb * 32u + lane];
        c.qh  = qh_slab[sb * 32u + lane];
        c.ds0 = get_sb16_scale(h, sb * 2u);
        c.ds1 = get_sb16_scale(h, sb * 2u + 1u);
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
        c.ql  = load_u2_nt_dev(ql_slab + sb * 32u + lane);
        c.qh  = load_u32_nt_dev(qh_slab + sb * 32u + lane);
        c.ds0 = get_sb16_scale(h, sb * 2u);
        c.ds1 = get_sb16_scale(h, sb * 2u + 1u);
        return c;
    }

    __device__ static __forceinline__ void decode_16_q3_f16(
        uint32_t ql_w,
        uint32_t qh_16,
        float ds,
        _Float16 out[16]) {
        decode_u16_3bit_8_f16(ql_w & 0xFFFFu, qh_16 & 0xFFu, ds, out);
        decode_u16_3bit_8_f16(ql_w >> 16u, (qh_16 >> 8u) & 0xFFu, ds, out + 8u);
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
};

} // namespace valinor::engine::kernels::device
