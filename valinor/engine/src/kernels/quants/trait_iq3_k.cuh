#pragma once

#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ3K {
    static constexpr QuantId  kQuantId      = QuantId::IQ3_K;
    static constexpr uint32_t kHeaderBytes  = 512u;
    static constexpr uint32_t kQlOffset     = 512u;
    static constexpr uint32_t kQhOffset     = 512u + 2048u;
    static constexpr uint32_t kPayloadBytes = 3072u;
    static constexpr uint32_t kTileBytes    = 3584u;

    struct TileHeader {
        float    d;
        uint32_t extra_sh; // lo16 = extra (shift bits), hi16 = scales_h (sign bits)
        uint2    scales_l; // 8 bytes: scales_l[sb] lo4=half0, hi4=half1
    };

    struct Chunk32 {
        uint2    ql;
        uint32_t qh;
        float    dl0;
        float    dl1;
        uint32_t shift_pair; // bit 0 = shift0, bit 1 = shift1
        uint32_t lut_bits;
    };

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.extra_sh = (raw.x >> 16u) | ((raw.y & 0xFFFFu) << 16u);
        h.scales_l = make_uint2(raw.z, raw.w);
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

    __device__ static __forceinline__ float get_sb16_dl(const TileHeader& h, uint32_t sb16) {
        const uint32_t sb      = sb16 >> 1u;
        const uint32_t half    = sb16 & 1u;
        const uint32_t w       = (sb < 4u) ? h.scales_l.x : h.scales_l.y;
        const uint32_t sc_byte = (w >> ((sb & 3u) * 8u)) & 0xFFu;
        const uint32_t sc4     = (half == 0u) ? (sc_byte & 0x0Fu) : (sc_byte >> 4u);
        const uint32_t neg     = (h.extra_sh >> (16u + sb16)) & 1u;
        const int32_t  mag     = static_cast<int32_t>(2u * sc4 + 1u);
        return h.d * static_cast<float>(neg ? -mag : mag);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.ql         = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset)[idx];
        c.qh         = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        c.dl0        = get_sb16_dl(h, sb * 2u);
        c.dl1        = get_sb16_dl(h, sb * 2u + 1u);
        c.shift_pair = (h.extra_sh >> (sb * 2u)) & 3u;
        c.lut_bits   = iq_dev::iq3nl_lane_f16_bits(lane);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.ql         = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr + kQlOffset) + idx);
        c.qh         = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset) + idx);
        c.dl0        = get_sb16_dl(h, sb * 2u);
        c.dl1        = get_sb16_dl(h, sb * 2u + 1u);
        c.shift_pair = (h.extra_sh >> (sb * 2u)) & 3u;
        c.lut_bits   = iq_dev::iq3nl_lane_f16_bits(lane);
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t ql_w  = (half_idx == 0u) ? c.ql.x : c.ql.y;
        const uint32_t qh_16 = c.qh >> (half_idx * 16u);
        const float    dl    = (half_idx == 0u) ? c.dl0 : c.dl1;
        const uint32_t sh    = (c.shift_pair >> half_idx) & 1u;
        iq_dev::decode_iq3nl_shift_16_f16(ql_w, qh_16, dl, sh, c.lut_bits, out);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const uint32_t ql_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_16    = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx] >> (half_idx * 16u);
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra_sh >> chunk16) & 1u;
        const uint32_t lut_bits = iq_dev::iq3nl_lane_f16_bits(lane);
        iq_dev::decode_iq3nl_shift_16_f16(ql_w, qh_16, dl, sh, lut_bits, out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const uint32_t ql_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_16    = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx] >> (half_idx * 16u);
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra_sh >> chunk16) & 1u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint32_t q = ((ql_w >> (2u * i)) & 3u) | (((qh_16 >> i) & 1u) << 2u);
            out[i] = dl * static_cast<float>(iq_dev::iq3nl_val_dev(q, sh));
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
                const uint32_t sb16 = sb * 2u + half;
                const float    dl   = get_sb16_dl(h, sb16);
                const uint32_t sh   = (h.extra_sh >> sb16) & 1u;
                const uint32_t w    = ql_w[half];
                const uint32_t hm16 = qh >> (half * 16u);
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + 8u, xv1);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const uint32_t q0 = ((w >> (2u * i)) & 3u) | (((hm16 >> i) & 1u) << 2u);
                    const uint32_t q1 = ((w >> (2u * (i + 8u))) & 3u) | (((hm16 >> (i + 8u)) & 1u) << 2u);
                    sum_qx = fmaf(static_cast<float>(iq_dev::iq3nl_val_dev(q0, sh)), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(iq_dev::iq3nl_val_dev(q1, sh)), xv1[i], sum_qx);
                }
                acc = fmaf(dl, sum_qx, acc);
            }
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
