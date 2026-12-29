#pragma once

#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

template <QuantId Q>
struct TraitIQ3KSBase {
    static constexpr QuantId  kQuantId      = Q;
    static constexpr uint32_t kHeaderBytes  = 256u;
    static constexpr uint32_t kQlOffset     = 256u;
    static constexpr uint32_t kQhOffset     = 256u + 2048u;
    static constexpr uint32_t kPayloadBytes = 3072u;
    static constexpr uint32_t kTileBytes    = 3328u;

    struct TileHeader {
        float    d;
        uint32_t extra;  // low 8b = scale bit4, high 8b = shift flag per sb
        uint32_t scales; // 4 bytes: sb 0..3 in lo nibbles, sb 4..7 in hi nibbles
    };

    struct Chunk32 {
        uint2    ql;
        uint32_t qh;
        float    dl;
        uint32_t shift_flag;
        uint32_t lut_bits;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint2 raw = reinterpret_cast<const uint2*>(tile_ptr)[lane];
        TileHeader h{};
        h.d      = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.extra  = raw.x >> 16u;
        h.scales = raw.y;
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint2 raw = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr) + lane);
        TileHeader h{};
        h.d      = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.extra  = raw.x >> 16u;
        h.scales = raw.y;
        return h;
    }

    __device__ static __forceinline__ float get_sb_dl(const TileHeader& h, uint32_t sb) {
        const uint32_t lo4 = (h.scales >> ((sb & 3u) * 8u + 4u * (sb >> 2u))) & 0x0Fu;
        const uint32_t hi1 = ((h.extra >> sb) & 1u) << 4u;
        const int32_t  ls  = static_cast<int32_t>(lo4 | hi1) - 16;
        return h.d * static_cast<float>(ls);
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
        c.dl         = get_sb_dl(h, sb);
        c.shift_flag = (h.extra >> (8u + sb)) & 1u;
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
        c.dl         = get_sb_dl(h, sb);
        c.shift_flag = (h.extra >> (8u + sb)) & 1u;
        c.lut_bits   = iq_dev::iq3nl_lane_f16_bits(lane);
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t ql_w  = (half_idx == 0u) ? c.ql.x : c.ql.y;
        const uint32_t qh_16 = c.qh >> (half_idx * 16u);
        iq_dev::decode_iq3nl_shift_16_f16(ql_w, qh_16, c.dl, c.shift_flag, c.lut_bits, out);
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
        const float    dl       = get_sb_dl(h, sb);
        const uint32_t sh       = (h.extra >> (8u + sb)) & 1u;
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
        const float    dl       = get_sb_dl(h, sb);
        const uint32_t sh       = (h.extra >> (8u + sb)) & 1u;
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
            const float    dl = get_sb_dl(h, sb);
            const uint32_t sh = (h.extra >> (8u + sb)) & 1u;
            const uint32_t ql_w[2] = {ql.x, ql.y};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t w    = ql_w[half];
                const uint32_t hm16 = qh >> (half * 16u);
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + 8u, xv1);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const uint32_t q0 = ((w >> (2u * i)) & 3u) | (((hm16 >> i) & 1u) << 2u);
                    const uint32_t q1 = ((w >> (2u * (i + 8u))) & 3u) | (((hm16 >> (i + 8u)) & 1u) << 2u);
                    sum_qx = fmaf(static_cast<float>(iq_dev::iq3nl_val_dev(q0, sh)), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(iq_dev::iq3nl_val_dev(q1, sh)), xv1[i], sum_qx);
                }
            }
            acc = fmaf(dl, sum_qx, acc);
        }
        return acc;
    }
};

using TraitIQ3KS = TraitIQ3KSBase<QuantId::IQ3_KS>;

} // namespace valinor::engine::kernels::device
