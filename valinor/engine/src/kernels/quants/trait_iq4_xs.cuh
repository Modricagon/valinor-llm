#pragma once

#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ4XS {
    static constexpr QuantId  kQuantId      = QuantId::IQ4_XS;
    static constexpr uint32_t kHeaderBytes  = 256u;
    static constexpr uint32_t kPayloadBytes = 4096u;
    static constexpr uint32_t kTileBytes    = 4352u;

    struct TileHeader {
        float    d;
        uint32_t scales_h; // 16-bit: 8 x 2-bit high scale bits
        uint32_t scales_l; // 32-bit: 8 x 4-bit low scale nibbles
    };

    struct Chunk32 {
        uint4    qs;
        float    dl;
        uint32_t lut_bits;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint2 raw = reinterpret_cast<const uint2*>(tile_ptr)[lane];
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.scales_h = raw.x >> 16u;
        h.scales_l = raw.y;
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint2 raw = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr) + lane);
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.scales_h = raw.x >> 16u;
        h.scales_l = raw.y;
        return h;
    }

    __device__ static __forceinline__ float get_sb_dl(const TileHeader& h, uint32_t sb) {
        const uint32_t lo4 = (h.scales_l >> (4u * sb)) & 0x0Fu;
        const uint32_t hi2 = ((h.scales_h >> (2u * sb)) & 3u) << 4u;
        return h.d * static_cast<float>(static_cast<int32_t>(lo4 | hi2) - 32);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs       = payload[sb * 32u + lane];
        c.dl       = get_sb_dl(h, sb);
        c.lut_bits = iq_dev::iq4nl_lane_f16_bits(lane);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs       = load_u4_nt_dev(payload + sb * 32u + lane);
        c.dl       = get_sb_dl(h, sb);
        c.lut_bits = iq_dev::iq4nl_lane_f16_bits(lane);
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        iq_dev::decode_iq4nl_u32_8_f16(w0, c.dl, c.lut_bits, out);
        iq_dev::decode_iq4nl_u32_8_f16(w1, c.dl, c.lut_bits, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2    q        = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        const float    dl       = get_sb_dl(h, sb);
        const uint32_t lut_bits = iq_dev::iq4nl_lane_f16_bits(lane);
        iq_dev::decode_iq4nl_u32_8_f16(q.x, dl, lut_bits, out);
        iq_dev::decode_iq4nl_u32_8_f16(q.y, dl, lut_bits, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2    q        = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        const float    dl       = get_sb_dl(h, sb);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i]      = static_cast<float>(iq_dev::iq4nl_val_dev((q.x >> (4u * i)) & 0x0Fu)) * dl;
            out[i + 8u] = static_cast<float>(iq_dev::iq4nl_val_dev((q.y >> (4u * i)) & 0x0Fu)) * dl;
        }
    }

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
            const float dl = get_sb_dl(h, sb);
            const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + w * 8u, xv);
                const uint32_t pack = words[w];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float qf = static_cast<float>(iq_dev::iq4nl_val_dev((pack >> (4u * i)) & 0x0Fu));
                    sum_qx = fmaf(qf, xv[i], sum_qx);
                }
            }
            acc = fmaf(dl, sum_qx, acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
