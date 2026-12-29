#pragma once

#define VALINOR_NEED_IQ1S_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ1S {
    static constexpr QuantId  kQuantId      = QuantId::IQ1_S;
    static constexpr uint32_t kHeaderBytes  = 128u;
    static constexpr uint32_t kQsOffset     = 128u;
    static constexpr uint32_t kQhOffset     = 128u + 1024u;
    static constexpr uint32_t kPayloadBytes = 1536u;
    static constexpr uint32_t kTileBytes    = 1664u;

    struct TileHeader {
        float d;
    };

    struct Chunk32 {
        uint32_t qs4;
        uint32_t qh16;
        float    dl;
        float    delta;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d = reinterpret_cast<const float*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs4   = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset)[idx];
        c.qh16  = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset)[idx]);
        c.dl    = h.d * static_cast<float>(2u * ((c.qh16 >> 12u) & 7u) + 1u);
        c.delta = (c.qh16 & 0x8000u) ? -0.125f : 0.125f;
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t grid_idx,
        float dl,
        float delta,
        _Float16* out8) {
        const uint32_t packed   = static_cast<uint32_t>(iq_dev::kDevGridIq1S[grid_idx & 2047u]);
        const float    delta_m1 = delta - 1.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const float u = static_cast<float>((packed >> (2u * j)) & 3u);
            out8[j] = static_cast<_Float16>(dl * (u + delta_m1));
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t l0 = half_idx * 2u;
        const uint32_t l1 = l0 + 1u;
        const uint32_t i0 = ((c.qs4 >> (8u * l0)) & 0xFFu) | (((c.qh16 >> (3u * l0)) & 7u) << 8u);
        const uint32_t i1 = ((c.qs4 >> (8u * l1)) & 0xFFu) | (((c.qh16 >> (3u * l1)) & 7u) << 8u);
        decode_8_f16(i0, c.dl, c.delta, out);
        decode_8_f16(i1, c.dl, c.delta, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const Chunk32 c = load_chunk32(tile_ptr, h, lane, chunk16 >> 1u);
        decode_half16_f16(c, chunk16 & 1u, out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const Chunk32  c        = load_chunk32(tile_ptr, h, lane, chunk16 >> 1u);
        const uint32_t half_idx = chunk16 & 1u;
        const float    delta_m1 = c.delta - 1.0f;
        #pragma unroll
        for (uint32_t sub = 0; sub < 2u; ++sub) {
            const uint32_t l      = half_idx * 2u + sub;
            const uint32_t gi     = ((c.qs4 >> (8u * l)) & 0xFFu) | (((c.qh16 >> (3u * l)) & 7u) << 8u);
            const uint32_t packed = static_cast<uint32_t>(iq_dev::kDevGridIq1S[gi]);
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const float u = static_cast<float>((packed >> (2u * j)) & 3u);
                out[sub * 8u + j] = c.dl * (u + delta_m1);
            }
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* qs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint32_t qs4   = qs_slab[idx];
            const uint32_t qh16  = static_cast<uint32_t>(qh_slab[idx]);
            const float    dl    = h.d * static_cast<float>(2u * ((qh16 >> 12u) & 7u) + 1u);
            const float    dm1   = (qh16 & 0x8000u) ? -1.125f : -0.875f;
            float sum_ux = 0.0f;
            float sum_x  = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t gi     = ((qs4 >> (8u * l)) & 0xFFu) | (((qh16 >> (3u * l)) & 7u) << 8u);
                const uint32_t packed = static_cast<uint32_t>(iq_dev::kDevGridIq1S[gi]);
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    const float u = static_cast<float>((packed >> (2u * j)) & 3u);
                    sum_ux = fmaf(u, xv[j], sum_ux);
                    sum_x += xv[j];
                }
            }
            acc = fmaf(dl, fmaf(dm1, sum_x, sum_ux), acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
