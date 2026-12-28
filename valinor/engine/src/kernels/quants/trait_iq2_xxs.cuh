#pragma once

#define VALINOR_NEED_IQ2XXS_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ2XXS {
    static constexpr QuantId  kQuantId      = QuantId::IQ2_XXS;
    static constexpr uint32_t kHeaderBytes  = 128u;
    static constexpr uint32_t kPayloadBytes = 2048u;
    static constexpr uint32_t kTileBytes    = 2176u;

    struct TileHeader {
        float d;
    };

    struct Chunk32 {
        uint2 aux; // x = 4 x uint8 grid idx, y = 4 x 7b sign idx | (scale4 << 28)
        float db;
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
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        c.aux = payload[sb * 32u + lane];
        c.db  = h.d * (0.5f + static_cast<float>(c.aux.y >> 28u)) * 0.25f;
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t grid_idx,
        uint32_t sign7,
        float db,
        _Float16* out8) {
        const uint64_t g     = iq_dev::kDevGridIq2Xxs[grid_idx & 0xFFu];
        const uint32_t signs = iq_dev::ksigns_iq2xs_dev(sign7);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
            const float val = db * ((signs & (1u << j)) ? -mag : mag);
            out8[j] = static_cast<_Float16>(val);
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t l0 = half_idx * 2u;
        const uint32_t l1 = l0 + 1u;
        decode_8_f16((c.aux.x >> (8u * l0)) & 0xFFu, (c.aux.y >> (7u * l0)) & 0x7Fu, c.db, out);
        decode_8_f16((c.aux.x >> (8u * l1)) & 0xFFu, (c.aux.y >> (7u * l1)) & 0x7Fu, c.db, out + 8u);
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
        #pragma unroll
        for (uint32_t sub = 0; sub < 2u; ++sub) {
            const uint32_t l     = half_idx * 2u + sub;
            const uint64_t g     = iq_dev::kDevGridIq2Xxs[(c.aux.x >> (8u * l)) & 0xFFu];
            const uint32_t signs = iq_dev::ksigns_iq2xs_dev((c.aux.y >> (7u * l)) & 0x7Fu);
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                out[sub * 8u + j] = c.db * ((signs & (1u << j)) ? -mag : mag);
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
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint2 aux = payload[sb * 32u + lane];
            const float db  = h.d * (0.5f + static_cast<float>(aux.y >> 28u)) * 0.25f;
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint64_t g     = iq_dev::kDevGridIq2Xxs[(aux.x >> (8u * l)) & 0xFFu];
                const uint32_t signs = iq_dev::ksigns_iq2xs_dev((aux.y >> (7u * l)) & 0x7Fu);
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                    const float w   = (signs & (1u << j)) ? -mag : mag;
                    sum_qx = fmaf(w, xv[j], sum_qx);
                }
            }
            acc = fmaf(db, sum_qx, acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
