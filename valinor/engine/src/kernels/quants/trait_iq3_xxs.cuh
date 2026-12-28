#pragma once

#define VALINOR_NEED_IQ3XXS_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ3XXS {
    static constexpr QuantId  kQuantId      = QuantId::IQ3_XXS;
    static constexpr uint32_t kHeaderBytes  = 128u;
    static constexpr uint32_t kQsOffset     = 128u;
    static constexpr uint32_t kAuxOffset    = 128u + 2048u;
    static constexpr uint32_t kPayloadBytes = 3072u;
    static constexpr uint32_t kTileBytes    = 3200u;

    struct TileHeader {
        float d;
    };

    struct Chunk32 {
        uint2    qs;    // 8 x uint8 grid indices (x: bytes 0..3, y: bytes 4..7)
        uint32_t aux32; // low 28b = 4 x 7b sign idx, top 4b = scale4
        float    db;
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
        c.qs    = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset)[idx];
        c.aux32 = reinterpret_cast<const uint32_t*>(tile_ptr + kAuxOffset)[idx];
        c.db    = h.d * (0.5f + static_cast<float>(c.aux32 >> 28u)) * 0.5f;
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t idx1,
        uint32_t idx2,
        uint32_t sign7,
        float db,
        _Float16* out8) {
        const uint32_t g1    = iq_dev::kDevGridIq3Xxs[idx1 & 0xFFu];
        const uint32_t g2    = iq_dev::kDevGridIq3Xxs[idx2 & 0xFFu];
        const uint32_t signs = iq_dev::ksigns_iq2xs_dev(sign7);
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float m1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
            const float m2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
            out8[j]      = static_cast<_Float16>(db * ((signs & (1u << j)) ? -m1 : m1));
            out8[j + 4u] = static_cast<_Float16>(db * ((signs & (1u << (j + 4u))) ? -m2 : m2));
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t qpair = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const uint32_t l0    = half_idx * 2u;
        const uint32_t l1    = l0 + 1u;
        decode_8_f16(qpair & 0xFFu, (qpair >> 8u) & 0xFFu, (c.aux32 >> (7u * l0)) & 0x7Fu, c.db, out);
        decode_8_f16((qpair >> 16u) & 0xFFu, (qpair >> 24u) & 0xFFu, (c.aux32 >> (7u * l1)) & 0x7Fu, c.db, out + 8u);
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
        const uint32_t qpair    = (half_idx == 0u) ? c.qs.x : c.qs.y;
        #pragma unroll
        for (uint32_t sub = 0; sub < 2u; ++sub) {
            const uint32_t l     = half_idx * 2u + sub;
            const uint32_t g1    = iq_dev::kDevGridIq3Xxs[(qpair >> (16u * sub)) & 0xFFu];
            const uint32_t g2    = iq_dev::kDevGridIq3Xxs[(qpair >> (16u * sub + 8u)) & 0xFFu];
            const uint32_t signs = iq_dev::ksigns_iq2xs_dev((c.aux32 >> (7u * l)) & 0x7Fu);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const float m1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
                const float m2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
                out[sub * 8u + j]      = c.db * ((signs & (1u << j)) ? -m1 : m1);
                out[sub * 8u + j + 4u] = c.db * ((signs & (1u << (j + 4u))) ? -m2 : m2);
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
        const auto* qs_slab  = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset);
        const auto* aux_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kAuxOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint2    qs    = qs_slab[idx];
            const uint32_t aux32 = aux_slab[idx];
            const float    db    = h.d * (0.5f + static_cast<float>(aux32 >> 28u)) * 0.5f;
            const uint32_t qp[2] = {qs.x, qs.y};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t qpair = qp[l >> 1u];
                const uint32_t sh    = (l & 1u) * 16u;
                const uint32_t g1    = iq_dev::kDevGridIq3Xxs[(qpair >> sh) & 0xFFu];
                const uint32_t g2    = iq_dev::kDevGridIq3Xxs[(qpair >> (sh + 8u)) & 0xFFu];
                const uint32_t signs = iq_dev::ksigns_iq2xs_dev((aux32 >> (7u * l)) & 0x7Fu);
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    const float m1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
                    const float m2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
                    sum_qx = fmaf((signs & (1u << j)) ? -m1 : m1, xv[j], sum_qx);
                    sum_qx = fmaf((signs & (1u << (j + 4u))) ? -m2 : m2, xv[j + 4u], sum_qx);
                }
            }
            acc = fmaf(db, sum_qx, acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
