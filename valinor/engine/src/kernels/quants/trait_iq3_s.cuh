#pragma once

#define VALINOR_NEED_IQ3S_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ3S {
    static constexpr QuantId  kQuantId      = QuantId::IQ3_S;
    static constexpr uint32_t kHeaderBytes  = 256u;
    static constexpr uint32_t kQsOffset     = 256u;
    static constexpr uint32_t kSignsOffset  = 256u + 2048u;
    static constexpr uint32_t kQhOffset     = 256u + 3072u;
    static constexpr uint32_t kPayloadBytes = 3328u;
    static constexpr uint32_t kTileBytes    = 3584u;

    struct TileHeader {
        float    d;
        uint32_t scales; // 8 x 4-bit scales packed in nibble order sb = 0..7
    };

    struct Chunk32 {
        uint2    qs;
        uint32_t signs;
        uint32_t qhb;
        float    db;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint2 raw = reinterpret_cast<const uint2*>(tile_ptr)[lane];
        TileHeader h{};
        __builtin_memcpy(&h.d, &raw.x, sizeof(float));
        h.scales = raw.y;
        return h;
    }

    __device__ static __forceinline__ float get_sb_db(const TileHeader& h, uint32_t sb) {
        const uint32_t sc4 = (h.scales >> (4u * sb)) & 0x0Fu;
        return h.d * static_cast<float>(1u + 2u * sc4);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs    = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset)[idx];
        c.signs = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset)[idx];
        c.qhb   = static_cast<uint32_t>(tile_ptr[kQhOffset + idx]);
        c.db    = get_sb_db(h, sb);
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t idx1,
        uint32_t idx2,
        uint32_t sign8,
        float db,
        _Float16* out8) {
        const uint32_t g1 = iq_dev::kDevGridIq3S[idx1 & 511u];
        const uint32_t g2 = iq_dev::kDevGridIq3S[idx2 & 511u];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float m1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
            const float m2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
            out8[j]      = static_cast<_Float16>(db * ((sign8 & (1u << j)) ? -m1 : m1));
            out8[j + 4u] = static_cast<_Float16>(db * ((sign8 & (1u << (j + 4u))) ? -m2 : m2));
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t qpair = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const uint32_t l0    = half_idx * 2u;
        const uint32_t l1    = l0 + 1u;
        const uint32_t i00   = (qpair & 0xFFu) | (((c.qhb >> (2u * l0)) & 1u) << 8u);
        const uint32_t i01   = ((qpair >> 8u) & 0xFFu) | (((c.qhb >> (2u * l0 + 1u)) & 1u) << 8u);
        const uint32_t i10   = ((qpair >> 16u) & 0xFFu) | (((c.qhb >> (2u * l1)) & 1u) << 8u);
        const uint32_t i11   = ((qpair >> 24u) & 0xFFu) | (((c.qhb >> (2u * l1 + 1u)) & 1u) << 8u);
        decode_8_f16(i00, i01, (c.signs >> (8u * l0)) & 0xFFu, c.db, out);
        decode_8_f16(i10, i11, (c.signs >> (8u * l1)) & 0xFFu, c.db, out + 8u);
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
            const uint32_t l  = half_idx * 2u + sub;
            const uint32_t i1 = ((qpair >> (16u * sub)) & 0xFFu) | (((c.qhb >> (2u * l)) & 1u) << 8u);
            const uint32_t i2 = ((qpair >> (16u * sub + 8u)) & 0xFFu) | (((c.qhb >> (2u * l + 1u)) & 1u) << 8u);
            const uint32_t g1 = iq_dev::kDevGridIq3S[i1];
            const uint32_t g2 = iq_dev::kDevGridIq3S[i2];
            const uint32_t s  = (c.signs >> (8u * l)) & 0xFFu;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const float m1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
                const float m2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
                out[sub * 8u + j]      = c.db * ((s & (1u << j)) ? -m1 : m1);
                out[sub * 8u + j + 4u] = c.db * ((s & (1u << (j + 4u))) ? -m2 : m2);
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
        const auto* qs_slab    = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset);
        const auto* signs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset);
        const auto* qh_slab    = tile_ptr + kQhOffset;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint2    qs    = qs_slab[idx];
            const uint32_t signs = signs_slab[idx];
            const uint32_t qhb   = static_cast<uint32_t>(qh_slab[idx]);
            const float    db    = get_sb_db(h, sb);
            const uint32_t qp[2] = {qs.x, qs.y};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t qpair = qp[l >> 1u];
                const uint32_t sh    = (l & 1u) * 16u;
                const uint32_t i1    = ((qpair >> sh) & 0xFFu) | (((qhb >> (2u * l)) & 1u) << 8u);
                const uint32_t i2    = ((qpair >> (sh + 8u)) & 0xFFu) | (((qhb >> (2u * l + 1u)) & 1u) << 8u);
                const uint32_t g1    = iq_dev::kDevGridIq3S[i1];
                const uint32_t g2    = iq_dev::kDevGridIq3S[i2];
                const uint32_t s     = (signs >> (8u * l)) & 0xFFu;
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    const float m1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
                    const float m2 = static_cast<float>((g2 >> (8u * j)) & 0xFFu);
                    sum_qx = fmaf((s & (1u << j)) ? -m1 : m1, xv[j], sum_qx);
                    sum_qx = fmaf((s & (1u << (j + 4u))) ? -m2 : m2, xv[j + 4u], sum_qx);
                }
            }
            acc = fmaf(db, sum_qx, acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
