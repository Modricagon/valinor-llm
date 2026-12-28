#pragma once

#define VALINOR_NEED_IQ2S_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ2S {
    static constexpr QuantId  kQuantId      = QuantId::IQ2_S;
    static constexpr uint32_t kHeaderBytes  = 384u;
    static constexpr uint32_t kQsLoOffset   = 384u;
    static constexpr uint32_t kSignsOffset  = 384u + 1024u;
    static constexpr uint32_t kQhOffset     = 384u + 2048u;
    static constexpr uint32_t kPayloadBytes = 2304u;
    static constexpr uint32_t kTileBytes    = 2688u;

    struct TileHeader {
        float d;
        uint2 scales;
    };

    struct Chunk32 {
        uint32_t qs_lo;
        uint32_t signs;
        uint32_t qhb;
        float    db0;
        float    db1;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d      = reinterpret_cast<const float*>(tile_ptr)[lane];
        h.scales = reinterpret_cast<const uint2*>(tile_ptr + 128u)[lane];
        return h;
    }

    __device__ static __forceinline__ uint32_t get_scale_byte(const TileHeader& h, uint32_t sb) {
        const uint32_t w = (sb < 4u) ? h.scales.x : h.scales.y;
        return (w >> ((sb & 3u) * 8u)) & 0xFFu;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs_lo = reinterpret_cast<const uint32_t*>(tile_ptr + kQsLoOffset)[idx];
        c.signs = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset)[idx];
        c.qhb   = static_cast<uint32_t>(tile_ptr[kQhOffset + idx]);
        const uint32_t sc = get_scale_byte(h, sb);
        c.db0 = h.d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
        c.db1 = h.d * (0.5f + static_cast<float>(sc >> 4u)) * 0.25f;
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t grid_idx,
        uint32_t sign8,
        float db,
        _Float16* out8) {
        const uint64_t g = iq_dev::kDevGridIq2S[grid_idx & 1023u];
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
            const float val = db * ((sign8 & (1u << j)) ? -mag : mag);
            out8[j] = static_cast<_Float16>(val);
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const float    db = (half_idx == 0u) ? c.db0 : c.db1;
        const uint32_t l0 = half_idx * 2u;
        const uint32_t l1 = l0 + 1u;
        const uint32_t i0 = ((c.qs_lo >> (8u * l0)) & 0xFFu) | (((c.qhb >> (2u * l0)) & 3u) << 8u);
        const uint32_t i1 = ((c.qs_lo >> (8u * l1)) & 0xFFu) | (((c.qhb >> (2u * l1)) & 3u) << 8u);
        decode_8_f16(i0, (c.signs >> (8u * l0)) & 0xFFu, db, out);
        decode_8_f16(i1, (c.signs >> (8u * l1)) & 0xFFu, db, out + 8u);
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
        const float    db       = (half_idx == 0u) ? c.db0 : c.db1;
        #pragma unroll
        for (uint32_t sub = 0; sub < 2u; ++sub) {
            const uint32_t l   = half_idx * 2u + sub;
            const uint32_t idx = ((c.qs_lo >> (8u * l)) & 0xFFu) | (((c.qhb >> (2u * l)) & 3u) << 8u);
            const uint64_t g   = iq_dev::kDevGridIq2S[idx];
            const uint32_t s   = (c.signs >> (8u * l)) & 0xFFu;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                out[sub * 8u + j] = db * ((s & (1u << j)) ? -mag : mag);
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
        const auto* qs_lo_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQsLoOffset);
        const auto* signs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset);
        const auto* qh_slab    = tile_ptr + kQhOffset;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint32_t qs_lo = qs_lo_slab[idx];
            const uint32_t signs = signs_slab[idx];
            const uint32_t qhb   = static_cast<uint32_t>(qh_slab[idx]);
            const uint32_t sc    = get_scale_byte(h, sb);
            const float    dbs[2] = {
                h.d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f,
                h.d * (0.5f + static_cast<float>(sc >> 4u)) * 0.25f,
            };
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    const uint32_t l = half * 2u + sub;
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                    const uint32_t gi = ((qs_lo >> (8u * l)) & 0xFFu) | (((qhb >> (2u * l)) & 3u) << 8u);
                    const uint64_t g  = iq_dev::kDevGridIq2S[gi];
                    const uint32_t s  = (signs >> (8u * l)) & 0xFFu;
                    #pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                        const float w   = (s & (1u << j)) ? -mag : mag;
                        sum_qx = fmaf(w, xv[j], sum_qx);
                    }
                }
                acc = fmaf(dbs[half], sum_qx, acc);
            }
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
