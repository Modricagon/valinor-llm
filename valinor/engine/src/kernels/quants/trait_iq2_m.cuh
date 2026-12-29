#pragma once

#define VALINOR_NEED_IQ2S_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ2M {
    static constexpr QuantId  kQuantId      = QuantId::IQ2_M;
    static constexpr uint32_t kHeaderBytes  = 512u;
    static constexpr uint32_t kQsLoOffset   = 512u;
    static constexpr uint32_t kSignsOffset  = 512u + 1024u;
    static constexpr uint32_t kQhOffset     = 512u + 2048u;
    static constexpr uint32_t kPayloadBytes = 2304u;
    static constexpr uint32_t kTileBytes    = 2816u;
    static constexpr uint32_t kLutBytes     = sizeof(iq_dev::kDevGridIq2S);

    struct TileHeader {
        float d;
        uint4 scales_u4; // 16 x uint8 unsigned 6-bit scales (0..63)
    };

    struct Chunk32 {
        uint32_t qs_lo;
        uint32_t signs;
        uint32_t qhb;
        float    db0;
        float    db1;
    };

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
        coop_load_lut_u4_lds(lds_lut, iq_dev::kDevGridIq2S, kLutBytes, tid, n_threads);
    }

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

    __device__ static __forceinline__ float get_sb16_db(const TileHeader& h, uint32_t sb16) {
        const uint32_t wi = sb16 >> 2u;
        const uint32_t bi = sb16 & 3u;
        uint32_t w = h.scales_u4.x;
        if (wi == 1u) {
            w = h.scales_u4.y;
        } else if (wi == 2u) {
            w = h.scales_u4.z;
        } else if (wi == 3u) {
            w = h.scales_u4.w;
        }
        const uint32_t sc6 = (w >> (bi * 8u)) & 0x3Fu;
        return h.d * (0.5f + static_cast<float>(sc6)) * 0.125f;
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
        c.db0   = get_sb16_db(h, sb * 2u);
        c.db1   = get_sb16_db(h, sb * 2u + 1u);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs_lo = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kQsLoOffset) + idx);
        c.signs = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset) + idx);
        c.qhb   = static_cast<uint32_t>(load_u8_nt_dev(tile_ptr + kQhOffset + idx));
        c.db0   = get_sb16_db(h, sb * 2u);
        c.db1   = get_sb16_db(h, sb * 2u + 1u);
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t grid_idx,
        uint32_t sign8,
        float db,
        _Float16* out8) {
        const uint64_t g = iq_dev::kDevGridIq2S[grid_idx & 1023u];
        decode_grid4_signed_f16(static_cast<uint32_t>(g), sign8 & 0x0Fu, db, out8);
        decode_grid4_signed_f16(static_cast<uint32_t>(g >> 32u), sign8 >> 4u, db, out8 + 4u);
    }

    __device__ static __forceinline__ void decode_8_f16_lds(
        uint32_t grid_idx,
        uint32_t sign8,
        float db,
        const uint32_t* __restrict__ lds_lut,
        _Float16* out8) {
        const uint2 g = reinterpret_cast<const uint2*>(lds_lut)[grid_idx & 1023u];
        decode_grid4_signed_f16(g.x, sign8 & 0x0Fu, db, out8);
        decode_grid4_signed_f16(g.y, sign8 >> 4u, db, out8 + 4u);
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

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const float    db = (half_idx == 0u) ? c.db0 : c.db1;
        const uint32_t l0 = half_idx * 2u;
        const uint32_t l1 = l0 + 1u;
        const uint32_t i0 = ((c.qs_lo >> (8u * l0)) & 0xFFu) | (((c.qhb >> (2u * l0)) & 3u) << 8u);
        const uint32_t i1 = ((c.qs_lo >> (8u * l1)) & 0xFFu) | (((c.qhb >> (2u * l1)) & 3u) << 8u);
        decode_8_f16_lds(i0, (c.signs >> (8u * l0)) & 0xFFu, db, lds_lut, out);
        decode_8_f16_lds(i1, (c.signs >> (8u * l1)) & 0xFFu, db, lds_lut, out + 8u);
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
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t l   = half_idx * 2u + sub;
            const uint32_t idx = ((c.qs_lo >> (8u * l)) & 0xFFu) | (((c.qhb >> (2u * l)) & 3u) << 8u);
            const uint64_t g   = iq_dev::kDevGridIq2S[idx];
            const uint32_t s   = (c.signs >> (8u * l)) & 0xFFu;
            decode_grid4_signed_f32(static_cast<uint32_t>(g), s & 0x0Fu, db, out + sub * 8u);
            decode_grid4_signed_f32(static_cast<uint32_t>(g >> 32u), s >> 4u, db, out + sub * 8u + 4u);
        }
    }

    __device__ static __forceinline__ float dot_tile_t1_lds(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base,
        const uint32_t* __restrict__ lds_lut) {
        const TileHeader h = load_header_nt(tile_ptr, lane);
        const auto* qs_lo_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQsLoOffset);
        const auto* signs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset);
        const auto* qh_slab    = tile_ptr + kQhOffset;
        const auto* lut_u2     = reinterpret_cast<const uint2*>(lds_lut);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint32_t qs_lo = load_u32_nt_dev(qs_lo_slab + idx);
            const uint32_t signs = load_u32_nt_dev(signs_slab + idx);
            const uint32_t qhb   = static_cast<uint32_t>(load_u8_nt_dev(qh_slab + idx));
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                const float db = get_sb16_db(h, sb * 2u + half);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t l = half * 2u + sub;
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                    const uint32_t gi = ((qs_lo >> (8u * l)) & 0xFFu) | (((qhb >> (2u * l)) & 3u) << 8u);
                    const uint2    g  = lut_u2[gi];
                    const uint32_t s  = (signs >> (8u * l)) & 0xFFu;
                    float w[8];
                    decode_grid4_signed_f32(g.x, s & 0x0Fu, 1.0f, w);
                    decode_grid4_signed_f32(g.y, s >> 4u, 1.0f, w + 4u);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        sum_qx = fmaf(w[j], xv[j], sum_qx);
                    }
                }
                acc = fmaf(db, sum_qx, acc);
            }
        }
        return acc;
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header_nt(tile_ptr, lane);
        const auto* qs_lo_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQsLoOffset);
        const auto* signs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset);
        const auto* qh_slab    = tile_ptr + kQhOffset;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint32_t qs_lo = load_u32_nt_dev(qs_lo_slab + idx);
            const uint32_t signs = load_u32_nt_dev(signs_slab + idx);
            const uint32_t qhb   = static_cast<uint32_t>(load_u8_nt_dev(qh_slab + idx));
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                const float db = get_sb16_db(h, sb * 2u + half);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t l = half * 2u + sub;
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                    const uint32_t gi = ((qs_lo >> (8u * l)) & 0xFFu) | (((qhb >> (2u * l)) & 3u) << 8u);
                    const uint64_t g  = iq_dev::kDevGridIq2S[gi];
                    const uint32_t s  = (signs >> (8u * l)) & 0xFFu;
                    float w[8];
                    decode_grid4_signed_f32(static_cast<uint32_t>(g), s & 0x0Fu, 1.0f, w);
                    decode_grid4_signed_f32(static_cast<uint32_t>(g >> 32u), s >> 4u, 1.0f, w + 4u);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        sum_qx = fmaf(w[j], xv[j], sum_qx);
                    }
                }
                acc = fmaf(db, sum_qx, acc);
            }
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
