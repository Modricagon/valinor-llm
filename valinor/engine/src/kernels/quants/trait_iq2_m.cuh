#pragma once

#define VALINOR_NEED_IQ2S_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ2M {
    static constexpr QuantId  kQuantId          = QuantId::IQ2_M;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kQsLoOffset       = 512u;
    static constexpr uint32_t kSignsOffset      = 512u + 1024u;
    static constexpr uint32_t kQhOffset         = 512u + 2048u;
    static constexpr uint32_t kPayloadBytes     = 2304u;
    static constexpr uint32_t kTileBytes        = 2816u;
    static constexpr uint32_t kLutBytes         = sizeof(iq_dev::kDevGridIq2S) * 2u; // 16 KiB pre-decoded Half2 (0 extra LDS!)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d;
        uint32_t s0, s1, s2, s3; // 16 x uint8 unsigned 6-bit scales (4B aligned -> 20B total, unlocks shared-X SwiGLU!)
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
        coop_load_lut_u8_to_f16_lds(lds_lut, iq_dev::kDevGridIq2S, sizeof(iq_dev::kDevGridIq2S), 0.03125f, tid, n_threads);
    }

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        h.d = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        const uint32_t w0 = raw.y;
        const uint32_t w1 = raw.z;
        const uint32_t w2 = raw.w;
        h.s0 = (w0 & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4u);
        h.s1 = (w1 & 0x0F0F0F0Fu) | (((w2 >> 2u) & 0x03030303u) << 4u);
        h.s2 = ((w0 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 4u) & 0x03030303u) << 4u);
        h.s3 = ((w1 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 6u) & 0x03030303u) << 4u);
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
        uint32_t w = h.s0;
        if (wi == 1u) {
            w = h.s1;
        } else if (wi == 2u) {
            w = h.s2;
        } else if (wi == 3u) {
            w = h.s3;
        }
        const uint32_t sc6 = (w >> (bi * 8u)) & 0x3Fu;
        return h.d * (0.5f + static_cast<float>(sc6)) * 0.125f;
    }

    __device__ static __forceinline__ void get_sb_db_pair(
        const TileHeader& h,
        uint32_t sb,
        float& db0,
        float& db1) {
        const uint32_t wi  = sb >> 1u;
        const uint32_t w01 = (wi & 1u) ? h.s1 : h.s0;
        const uint32_t w23 = (wi & 1u) ? h.s3 : h.s2;
        const uint32_t w   = (wi & 2u) ? w23 : w01;
        const uint32_t sh  = (sb & 1u) * 16u;
        const uint32_t sc0 = (w >> sh) & 0x3Fu;
        const uint32_t sc1 = (w >> (sh + 8u)) & 0x3Fu;
        const float    d8  = h.d * 0.125f;
        db0 = d8 * (0.5f + static_cast<float>(sc0));
        db1 = d8 * (0.5f + static_cast<float>(sc1));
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
        get_sb_db_pair(h, sb, c.db0, c.db1);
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
        c.qhb   = static_cast<uint32_t>(tile_ptr[kQhOffset + idx]); // 256B slab: L1-cached (2 cache lines across 8 sbs)
        get_sb_db_pair(h, sb, c.db0, c.db1);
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
        const uint4 g = reinterpret_cast<const uint4*>(lds_lut)[grid_idx & 1023u];
        decode_half2_quad_signed_f16(g, sign8, db, out8);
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
        // Issue both L0-cached 64-bit codebook loads back-to-back before sign/scale decode!
        const uint64_t g0 = iq_dev::kDevGridIq2S[i0 & 1023u];
        const uint64_t g1 = iq_dev::kDevGridIq2S[i1 & 1023u];
        decode_grid8_signed_f16(static_cast<uint32_t>(g0), static_cast<uint32_t>(g0 >> 32u), (c.signs >> (8u * l0)) & 0xFFu, db, out);
        decode_grid8_signed_f16(static_cast<uint32_t>(g1), static_cast<uint32_t>(g1 >> 32u), (c.signs >> (8u * l1)) & 0xFFu, db, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const float    db  = (half_idx == 0u) ? c.db0 : c.db1;
        const uint32_t l0  = half_idx * 2u;
        const uint32_t l1  = l0 + 1u;
        const uint32_t i0  = ((c.qs_lo >> (8u * l0)) & 0xFFu) | (((c.qhb >> (2u * l0)) & 3u) << 8u);
        const uint32_t i1  = ((c.qs_lo >> (8u * l1)) & 0xFFu) | (((c.qhb >> (2u * l1)) & 3u) << 8u);
        const auto*    lut = reinterpret_cast<const uint4*>(lds_lut);
        const uint4    g0  = lut[i0 & 1023u];
        const uint4    g1  = lut[i1 & 1023u];
        decode_half2_quad_signed_f16(g0, (c.signs >> (8u * l0)) & 0xFFu, db, out);
        decode_half2_quad_signed_f16(g1, (c.signs >> (8u * l1)) & 0xFFu, db, out + 8u);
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
        const auto* lut_u4     = reinterpret_cast<const uint4*>(lds_lut);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint32_t qs_lo = load_u32_nt_dev(qs_lo_slab + idx);
            const uint32_t signs = load_u32_nt_dev(signs_slab + idx);
            const uint32_t qhb   = static_cast<uint32_t>(qh_slab[idx]);
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                const float db = get_sb16_db(h, sb * 2u + half) * 32.0f;
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t l = half * 2u + sub;
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                    const uint32_t gi = ((qs_lo >> (8u * l)) & 0xFFu) | (((qhb >> (2u * l)) & 3u) << 8u);
                    const uint4    g  = lut_u4[gi];
                    const uint32_t s  = (signs >> (8u * l)) & 0xFFu;
                    float w[8];
                    decode_half2_quad_signed_f32(g, s, w);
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
            const uint32_t qhb   = static_cast<uint32_t>(qh_slab[idx]);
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

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint4;
    struct Raw16Fp8 {
        uint32_t qs_lo;
        uint32_t signs;
        uint32_t qhb;
    };

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint4*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h = unpack_header(raw);
        h.d *= w_scale;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb  = chunk16 >> 1u;
        const uint32_t idx = sb * 32u + lane;
        Raw16Fp8 r{};
        r.qs_lo = reinterpret_cast<const uint32_t*>(tile_ptr + kQsLoOffset)[idx];
        r.signs = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset)[idx];
        r.qhb   = static_cast<uint32_t>(tile_ptr[kQhOffset + idx]);
        return r;
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t half_idx = chunk16 & 1u;
        const float    db       = get_sb16_db(h, chunk16);
        const uint32_t l0       = half_idx * 2u;
        const uint32_t l1       = l0 + 1u;
        const uint32_t i0       = ((raw.qs_lo >> (8u * l0)) & 0xFFu) | (((raw.qhb >> (2u * l0)) & 3u) << 8u);
        const uint32_t i1       = ((raw.qs_lo >> (8u * l1)) & 0xFFu) | (((raw.qhb >> (2u * l1)) & 3u) << 8u);
        const uint64_t g0       = iq_dev::kDevGridIq2S[i0];
        const uint64_t g1       = iq_dev::kDevGridIq2S[i1];
        const uint32_t s0       = (raw.signs >> (8u * l0)) & 0xFFu;
        const uint32_t s1       = (raw.signs >> (8u * l1)) & 0xFFu;
        return make_uint4(
            decode_grid4_signed_fp8_gfx12(static_cast<uint32_t>(g0),        s0 & 0x0Fu, db),
            decode_grid4_signed_fp8_gfx12(static_cast<uint32_t>(g0 >> 32u), s0 >> 4u,   db),
            decode_grid4_signed_fp8_gfx12(static_cast<uint32_t>(g1),        s1 & 0x0Fu, db),
            decode_grid4_signed_fp8_gfx12(static_cast<uint32_t>(g1 >> 32u), s1 >> 4u,   db));
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
