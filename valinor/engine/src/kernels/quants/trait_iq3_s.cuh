#pragma once

#define VALINOR_NEED_IQ3S_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ3S {
    static constexpr QuantId  kQuantId          = QuantId::IQ3_S;
    static constexpr uint32_t kHeaderBytes      = 512u; // 32 x 16B [d, scales, qh[8]] -> 1x 128-bit load/tile!
    static constexpr uint32_t kQsOffset         = 512u;
    static constexpr uint32_t kSignsOffset      = 512u + 2048u;
    static constexpr uint32_t kPayloadBytes     = 3072u;
    static constexpr uint32_t kTileBytes        = 3584u;
    static constexpr uint32_t kLutBytes         = sizeof(iq_dev::kDevGridIq3S) * 2u; // 4 KiB pre-decoded Half2 (0 extra LDS!)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d;
        uint32_t scales; // 8 x 4-bit scales packed in nibble order sb = 0..7
        uint2    qh;     // 8 x 1-byte high grid bits (qh.x = sb 0..3, qh.y = sb 4..7)
    };

    struct Chunk32 {
        uint2    qs;
        uint32_t signs;
        uint32_t qhb;
        float    db;
    };

    struct RawChunkNt {
        uint2    qs;
        uint32_t signs;
    };

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
        coop_load_lut_u8_to_f16_lds(lds_lut, iq_dev::kDevGridIq3S, sizeof(iq_dev::kDevGridIq3S), 0.03125f, tid, n_threads);
    }

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        __builtin_memcpy(&h.d, &raw.x, sizeof(float));
        h.scales = raw.y;
        h.qh     = make_uint2(raw.z, raw.w);
        return h;
    }

    __device__ static __forceinline__ uint4 load_raw_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane);
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(reinterpret_cast<const uint4*>(tile_ptr)[lane]);
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(load_raw_header_nt(tile_ptr, lane));
    }

    __device__ static __forceinline__ float get_sb_db(const TileHeader& h, uint32_t sb) {
        const uint32_t sc4 = (h.scales >> (4u * sb)) & 0x0Fu;
        return h.d * static_cast<float>(1u + 2u * sc4);
    }

    __device__ static __forceinline__ uint32_t get_sb_qhb(const TileHeader& h, uint32_t sb) {
        const uint32_t w = (sb < 4u) ? h.qh.x : h.qh.y;
        return (w >> ((sb & 3u) * 8u)) & 0xFFu;
    }

    __device__ static __forceinline__ RawChunkNt load_raw_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t sb) {
        const uint32_t idx = sb * 32u + lane;
        return RawChunkNt{
            load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr + kQsOffset) + idx),
            load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset) + idx)};
    }

    __device__ static __forceinline__ Chunk32 make_chunk32(
        const RawChunkNt& raw,
        const TileHeader& h,
        uint32_t sb) {
        Chunk32 c{};
        c.qs    = raw.qs;
        c.signs = raw.signs;
        c.qhb   = get_sb_qhb(h, sb);
        c.db    = get_sb_db(h, sb);
        return c;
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
        c.qhb   = get_sb_qhb(h, sb);
        c.db    = get_sb_db(h, sb);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        return make_chunk32(load_raw_chunk32_nt(tile_ptr, lane, sb), h, sb);
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t idx1,
        uint32_t idx2,
        uint32_t sign8,
        float db,
        _Float16* out8) {
        const uint32_t g1 = iq_dev::kDevGridIq3S[idx1 & 511u];
        const uint32_t g2 = iq_dev::kDevGridIq3S[idx2 & 511u];
        decode_grid4_signed_f16(g1, sign8 & 0x0Fu, db, out8);
        decode_grid4_signed_f16(g2, sign8 >> 4u, db, out8 + 4u);
    }

    __device__ static __forceinline__ void decode_8_f16_lds(
        uint32_t idx1,
        uint32_t idx2,
        uint32_t sign8,
        float db,
        const uint32_t* __restrict__ lds_lut,
        _Float16* out8) {
        const auto* lut_u2 = reinterpret_cast<const uint2*>(lds_lut);
        const uint2 g1     = lut_u2[idx1 & 511u];
        const uint2 g2     = lut_u2[idx2 & 511u];
        decode_half2_pair_signed_f16(g1, sign8 & 0x0Fu, db, out8);
        decode_half2_pair_signed_f16(g2, sign8 >> 4u, db, out8 + 4u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t qpair = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const uint32_t qh4   = c.qhb >> (half_idx * 4u);
        const uint32_t s16   = c.signs >> (half_idx * 16u);
        const uint32_t i00   = (qpair & 0xFFu) | ((qh4 & 1u) << 8u);
        const uint32_t i01   = ((qpair >> 8u) & 0xFFu) | ((qh4 & 2u) << 7u);
        const uint32_t i10   = ((qpair >> 16u) & 0xFFu) | ((qh4 & 4u) << 6u);
        const uint32_t i11   = ((qpair >> 24u) & 0xFFu) | ((qh4 & 8u) << 5u);
        // Issue all 4 L0-cached codebook loads back-to-back before sign/scale decode!
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        const uint2 g00 = iq_dev::kDevGridIq3SF16[i00];
        const uint2 g01 = iq_dev::kDevGridIq3SF16[i01];
        const uint2 g10 = iq_dev::kDevGridIq3SF16[i10];
        const uint2 g11 = iq_dev::kDevGridIq3SF16[i11];
        decode_half2_quad_signed_unit_f16(make_uint4(g00.x, g00.y, g01.x, g01.y), s16 & 0xFFu, c.db, out);
        decode_half2_quad_signed_unit_f16(make_uint4(g10.x, g10.y, g11.x, g11.y), (s16 >> 8u) & 0xFFu, c.db, out + 8u);
#else
        const uint32_t g00 = iq_dev::kDevGridIq3S[i00];
        const uint32_t g01 = iq_dev::kDevGridIq3S[i01];
        const uint32_t g10 = iq_dev::kDevGridIq3S[i10];
        const uint32_t g11 = iq_dev::kDevGridIq3S[i11];
        decode_grid8_signed_f16(g00, g01, s16 & 0xFFu, c.db, out);
        decode_grid8_signed_f16(g10, g11, (s16 >> 8u) & 0xFFu, c.db, out + 8u);
#endif
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const auto*    lut_u2 = reinterpret_cast<const uint2*>(lds_lut);
        const uint32_t qpair  = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const uint32_t qh4    = c.qhb >> (half_idx * 4u);
        const uint32_t s16    = c.signs >> (half_idx * 16u);
        const uint32_t i00    = (qpair & 0xFFu) | ((qh4 & 1u) << 8u);
        const uint32_t i01    = ((qpair >> 8u) & 0xFFu) | ((qh4 & 2u) << 7u);
        const uint32_t i10    = ((qpair >> 16u) & 0xFFu) | ((qh4 & 4u) << 6u);
        const uint32_t i11    = ((qpair >> 24u) & 0xFFu) | ((qh4 & 8u) << 5u);
        // Issue all 4 ds_load_b64 lookups up front so hardware overlaps them behind 1 s_wait_dscnt!
        const uint2 g00 = lut_u2[i00];
        const uint2 g01 = lut_u2[i01];
        const uint2 g10 = lut_u2[i10];
        const uint2 g11 = lut_u2[i11];
        decode_half2_quad_signed_f16(make_uint4(g00.x, g00.y, g01.x, g01.y), s16 & 0xFFu, c.db, out);
        decode_half2_quad_signed_f16(make_uint4(g10.x, g10.y, g11.x, g11.y), (s16 >> 8u) & 0xFFu, c.db, out + 8u);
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
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t l  = half_idx * 2u + sub;
            const uint32_t i1 = ((qpair >> (16u * sub)) & 0xFFu) | (((c.qhb >> (2u * l)) & 1u) << 8u);
            const uint32_t i2 = ((qpair >> (16u * sub + 8u)) & 0xFFu) | (((c.qhb >> (2u * l + 1u)) & 1u) << 8u);
            const uint32_t g1 = iq_dev::kDevGridIq3S[i1];
            const uint32_t g2 = iq_dev::kDevGridIq3S[i2];
            const uint32_t s  = (c.signs >> (8u * l)) & 0xFFu;
            decode_grid4_signed_f32(g1, s & 0x0Fu, c.db, out + sub * 8u);
            decode_grid4_signed_f32(g2, s >> 4u, c.db, out + sub * 8u + 4u);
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
        const auto* qs_slab    = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset);
        const auto* signs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset);
        const auto* lut_u2     = reinterpret_cast<const uint2*>(lds_lut);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint2    qs    = load_u2_nt_dev(qs_slab + idx);
            const uint32_t signs = load_u32_nt_dev(signs_slab + idx);
            const uint32_t qhb   = get_sb_qhb(h, sb);
            const float    db    = get_sb_db(h, sb);
            const uint32_t qp[2] = {qs.x, qs.y};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t qpair = qp[l >> 1u];
                const uint32_t sh    = (l & 1u) * 16u;
                const uint32_t i1    = ((qpair >> sh) & 0xFFu) | (((qhb >> (2u * l)) & 1u) << 8u);
                const uint32_t i2    = ((qpair >> (sh + 8u)) & 0xFFu) | (((qhb >> (2u * l + 1u)) & 1u) << 8u);
                const uint2    g1    = lut_u2[i1];
                const uint2    g2    = lut_u2[i2];
                const uint32_t s     = (signs >> (8u * l)) & 0xFFu;
                float w[8];
                decode_half2_pair_signed_f32(g1, s & 0x0Fu, w);
                decode_half2_pair_signed_f32(g2, s >> 4u, w + 4u);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sum_qx = fmaf(w[j], xv[j], sum_qx);
                }
            }
            acc = fmaf(db * 32.0f, sum_qx, acc);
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
        const auto* qs_slab    = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset);
        const auto* signs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint2    qs    = load_u2_nt_dev(qs_slab + idx);
            const uint32_t signs = load_u32_nt_dev(signs_slab + idx);
            const uint32_t qhb   = get_sb_qhb(h, sb);
            const float    db    = get_sb_db(h, sb);
            const uint32_t qp[2] = {qs.x, qs.y};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t qpair = qp[l >> 1u];
                const uint32_t sh    = (l & 1u) * 16u;
                const uint32_t i1    = ((qpair >> sh) & 0xFFu) | (((qhb >> (2u * l)) & 1u) << 8u);
                const uint32_t i2    = ((qpair >> (sh + 8u)) & 0xFFu) | (((qhb >> (2u * l + 1u)) & 1u) << 8u);
                const uint32_t g1    = iq_dev::kDevGridIq3S[i1];
                const uint32_t g2    = iq_dev::kDevGridIq3S[i2];
                const uint32_t s     = (signs >> (8u * l)) & 0xFFu;
                float w[8];
                decode_grid4_signed_f32(g1, s & 0x0Fu, 1.0f, w);
                decode_grid4_signed_f32(g2, s >> 4u, 1.0f, w + 4u);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sum_qx = fmaf(w[j], xv[j], sum_qx);
                }
            }
            acc = fmaf(db, sum_qx, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface (CAT3-R3-HIGH-1)
    // Keep RawHdrFp8 = uint2 (d + scales, 2 VGPRs instead of 4) and load qh on new_kt (1/8 iters)
    // in unpack_hdr_fp8_ptr so k_swiglu_prefill_gfx12_fp8_64x128 fits cleanly <= 128 VGPRs!
    using RawHdrFp8 = uint2;
    struct Raw16Fp8 {
        uint32_t qpair;
        uint32_t signs;
    };

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint2*>(tile_ptr)[lane * 2u];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8_ptr(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h{};
        __builtin_memcpy(&h.d, &raw.x, sizeof(float));
        h.d     *= w_scale;
        h.scales = raw.y;
        h.qh     = reinterpret_cast<const uint2*>(tile_ptr)[lane * 2u + 1u];
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        Raw16Fp8 r{};
        r.qpair = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset)[idx * 2u + half_idx];
        r.signs = reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset)[idx];
        return r;
    }

    struct Grid16Fp8 {
        uint32_t g00;
        uint32_t g01;
        uint32_t g10;
        uint32_t g11;
    };

    __device__ static __forceinline__ Grid16Fp8 prefetch_grid_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t sb  = chunk16 >> 1u;
        const uint32_t qhb = get_sb_qhb(h, sb);
        const uint32_t l0  = (chunk16 & 1u) * 2u;
        const uint32_t l1  = l0 + 1u;
        const uint32_t i00 = (raw.qpair & 0xFFu) | (((qhb >> (2u * l0)) & 1u) << 8u);
        const uint32_t i01 = ((raw.qpair >> 8u) & 0xFFu) | (((qhb >> (2u * l0 + 1u)) & 1u) << 8u);
        const uint32_t i10 = ((raw.qpair >> 16u) & 0xFFu) | (((qhb >> (2u * l1)) & 1u) << 8u);
        const uint32_t i11 = ((raw.qpair >> 24u) & 0xFFu) | (((qhb >> (2u * l1 + 1u)) & 1u) << 8u);
        return Grid16Fp8{
            iq_dev::kDevGridIq3S[i00],
            iq_dev::kDevGridIq3S[i01],
            iq_dev::kDevGridIq3S[i10],
            iq_dev::kDevGridIq3S[i11]};
#else
        (void)raw; (void)h; (void)chunk16;
        return Grid16Fp8{};
#endif
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8_with_grid(
        const Raw16Fp8& raw,
        const Grid16Fp8& grid,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const float    db       = get_sb_db(h, sb);
        const uint32_t l0       = half_idx * 2u;
        const uint32_t l1       = l0 + 1u;
        const uint32_t s0       = (raw.signs >> (8u * l0)) & 0xFFu;
        const uint2    lo       = decode_grid8_signed_fp8_gfx12(grid.g00, grid.g01, s0, db);
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t s1       = (raw.signs >> (8u * l1)) & 0xFFu;
        const uint2    hi       = decode_grid8_signed_fp8_gfx12(grid.g10, grid.g11, s1, db);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)grid; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float w_scale) {
        return decode_raw_16_fp8_with_grid(raw, prefetch_grid_16_fp8(raw, h, chunk16), h, chunk16, w_scale);
    }
};

} // namespace valinor::engine::kernels::device
