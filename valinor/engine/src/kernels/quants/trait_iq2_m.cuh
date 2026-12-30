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
    // 8 KiB raw uint64[1024] grid LUT in LDS on gfx12 (fits 100% inside 4w_nt's 8 KiB smem.red union ->
    // 0 extra LDS, 8 WGs/WGP = 1 wave for rt=208, 1-cycle ds_read_b64; auto-bypassed on gfx11 > 256 B!).
    static constexpr uint32_t kLutBytes         = sizeof(iq_dev::kDevGridIq2S);
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d8; // Pre-scaled d * 0.125f (exact power-of-two exponent shift)
        uint32_t w0; // Packed lo-4-bit scales for wi in {0, 2} (zero-cost alias of raw.y)
        uint32_t w1; // Packed lo-4-bit scales for wi in {1, 3} (zero-cost alias of raw.z)
        uint32_t w2; // Packed hi-2-bit scales for wi in {0..3} (zero-cost alias of raw.w)
    };

    struct Chunk32 {
        uint32_t qs_lo;
        uint32_t signs;
        uint32_t qhb;
        float    db0;
        float    db1;
    };

    struct RawChunkNt {
        uint32_t qs_lo;
        uint32_t signs;
        uint32_t qhb;
    };

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
        const auto* src = reinterpret_cast<const uint4*>(iq_dev::kDevGridIq2S);
        auto*       dst = reinterpret_cast<uint4*>(lds_lut);
        constexpr uint32_t kVec4Count = sizeof(iq_dev::kDevGridIq2S) / 16u; // 512 x 16B = 8 KiB
        for (uint32_t i = tid; i < kVec4Count; i += n_threads) {
            dst[i] = src[i];
        }
    }

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        h.d8 = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)) * 0.125f;
        h.w0 = raw.y;
        h.w1 = raw.z;
        h.w2 = raw.w;
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(reinterpret_cast<const uint4*>(tile_ptr)[lane]);
    }

    __device__ static __forceinline__ uint4 load_raw_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane);
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(load_raw_header_nt(tile_ptr, lane));
    }

    __device__ static __forceinline__ float get_sb16_db(const TileHeader& h, uint32_t sb16) {
        const uint32_t wi    = sb16 >> 2u;
        const uint32_t base  = (sb16 & 3u) * 8u;
        const uint32_t w_lo  = (wi & 1u) ? h.w1 : h.w0;
        const uint32_t lo_sh = (wi & 2u) << 1u;
        const uint32_t hi_sh = wi * 2u;
        const uint32_t sc6   = ((w_lo >> (base + lo_sh)) & 0x0Fu) |
                               (((h.w2 >> (base + hi_sh)) & 0x03u) << 4u);
        return h.d8 * (0.5f + static_cast<float>(sc6));
    }

    __device__ static __forceinline__ void get_sb_db_pair(
        const TileHeader& h,
        uint32_t sb,
        float& db0,
        float& db1) {
        const uint32_t wi    = sb >> 1u;
        const uint32_t sh    = (sb & 1u) * 16u;
        const uint32_t w_lo  = (wi & 1u) ? h.w1 : h.w0;
        const uint32_t lo_sh = (wi & 2u) << 1u;
        const uint32_t hi_sh = wi * 2u;
        const uint32_t sc0   = ((w_lo >> (sh + lo_sh)) & 0x0Fu) |
                               (((h.w2 >> (sh + hi_sh)) & 0x03u) << 4u);
        const uint32_t sc1   = ((w_lo >> (sh + 8u + lo_sh)) & 0x0Fu) |
                               (((h.w2 >> (sh + 8u + hi_sh)) & 0x03u) << 4u);
        db0 = h.d8 * (0.5f + static_cast<float>(sc0));
        db1 = h.d8 * (0.5f + static_cast<float>(sc1));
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

    __device__ static __forceinline__ RawChunkNt load_raw_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t sb) {
        const uint32_t idx = sb * 32u + lane;
        return RawChunkNt{
            load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kQsLoOffset) + idx),
            load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kSignsOffset) + idx),
            static_cast<uint32_t>(tile_ptr[kQhOffset + idx])};
    }

    __device__ static __forceinline__ Chunk32 make_chunk32(
        const RawChunkNt& raw,
        const TileHeader& h,
        uint32_t sb) {
        Chunk32 c{};
        c.qs_lo = raw.qs_lo;
        c.signs = raw.signs;
        c.qhb   = raw.qhb;
        get_sb_db_pair(h, sb, c.db0, c.db1);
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
        decode_grid8_signed_f16(g.x, g.y, sign8, db, out8);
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
        const auto*    lut = reinterpret_cast<const uint2*>(lds_lut);
        const uint2    g0  = lut[i0 & 1023u];
        const uint2    g1  = lut[i1 & 1023u];
        decode_grid8_signed_f16(g0.x, g0.y, (c.signs >> (8u * l0)) & 0xFFu, db, out);
        decode_grid8_signed_f16(g1.x, g1.y, (c.signs >> (8u * l1)) & 0xFFu, db, out + 8u);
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
        uint32_t qs16_qh; // bits [0..15]: qs_lo half, bits [16..23]: qhb
        uint32_t signs16; // bits [0..15]: signs half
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
        h.d8 *= w_scale;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const uint32_t qs16     = static_cast<uint32_t>(
            reinterpret_cast<const uint16_t*>(tile_ptr + kQsLoOffset)[idx * 2u + half_idx]);
        const uint32_t qhb      = static_cast<uint32_t>(tile_ptr[kQhOffset + idx]);
        const uint32_t sg16     = static_cast<uint32_t>(
            reinterpret_cast<const uint16_t*>(tile_ptr + kSignsOffset)[idx * 2u + half_idx]);
        Raw16Fp8 r{};
        r.qs16_qh = qs16 | (qhb << 16u);
        r.signs16 = sg16;
        return r;
    }

    struct Grid16Fp8 {
        uint64_t g0;
        uint64_t g1;
    };

    __device__ static __forceinline__ Grid16Fp8 prefetch_grid_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader&,
        uint32_t chunk16) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t qh_sh = (chunk16 & 1u) * 4u + 16u;
        const uint32_t i0    = (raw.qs16_qh & 0xFFu) | (((raw.qs16_qh >> qh_sh) & 3u) << 8u);
        const uint32_t i1    = ((raw.qs16_qh >> 8u) & 0xFFu) | (((raw.qs16_qh >> (qh_sh + 2u)) & 3u) << 8u);
        return Grid16Fp8{iq_dev::kDevGridIq2S[i0], iq_dev::kDevGridIq2S[i1]};
#else
        (void)raw; (void)chunk16;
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
        const float    db = get_sb16_db(h, chunk16);
        const uint32_t s0 = raw.signs16 & 0xFFu;
        const uint2    lo = decode_grid8_signed_fp8_gfx12(
            static_cast<uint32_t>(grid.g0), static_cast<uint32_t>(grid.g0 >> 32u), s0, db);
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t s1 = (raw.signs16 >> 8u) & 0xFFu;
        const uint2    hi = decode_grid8_signed_fp8_gfx12(
            static_cast<uint32_t>(grid.g1), static_cast<uint32_t>(grid.g1 >> 32u), s1, db);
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
