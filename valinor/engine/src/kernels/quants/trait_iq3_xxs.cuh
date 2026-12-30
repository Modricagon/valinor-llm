#pragma once

#define VALINOR_NEED_IQ3XXS_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ3XXS {
    static constexpr QuantId  kQuantId          = QuantId::IQ3_XXS;
    static constexpr uint32_t kHeaderBytes      = 128u;
    static constexpr uint32_t kQsOffset         = 128u;
    static constexpr uint32_t kAuxOffset        = 128u + 2048u;
    static constexpr uint32_t kPayloadBytes     = 3072u;
    static constexpr uint32_t kTileBytes        = 3200u;
    static constexpr uint32_t kLutBytes         = sizeof(iq_dev::kDevGridIq3Xxs) * 2u; // 2 KiB pre-decoded Half2 (0 extra LDS!)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float d;
    };

    struct Chunk32 {
        uint2    qs;    // 8 x uint8 grid indices (x: bytes 0..3, y: bytes 4..7)
        uint32_t aux32; // low 28b = 4 x 7b sign idx, top 4b = scale4
        float    db;
    };

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
        coop_load_lut_u8_to_f16_lds(lds_lut, iq_dev::kDevGridIq3Xxs, sizeof(iq_dev::kDevGridIq3Xxs), 0.03125f, tid, n_threads);
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d = reinterpret_cast<const float*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d = load_f32_nt_dev(reinterpret_cast<const float*>(tile_ptr) + lane);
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

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs    = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr + kQsOffset) + idx);
        c.aux32 = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kAuxOffset) + idx);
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
        decode_grid4_signed_f16(g1, signs & 0x0Fu, db, out8);
        decode_grid4_signed_f16(g2, signs >> 4u, db, out8 + 4u);
    }

    __device__ static __forceinline__ void decode_8_f16_lds(
        uint32_t idx1,
        uint32_t idx2,
        uint32_t sign7,
        float db,
        const uint32_t* __restrict__ lds_lut,
        _Float16* out8) {
        const auto*    lut_u2 = reinterpret_cast<const uint2*>(lds_lut);
        const uint2    g1     = lut_u2[idx1 & 0xFFu];
        const uint2    g2     = lut_u2[idx2 & 0xFFu];
        const uint32_t signs  = iq_dev::ksigns_iq2xs_dev(sign7);
        decode_half2_pair_signed_f16(g1, signs & 0x0Fu, db, out8);
        decode_half2_pair_signed_f16(g2, signs >> 4u, db, out8 + 4u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t qpair = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const uint32_t l0    = half_idx * 2u;
        const uint32_t l1    = l0 + 1u;
        // Issue all 4 L0-cached 32-bit codebook loads back-to-back before sign/scale decode!
        const uint32_t g00 = iq_dev::kDevGridIq3Xxs[qpair & 0xFFu];
        const uint32_t g01 = iq_dev::kDevGridIq3Xxs[(qpair >> 8u) & 0xFFu];
        const uint32_t g10 = iq_dev::kDevGridIq3Xxs[(qpair >> 16u) & 0xFFu];
        const uint32_t g11 = iq_dev::kDevGridIq3Xxs[(qpair >> 24u) & 0xFFu];
        const uint32_t s0  = iq_dev::ksigns_iq2xs_dev((c.aux32 >> (7u * l0)) & 0x7Fu);
        const uint32_t s1  = iq_dev::ksigns_iq2xs_dev((c.aux32 >> (7u * l1)) & 0x7Fu);
        decode_grid8_signed_f16(g00, g01, s0, c.db, out);
        decode_grid8_signed_f16(g10, g11, s1, c.db, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const auto*    lut_u2 = reinterpret_cast<const uint2*>(lds_lut);
        const uint32_t qpair  = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const uint32_t l0     = half_idx * 2u;
        const uint32_t l1     = l0 + 1u;
        // Issue all 4 ds_load_b64 lookups up front so hardware overlaps them behind 1 s_wait_dscnt!
        const uint2 g00 = lut_u2[qpair & 0xFFu];
        const uint2 g01 = lut_u2[(qpair >> 8u) & 0xFFu];
        const uint2 g10 = lut_u2[(qpair >> 16u) & 0xFFu];
        const uint2 g11 = lut_u2[(qpair >> 24u) & 0xFFu];
        const uint32_t s0 = iq_dev::ksigns_iq2xs_dev((c.aux32 >> (7u * l0)) & 0x7Fu);
        const uint32_t s1 = iq_dev::ksigns_iq2xs_dev((c.aux32 >> (7u * l1)) & 0x7Fu);
        decode_half2_quad_signed_f16(make_uint4(g00.x, g00.y, g01.x, g01.y), s0, c.db, out);
        decode_half2_quad_signed_f16(make_uint4(g10.x, g10.y, g11.x, g11.y), s1, c.db, out + 8u);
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
            const uint32_t l     = half_idx * 2u + sub;
            const uint32_t g1    = iq_dev::kDevGridIq3Xxs[(qpair >> (16u * sub)) & 0xFFu];
            const uint32_t g2    = iq_dev::kDevGridIq3Xxs[(qpair >> (16u * sub + 8u)) & 0xFFu];
            const uint32_t signs = iq_dev::ksigns_iq2xs_dev((c.aux32 >> (7u * l)) & 0x7Fu);
            decode_grid4_signed_f32(g1, signs & 0x0Fu, c.db, out + sub * 8u);
            decode_grid4_signed_f32(g2, signs >> 4u, c.db, out + sub * 8u + 4u);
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
        const auto* qs_slab  = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset);
        const auto* aux_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kAuxOffset);
        const auto* lut_u2   = reinterpret_cast<const uint2*>(lds_lut);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint2    qs    = load_u2_nt_dev(qs_slab + idx);
            const uint32_t aux32 = load_u32_nt_dev(aux_slab + idx);
            const float    db    = h.d * (0.5f + static_cast<float>(aux32 >> 28u)) * 0.5f;
            const uint32_t qp[2] = {qs.x, qs.y};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t qpair = qp[l >> 1u];
                const uint32_t sh    = (l & 1u) * 16u;
                const uint2    g1    = lut_u2[(qpair >> sh) & 0xFFu];
                const uint2    g2    = lut_u2[(qpair >> (sh + 8u)) & 0xFFu];
                const uint32_t signs = iq_dev::ksigns_iq2xs_dev((aux32 >> (7u * l)) & 0x7Fu);
                float w[8];
                decode_half2_pair_signed_f32(g1, signs & 0x0Fu, w);
                decode_half2_pair_signed_f32(g2, signs >> 4u, w + 4u);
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
        const auto* qs_slab  = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset);
        const auto* aux_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kAuxOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint2    qs    = load_u2_nt_dev(qs_slab + idx);
            const uint32_t aux32 = load_u32_nt_dev(aux_slab + idx);
            const float    db    = h.d * (0.5f + static_cast<float>(aux32 >> 28u)) * 0.5f;
            const uint32_t qp[2] = {qs.x, qs.y};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t qpair = qp[l >> 1u];
                const uint32_t sh    = (l & 1u) * 16u;
                const uint32_t g1    = iq_dev::kDevGridIq3Xxs[(qpair >> sh) & 0xFFu];
                const uint32_t g2    = iq_dev::kDevGridIq3Xxs[(qpair >> (sh + 8u)) & 0xFFu];
                const uint32_t signs = iq_dev::ksigns_iq2xs_dev((aux32 >> (7u * l)) & 0x7Fu);
                float w[8];
                decode_grid4_signed_f32(g1, signs & 0x0Fu, 1.0f, w);
                decode_grid4_signed_f32(g2, signs >> 4u, 1.0f, w + 4u);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sum_qx = fmaf(w[j], xv[j], sum_qx);
                }
            }
            acc = fmaf(db, sum_qx, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = float;
    using Raw16Fp8  = uint2; // x = qpair, y = aux32

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const float*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h{};
        h.d = raw * w_scale;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const uint32_t qpair    = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset)[idx * 2u + half_idx];
        const uint32_t aux32    = reinterpret_cast<const uint32_t*>(tile_ptr + kAuxOffset)[idx];
        return make_uint2(qpair, aux32);
    }

    struct Grid16Fp8 {
        uint32_t g00;
        uint32_t g01;
        uint32_t g10;
        uint32_t g11;
    };

    __device__ static __forceinline__ Grid16Fp8 prefetch_grid_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader&,
        uint32_t) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        return Grid16Fp8{
            iq_dev::kDevGridIq3Xxs[raw.x & 0xFFu],
            iq_dev::kDevGridIq3Xxs[(raw.x >> 8u) & 0xFFu],
            iq_dev::kDevGridIq3Xxs[(raw.x >> 16u) & 0xFFu],
            iq_dev::kDevGridIq3Xxs[(raw.x >> 24u) & 0xFFu]};
#else
        (void)raw;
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
        const uint32_t half_idx = chunk16 & 1u;
        const float    db       = h.d * (0.5f + static_cast<float>(raw.y >> 28u)) * 0.5f;
        const uint32_t l0       = half_idx * 2u;
        const uint32_t l1       = l0 + 1u;
        const uint32_t s0       = iq_dev::ksigns_iq2xs_dev((raw.y >> (7u * l0)) & 0x7Fu);
        const uint2    lo       = decode_grid8_signed_fp8_gfx12(grid.g00, grid.g01, s0, db);
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t s1       = iq_dev::ksigns_iq2xs_dev((raw.y >> (7u * l1)) & 0x7Fu);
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
