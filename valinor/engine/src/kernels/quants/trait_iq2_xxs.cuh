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
    static constexpr uint32_t kTileBytes        = 2176u;
    static constexpr uint32_t kLutBytes         = sizeof(iq_dev::kDevGridIq2Xxs) * 2u; // 4 KiB pre-decoded Half2 (0 extra LDS!)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float d;
    };

    struct Chunk32 {
        uint2 aux; // x = 4 x uint8 grid idx, y = 4 x 7b sign idx | (scale4 << 28)
        float d;   // defer scale unpack to decode so load_chunk32_nt never stalls on aux.y
    };

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
        coop_load_lut_u8_to_f16_lds(lds_lut, iq_dev::kDevGridIq2Xxs, sizeof(iq_dev::kDevGridIq2Xxs), 0.03125f, tid, n_threads);
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d = reinterpret_cast<const float*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader unpack_header(float raw_d) {
        TileHeader h{};
        h.d = raw_d;
        return h;
    }

    __device__ static __forceinline__ float load_raw_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return load_f32_nt_dev(reinterpret_cast<const float*>(tile_ptr) + lane);
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(load_raw_header_nt(tile_ptr, lane));
    }

    __device__ static __forceinline__ float chunk_db(const Chunk32& c) {
        return c.d * (0.5f + static_cast<float>(c.aux.y >> 28u)) * 0.25f;
    }

    __device__ static __forceinline__ uint2 load_raw_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t sb) {
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        return load_u2_nt_dev(payload + sb * 32u + lane);
    }

    __device__ static __forceinline__ Chunk32 make_chunk32(
        const uint2& raw_aux,
        const TileHeader& h,
        uint32_t /*sb*/) {
        Chunk32 c{};
        c.aux = raw_aux;
        c.d   = h.d;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        c.aux = payload[sb * 32u + lane];
        c.d   = h.d;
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
        uint32_t sign7,
        float db,
        _Float16* out8) {
        const uint64_t g     = iq_dev::kDevGridIq2Xxs[grid_idx & 0xFFu];
        const uint32_t signs = iq_dev::ksigns_iq2xs_dev(sign7);
        decode_grid4_signed_f16(static_cast<uint32_t>(g), signs & 0x0Fu, db, out8);
        decode_grid4_signed_f16(static_cast<uint32_t>(g >> 32u), signs >> 4u, db, out8 + 4u);
    }

    __device__ static __forceinline__ void decode_8_f16_lds(
        uint32_t grid_idx,
        uint32_t sign7,
        float db,
        const uint32_t* __restrict__ lds_lut,
        _Float16* out8) {
        const uint4    g     = reinterpret_cast<const uint4*>(lds_lut)[grid_idx & 0xFFu];
        const uint32_t signs = iq_dev::ksigns_iq2xs_dev(sign7);
        decode_half2_quad_signed_f16(g, signs, db, out8);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const float    db = chunk_db(c);
        const uint32_t l0 = half_idx * 2u;
        const uint32_t l1 = l0 + 1u;
        // Issue both L0-cached 64-bit codebook loads back-to-back before sign/scale decode!
        const uint64_t g0 = iq_dev::kDevGridIq2Xxs[(c.aux.x >> (8u * l0)) & 0xFFu];
        const uint64_t g1 = iq_dev::kDevGridIq2Xxs[(c.aux.x >> (8u * l1)) & 0xFFu];
        const uint32_t s0 = iq_dev::ksigns_iq2xs_dev((c.aux.y >> (7u * l0)) & 0x7Fu);
        const uint32_t s1 = iq_dev::ksigns_iq2xs_dev((c.aux.y >> (7u * l1)) & 0x7Fu);
        decode_grid8_signed_f16(static_cast<uint32_t>(g0), static_cast<uint32_t>(g0 >> 32u), s0, db, out);
        decode_grid8_signed_f16(static_cast<uint32_t>(g1), static_cast<uint32_t>(g1 >> 32u), s1, db, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const float    db = chunk_db(c);
        const uint32_t l0 = half_idx * 2u;
        const uint32_t l1 = l0 + 1u;
        const auto*    lut4 = reinterpret_cast<const uint4*>(lds_lut);
        // Issue BOTH 128-bit LDS grid loads back-to-back before sign/scale decode to halve s_wait_dscnt stalls!
        const uint4    g0 = lut4[(c.aux.x >> (8u * l0)) & 0xFFu];
        const uint4    g1 = lut4[(c.aux.x >> (8u * l1)) & 0xFFu];
        const uint32_t s0 = iq_dev::ksigns_iq2xs_dev((c.aux.y >> (7u * l0)) & 0x7Fu);
        const uint32_t s1 = iq_dev::ksigns_iq2xs_dev((c.aux.y >> (7u * l1)) & 0x7Fu);
        decode_half2_quad_signed_f16(g0, s0, db, out);
        decode_half2_quad_signed_f16(g1, s1, db, out + 8u);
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
        const float    db       = chunk_db(c);
        const uint32_t half_idx = chunk16 & 1u;
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t l     = half_idx * 2u + sub;
            const uint64_t g     = iq_dev::kDevGridIq2Xxs[(c.aux.x >> (8u * l)) & 0xFFu];
            const uint32_t signs = iq_dev::ksigns_iq2xs_dev((c.aux.y >> (7u * l)) & 0x7Fu);
            decode_grid4_signed_f32(static_cast<uint32_t>(g), signs & 0x0Fu, db, out + sub * 8u);
            decode_grid4_signed_f32(static_cast<uint32_t>(g >> 32u), signs >> 4u, db, out + sub * 8u + 4u);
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
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const auto* lut_u4  = reinterpret_cast<const uint4*>(lds_lut);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint2 aux = load_u2_nt_dev(payload + sb * 32u + lane);
            const float db = h.d * (0.5f + static_cast<float>(aux.y >> 28u)) * 0.25f;
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint4    g     = lut_u4[(aux.x >> (8u * l)) & 0xFFu];
                const uint32_t signs = iq_dev::ksigns_iq2xs_dev((aux.y >> (7u * l)) & 0x7Fu);
                float w[8];
                decode_half2_quad_signed_f32(g, signs, w);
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
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint2 aux = load_u2_nt_dev(payload + sb * 32u + lane);
            const float db  = h.d * (0.5f + static_cast<float>(aux.y >> 28u)) * 0.25f;
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint64_t g     = iq_dev::kDevGridIq2Xxs[(aux.x >> (8u * l)) & 0xFFu];
                const uint32_t signs = iq_dev::ksigns_iq2xs_dev((aux.y >> (7u * l)) & 0x7Fu);
                float w[8];
                decode_grid4_signed_f32(static_cast<uint32_t>(g), signs & 0x0Fu, 1.0f, w);
                decode_grid4_signed_f32(static_cast<uint32_t>(g >> 32u), signs >> 4u, 1.0f, w + 4u);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sum_qx = fmaf(w[j], xv[j], sum_qx);
                }
            }
            acc = fmaf(db, sum_qx, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface (direct FP32->FP8, zero FP16 round-trip!)
    using RawHdrFp8 = float;
    using Raw16Fp8  = uint2;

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
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        return payload[(chunk16 >> 1u) * 32u + lane];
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
        const uint32_t l0 = (chunk16 & 1u) * 2u;
        const uint32_t l1 = l0 + 1u;
        return Grid16Fp8{
            iq_dev::kDevGridIq2Xxs[(raw.x >> (8u * l0)) & 0xFFu],
            iq_dev::kDevGridIq2Xxs[(raw.x >> (8u * l1)) & 0xFFu]};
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
        const float    db = h.d * (0.5f + static_cast<float>(raw.y >> 28u)) * 0.25f;
        const uint32_t l0 = (chunk16 & 1u) * 2u;
        const uint32_t l1 = l0 + 1u;
        const uint32_t s0 = iq_dev::ksigns_iq2xs_dev((raw.y >> (7u * l0)) & 0x7Fu);
        const uint2    lo = decode_grid8_signed_fp8_gfx12(
            static_cast<uint32_t>(grid.g0), static_cast<uint32_t>(grid.g0 >> 32u), s0, db);
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t s1 = iq_dev::ksigns_iq2xs_dev((raw.y >> (7u * l1)) & 0x7Fu);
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
