#pragma once

#define VALINOR_NEED_IQ2XS_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ2XS {
    static constexpr QuantId  kQuantId      = QuantId::IQ2_XS;
    static constexpr uint32_t kHeaderBytes  = 384u;
    static constexpr uint32_t kPayloadBytes = 2048u;
    static constexpr uint32_t kTileBytes        = 2432u;
    static constexpr uint32_t kLutBytes         = sizeof(iq_dev::kDevGridIq2Xs) * 2u; // 8 KiB pre-decoded Half2 (0 extra LDS!)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float d;
        uint2 scales; // 8 bytes: scales[sb] lo4=half0, hi4=half1
    };

    struct Chunk32 {
        uint2 qs; // x: l=0(lo16), l=1(hi16); y: l=2(lo16), l=3(hi16)
        float db0;
        float db1;
    };

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
        coop_load_lut_u8_to_f16_lds(lds_lut, iq_dev::kDevGridIq2Xs, sizeof(iq_dev::kDevGridIq2Xs), 0.03125f, tid, n_threads);
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d      = reinterpret_cast<const float*>(tile_ptr)[lane];
        h.scales = reinterpret_cast<const uint2*>(tile_ptr + 128u)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d      = load_f32_nt_dev(reinterpret_cast<const float*>(tile_ptr) + lane);
        h.scales = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr + 128u) + lane);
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
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        c.qs = payload[sb * 32u + lane];
        const uint32_t sc = get_scale_byte(h, sb);
        c.db0 = h.d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
        c.db1 = h.d * (0.5f + static_cast<float>(sc >> 4u)) * 0.25f;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        c.qs = load_u2_nt_dev(payload + sb * 32u + lane);
        const uint32_t sc = get_scale_byte(h, sb);
        c.db0 = h.d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
        c.db1 = h.d * (0.5f + static_cast<float>(sc >> 4u)) * 0.25f;
        return c;
    }

    __device__ static __forceinline__ void decode_word8_f16(
        uint32_t word16,
        float db,
        _Float16* out8) {
        const uint64_t g     = iq_dev::kDevGridIq2Xs[word16 & 511u];
        const uint32_t signs = iq_dev::ksigns_iq2xs_dev(word16 >> 9u);
        decode_grid4_signed_f16(static_cast<uint32_t>(g), signs & 0x0Fu, db, out8);
        decode_grid4_signed_f16(static_cast<uint32_t>(g >> 32u), signs >> 4u, db, out8 + 4u);
    }

    __device__ static __forceinline__ void decode_word8_f16_lds(
        uint32_t word16,
        float db,
        const uint32_t* __restrict__ lds_lut,
        _Float16* out8) {
        const uint4    g     = reinterpret_cast<const uint4*>(lds_lut)[word16 & 511u];
        const uint32_t signs = iq_dev::ksigns_iq2xs_dev(word16 >> 9u);
        decode_half2_quad_signed_f16(g, signs, db, out8);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t pair = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const float    db   = (half_idx == 0u) ? c.db0 : c.db1;
        const uint32_t w0   = pair & 0xFFFFu;
        const uint32_t w1   = pair >> 16u;
        // Issue both L0-cached 64-bit codebook loads back-to-back before sign/scale decode!
        const uint64_t g0   = iq_dev::kDevGridIq2Xs[w0 & 511u];
        const uint64_t g1   = iq_dev::kDevGridIq2Xs[w1 & 511u];
        const uint32_t s0   = iq_dev::ksigns_iq2xs_dev(w0 >> 9u);
        const uint32_t s1   = iq_dev::ksigns_iq2xs_dev(w1 >> 9u);
        decode_grid8_signed_f16(static_cast<uint32_t>(g0), static_cast<uint32_t>(g0 >> 32u), s0, db, out);
        decode_grid8_signed_f16(static_cast<uint32_t>(g1), static_cast<uint32_t>(g1 >> 32u), s1, db, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const uint32_t pair = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const float    db   = (half_idx == 0u) ? c.db0 : c.db1;
        const uint32_t w0   = pair & 0xFFFFu;
        const uint32_t w1   = pair >> 16u;
        const auto*    lut  = reinterpret_cast<const uint4*>(lds_lut);
        const uint4    g0   = lut[w0 & 511u];
        const uint4    g1   = lut[w1 & 511u];
        const uint32_t s0   = iq_dev::ksigns_iq2xs_dev(w0 >> 9u);
        const uint32_t s1   = iq_dev::ksigns_iq2xs_dev(w1 >> 9u);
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
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t pair     = (half_idx == 0u) ? c.qs.x : c.qs.y;
        const float    db       = (half_idx == 0u) ? c.db0 : c.db1;
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t word  = (sub == 0u) ? (pair & 0xFFFFu) : (pair >> 16u);
            const uint64_t g     = iq_dev::kDevGridIq2Xs[word & 511u];
            const uint32_t signs = iq_dev::ksigns_iq2xs_dev(word >> 9u);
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
            const uint2    qs = load_u2_nt_dev(payload + sb * 32u + lane);
            const uint32_t sc = get_scale_byte(h, sb);
            const uint32_t pairs[2] = {qs.x, qs.y};
            const float    dbs[2]   = {
                h.d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f,
                h.d * (0.5f + static_cast<float>(sc >> 4u)) * 0.25f,
            };
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + sub * 8u, xv);
                    const uint32_t word  = (sub == 0u) ? (pairs[half] & 0xFFFFu) : (pairs[half] >> 16u);
                    const uint4    g     = lut_u4[word & 511u];
                    const uint32_t signs = iq_dev::ksigns_iq2xs_dev(word >> 9u);
                    float w[8];
                    decode_half2_quad_signed_f32(g, signs, w);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        sum_qx = fmaf(w[j], xv[j], sum_qx);
                    }
                }
                acc = fmaf(dbs[half] * 32.0f, sum_qx, acc);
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
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint2    qs = load_u2_nt_dev(payload + sb * 32u + lane);
            const uint32_t sc = get_scale_byte(h, sb);
            const uint32_t pairs[2] = {qs.x, qs.y};
            const float    dbs[2]   = {
                h.d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f,
                h.d * (0.5f + static_cast<float>(sc >> 4u)) * 0.25f,
            };
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + sub * 8u, xv);
                    const uint32_t word  = (sub == 0u) ? (pairs[half] & 0xFFFFu) : (pairs[half] >> 16u);
                    const uint64_t g     = iq_dev::kDevGridIq2Xs[word & 511u];
                    const uint32_t signs = iq_dev::ksigns_iq2xs_dev(word >> 9u);
                    float w[8];
                    decode_grid4_signed_f32(static_cast<uint32_t>(g), signs & 0x0Fu, 1.0f, w);
                    decode_grid4_signed_f32(static_cast<uint32_t>(g >> 32u), signs >> 4u, 1.0f, w + 4u);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        sum_qx = fmaf(w[j], xv[j], sum_qx);
                    }
                }
                acc = fmaf(dbs[half], sum_qx, acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface (direct FP32->FP8, zero FP16 round-trip!)
    struct RawHdrFp8 {
        float d;
        uint2 scales;
    };
    using Raw16Fp8 = uint32_t;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        RawHdrFp8 r{};
        r.d      = reinterpret_cast<const float*>(tile_ptr)[lane];
        r.scales = reinterpret_cast<const uint2*>(tile_ptr + 128u)[lane];
        return r;
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h{};
        h.d      = raw.d * w_scale;
        h.scales = raw.scales;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto*    payload  = reinterpret_cast<const uint32_t*>(tile_ptr + kHeaderBytes);
        return payload[(sb * 32u + lane) * 2u + half_idx];
    }

    struct Grid16Fp8 {
        uint64_t g0;
        uint64_t g1;
    };

    __device__ static __forceinline__ Grid16Fp8 prefetch_grid_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader&,
        uint32_t) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        return Grid16Fp8{
            iq_dev::kDevGridIq2Xs[raw & 511u],
            iq_dev::kDevGridIq2Xs[(raw >> 16u) & 511u]};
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
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t sc       = get_scale_byte(h, sb);
        const float    db       = h.d * (0.5f + static_cast<float>((half_idx == 0u) ? (sc & 0x0Fu) : (sc >> 4u))) * 0.25f;
        const uint32_t s0       = iq_dev::ksigns_iq2xs_dev((raw & 0xFFFFu) >> 9u);
        const uint2    lo       = decode_grid8_signed_fp8_gfx12(
            static_cast<uint32_t>(grid.g0), static_cast<uint32_t>(grid.g0 >> 32u), s0, db);
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t s1       = iq_dev::ksigns_iq2xs_dev(raw >> 25u);
        const uint2    hi       = decode_grid8_signed_fp8_gfx12(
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
