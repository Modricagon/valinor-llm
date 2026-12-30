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
    static constexpr uint32_t kTileBytes    = 2432u;
    static constexpr uint32_t kLutBytes     = sizeof(iq_dev::kDevGridIq2Xs) * 2u; // 8 KiB pre-decoded Half2 (0 extra LDS!)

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
        decode_word8_f16(pair & 0xFFFFu, db, out);
        decode_word8_f16(pair >> 16u, db, out + 8u);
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
};

} // namespace valinor::engine::kernels::device
