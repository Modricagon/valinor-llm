#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ4K {
    static constexpr QuantId  kQuantId      = QuantId::Q4_K;
    static constexpr uint32_t kHeaderBytes  = 512u;
    static constexpr uint32_t kPayloadBytes = 4096u;
    static constexpr uint32_t kTileBytes    = 4608u;

    struct TileHeader {
        float    d;
        float    neg_dmin;
        uint32_t sc_lo; // 4 x uint8 scales[0..3]
        uint32_t sc_hi; // 4 x uint8 scales[4..7]
        uint32_t m_lo;  // 4 x uint8 mins[0..3]
        uint32_t m_hi;  // 4 x uint8 mins[4..7]
    };

    struct Chunk32 {
        uint4 qs;
        float ds;
        float neg_dm;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint4 raw = reinterpret_cast<const uint4*>(tile_ptr)[lane];
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.neg_dmin = -u16_f16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
        const uint32_t w1 = raw.y;
        const uint32_t w2 = raw.z;
        const uint32_t w3 = raw.w;
        h.sc_lo = w1 & 0x3F3F3F3Fu;
        h.m_lo  = w2 & 0x3F3F3F3Fu;
        h.sc_hi = (w3 & 0x0F0F0F0Fu) | ((w1 >> 2u) & 0x30303030u);
        h.m_hi  = ((w3 >> 4u) & 0x0F0F0F0Fu) | ((w2 >> 2u) & 0x30303030u);
        return h;
    }

    __device__ static __forceinline__ void get_sb_scale_min(
        const TileHeader& h,
        uint32_t sb,
        float& ds,
        float& neg_dm) {
        const uint32_t sc_word = (sb < 4u) ? h.sc_lo : h.sc_hi;
        const uint32_t m_word  = (sb < 4u) ? h.m_lo : h.m_hi;
        const uint32_t shift   = (sb & 3u) * 8u;
        const uint32_t sc      = (sc_word >> shift) & 0xFFu;
        const uint32_t mn      = (m_word >> shift) & 0xFFu;
        ds     = h.d * static_cast<float>(sc);
        neg_dm = h.neg_dmin * static_cast<float>(mn);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs = payload[sb * 32u + lane];
        get_sb_scale_min(h, sb, c.ds, c.neg_dm);
        return c;
    }

    using Half2 = _Float16 __attribute__((ext_vector_type(2)));

    struct Raw16 {
        uint2 q{};
    };

    __device__ static __forceinline__ Raw16 prefetch_raw_16(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        return Raw16{payload_u2[(sb * 32u + lane) * 2u + half_idx]};
    }

    // Exact FP32-dequant -> packed FP16 conversion for 8 4-bit nibbles from one uint32_t.
    // Preserves 100% WMMA-exact FP32 intermediate precision (zero tolerance drift).
    __device__ static __forceinline__ void decode_u32_8_f16(
        uint32_t w,
        float ds,
        float neg_dm,
        _Float16* out8) {
        const float v0 = fmaf(static_cast<float>(w & 0x0Fu), ds, neg_dm);
        const float v1 = fmaf(static_cast<float>((w >> 4u) & 0x0Fu), ds, neg_dm);
        const float v2 = fmaf(static_cast<float>((w >> 8u) & 0x0Fu), ds, neg_dm);
        const float v3 = fmaf(static_cast<float>((w >> 12u) & 0x0Fu), ds, neg_dm);
        const float v4 = fmaf(static_cast<float>((w >> 16u) & 0x0Fu), ds, neg_dm);
        const float v5 = fmaf(static_cast<float>((w >> 20u) & 0x0Fu), ds, neg_dm);
        const float v6 = fmaf(static_cast<float>((w >> 24u) & 0x0Fu), ds, neg_dm);
        const float v7 = fmaf(static_cast<float>((w >> 28u) & 0x0Fu), ds, neg_dm);
        out8[0] = static_cast<_Float16>(v0);
        out8[1] = static_cast<_Float16>(v1);
        out8[2] = static_cast<_Float16>(v2);
        out8[3] = static_cast<_Float16>(v3);
        out8[4] = static_cast<_Float16>(v4);
        out8[5] = static_cast<_Float16>(v5);
        out8[6] = static_cast<_Float16>(v6);
        out8[7] = static_cast<_Float16>(v7);
    }

    __device__ static __forceinline__ void decode_raw_16_f16(
        const Raw16& raw,
        const TileHeader& h,
        uint32_t chunk16,
        _Float16 out[16]) {
        float ds     = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, chunk16 >> 1u, ds, neg_dm);
        decode_u32_8_f16(raw.q.x, ds, neg_dm, out);
        decode_u32_8_f16(raw.q.y, ds, neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        decode_u32_8_f16(w0, c.ds, c.neg_dm, out);
        decode_u32_8_f16(w1, c.ds, c.neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2 = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2 q = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        float ds = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, sb, ds, neg_dm);
        decode_u32_8_f16(q.x, ds, neg_dm, out);
        decode_u32_8_f16(q.y, ds, neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2 = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2 q = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        float ds = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, sb, ds, neg_dm);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t q0 = (q.x >> (4u * i)) & 0x0Fu;
            const uint32_t q1 = (q.y >> (4u * i)) & 0x0Fu;
            out[i]      = fmaf(static_cast<float>(q0), ds, neg_dm);
            out[i + 8u] = fmaf(static_cast<float>(q1), ds, neg_dm);
        }
    }

    // Ultra-fast T=1 dot product across 256 cols using algebraic factorization:
    //   sum_i (ds * q_i + neg_dm) * x_i = ds * sum_i (q_i * x_i) + neg_dm * sum_i x_i
    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint4 qs = payload[sb * 32u + lane];
            float ds = 0.0f;
            float neg_dm = 0.0f;
            get_sb_scale_min(h, sb, ds, neg_dm);

            const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
            float sum_qx = 0.0f;
            float sum_x  = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + w * 8u, xv);
                const uint32_t pack = words[w];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float qf = static_cast<float>((pack >> (4u * i)) & 0x0Fu);
                    sum_qx = fmaf(qf, xv[i], sum_qx);
                    sum_x += xv[i];
                }
            }
            acc = fmaf(ds, sum_qx, acc);
            acc = fmaf(neg_dm, sum_x, acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
