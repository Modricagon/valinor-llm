#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ5K {
    static constexpr QuantId  kQuantId      = QuantId::Q5_K;
    static constexpr uint32_t kHeaderBytes  = 512u;
    static constexpr uint32_t kQsBytes      = 4096u;
    static constexpr uint32_t kQhOffset     = 512u + 4096u;
    static constexpr uint32_t kPayloadBytes = 5120u;
    static constexpr uint32_t kTileBytes    = 5632u;

    struct TileHeader {
        float    d;
        float    neg_dmin;
        uint32_t sc_lo;
        uint32_t sc_hi;
        uint32_t m_lo;
        uint32_t m_hi;
    };

    struct Chunk32 {
        uint4    qs;
        uint32_t qh_mask;
        float    ds;
        float    neg_dm;
    };

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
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

    __device__ static __forceinline__ void get_sb_scale_min(
        const TileHeader& h,
        uint32_t sb,
        float& ds,
        float& neg_dm) {
        const uint32_t sc_word = (sb < 4u) ? h.sc_lo : h.sc_hi;
        const uint32_t m_word  = (sb < 4u) ? h.m_lo : h.m_hi;
        const uint32_t shift   = (sb & 3u) * 8u;
        ds     = h.d * static_cast<float>((sc_word >> shift) & 0xFFu);
        neg_dm = h.neg_dmin * static_cast<float>((m_word >> shift) & 0xFFu);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* qs_slab = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        c.qs      = qs_slab[sb * 32u + lane];
        c.qh_mask = qh_slab[sb * 32u + lane];
        get_sb_scale_min(h, sb, c.ds, c.neg_dm);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* qs_slab = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        c.qs      = load_u4_nt_dev(qs_slab + sb * 32u + lane);
        c.qh_mask = load_u32_nt_dev(qh_slab + sb * 32u + lane);
        get_sb_scale_min(h, sb, c.ds, c.neg_dm);
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const uint32_t hm = c.qh_mask >> (half_idx * 16u);
        decode_u32_5bit_8_f16(w0, hm & 0xFFu, c.ds, c.neg_dm, out);
        decode_u32_5bit_8_f16(w1, (hm >> 8u) & 0xFFu, c.ds, c.neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* qs_u2   = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint2    q  = qs_u2[(sb * 32u + lane) * 2u + half_idx];
        const uint32_t hm = qh_slab[sb * 32u + lane] >> (half_idx * 16u);
        float ds = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, sb, ds, neg_dm);
        decode_u32_5bit_8_f16(q.x, hm & 0xFFu, ds, neg_dm, out);
        decode_u32_5bit_8_f16(q.y, (hm >> 8u) & 0xFFu, ds, neg_dm, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* qs_u2   = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint2    q  = qs_u2[(sb * 32u + lane) * 2u + half_idx];
        const uint32_t hm = qh_slab[sb * 32u + lane] >> (half_idx * 16u);
        float ds = 0.0f;
        float neg_dm = 0.0f;
        get_sb_scale_min(h, sb, ds, neg_dm);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t q0 = ((q.x >> (4u * i)) & 0x0Fu) | (((hm >> i) & 1u) << 4u);
            const uint32_t q1 = ((q.y >> (4u * i)) & 0x0Fu) | (((hm >> (i + 8u)) & 1u) << 4u);
            out[i]      = fmaf(static_cast<float>(q0), ds, neg_dm);
            out[i + 8u] = fmaf(static_cast<float>(q1), ds, neg_dm);
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* qs_slab = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint4    qs = qs_slab[sb * 32u + lane];
            const uint32_t hm = qh_slab[sb * 32u + lane];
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
                const uint32_t hb   = hm >> (w * 8u);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const uint32_t q5 = ((pack >> (4u * i)) & 0x0Fu) | (((hb >> i) & 1u) << 4u);
                    sum_qx = fmaf(static_cast<float>(q5), xv[i], sum_qx);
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
