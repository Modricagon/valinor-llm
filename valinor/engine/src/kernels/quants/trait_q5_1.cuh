#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ5_1 {
    static constexpr QuantId  kQuantId      = QuantId::Q5_1;
    static constexpr uint32_t kHeaderBytes  = 1024u;
    static constexpr uint32_t kQsOffset     = 1024u;
    static constexpr uint32_t kQhOffset     = 1024u + 4096u;
    static constexpr uint32_t kPayloadBytes = 5120u;
    static constexpr uint32_t kTileBytes    = 6144u;

    struct TileHeader {
        uint32_t dm0, dm1, dm2, dm3; // 4 x {f16 d (lo16), f16 m (hi16)} for sb = 0..3
        uint32_t dm4, dm5, dm6, dm7; // 4 x {f16 d (lo16), f16 m (hi16)} for sb = 4..7
    };

    struct Chunk32 {
        uint4    qs;
        uint32_t qh_mask;
        float    d;
        float    m;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint4 v0 = reinterpret_cast<const uint4*>(tile_ptr)[lane];
        const uint4 v1 = reinterpret_cast<const uint4*>(tile_ptr + 512u)[lane];
        return TileHeader{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint4 v0 = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane);
        const uint4 v1 = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr + 512u) + lane);
        return TileHeader{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    }

    __device__ static __forceinline__ void get_sb_scale_min(
        const TileHeader& h,
        uint32_t sb,
        float& d,
        float& m) {
        uint32_t w = h.dm0;
        if (sb == 1u) {
            w = h.dm1;
        } else if (sb == 2u) {
            w = h.dm2;
        } else if (sb == 3u) {
            w = h.dm3;
        } else if (sb == 4u) {
            w = h.dm4;
        } else if (sb == 5u) {
            w = h.dm5;
        } else if (sb == 6u) {
            w = h.dm6;
        } else if (sb == 7u) {
            w = h.dm7;
        }
        d = u16_f16_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
        m = u16_f16_to_f32(static_cast<uint16_t>(w >> 16u));
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* qs_slab = reinterpret_cast<const uint4*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        c.qs      = qs_slab[sb * 32u + lane];
        c.qh_mask = qh_slab[sb * 32u + lane];
        get_sb_scale_min(h, sb, c.d, c.m);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* qs_slab = reinterpret_cast<const uint4*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        c.qs      = load_u4_nt_dev(qs_slab + sb * 32u + lane);
        c.qh_mask = load_u32_nt_dev(qh_slab + sb * 32u + lane);
        get_sb_scale_min(h, sb, c.d, c.m);
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const uint32_t hm = c.qh_mask >> (half_idx * 16u);
        decode_u32_5bit_8_f16(w0, hm & 0xFFu, c.d, c.m, out);
        decode_u32_5bit_8_f16(w1, (hm >> 8u) & 0xFFu, c.d, c.m, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* qs_u2   = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint2    q    = qs_u2[(sb * 32u + lane) * 2u + half_idx];
        const uint32_t hm   = qh_slab[sb * 32u + lane] >> (half_idx * 16u);
        float d = 0.0f;
        float m = 0.0f;
        get_sb_scale_min(h, sb, d, m);
        decode_u32_5bit_8_f16(q.x, hm & 0xFFu, d, m, out);
        decode_u32_5bit_8_f16(q.y, (hm >> 8u) & 0xFFu, d, m, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* qs_u2   = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint2    q    = qs_u2[(sb * 32u + lane) * 2u + half_idx];
        const uint32_t hm   = qh_slab[sb * 32u + lane] >> (half_idx * 16u);
        float d = 0.0f;
        float m = 0.0f;
        get_sb_scale_min(h, sb, d, m);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t q0 = ((q.x >> (4u * i)) & 0x0Fu) | (((hm >> i) & 1u) << 4u);
            const uint32_t q1 = ((q.y >> (4u * i)) & 0x0Fu) | (((hm >> (i + 8u)) & 1u) << 4u);
            out[i]      = fmaf(static_cast<float>(q0), d, m);
            out[i + 8u] = fmaf(static_cast<float>(q1), d, m);
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h  = load_header(tile_ptr, lane);
        const auto* qs_slab = reinterpret_cast<const uint4*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint4    qs = qs_slab[sb * 32u + lane];
            const uint32_t hm = qh_slab[sb * 32u + lane];
            float d = 0.0f;
            float m = 0.0f;
            get_sb_scale_min(h, sb, d, m);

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
            acc = fmaf(d, sum_qx, acc);
            acc = fmaf(m, sum_x, acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
