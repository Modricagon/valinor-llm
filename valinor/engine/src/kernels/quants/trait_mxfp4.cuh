#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitMXFP4 {
    static constexpr QuantId  kQuantId      = QuantId::MXFP4;
    static constexpr uint32_t kHeaderBytes  = 256u;
    static constexpr uint32_t kPayloadBytes = 4096u;
    static constexpr uint32_t kTileBytes    = 4352u;

    struct TileHeader {
        uint2 e_u2; // 8 x uint8_t E8M0 exponents for the 8 x 32-elem sub-blocks
    };

    struct Chunk32 {
        uint4 qs;
        float d_half;
    };

    __device__ static __forceinline__ float e8m0_to_f32_half_dev(uint8_t e) {
        const uint32_t bits = (e == 255u)
                                  ? 0u
                                  : ((e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23u));
        float out = 0.0f;
        __builtin_memcpy(&out, &bits, sizeof(out));
        return out;
    }

    // Register-only OCP E2M1 (doubled) LUT via v_perm_b32 — ZERO LDS, ZERO scratch spill!
    // Magnitudes for idx 0..7: {0, 1, 2, 3, 4, 6, 8, 12}; bit 3 is sign.
    __device__ static __forceinline__ float fp4_e2m1_doubled_dev(uint32_t nibble) {
        const uint32_t idx = nibble & 7u;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx) & 0xFFu;
#else
        static constexpr uint8_t kMag[8] = {0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u};
        const uint32_t mag = kMag[idx];
#endif
        const int32_t sv = ((nibble & 8u) != 0u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
        return static_cast<float>(sv);
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.e_u2 = reinterpret_cast<const uint2*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ float get_sb_scale_half(
        const TileHeader& h,
        uint32_t sb) {
        const uint32_t w = (sb < 4u) ? h.e_u2.x : h.e_u2.y;
        const uint8_t  e = static_cast<uint8_t>((w >> ((sb & 3u) * 8u)) & 0xFFu);
        return e8m0_to_f32_half_dev(e);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs     = payload[sb * 32u + lane];
        c.d_half = get_sb_scale_half(h, sb);
        return c;
    }

    __device__ static __forceinline__ void decode_u32_8_f16(
        uint32_t w,
        float d_half,
        _Float16* out8) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const float qv = fp4_e2m1_doubled_dev((w >> (4u * i)) & 0x0Fu);
            out8[i] = static_cast<_Float16>(qv * d_half);
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        decode_u32_8_f16(w0, c.d_half, out);
        decode_u32_8_f16(w1, c.d_half, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2    q        = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        const float    d_half   = get_sb_scale_half(h, sb);
        decode_u32_8_f16(q.x, d_half, out);
        decode_u32_8_f16(q.y, d_half, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2    q        = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        const float    d_half   = get_sb_scale_half(h, sb);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i]      = fp4_e2m1_doubled_dev((q.x >> (4u * i)) & 0x0Fu) * d_half;
            out[i + 8u] = fp4_e2m1_doubled_dev((q.y >> (4u * i)) & 0x0Fu) * d_half;
        }
    }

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
            const uint4 qs     = payload[sb * 32u + lane];
            const float d_half = get_sb_scale_half(h, sb);
            const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + w * 8u, xv);
                const uint32_t pack = words[w];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float qv = fp4_e2m1_doubled_dev((pack >> (4u * i)) & 0x0Fu);
                    sum_qx = fmaf(qv, xv[i], sum_qx);
                }
            }
            acc = fmaf(d_half, sum_qx, acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
