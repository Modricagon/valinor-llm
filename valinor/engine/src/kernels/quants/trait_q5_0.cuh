#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ5_0 {
    static constexpr QuantId  kQuantId          = QuantId::Q5_0;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kQsOffset         = 512u;
    static constexpr uint32_t kQhOffset         = 512u + 4096u;
    static constexpr uint32_t kPayloadBytes     = 5120u;
    static constexpr uint32_t kTileBytes        = 5632u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        uint4 d_f16_u4; // 8 x uint16_t binary16 scales for the 8 x 32-elem blocks
    };

    struct Chunk32 {
        uint4    qs;
        uint32_t qh_mask;
        float    d;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d_f16_u4 = reinterpret_cast<const uint4*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d_f16_u4 = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane);
        return h;
    }

    __device__ static __forceinline__ float get_sb_scale(
        const TileHeader& h,
        uint32_t sb) {
        uint32_t w = h.d_f16_u4.x;
        const uint32_t wi = sb >> 1u;
        if (wi == 1u) {
            w = h.d_f16_u4.y;
        } else if (wi == 2u) {
            w = h.d_f16_u4.z;
        } else if (wi == 3u) {
            w = h.d_f16_u4.w;
        }
        const uint16_t bits = static_cast<uint16_t>(((sb & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u));
        return u16_f16_to_f32(bits);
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
        c.d       = get_sb_scale(h, sb);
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
        c.d       = get_sb_scale(h, sb);
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const uint32_t hm = c.qh_mask >> (half_idx * 16u);
        decode_u32_5bit_m16_8_f16(w0, hm & 0xFFu, c.d, out);
        decode_u32_5bit_m16_8_f16(w1, (hm >> 8u) & 0xFFu, c.d, out + 8u);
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
        const float    d    = get_sb_scale(h, sb);
        decode_u32_5bit_m16_8_f16(q.x, hm & 0xFFu, d, out);
        decode_u32_5bit_m16_8_f16(q.y, (hm >> 8u) & 0xFFu, d, out + 8u);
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
        const float    d    = get_sb_scale(h, sb);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const int32_t q0 = static_cast<int32_t>(((q.x >> (4u * i)) & 0x0Fu) | (((hm >> i) & 1u) << 4u)) - 16;
            const int32_t q1 = static_cast<int32_t>(((q.y >> (4u * i)) & 0x0Fu) | (((hm >> (i + 8u)) & 1u) << 4u)) - 16;
            out[i]      = static_cast<float>(q0) * d;
            out[i + 8u] = static_cast<float>(q1) * d;
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* qs_slab = reinterpret_cast<const uint4*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint4    qs = qs_slab[sb * 32u + lane];
            const uint32_t hm = qh_slab[sb * 32u + lane];
            const float    d  = get_sb_scale(h, sb);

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
            acc = fmaf(d, fmaf(-16.0f, sum_x, sum_qx), acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint4;
    struct Raw16Fp8 {
        uint2    q;
        uint32_t qh;
    };

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint4*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float) {
        TileHeader h{};
        h.d_f16_u4 = raw;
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
        r.q  = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset)[idx * 2u + half_idx];
        r.qh = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        return r;
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t hm = raw.qh >> ((chunk16 & 1u) * 16u);
        const float    d  = get_sb_scale(h, chunk16 >> 1u) * w_scale;
        _Float16 h16[16];
        decode_u32_5bit_m16_8_f16(raw.q.x, hm & 0xFFu, d, h16);
        decode_u32_5bit_m16_8_f16(raw.q.y, (hm >> 8u) & 0xFFu, d, h16 + 8u);
        return pack_f16_16_to_fp8_gfx12(h16);
#else
        (void)raw; (void)h; (void)chunk16; (void)w_scale;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
