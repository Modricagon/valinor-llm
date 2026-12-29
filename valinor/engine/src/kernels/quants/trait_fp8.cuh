#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitFP8 {
    static constexpr QuantId  kQuantId          = QuantId::FP8;
    static constexpr uint32_t kHeaderBytes      = 0u;
    static constexpr uint32_t kPayloadBytes     = 8192u;
    static constexpr uint32_t kTileBytes        = 8192u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        uint32_t unused;
    };

    struct Chunk32 {
        const uint4* slab;
        uint32_t     lane;
        uint32_t     sb;
        bool         use_nt;
    };

    // Exact OCP FP8 E4M3FN VALU decode for RDNA3 (gfx11) and host fallback.
    __device__ static __forceinline__ float fp8_e4m3fn_to_f32_valu(uint8_t bits) {
        const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24u;
        const uint32_t exp  = (static_cast<uint32_t>(bits) >> 3u) & 0x0Fu;
        const uint32_t mant = static_cast<uint32_t>(bits) & 0x07u;

        uint32_t u = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                u = sign;
            } else {
                const float val = static_cast<float>(mant) * (1.0f / 512.0f);
                __builtin_memcpy(&u, &val, sizeof(u));
                u |= sign;
            }
        } else if (exp == 15u && mant == 7u) {
            u = sign | 0x7FC00000u;
        } else {
            u = sign | ((exp + 120u) << 23u) | (mant << 20u);
        }

        float out = 0.0f;
        __builtin_memcpy(&out, &u, sizeof(out));
        return out;
    }

    // Decode 4 packed OCP FP8 E4M3FN bytes in one uint32_t to 4 FP32 values:
    //   - RDNA4 (gfx12): native hardware v_cvt_pk_f32_fp8 (2 instructions for 4 weights!)
    //   - RDNA3 (gfx11): exact register-only VALU E4M3FN decode (zero spills!)
    __device__ static __forceinline__ void decode_u32_4_f32(uint32_t pack, float out4[4]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        if constexpr (__builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_f32_fp8)) {
            const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(pack, false);
            const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(pack, true);
            out4[0] = lo[0];
            out4[1] = lo[1];
            out4[2] = hi[0];
            out4[3] = hi[1];
            return;
        }
#endif
        out4[0] = fp8_e4m3fn_to_f32_valu(static_cast<uint8_t>(pack & 0xFFu));
        out4[1] = fp8_e4m3fn_to_f32_valu(static_cast<uint8_t>((pack >> 8u) & 0xFFu));
        out4[2] = fp8_e4m3fn_to_f32_valu(static_cast<uint8_t>((pack >> 16u) & 0xFFu));
        out4[3] = fp8_e4m3fn_to_f32_valu(static_cast<uint8_t>((pack >> 24u) & 0xFFu));
    }

    __device__ static __forceinline__ void decode_u4_16_f16(const uint4& raw, _Float16 out[16]) {
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            float f4[4];
            decode_u32_4_f32(words[w], f4);
            out[w * 4u + 0u] = static_cast<_Float16>(f4[0]);
            out[w * 4u + 1u] = static_cast<_Float16>(f4[1]);
            out[w * 4u + 2u] = static_cast<_Float16>(f4[2]);
            out[w * 4u + 3u] = static_cast<_Float16>(f4[3]);
        }
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__,
        uint32_t) {
        return TileHeader{0u};
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__,
        uint32_t) {
        return TileHeader{0u};
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t sb) {
        return Chunk32{reinterpret_cast<const uint4*>(tile_ptr), lane, sb, false};
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t sb) {
        return Chunk32{reinterpret_cast<const uint4*>(tile_ptr), lane, sb, true};
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t c16 = c.sb * 2u + half_idx;
        const uint4    raw = c.use_nt ? load_u4_nt_dev(c.slab + c16 * 32u + c.lane) : c.slab[c16 * 32u + c.lane];
        decode_u4_16_f16(raw, out);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        const uint4 raw  = slab[chunk16 * 32u + lane];
        decode_u4_16_f16(raw, out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        const uint4 raw  = slab[chunk16 * 32u + lane];
        decode_u32_4_f32(raw.x, out + 0u);
        decode_u32_4_f32(raw.y, out + 4u);
        decode_u32_4_f32(raw.z, out + 8u);
        decode_u32_4_f32(raw.w, out + 12u);
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t c16 = 0; c16 < 16u; ++c16) {
            const uint4 raw = slab[c16 * 32u + lane];
            float xv0[8];
            float xv1[8];
            load_x8_f32(x_f16, K, k_tile_base + c16 * 16u, xv0);
            load_x8_f32(x_f16, K, k_tile_base + c16 * 16u + 8u, xv1);
            float f0[4];
            float f1[4];
            float f2[4];
            float f3[4];
            decode_u32_4_f32(raw.x, f0);
            decode_u32_4_f32(raw.y, f1);
            decode_u32_4_f32(raw.z, f2);
            decode_u32_4_f32(raw.w, f3);
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                acc = fmaf(f0[i], xv0[i], acc);
                acc = fmaf(f1[i], xv0[i + 4u], acc);
                acc = fmaf(f2[i], xv1[i], acc);
                acc = fmaf(f3[i], xv1[i + 4u], acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) zero-dequant native OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint32_t;
    using Raw16Fp8  = uint4;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__,
        uint32_t) {
        return 0u;
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8&,
        float) {
        return TileHeader{0u};
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        return slab[chunk16 * 32u + lane];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader&,
        uint32_t,
        float) {
        return raw; // Already native OCP FP8 E4M3FN — zero ALU ops!
    }
};

} // namespace valinor::engine::kernels::device
