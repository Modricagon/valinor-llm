#pragma once

#define VALINOR_NEED_IQ1S_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ1S {
    static constexpr QuantId  kQuantId      = QuantId::IQ1_S;
    static constexpr uint32_t kHeaderBytes  = 128u;
    static constexpr uint32_t kQsOffset     = 128u;
    static constexpr uint32_t kQhOffset     = 128u + 1024u;
    static constexpr uint32_t kPayloadBytes = 1536u;
    static constexpr uint32_t kTileBytes        = 1664u;
    static constexpr uint32_t kLutBytes         = sizeof(iq_dev::kDevGridIq1S); // 4 KiB LDS LUT (0 extra LDS!)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float d;
    };

    struct Chunk32 {
        uint32_t qs4;
        uint32_t qh16;
        float    d; // defer scale/bias unpack to decode so load_chunk32_nt never stalls on qh16
    };

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
        coop_load_lut_u4_lds(lds_lut, iq_dev::kDevGridIq1S, kLutBytes, tid, n_threads);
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

    __device__ static __forceinline__ void chunk_dl_bias(const Chunk32& c, float& dl, float& bias) {
        dl   = c.d * static_cast<float>(2u * ((c.qh16 >> 12u) & 7u) + 1u);
        bias = dl * ((c.qh16 & 0x8000u) ? -1.125f : -0.875f);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs4  = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset)[idx];
        c.qh16 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset)[idx]);
        c.d    = h.d;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs4  = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset) + idx);
        // 512B qh slab (64B/sb): L1-cached so adjacent sb pairs share each 128B cache line.
        c.qh16 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset)[idx]);
        c.d    = h.d;
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t grid_idx,
        float dl,
        float bias,
        _Float16* out8) {
        const uint32_t packed = static_cast<uint32_t>(iq_dev::kDevGridIq1S[grid_idx & 2047u]);
        decode_u16_2bit_8_f16(packed, dl, bias, out8);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t l0 = half_idx * 2u;
        const uint32_t l1 = l0 + 1u;
        const uint32_t i0 = ((c.qs4 >> (8u * l0)) & 0xFFu) | (((c.qh16 >> (3u * l0)) & 7u) << 8u);
        const uint32_t i1 = ((c.qs4 >> (8u * l1)) & 0xFFu) | (((c.qh16 >> (3u * l1)) & 7u) << 8u);
        // Issue both L0-cached 16-bit codebook loads back-to-back before scale/bias decode!
        const uint32_t p0 = static_cast<uint32_t>(iq_dev::kDevGridIq1S[i0 & 2047u]);
        const uint32_t p1 = static_cast<uint32_t>(iq_dev::kDevGridIq1S[i1 & 2047u]);
        float dl = 0.0f, bias = 0.0f;
        chunk_dl_bias(c, dl, bias);
        decode_u16_2bit_8_f16(p0, dl, bias, out);
        decode_u16_2bit_8_f16(p1, dl, bias, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const auto*    lut_u16 = reinterpret_cast<const uint16_t*>(lds_lut);
        const uint32_t l0 = half_idx * 2u;
        const uint32_t l1 = l0 + 1u;
        const uint32_t i0 = ((c.qs4 >> (8u * l0)) & 0xFFu) | (((c.qh16 >> (3u * l0)) & 7u) << 8u);
        const uint32_t i1 = ((c.qs4 >> (8u * l1)) & 0xFFu) | (((c.qh16 >> (3u * l1)) & 7u) << 8u);
        const uint32_t p0 = static_cast<uint32_t>(lut_u16[i0 & 2047u]);
        const uint32_t p1 = static_cast<uint32_t>(lut_u16[i1 & 2047u]);
        float dl = 0.0f, bias = 0.0f;
        chunk_dl_bias(c, dl, bias);
        decode_u16_2bit_8_f16(p0, dl, bias, out);
        decode_u16_2bit_8_f16(p1, dl, bias, out + 8u);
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
        float dl = 0.0f, bias = 0.0f;
        chunk_dl_bias(c, dl, bias);
        const uint32_t half_idx = chunk16 & 1u;
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t l      = half_idx * 2u + sub;
            const uint32_t gi     = ((c.qs4 >> (8u * l)) & 0xFFu) | (((c.qh16 >> (3u * l)) & 7u) << 8u);
            const uint32_t packed = static_cast<uint32_t>(iq_dev::kDevGridIq1S[gi]);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float u = static_cast<float>((packed >> (2u * j)) & 3u);
                out[sub * 8u + j] = fmaf(u, dl, bias);
            }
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
        const auto* qs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset);
        const auto* lut_u16 = reinterpret_cast<const uint16_t*>(lds_lut);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint32_t qs4   = load_u32_nt_dev(qs_slab + idx);
            const uint32_t qh16  = static_cast<uint32_t>(qh_slab[idx]);
            const float    dl    = h.d * static_cast<float>(2u * ((qh16 >> 12u) & 7u) + 1u);
            const float    dm1   = (qh16 & 0x8000u) ? -1.125f : -0.875f;
            float sum_ux = 0.0f;
            float sum_x  = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t gi     = ((qs4 >> (8u * l)) & 0xFFu) | (((qh16 >> (3u * l)) & 7u) << 8u);
                const uint32_t packed = static_cast<uint32_t>(lut_u16[gi & 2047u]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float u = static_cast<float>((packed >> (2u * j)) & 3u);
                    sum_ux = fmaf(u, xv[j], sum_ux);
                    sum_x += xv[j];
                }
            }
            acc = fmaf(dl, fmaf(dm1, sum_x, sum_ux), acc);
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
        const auto* qs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx   = sb * 32u + lane;
            const uint32_t qs4   = load_u32_nt_dev(qs_slab + idx);
            const uint32_t qh16  = static_cast<uint32_t>(qh_slab[idx]);
            const float    dl    = h.d * static_cast<float>(2u * ((qh16 >> 12u) & 7u) + 1u);
            const float    dm1   = (qh16 & 0x8000u) ? -1.125f : -0.875f;
            float sum_ux = 0.0f;
            float sum_x  = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                const uint32_t gi     = ((qs4 >> (8u * l)) & 0xFFu) | (((qh16 >> (3u * l)) & 7u) << 8u);
                const uint32_t packed = static_cast<uint32_t>(iq_dev::kDevGridIq1S[gi]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float u = static_cast<float>((packed >> (2u * j)) & 3u);
                    sum_ux = fmaf(u, xv[j], sum_ux);
                    sum_x += xv[j];
                }
            }
            acc = fmaf(dl, fmaf(dm1, sum_x, sum_ux), acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface (direct FP32->FP8, zero FP16 round-trip!)
    using RawHdrFp8 = float;
    using Raw16Fp8  = uint2; // x = qs4, y = qh16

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
        const uint32_t idx  = (chunk16 >> 1u) * 32u + lane;
        const uint32_t qs4  = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset)[idx];
        const uint32_t qh16 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset)[idx]);
        return make_uint2(qs4, qh16);
    }

    struct Grid16Fp8 {
        uint32_t p0;
        uint32_t p1;
    };

    __device__ static __forceinline__ Grid16Fp8 prefetch_grid_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader&,
        uint32_t chunk16) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t l0 = (chunk16 & 1u) * 2u;
        const uint32_t l1 = l0 + 1u;
        const uint32_t i0 = ((raw.x >> (8u * l0)) & 0xFFu) | (((raw.y >> (3u * l0)) & 7u) << 8u);
        const uint32_t i1 = ((raw.x >> (8u * l1)) & 0xFFu) | (((raw.y >> (3u * l1)) & 7u) << 8u);
        return Grid16Fp8{
            static_cast<uint32_t>(iq_dev::kDevGridIq1S[i0 & 2047u]),
            static_cast<uint32_t>(iq_dev::kDevGridIq1S[i1 & 2047u])};
#else
        (void)raw; (void)chunk16;
        return Grid16Fp8{};
#endif
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8_with_grid(
        const Raw16Fp8& raw,
        const Grid16Fp8& grid,
        const TileHeader& h,
        uint32_t,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const float dl   = h.d * static_cast<float>(2u * ((raw.y >> 12u) & 7u) + 1u);
        const float bias = dl * ((raw.y & 0x8000u) ? -1.125f : -0.875f);
        const uint2 lo   = decode_u16_2bit_8_fp8_gfx12(grid.p0, dl, bias);
        __builtin_amdgcn_sched_barrier(0);
        const uint2 hi   = decode_u16_2bit_8_fp8_gfx12(grid.p1, dl, bias);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)grid; (void)h;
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
