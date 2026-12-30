#pragma once

#define VALINOR_NEED_IQ1S_GRID
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ1M {
    static constexpr QuantId  kQuantId      = QuantId::IQ1_M;
    static constexpr uint32_t kHeaderBytes  = 384u;
    static constexpr uint32_t kQsOffset     = 384u;
    static constexpr uint32_t kQhOffset     = 384u + 1024u;
    static constexpr uint32_t kPayloadBytes = 1536u;
    static constexpr uint32_t kTileBytes        = 1920u;
    static constexpr uint32_t kLutBytes         = sizeof(iq_dev::kDevGridIq1S); // 4 KiB LDS LUT (0 extra LDS!)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float d;
        uint2 sc; // 4 x uint16 scales[0..3]
    };

    struct Chunk32 {
        uint32_t qs4;
        uint32_t qh16;
        float    dl1;
        float    dl2;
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
        h.d  = reinterpret_cast<const float*>(tile_ptr)[lane];
        h.sc = reinterpret_cast<const uint2*>(tile_ptr + 128u)[lane];
        return h;
    }

    struct RawHdrNt {
        float d;
        uint2 sc;
    };

    struct RawChunkNt {
        uint32_t qs4;
        uint32_t qh16;
    };

    __device__ static __forceinline__ TileHeader unpack_header(const RawHdrNt& raw) {
        TileHeader h{};
        h.d  = raw.d;
        h.sc = raw.sc;
        return h;
    }

    __device__ static __forceinline__ RawHdrNt load_raw_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return RawHdrNt{
            load_f32_nt_dev(reinterpret_cast<const float*>(tile_ptr) + lane),
            load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr + 128u) + lane)};
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(load_raw_header_nt(tile_ptr, lane));
    }

    __device__ static __forceinline__ RawChunkNt load_raw_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t sb) {
        const uint32_t idx = sb * 32u + lane;
        return RawChunkNt{
            load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset) + idx),
            static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset)[idx])};
    }

    __device__ static __forceinline__ Chunk32 make_chunk32(
        const RawChunkNt& raw,
        const TileHeader& h,
        uint32_t sb) {
        Chunk32 c{};
        c.qs4  = raw.qs4;
        c.qh16 = raw.qh16;
        get_sb_scales(h, sb, c.dl1, c.dl2);
        return c;
    }

    __device__ static __forceinline__ void get_sb_scales(
        const TileHeader& h,
        uint32_t sb,
        float& dl1,
        float& dl2) {
        const uint32_t u32  = (sb < 4u) ? h.sc.x : h.sc.y;
        const uint32_t sc16 = (((sb >> 1u) & 1u) == 0u) ? (u32 & 0xFFFFu) : (u32 >> 16u);
        const uint32_t sh   = 6u * (sb & 1u);
        dl1 = h.d * static_cast<float>(2u * ((sc16 >> (sh + 0u)) & 7u) + 1u);
        dl2 = h.d * static_cast<float>(2u * ((sc16 >> (sh + 3u)) & 7u) + 1u);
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
        get_sb_scales(h, sb, c.dl1, c.dl2);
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
        get_sb_scales(h, sb, c.dl1, c.dl2);
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t grid_idx,
        float dl,
        float delta_m1,
        _Float16* out8) {
        const uint32_t packed = static_cast<uint32_t>(iq_dev::kDevGridIq1S[grid_idx & 2047u]);
        decode_u16_2bit_8_f16(packed, dl, dl * delta_m1, out8);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const float    dl   = (half_idx == 0u) ? c.dl1 : c.dl2;
        const uint32_t l0   = half_idx * 2u;
        const uint32_t l1   = l0 + 1u;
        const uint32_t nib0 = (c.qh16 >> (4u * l0)) & 0x0Fu;
        const uint32_t nib1 = (c.qh16 >> (4u * l1)) & 0x0Fu;
        const uint32_t i0   = ((c.qs4 >> (8u * l0)) & 0xFFu) | ((nib0 & 7u) << 8u);
        const uint32_t i1   = ((c.qs4 >> (8u * l1)) & 0xFFu) | ((nib1 & 7u) << 8u);
        // Issue both L0-cached 16-bit codebook loads back-to-back before scale/bias decode!
        const uint32_t p0   = static_cast<uint32_t>(iq_dev::kDevGridIq1S[i0 & 2047u]);
        const uint32_t p1   = static_cast<uint32_t>(iq_dev::kDevGridIq1S[i1 & 2047u]);
        const float    dm0  = (nib0 & 8u) ? -1.125f : -0.875f;
        const float    dm1  = (nib1 & 8u) ? -1.125f : -0.875f;
        decode_u16_2bit_8_f16(p0, dl, dl * dm0, out);
        decode_u16_2bit_8_f16(p1, dl, dl * dm1, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const auto*    lut_u16 = reinterpret_cast<const uint16_t*>(lds_lut);
        const float    dl   = (half_idx == 0u) ? c.dl1 : c.dl2;
        const uint32_t l0   = half_idx * 2u;
        const uint32_t l1   = l0 + 1u;
        const uint32_t nib0 = (c.qh16 >> (4u * l0)) & 0x0Fu;
        const uint32_t nib1 = (c.qh16 >> (4u * l1)) & 0x0Fu;
        const uint32_t i0   = ((c.qs4 >> (8u * l0)) & 0xFFu) | ((nib0 & 7u) << 8u);
        const uint32_t i1   = ((c.qs4 >> (8u * l1)) & 0xFFu) | ((nib1 & 7u) << 8u);
        const uint32_t p0   = static_cast<uint32_t>(lut_u16[i0 & 2047u]);
        const uint32_t p1   = static_cast<uint32_t>(lut_u16[i1 & 2047u]);
        const float    dm0  = (nib0 & 8u) ? -1.125f : -0.875f;
        const float    dm1  = (nib1 & 8u) ? -1.125f : -0.875f;
        decode_u16_2bit_8_f16(p0, dl, dl * dm0, out);
        decode_u16_2bit_8_f16(p1, dl, dl * dm1, out + 8u);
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
        const float    dl       = (half_idx == 0u) ? c.dl1 : c.dl2;
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t l      = half_idx * 2u + sub;
            const uint32_t nib    = (c.qh16 >> (4u * l)) & 0x0Fu;
            const uint32_t gi     = ((c.qs4 >> (8u * l)) & 0xFFu) | ((nib & 7u) << 8u);
            const float    bias   = dl * ((nib & 8u) ? -1.125f : -0.875f);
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
        const TileHeader h  = load_header_nt(tile_ptr, lane);
        const auto* qs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset);
        const auto* lut_u16 = reinterpret_cast<const uint16_t*>(lds_lut);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx  = sb * 32u + lane;
            const uint32_t qs4  = load_u32_nt_dev(qs_slab + idx);
            const uint32_t qh16 = static_cast<uint32_t>(load_u16_nt_dev(qh_slab + idx));
            float dl1 = 0.0f;
            float dl2 = 0.0f;
            get_sb_scales(h, sb, dl1, dl2);
            const float dls[2] = {dl1, dl2};
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                float half_sum = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t l = half * 2u + sub;
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                    const uint32_t nib    = (qh16 >> (4u * l)) & 0x0Fu;
                    const uint32_t gi     = ((qs4 >> (8u * l)) & 0xFFu) | ((nib & 7u) << 8u);
                    const float    dm1    = (nib & 8u) ? -1.125f : -0.875f;
                    const uint32_t packed = static_cast<uint32_t>(lut_u16[gi & 2047u]);
                    float sum_ux = 0.0f;
                    float sum_x  = 0.0f;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float u = static_cast<float>((packed >> (2u * j)) & 3u);
                        sum_ux = fmaf(u, xv[j], sum_ux);
                        sum_x += xv[j];
                    }
                    half_sum += fmaf(dm1, sum_x, sum_ux);
                }
                acc = fmaf(dls[half], half_sum, acc);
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
        const TileHeader h  = load_header_nt(tile_ptr, lane);
        const auto* qs_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQsOffset);
        const auto* qh_slab = reinterpret_cast<const uint16_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            const uint32_t idx  = sb * 32u + lane;
            const uint32_t qs4  = load_u32_nt_dev(qs_slab + idx);
            const uint32_t qh16 = static_cast<uint32_t>(load_u16_nt_dev(qh_slab + idx));
            float dl1 = 0.0f;
            float dl2 = 0.0f;
            get_sb_scales(h, sb, dl1, dl2);
            const float dls[2] = {dl1, dl2};
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                float half_sum = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t l = half * 2u + sub;
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + l * 8u, xv);
                    const uint32_t nib    = (qh16 >> (4u * l)) & 0x0Fu;
                    const uint32_t gi     = ((qs4 >> (8u * l)) & 0xFFu) | ((nib & 7u) << 8u);
                    const float    dm1    = (nib & 8u) ? -1.125f : -0.875f;
                    const uint32_t packed = static_cast<uint32_t>(iq_dev::kDevGridIq1S[gi]);
                    float sum_ux = 0.0f;
                    float sum_x  = 0.0f;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float u = static_cast<float>((packed >> (2u * j)) & 3u);
                        sum_ux = fmaf(u, xv[j], sum_ux);
                        sum_x += xv[j];
                    }
                    half_sum += fmaf(dm1, sum_x, sum_ux);
                }
                acc = fmaf(dls[half], half_sum, acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface (direct FP32->FP8, zero FP16 round-trip!)
    // CAT3-R4-MED-1: Keep RawHdrFp8 = float (1 VGPR instead of 3!) and load sc on new_kt (1/8 iters)
    // in unpack_hdr_fp8_ptr so k_swiglu_prefill_gfx12_fp8_64x128 fits cleanly <= 128 VGPRs (0 B spill)!
    using RawHdrFp8 = float;
    using Raw16Fp8  = uint2; // x = qs4, y = qh16

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const float*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8_ptr(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h{};
        h.d  = raw * w_scale;
        h.sc = reinterpret_cast<const uint2*>(tile_ptr + 128u)[lane];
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
        uint32_t p01; // lo16 = p0, hi16 = p1 (saves 1 VGPR -> <= 128 VGPRs in SwiGLU!)
    };

    __device__ static __forceinline__ Grid16Fp8 prefetch_grid_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader&,
        uint32_t chunk16) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t l0   = (chunk16 & 1u) * 2u;
        const uint32_t l1   = l0 + 1u;
        const uint32_t nib0 = (raw.y >> (4u * l0)) & 0x0Fu;
        const uint32_t nib1 = (raw.y >> (4u * l1)) & 0x0Fu;
        const uint32_t i0   = ((raw.x >> (8u * l0)) & 0xFFu) | ((nib0 & 7u) << 8u);
        const uint32_t i1   = ((raw.x >> (8u * l1)) & 0xFFu) | ((nib1 & 7u) << 8u);
        const uint32_t p0   = static_cast<uint32_t>(iq_dev::kDevGridIq1S[i0 & 2047u]);
        const uint32_t p1   = static_cast<uint32_t>(iq_dev::kDevGridIq1S[i1 & 2047u]);
        return Grid16Fp8{p0 | (p1 << 16u)};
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
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        float dl1 = 0.0f, dl2 = 0.0f;
        get_sb_scales(h, sb, dl1, dl2);
        const float    dl   = (half_idx == 0u) ? dl1 : dl2;
        const uint32_t l0   = half_idx * 2u;
        const uint32_t l1   = l0 + 1u;
        const uint32_t nib0 = (raw.y >> (4u * l0)) & 0x0Fu;
        const uint32_t nib1 = (raw.y >> (4u * l1)) & 0x0Fu;
        const uint2    lo   = decode_u16_2bit_8_fp8_gfx12(grid.p01 & 0xFFFFu, dl, dl * ((nib0 & 8u) ? -1.125f : -0.875f));
        __builtin_amdgcn_sched_barrier(0);
        const uint2    hi   = decode_u16_2bit_8_fp8_gfx12(grid.p01 >> 16u, dl, dl * ((nib1 & 8u) ? -1.125f : -0.875f));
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
