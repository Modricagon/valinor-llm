#pragma once

#define VALINOR_NEED_IQ5NL_LUT
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ5K {
    static constexpr QuantId  kQuantId          = QuantId::IQ5_K;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kQsOffset         = 512u;
    static constexpr uint32_t kQhOffset         = 512u + 4096u;
    static constexpr uint32_t kPayloadBytes     = 5120u;
    static constexpr uint32_t kTileBytes        = 5632u;
    static constexpr uint32_t kLutBytes         = 64u; // 32 x FP16 in LDS on gfx11 (0 extra LDS bytes; zero __constant__ stalls!)
    static constexpr bool     kLdsLutGfx11Only  = true; // On gfx12, avoid LDS coop-init + pipe contention (CAT3-R2-MED-1)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d;
        uint32_t extra;    // 16 bits: 1 shift flag per 16-elem sub-block
        uint32_t scales_h; // 4 bytes: 2 x 2-bit high scale bits per sb
        uint2    scales_l; // 8 bytes: scales_l[sb] lo4=half0, hi4=half1
    };

    struct Chunk32 {
        uint4    qs;
        uint32_t qh;
        float    dl0;
        float    dl1;
        uint32_t shift_pair;
    };

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.extra    = raw.x >> 16u;
        h.scales_h = raw.y;
        h.scales_l = make_uint2(raw.z, raw.w);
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

    __device__ static __forceinline__ float get_sb16_dl(const TileHeader& h, uint32_t sb16) {
        const uint32_t sb   = sb16 >> 1u;
        const uint32_t half = sb16 & 1u;
        const uint32_t sh   = (h.scales_h >> (4u * sb)) & 0x0Fu;
        const uint32_t w    = (sb < 4u) ? h.scales_l.x : h.scales_l.y;
        const uint32_t sl   = (w >> ((sb & 3u) * 8u)) & 0xFFu;
        const uint32_t raw6 = (half == 0u) ? ((sl & 0x0Fu) | ((sh << 4u) & 0x30u))
                                           : ((sl >> 4u) | ((sh << 2u) & 0x30u));
        return h.d * static_cast<float>(static_cast<int32_t>(raw6) - 32);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs         = reinterpret_cast<const uint4*>(tile_ptr + kQsOffset)[idx];
        c.qh         = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        c.dl0        = get_sb16_dl(h, sb * 2u);
        c.dl1        = get_sb16_dl(h, sb * 2u + 1u);
        c.shift_pair = (h.extra >> (sb * 2u)) & 3u;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.qs         = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr + kQsOffset) + idx);
        c.qh         = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset) + idx);
        c.dl0        = get_sb16_dl(h, sb * 2u);
        c.dl1        = get_sb16_dl(h, sb * 2u + 1u);
        c.shift_pair = (h.extra >> (sb * 2u)) & 3u;
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t w,
        uint32_t hm8,
        float dl,
        uint32_t shift_flag,
        _Float16* out8) {
        const uint32_t lut_bits = iq_dev::iq5nl_lane_f16_bits();
        iq_dev::decode_iq5nl_shift_8_f16(w, hm8, dl, shift_flag, lut_bits, out8);
    }

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t /*n_threads*/) {
        if (tid < 16u) {
            lds_lut[tid] = reinterpret_cast<const uint32_t*>(iq_dev::kDevIq5NlF16)[tid];
        }
    }

    __device__ static __forceinline__ void decode_8_f16_lds(
        uint32_t w,
        uint32_t hm8,
        float dl,
        uint32_t shift_flag,
        const _Float16* __restrict__ lut16,
        _Float16* out8) {
        const float bias = shift_flag ? (2.0f * dl) : 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t q5 = ((w >> (4u * i)) & 0x0Fu) | (((hm8 >> i) & 1u) << 4u);
            out8[i] = static_cast<_Float16>(fmaf(static_cast<float>(lut16[q5]), dl, bias));
        }
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const auto*    lut16 = reinterpret_cast<const _Float16*>(lds_lut);
        const uint32_t w0    = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1    = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const uint32_t hm16  = c.qh >> (half_idx * 16u);
        const float    dl    = (half_idx == 0u) ? c.dl0 : c.dl1;
        const uint32_t sh    = (c.shift_pair >> half_idx) & 1u;
        decode_8_f16_lds(w0, hm16, dl, sh, lut16, out);
        decode_8_f16_lds(w1, hm16 >> 8u, dl, sh, lut16, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0   = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1   = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const uint32_t hm16 = c.qh >> (half_idx * 16u);
        const float    dl   = (half_idx == 0u) ? c.dl0 : c.dl1;
        const uint32_t sh   = (c.shift_pair >> half_idx) & 1u;
        decode_8_f16(w0, hm16, dl, sh, out);
        decode_8_f16(w1, hm16 >> 8u, dl, sh, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const uint2    q        = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset)[idx * 2u + half_idx];
        const uint32_t hm16     = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx] >> (half_idx * 16u);
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra >> chunk16) & 1u;
        decode_8_f16(q.x, hm16, dl, sh, out);
        decode_8_f16(q.y, hm16 >> 8u, dl, sh, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const uint2    q        = reinterpret_cast<const uint2*>(tile_ptr + kQsOffset)[idx * 2u + half_idx];
        const uint32_t hm16     = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx] >> (half_idx * 16u);
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra >> chunk16) & 1u;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t q0 = ((q.x >> (4u * i)) & 0x0Fu) | (((hm16 >> i) & 1u) << 4u);
            const uint32_t q1 = ((q.y >> (4u * i)) & 0x0Fu) | (((hm16 >> (i + 8u)) & 1u) << 4u);
            out[i]      = static_cast<float>(iq_dev::iq5nl_val_dev(q0, sh)) * dl;
            out[i + 8u] = static_cast<float>(iq_dev::iq5nl_val_dev(q1, sh)) * dl;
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
            const uint32_t idx = sb * 32u + lane;
            const uint4    qs  = qs_slab[idx];
            const uint32_t qh  = qh_slab[idx];
            const uint32_t wpair[2][2] = {{qs.x, qs.y}, {qs.z, qs.w}};
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t sb16 = sb * 2u + half;
                const float    dl   = get_sb16_dl(h, sb16);
                const uint32_t sh   = (h.extra >> sb16) & 1u;
                const uint32_t hm16 = qh >> (half * 16u);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t w = 0; w < 2u; ++w) {
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + w * 8u, xv);
                    const uint32_t pack = wpair[half][w];
                    const uint32_t hm8  = hm16 >> (w * 8u);
                    #pragma unroll
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t q5 = ((pack >> (4u * i)) & 0x0Fu) | (((hm8 >> i) & 1u) << 4u);
                        sum_qx = fmaf(static_cast<float>(iq_dev::iq5nl_val_dev(q5, sh)), xv[i], sum_qx);
                    }
                }
                acc = fmaf(dl, sum_qx, acc);
            }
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
        float w_scale) {
        TileHeader h = unpack_header(raw);
        h.d *= w_scale;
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
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t hm16     = raw.qh >> ((chunk16 & 1u) * 16u);
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra >> chunk16) & 1u;
        const uint32_t lut_bits = iq_dev::iq5nl_lane_f32_bits();
        const uint2    lo       = iq_dev::decode_iq5nl_shift_8_fp8_gfx12(raw.q.x, hm16 & 0xFFu, dl, sh, lut_bits);
        const uint2    hi       = iq_dev::decode_iq5nl_shift_8_fp8_gfx12(raw.q.y, (hm16 >> 8u) & 0xFFu, dl, sh, lut_bits);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
