#pragma once

#define VALINOR_NEED_IQ6NL_LUT
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ6K {
    static constexpr QuantId  kQuantId          = QuantId::IQ6_K;
    static constexpr uint32_t kHeaderBytes      = 640u;
    static constexpr uint32_t kQlOffset         = 640u;
    static constexpr uint32_t kQhOffset         = 640u + 4096u;
    static constexpr uint32_t kPayloadBytes     = 6144u;
    static constexpr uint32_t kTileBytes        = 6784u;
    static constexpr uint32_t kLutBytes         = 128u; // 64 x FP16 in LDS on gfx11 (0 extra LDS bytes; zero __constant__ stalls!)
    static constexpr bool     kLdsLutGfx11Only  = true; // On gfx12, avoid LDS coop-init + pipe contention (CAT3-R2-MED-1)
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d;
        uint32_t extra;     // 16 bits: 1 shift flag (+1) per 16-elem sub-block
        uint4    scales_u4; // 16 x int8_t signed scales
    };

    struct Chunk32 {
        uint4    ql;
        uint2    qh;
        float    dl0;
        float    dl1;
        uint32_t shift_pair;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint32_t de = reinterpret_cast<const uint32_t*>(tile_ptr)[lane];
        TileHeader h{};
        h.d         = u16_f16_to_f32(static_cast<uint16_t>(de & 0xFFFFu));
        h.extra     = de >> 16u;
        h.scales_u4 = reinterpret_cast<const uint4*>(tile_ptr + 128u)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        const uint32_t de = load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr) + lane);
        TileHeader h{};
        h.d         = u16_f16_to_f32(static_cast<uint16_t>(de & 0xFFFFu));
        h.extra     = de >> 16u;
        h.scales_u4 = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr + 128u) + lane);
        return h;
    }

    __device__ static __forceinline__ float get_sb16_dl(const TileHeader& h, uint32_t sb16) {
        const uint32_t wi = sb16 >> 2u;
        const uint32_t bi = sb16 & 3u;
        uint32_t w = h.scales_u4.x;
        if (wi == 1u) {
            w = h.scales_u4.y;
        } else if (wi == 2u) {
            w = h.scales_u4.z;
        } else if (wi == 3u) {
            w = h.scales_u4.w;
        }
        const int32_t sc = static_cast<int32_t>(static_cast<int8_t>((w >> (bi * 8u)) & 0xFFu));
        return h.d * static_cast<float>(sc);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.ql         = reinterpret_cast<const uint4*>(tile_ptr + kQlOffset)[idx];
        c.qh         = reinterpret_cast<const uint2*>(tile_ptr + kQhOffset)[idx];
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
        c.ql         = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr + kQlOffset) + idx);
        c.qh         = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr + kQhOffset) + idx);
        c.dl0        = get_sb16_dl(h, sb * 2u);
        c.dl1        = get_sb16_dl(h, sb * 2u + 1u);
        c.shift_pair = (h.extra >> (sb * 2u)) & 3u;
        return c;
    }

    __device__ static __forceinline__ void decode_8_f16(
        uint32_t ql_w,
        uint32_t qh_16,
        float dl,
        uint32_t shift_flag,
        _Float16* out8) {
        iq_dev::decode_iq6nl_shift_8_f16(ql_w, qh_16, dl, shift_flag, out8);
    }

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t /*n_threads*/) {
        if (tid < 32u) {
            lds_lut[tid] = reinterpret_cast<const uint32_t*>(iq_dev::kDevIq6NlF16)[tid];
        }
    }

    __device__ static __forceinline__ void decode_8_f16_lds(
        uint32_t ql_w,
        uint32_t qh_16,
        float dl,
        uint32_t shift_flag,
        const _Float16* __restrict__ lut16,
        _Float16* out8) {
        const float bias = (shift_flag & 1u) ? dl : 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t q6 = ((ql_w >> (4u * i)) & 0x0Fu) | (((qh_16 >> (2u * i)) & 3u) << 4u);
            out8[i] = static_cast<_Float16>(fmaf(static_cast<float>(lut16[q6]), dl, bias));
        }
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const auto*    lut16 = reinterpret_cast<const _Float16*>(lds_lut);
        const uint32_t w0    = (half_idx == 0u) ? c.ql.x : c.ql.z;
        const uint32_t w1    = (half_idx == 0u) ? c.ql.y : c.ql.w;
        const uint32_t qh_w  = (half_idx == 0u) ? c.qh.x : c.qh.y;
        const float    dl    = (half_idx == 0u) ? c.dl0 : c.dl1;
        const uint32_t sh    = (c.shift_pair >> half_idx) & 1u;
        decode_8_f16_lds(w0, qh_w, dl, sh, lut16, out);
        decode_8_f16_lds(w1, qh_w >> 16u, dl, sh, lut16, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0   = (half_idx == 0u) ? c.ql.x : c.ql.z;
        const uint32_t w1   = (half_idx == 0u) ? c.ql.y : c.ql.w;
        const uint32_t qh_w = (half_idx == 0u) ? c.qh.x : c.qh.y;
        const float    dl   = (half_idx == 0u) ? c.dl0 : c.dl1;
        const uint32_t sh   = (c.shift_pair >> half_idx) & 1u;
        decode_8_f16(w0, qh_w, dl, sh, out);
        decode_8_f16(w1, qh_w >> 16u, dl, sh, out + 8u);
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
        const uint2    ql       = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx * 2u + half_idx];
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra >> chunk16) & 1u;
        decode_8_f16(ql.x, qh_w, dl, sh, out);
        decode_8_f16(ql.y, qh_w >> 16u, dl, sh, out + 8u);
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
        const uint2    ql       = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx * 2u + half_idx];
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra >> chunk16) & 1u;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t q0 = ((ql.x >> (4u * i)) & 0x0Fu) | (((qh_w >> (2u * i)) & 3u) << 4u);
            const uint32_t q1 = ((ql.y >> (4u * i)) & 0x0Fu) | (((qh_w >> (2u * (i + 8u))) & 3u) << 4u);
            out[i]      = static_cast<float>(iq_dev::iq6nl_val_dev(q0, sh)) * dl;
            out[i + 8u] = static_cast<float>(iq_dev::iq6nl_val_dev(q1, sh)) * dl;
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* ql_slab = reinterpret_cast<const uint4*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint2*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint32_t idx = sb * 32u + lane;
            const uint4    ql  = ql_slab[idx];
            const uint2    qh  = qh_slab[idx];
            const uint32_t wpair[2][2] = {{ql.x, ql.y}, {ql.z, ql.w}};
            const uint32_t qhw[2]      = {qh.x, qh.y};
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t sb16 = sb * 2u + half;
                const float    dl   = get_sb16_dl(h, sb16);
                const uint32_t sh   = (h.extra >> sb16) & 1u;
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t w = 0; w < 2u; ++w) {
                    float xv[8];
                    load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + w * 8u, xv);
                    const uint32_t pack = wpair[half][w];
                    const uint32_t hm16 = qhw[half] >> (w * 16u);
                    #pragma unroll
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t q6 = ((pack >> (4u * i)) & 0x0Fu) | (((hm16 >> (2u * i)) & 3u) << 4u);
                        sum_qx = fmaf(static_cast<float>(iq_dev::iq6nl_val_dev(q6, sh)), xv[i], sum_qx);
                    }
                }
                acc = fmaf(dl, sum_qx, acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    struct RawHdrFp8 {
        uint32_t de;
        uint4    scales_u4;
    };
    struct Raw16Fp8 {
        uint2    ql;
        uint32_t qh;
    };

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        RawHdrFp8 r{};
        r.de        = reinterpret_cast<const uint32_t*>(tile_ptr)[lane];
        r.scales_u4 = reinterpret_cast<const uint4*>(tile_ptr + 128u)[lane];
        return r;
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h{};
        h.d         = u16_f16_to_f32(static_cast<uint16_t>(raw.de & 0xFFFFu)) * w_scale;
        h.extra     = raw.de >> 16u;
        h.scales_u4 = raw.scales_u4;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = (sb * 32u + lane) * 2u + half_idx;
        Raw16Fp8 r{};
        r.ql = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset)[idx];
        r.qh = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        return r;
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t wi       = wave_uniform_u32(chunk16 >> 2u);
        const uint32_t bi       = chunk16 & 3u;
        uint32_t sw = h.scales_u4.x;
        if (wi == 1u) {
            sw = h.scales_u4.y;
        } else if (wi == 2u) {
            sw = h.scales_u4.z;
        } else if (wi == 3u) {
            sw = h.scales_u4.w;
        }
        const float    dl       = h.d * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((sw >> (bi * 8u)) & 0xFFu)));
        const uint32_t sh       = (h.extra >> chunk16) & 1u;
        const uint32_t lut_bits = iq_dev::iq6nl_lane_h2_bits();
        const uint2    lo       = iq_dev::decode_iq6nl_shift_8_fp8_gfx12(raw.ql.x, raw.qh, dl, sh, lut_bits);
        const uint2    hi       = iq_dev::decode_iq6nl_shift_8_fp8_gfx12(raw.ql.y, raw.qh >> 16u, dl, sh, lut_bits);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
