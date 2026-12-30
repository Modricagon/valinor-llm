#pragma once

#define VALINOR_NEED_IQ3NL_LUT
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ3K {
    static constexpr QuantId  kQuantId          = QuantId::IQ3_K;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kQlOffset         = 512u;
    static constexpr uint32_t kQhOffset         = 512u + 2048u;
    static constexpr uint32_t kPayloadBytes        = 3072u;
    static constexpr uint32_t kTileBytes           = 3584u;
    // 512 B (128 x Half2) pair LUT in LDS (matches TraitIQ3KSBase; 0 extra wave-occupancy penalty).
    static constexpr uint32_t kLutBytes            = 512u;
    static constexpr bool     kSupportsGfx12Fp8    = true;
    // On gfx11 (RDNA 3), fused 2-wave SwiGLU stays <= 96 VGPRs (max occupancy) vs 4/8-wave VGPR pressure.
    static constexpr bool     kPrefer2wSwigluGfx11 = true;

    struct TileHeader {
        float    d;
        uint32_t extra_sh; // lo16 = extra (shift bits), hi16 = scales_h (sign bits)
        uint2    scales_l; // 8 bytes: scales_l[sb] lo4=half0, hi4=half1
    };

    struct Chunk32 {
        uint2    ql;
        uint32_t qh;
        float    dl0;
        float    dl1;
        uint32_t shift_pair; // bit 0 = shift0, bit 1 = shift1
    };

    struct RawChunkNt {
        uint2    ql;
        uint32_t qh;
    };

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.extra_sh = (raw.x >> 16u) | ((raw.y & 0xFFFFu) << 16u);
        h.scales_l = make_uint2(raw.z, raw.w);
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(reinterpret_cast<const uint4*>(tile_ptr)[lane]);
    }

    __device__ static __forceinline__ uint4 load_raw_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane);
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(load_raw_header_nt(tile_ptr, lane));
    }

    __device__ static __forceinline__ float get_sb16_dl(const TileHeader& h, uint32_t sb16) {
        const uint32_t sb      = sb16 >> 1u;
        const uint32_t half    = sb16 & 1u;
        const uint32_t w       = (sb < 4u) ? h.scales_l.x : h.scales_l.y;
        const uint32_t sc_byte = (w >> ((sb & 3u) * 8u)) & 0xFFu;
        const uint32_t sc4     = (half == 0u) ? (sc_byte & 0x0Fu) : (sc_byte >> 4u);
        const uint32_t neg     = (h.extra_sh >> (16u + sb16)) & 1u;
        const int32_t  mag     = static_cast<int32_t>(2u * sc4 + 1u);
        return h.d * static_cast<float>(neg ? -mag : mag);
    }

    __device__ static __forceinline__ void get_sb_dl_pair(
        const TileHeader& h,
        uint32_t sb,
        float& dl0,
        float& dl1) {
        const uint32_t w       = (sb < 4u) ? h.scales_l.x : h.scales_l.y;
        const uint32_t sc_byte = (w >> ((sb & 3u) * 8u)) & 0xFFu;
        const uint32_t signs   = h.extra_sh >> (16u + sb * 2u);
        const float    d2      = h.d + h.d;
        const float    m0      = fmaf(static_cast<float>(sc_byte & 0x0Fu), d2, h.d);
        const float    m1      = fmaf(static_cast<float>(sc_byte >> 4u), d2, h.d);
        dl0 = __uint_as_float(__float_as_uint(m0) ^ ((signs & 1u) << 31u));
        dl1 = __uint_as_float(__float_as_uint(m1) ^ ((signs & 2u) << 30u));
    }

    __device__ static __forceinline__ RawChunkNt load_raw_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t sb) {
        const uint32_t idx = sb * 32u + lane;
        return RawChunkNt{
            load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr + kQlOffset) + idx),
            load_u32_nt_dev(reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset) + idx)};
    }

    __device__ static __forceinline__ Chunk32 make_chunk32(
        const RawChunkNt& raw,
        const TileHeader& h,
        uint32_t sb) {
        Chunk32 c{};
        c.ql         = raw.ql;
        c.qh         = raw.qh;
        get_sb_dl_pair(h, sb, c.dl0, c.dl1);
        c.shift_pair = (h.extra_sh >> (sb * 2u)) & 3u;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const uint32_t idx = sb * 32u + lane;
        c.ql         = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset)[idx];
        c.qh         = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        get_sb_dl_pair(h, sb, c.dl0, c.dl1);
        c.shift_pair = (h.extra_sh >> (sb * 2u)) & 3u;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        return make_chunk32(load_raw_chunk32_nt(tile_ptr, lane, sb), h, sb);
    }

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
#if defined(__HIP_DEVICE_COMPILE__)
        for (uint32_t i = tid; i < 128u; i += n_threads) {
            lds_lut[i] = iq_dev::kDevIq3NlPairF16[i];
        }
#else
        (void)lds_lut; (void)tid; (void)n_threads;
#endif
    }

    __device__ static __forceinline__ void decode_half16_f16_lds(
        const Chunk32& c,
        uint32_t half_idx,
        const uint32_t* __restrict__ lds_lut,
        _Float16 out[16]) {
        const uint32_t ql_w  = (half_idx == 0u) ? c.ql.x : c.ql.y;
        const uint32_t qh_16 = c.qh >> (half_idx * 16u);
        const float    dl    = (half_idx == 0u) ? c.dl0 : c.dl1;
        const uint32_t sh6   = ((c.shift_pair >> half_idx) & 1u) << 6u;
        const uint32_t qh_sh = qh_16 << 4u;
        uint32_t p[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t idx = ((ql_w >> (4u * j)) & 0x0Fu) | ((qh_sh >> (2u * j)) & 0x30u) | sh6;
            p[j] = lds_lut[idx];
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const Half2 h2 = bits_to_half2(p[j]);
            out[2u * j + 0u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[0]), dl, 0.0f));
            out[2u * j + 1u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[1]), dl, 0.0f));
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t ql_w     = (half_idx == 0u) ? c.ql.x : c.ql.y;
        const uint32_t qh_16    = c.qh >> (half_idx * 16u);
        const float    dl       = (half_idx == 0u) ? c.dl0 : c.dl1;
        const uint32_t sh       = (c.shift_pair >> half_idx) & 1u;
        const uint32_t lut_bits = iq_dev::iq3nl_lane_f16_bits();
        iq_dev::decode_iq3nl_shift_16_f16(ql_w, qh_16, dl, sh, lut_bits, out);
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
        const uint32_t ql_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_16    = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx] >> (half_idx * 16u);
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra_sh >> chunk16) & 1u;
        const uint32_t lut_bits = iq_dev::iq3nl_lane_f16_bits(lane);
        iq_dev::decode_iq3nl_shift_16_f16(ql_w, qh_16, dl, sh, lut_bits, out);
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
        const uint32_t ql_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_16    = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx] >> (half_idx * 16u);
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra_sh >> chunk16) & 1u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint32_t q = ((ql_w >> (2u * i)) & 3u) | (((qh_16 >> i) & 1u) << 2u);
            out[i] = dl * static_cast<float>(iq_dev::iq3nl_val_dev(q, sh));
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* ql_slab = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint2    ql = ql_slab[sb * 32u + lane];
            const uint32_t qh = qh_slab[sb * 32u + lane];
            const uint32_t ql_w[2] = {ql.x, ql.y};
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t sb16 = sb * 2u + half;
                const float    dl   = get_sb16_dl(h, sb16);
                const uint32_t sh   = (h.extra_sh >> sb16) & 1u;
                const uint32_t w    = ql_w[half];
                const uint32_t hm16 = qh >> (half * 16u);
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + 8u, xv1);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const uint32_t q0 = ((w >> (2u * i)) & 3u) | (((hm16 >> i) & 1u) << 2u);
                    const uint32_t q1 = ((w >> (2u * (i + 8u))) & 3u) | (((hm16 >> (i + 8u)) & 1u) << 2u);
                    sum_qx = fmaf(static_cast<float>(iq_dev::iq3nl_val_dev(q0, sh)), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(iq_dev::iq3nl_val_dev(q1, sh)), xv1[i], sum_qx);
                }
                acc = fmaf(dl, sum_qx, acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint4;
    using Raw16Fp8  = uint2; // x = ql_w, y = qh_w (all 32 bits of sb; shifted by half_idx*16 in decode)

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
        const uint32_t ql_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        return make_uint2(ql_w, qh_w);
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t qh_16    = raw.y >> ((chunk16 & 1u) * 16u);
        const float    dl       = get_sb16_dl(h, chunk16);
        const uint32_t sh       = (h.extra_sh >> chunk16) & 1u;
        const uint32_t lut_bits = iq_dev::iq3nl_lane_f32_bits();
        return iq_dev::decode_iq3nl_shift_16_fp8_gfx12(raw.x, qh_16, dl, sh, lut_bits);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
