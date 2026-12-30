#pragma once

#define VALINOR_NEED_IQ4NL_LUT
#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ4XS {
    static constexpr QuantId  kQuantId          = QuantId::IQ4_XS;
    static constexpr uint32_t kHeaderBytes        = 256u;
    static constexpr uint32_t kPayloadBytes       = 4096u;
    static constexpr uint32_t kTileBytes          = 4352u;
    // 1 KiB (256 x Half2) unshifted IQ4NL pair LUT in LDS: 5 KiB total LDS <= 8 KiB -> 8 WGs/WGP!
    static constexpr uint32_t kLutBytes           = 1024u;
    static constexpr bool     kSupportsGfx12Fp8   = true;
    // On gfx11 (RDNA 3), fused 4-wave SwiGLU stays <= 96 VGPRs (16 waves/SIMD) vs 8-wave register pressure.
    static constexpr bool     kPrefer4wSwigluGfx11 = true;

    struct TileHeader {
        float    d;
        uint32_t scales_h; // 16-bit: 8 x 2-bit high scale bits
        uint32_t scales_l; // 32-bit: 8 x 4-bit low scale nibbles
    };

    struct Chunk32 {
        uint4 qs;
        float dl;
    };

    using RawChunk32 = uint4;

    __device__ static __forceinline__ TileHeader unpack_header(const uint2& raw) {
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        h.scales_h = raw.x >> 16u;
        h.scales_l = raw.y;
        return h;
    }

    __device__ static __forceinline__ uint2 load_raw_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr) + lane);
    }

    __device__ static __forceinline__ RawChunk32 load_raw_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t sb) {
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        return load_u4_nt_dev(payload + sb * 32u + lane);
    }

    __device__ static __forceinline__ Chunk32 make_chunk32(
        const RawChunk32& raw,
        const TileHeader& h,
        uint32_t sb) {
        Chunk32 c{};
        c.qs = raw;
        c.dl = get_sb_dl(h, sb);
        return c;
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(reinterpret_cast<const uint2*>(tile_ptr)[lane]);
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(load_raw_header_nt(tile_ptr, lane));
    }

    __device__ static __forceinline__ float get_sb_dl(const TileHeader& h, uint32_t sb) {
        const uint32_t lo4 = (h.scales_l >> (4u * sb)) & 0x0Fu;
        const uint32_t hi2 = ((h.scales_h >> (2u * sb)) & 3u) << 4u;
        return h.d * static_cast<float>(static_cast<int32_t>(lo4 | hi2) - 32);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs = payload[sb * 32u + lane];
        c.dl = get_sb_dl(h, sb);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs = load_u4_nt_dev(payload + sb * 32u + lane);
        c.dl = get_sb_dl(h, sb);
        return c;
    }

    __device__ static __forceinline__ void load_lut_lds(
        uint32_t* __restrict__ lds_lut,
        uint32_t tid,
        uint32_t n_threads) {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto* src4 = reinterpret_cast<const uint4*>(iq_dev::kDevIq4NlPairF16);
        auto*       dst4 = reinterpret_cast<uint4*>(lds_lut);
        for (uint32_t i = tid; i < 64u; i += n_threads) {
            dst4[i] = src4[i];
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
        const uint32_t w0    = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1    = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const uint32_t ps[8] = {
            lds_lut[w0 & 0xFFu],
            lds_lut[(w0 >> 8u) & 0xFFu],
            lds_lut[(w0 >> 16u) & 0xFFu],
            lds_lut[w0 >> 24u],
            lds_lut[w1 & 0xFFu],
            lds_lut[(w1 >> 8u) & 0xFFu],
            lds_lut[(w1 >> 16u) & 0xFFu],
            lds_lut[w1 >> 24u],
        };
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const Half2 h2 = bits_to_half2(ps[j]);
            out[2u * j + 0u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[0]), c.dl, 0.0f));
            out[2u * j + 1u] = static_cast<_Float16>(fmaf(static_cast<float>(h2[1]), c.dl, 0.0f));
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0       = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1       = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const uint32_t lut_bits = iq_dev::iq4nl_lane_f16_bits();
        iq_dev::decode_iq4nl_u32_8_f16(w0, c.dl, lut_bits, out);
        iq_dev::decode_iq4nl_u32_8_f16(w1, c.dl, lut_bits, out + 8u);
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
        const float    dl       = get_sb_dl(h, sb);
        const uint32_t lut_bits = iq_dev::iq4nl_lane_f16_bits(lane);
        iq_dev::decode_iq4nl_u32_8_f16(q.x, dl, lut_bits, out);
        iq_dev::decode_iq4nl_u32_8_f16(q.y, dl, lut_bits, out + 8u);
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
        const float    dl       = get_sb_dl(h, sb);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i]      = static_cast<float>(iq_dev::iq4nl_val_dev((q.x >> (4u * i)) & 0x0Fu)) * dl;
            out[i + 8u] = static_cast<float>(iq_dev::iq4nl_val_dev((q.y >> (4u * i)) & 0x0Fu)) * dl;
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
            const uint4 qs = payload[sb * 32u + lane];
            const float dl = get_sb_dl(h, sb);
            const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + w * 8u, xv);
                const uint32_t pack = words[w];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float qf = static_cast<float>(iq_dev::iq4nl_val_dev((pack >> (4u * i)) & 0x0Fu));
                    sum_qx = fmaf(qf, xv[i], sum_qx);
                }
            }
            acc = fmaf(dl, sum_qx, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint2;
    using Raw16Fp8  = uint2;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint2*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h{};
        h.d        = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)) * w_scale;
        h.scales_h = raw.x >> 16u;
        h.scales_l = raw.y;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        return payload_u2[(sb * 32u + lane) * 2u + half_idx];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const float    dl       = get_sb_dl(h, chunk16 >> 1u);
        const uint32_t lut_bits = iq_dev::iq4nl_lane_f32_bits();
        const uint2    lo       = iq_dev::decode_iq4nl_shift_u32_8_fp8_gfx12(raw.x, dl, 0u, lut_bits);
        const uint2    hi       = iq_dev::decode_iq4nl_shift_u32_8_fp8_gfx12(raw.y, dl, 0u, lut_bits);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
