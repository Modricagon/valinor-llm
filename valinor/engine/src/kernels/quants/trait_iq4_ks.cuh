#pragma once

#include "iq_tables_dev.cuh"
#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitIQ4KS {
    static constexpr QuantId  kQuantId          = QuantId::IQ4_KS;
    static constexpr uint32_t kHeaderBytes      = 384u;
    static constexpr uint32_t kPayloadBytes     = 4096u;
    static constexpr uint32_t kTileBytes        = 4480u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float d;      // float32 super-scale (wire ID 48!)
        uint2 scales; // 8 bytes: bit0 = shift flag (+4), (b & 254) - 127 = scale
    };

    struct Chunk32 {
        uint4    qs;
        float    dl;
        uint32_t shift_flag;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d      = reinterpret_cast<const float*>(tile_ptr)[lane];
        h.scales = reinterpret_cast<const uint2*>(tile_ptr + 128u)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d      = load_f32_nt_dev(reinterpret_cast<const float*>(tile_ptr) + lane);
        h.scales = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr + 128u) + lane);
        return h;
    }

    __device__ static __forceinline__ uint32_t get_scale_byte(const TileHeader& h, uint32_t sb) {
        const uint32_t w = (sb < 4u) ? h.scales.x : h.scales.y;
        return (w >> ((sb & 3u) * 8u)) & 0xFFu;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        const uint32_t scb  = get_scale_byte(h, sb);
        c.qs         = payload[sb * 32u + lane];
        c.dl         = h.d * static_cast<float>(static_cast<int32_t>(scb & 254u) - 127);
        c.shift_flag = scb & 1u;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        const uint32_t scb  = get_scale_byte(h, sb);
        c.qs         = load_u4_nt_dev(payload + sb * 32u + lane);
        c.dl         = h.d * static_cast<float>(static_cast<int32_t>(scb & 254u) - 127);
        c.shift_flag = scb & 1u;
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0       = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1       = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const uint32_t lut_bits = iq_dev::iq4nl_lane_f16_bits();
        iq_dev::decode_iq4nl_shift_u32_8_f16(w0, c.dl, c.shift_flag, lut_bits, out);
        iq_dev::decode_iq4nl_shift_u32_8_f16(w1, c.dl, c.shift_flag, lut_bits, out + 8u);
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
        const uint32_t scb      = get_scale_byte(h, sb);
        const float    dl       = h.d * static_cast<float>(static_cast<int32_t>(scb & 254u) - 127);
        const uint32_t lut_bits = iq_dev::iq4nl_lane_f16_bits(lane);
        iq_dev::decode_iq4nl_shift_u32_8_f16(q.x, dl, scb & 1u, lut_bits, out);
        iq_dev::decode_iq4nl_shift_u32_8_f16(q.y, dl, scb & 1u, lut_bits, out + 8u);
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
        const uint32_t scb      = get_scale_byte(h, sb);
        const float    dl       = h.d * static_cast<float>(static_cast<int32_t>(scb & 254u) - 127);
        const int32_t  delta    = static_cast<int32_t>((scb & 1u) << 2u);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i]      = static_cast<float>(iq_dev::iq4nl_val_dev((q.x >> (4u * i)) & 0x0Fu) + delta) * dl;
            out[i + 8u] = static_cast<float>(iq_dev::iq4nl_val_dev((q.y >> (4u * i)) & 0x0Fu) + delta) * dl;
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
            const uint4    qs    = payload[sb * 32u + lane];
            const uint32_t scb   = get_scale_byte(h, sb);
            const float    dl    = h.d * static_cast<float>(static_cast<int32_t>(scb & 254u) - 127);
            const int32_t  delta = static_cast<int32_t>((scb & 1u) << 2u);
            const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + w * 8u, xv);
                const uint32_t pack = words[w];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float qf = static_cast<float>(iq_dev::iq4nl_val_dev((pack >> (4u * i)) & 0x0Fu) + delta);
                    sum_qx = fmaf(qf, xv[i], sum_qx);
                }
            }
            acc = fmaf(dl, sum_qx, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    struct RawHdrFp8 {
        float d;
        uint2 scales;
    };
    using Raw16Fp8 = uint2;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        RawHdrFp8 r{};
        r.d      = reinterpret_cast<const float*>(tile_ptr)[lane];
        r.scales = reinterpret_cast<const uint2*>(tile_ptr + 128u)[lane];
        return r;
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h{};
        h.d      = raw.d * w_scale;
        h.scales = raw.scales;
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
        const uint32_t scb      = get_scale_byte(h, chunk16 >> 1u);
        const float    dl       = h.d * static_cast<float>(static_cast<int32_t>(scb & 254u) - 127);
        const uint32_t lut_bits = iq_dev::iq4nl_lane_f32_bits();
        const uint2    lo       = iq_dev::decode_iq4nl_shift_u32_8_fp8_gfx12(raw.x, dl, scb & 1u, lut_bits);
        const uint2    hi       = iq_dev::decode_iq4nl_shift_u32_8_fp8_gfx12(raw.y, dl, scb & 1u, lut_bits);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
