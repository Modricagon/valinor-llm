#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitF16 {
    static constexpr QuantId  kQuantId      = QuantId::F16;
    static constexpr uint32_t kHeaderBytes  = 0u;
    static constexpr uint32_t kPayloadBytes = 16384u;
    static constexpr uint32_t kTileBytes    = 16384u;

    struct TileHeader {
        uint32_t unused;
    };

    struct Chunk32 {
        const uint4* slab;
        uint32_t     lane;
        uint32_t     sb;
        bool         use_nt;
    };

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
        const uint32_t c8 = c.sb * 4u + half_idx * 2u;
        const uint4 raw0 = c.use_nt ? load_u4_nt_dev(c.slab + c8 * 32u + c.lane) : c.slab[c8 * 32u + c.lane];
        const uint4 raw1 = c.use_nt ? load_u4_nt_dev(c.slab + (c8 + 1u) * 32u + c.lane) : c.slab[(c8 + 1u) * 32u + c.lane];
        __builtin_memcpy(out, &raw0, 16u);
        __builtin_memcpy(out + 8u, &raw1, 16u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        const uint4 raw0 = slab[(chunk16 * 2u) * 32u + lane];
        const uint4 raw1 = slab[(chunk16 * 2u + 1u) * 32u + lane];
        __builtin_memcpy(out, &raw0, 16u);
        __builtin_memcpy(out + 8u, &raw1, 16u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        _Float16 h[16];
        decode_16_f16(tile_ptr, TileHeader{0u}, lane, chunk16, h);
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            out[i] = static_cast<float>(h[i]);
        }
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
        for (uint32_t c8 = 0; c8 < 32u; ++c8) {
            const uint4 raw = slab[c8 * 32u + lane];
            _Float16 w[8];
            __builtin_memcpy(w, &raw, 16u);
            float xv[8];
            load_x8_f32(x_f16, K, k_tile_base + c8 * 8u, xv);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                acc = fmaf(static_cast<float>(w[i]), xv[i], acc);
            }
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
