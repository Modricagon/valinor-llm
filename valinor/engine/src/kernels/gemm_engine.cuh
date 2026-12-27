#pragma once

#include "quant_registry.hpp"
#include "wmma_adapter.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace valinor::engine::kernels::device {

namespace detail_launch {

inline core::Status check_hip_launch(const char* name) {
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(name);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

} // namespace detail_launch

// ---------------------------------------------------------------------------
// Store Helpers (FP32 / FP16, optional accumulate)
// ---------------------------------------------------------------------------
template <typename OutT>
__device__ __forceinline__ void store_elem(OutT* dst, size_t idx, float val, bool accumulate);

template <>
__device__ __forceinline__ void store_elem<float>(float* dst, size_t idx, float val, bool accumulate) {
    if (accumulate) {
        dst[idx] += val;
    } else {
        dst[idx] = val;
    }
}

template <>
__device__ __forceinline__ void store_elem<uint16_t>(uint16_t* dst, size_t idx, float val, bool accumulate) {
    if (accumulate) {
        val += u16_f16_to_f32(dst[idx]);
    }
    dst[idx] = f32_to_u16_f16(val);
}

// ---------------------------------------------------------------------------
// Core Reusable Device Bodies (shared by Single GEMM & Fused QKVG!)
// ---------------------------------------------------------------------------

// T = 1 Wave32 decode body (4 waves = 128 threads cooperate across K-tiles for 32 rows).
template <typename Trait, typename OutT>
__device__ __forceinline__ void run_gemm_decode_t1_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    float* __restrict__ partials,
    uint32_t N,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    uint32_t split_idx,
    uint32_t split_k,
    bool accumulate,
    float lds_red[4][32]) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;

    const uint32_t kt_begin = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end   = ((split_idx + 1u) * n_col_tiles) / split_k;

    const uint8_t* row_tile_base =
        w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;

    float acc = 0.0f;
    for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 4u) {
        const uint8_t* tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
        acc += Trait::dot_tile_t1(tile_ptr, lane, x_f16, K, kt * kTileCols);
    }

    lds_red[wave_id][lane] = acc;
    __syncthreads();

    if (wave_id == 0u) {
        const float sum = (lds_red[0][lane] + lds_red[1][lane]) +
                          (lds_red[2][lane] + lds_red[3][lane]);
        const uint32_t row = row_tile * kTileRows + lane;
        if (row < N) {
            if (split_k > 1u) {
                partials[static_cast<size_t>(split_idx) * N + row] = sum;
            } else {
                store_elem<OutT>(y_out, row, sum, accumulate);
            }
        }
    }
}

// T = 2..16 Register-Direct Wave32 WMMA decode body (2 waves = 64 threads, ZERO LDS for weights!).
template <typename Trait, typename OutT>
__device__ __forceinline__ void run_gemm_decode_wmma_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    float* __restrict__ partials,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    uint32_t split_idx,
    uint32_t split_k,
    bool accumulate,
    float lds_red[16][32]) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;

    const uint32_t kt_begin = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end   = ((split_idx + 1u) * n_col_tiles) / split_k;

    const uint8_t* row_tile_base =
        w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;

    Float8 acc_top = wmma_zero_acc();
    Float8 acc_bot = wmma_zero_acc();

    for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 2u) {
        const uint8_t* tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
        const typename Trait::TileHeader hdr = Trait::load_header(tile_ptr, lane);

        #pragma unroll
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const typename Trait::Chunk32 c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                _Float16 w16[16];
                Trait::decode_half16_f16(c, h, w16);
                const WmmaFragAB a_frag =
                    wmma_load_a_global(x_f16, T, K, kt * kTileCols + sb * 32u + h * 16u, lane);
                WmmaFragAB b_top{};
                WmmaFragAB b_bot{};
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                acc_top = wmma_f32_16x16x16_f16(a_frag, b_top, acc_top);
                acc_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, acc_bot);
            }
        }
    }

    const uint32_t col = wmma_out_col(lane);
    if (wave_id == 1u) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            lds_red[t][col]       = acc_top[i];
            lds_red[t][col + 16u] = acc_bot[i];
        }
    }
    __syncthreads();

    if (wave_id == 0u) {
        const uint32_t row_top = row_tile * kTileRows + col;
        const uint32_t row_bot = row_top + 16u;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            if (t < T) {
                const float v_top = acc_top[i] + lds_red[t][col];
                const float v_bot = acc_bot[i] + lds_red[t][col + 16u];
                if (row_top < N) {
                    if (split_k > 1u) {
                        partials[(static_cast<size_t>(split_idx) * T + t) * N + row_top] = v_top;
                    } else {
                        store_elem<OutT>(y_out, static_cast<size_t>(t) * N + row_top, v_top, accumulate);
                    }
                }
                if (row_bot < N) {
                    if (split_k > 1u) {
                        partials[(static_cast<size_t>(split_idx) * T + t) * N + row_bot] = v_bot;
                    } else {
                        store_elem<OutT>(y_out, static_cast<size_t>(t) * N + row_bot, v_bot, accumulate);
                    }
                }
            }
        }
    }
}

// Helper to cooperatively load a BM x 32 FP16 tile of X into lds_x[BM][40] with 128 threads.
template <uint32_t BM>
__device__ __forceinline__ void coop_load_x_tile_32(
    const _Float16* __restrict__ x_f16,
    uint32_t T,
    uint32_t K,
    uint32_t t_base,
    uint32_t k_base,
    _Float16 lds_x[BM][40]) {
    // 128 threads load BM * 32 elements.
    // For BM == 64: 16 elems/thread (2 threads per row).
    // For BM == 32:  8 elems/thread (4 threads per row).
    if constexpr (BM == 64u) {
        const uint32_t tx = threadIdx.x >> 1u;
        const uint32_t kx = (threadIdx.x & 1u) * 16u;
        const uint32_t gt = t_base + tx;
        const uint32_t gk = k_base + kx;
        if (gt < T && gk + 16u <= K && ((K & 7u) == 0u)) {
            const _Float16* src = x_f16 + static_cast<size_t>(gt) * K + gk;
            const uint4 v0 = *reinterpret_cast<const uint4*>(src);
            const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8u);
            *reinterpret_cast<uint4*>(&lds_x[tx][kx])      = v0;
            *reinterpret_cast<uint4*>(&lds_x[tx][kx + 8u]) = v1;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) {
                lds_x[tx][kx + i] = (gt < T && gk + i < K)
                                        ? x_f16[static_cast<size_t>(gt) * K + gk + i]
                                        : static_cast<_Float16>(0.0f);
            }
        }
    } else {
        static_assert(BM == 32u, "coop_load_x_tile_32 supports BM == 32 or BM == 64");
        const uint32_t tx = threadIdx.x >> 2u;
        const uint32_t kx = (threadIdx.x & 3u) * 8u;
        const uint32_t gt = t_base + tx;
        const uint32_t gk = k_base + kx;
        if (gt < T && gk + 8u <= K && ((K & 7u) == 0u)) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(gt) * K + gk);
            *reinterpret_cast<uint4*>(&lds_x[tx][kx]) = v0;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                lds_x[tx][kx + i] = (gt < T && gk + i < K)
                                        ? x_f16[static_cast<size_t>(gt) * K + gk + i]
                                        : static_cast<_Float16>(0.0f);
            }
        }
    }
}

// Helper to cooperatively decode a 64 x 32 weight tile into lds_w[64][40] with 128 threads (4 waves).
template <typename Trait>
__device__ __forceinline__ void coop_decode_w_tile_64x32(
    const uint8_t* __restrict__ dec_tile_ptr,
    const typename Trait::TileHeader& hdr,
    bool valid_dec_rt,
    uint32_t sb,
    uint32_t wave_id,
    uint32_t lane,
    _Float16 lds_w[64][40]) {
    const uint32_t dec_half = wave_id & 1u;
    const uint32_t lds_row  = (wave_id >> 1u) * 32u + lane;
    const uint32_t lds_col  = dec_half * 16u;
    if (valid_dec_rt) {
        _Float16 w16[16];
        Trait::decode_16_f16(dec_tile_ptr, hdr, lane, sb * 2u + dec_half, w16);
        uint4 v0{};
        uint4 v1{};
        __builtin_memcpy(&v0, w16, 16u);
        __builtin_memcpy(&v1, w16 + 8u, 16u);
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col])      = v0;
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col + 8u]) = v1;
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col])      = z;
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col + 8u]) = z;
    }
}

// T >= 17 Tiled LDS + Wave32 WMMA prefill body (BM=64, BN=64, BK=32, 4 waves = 128 threads).
template <typename Trait, typename OutT>
__device__ __forceinline__ void run_gemm_prefill_wmma_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t pref_n_tile,
    uint32_t pref_m_tile,
    bool accumulate,
    _Float16 lds_x[64][40],
    _Float16 lds_w[64][40]) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u; // 0: tokens 0..31, 1: tokens 32..63
    const uint32_t wave_n  = wave_id & 1u;  // 0: rows   0..31, 1: rows   32..63

    const uint32_t t_base = pref_m_tile * 64u;
    const uint32_t r_base = pref_n_tile * 64u;

    const uint32_t dec_rt       = pref_n_tile * 2u + (wave_id >> 1u);
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);

    Float8 acc00 = wmma_zero_acc();
    Float8 acc01 = wmma_zero_acc();
    Float8 acc10 = wmma_zero_acc();
    Float8 acc11 = wmma_zero_acc();

    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        const uint8_t* dec_tile_ptr =
            valid_dec_rt
                ? (w_data + (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes)
                : nullptr;
        typename Trait::TileHeader hdr{};
        if (valid_dec_rt) {
            hdr = Trait::load_header(dec_tile_ptr, lane);
        }

        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            coop_load_x_tile_32<64u>(x_f16, T, K, t_base, ct * kTileCols + sb * 32u, lds_x);
            coop_decode_w_tile_64x32<Trait>(dec_tile_ptr, hdr, valid_dec_rt, sb, wave_id, lane, lds_w);
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0; ks < 2u; ++ks) {
                const uint32_t k_off = ks * 16u;
                const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 40u, lane);
                const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][k_off], 40u, lane);
                const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 40u, lane);
                acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
            }
            __syncthreads();
        }
    }

    const uint32_t col   = wmma_out_col(lane);
    const uint32_t row0  = r_base + wave_n * 32u + col;
    const uint32_t row1  = row0 + 16u;
    const uint32_t t0_b  = t_base + wave_m * 32u;
    const uint32_t t1_b  = t0_b + 16u;

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t rm = wmma_out_row(lane, i);
        const uint32_t gt0 = t0_b + rm;
        const uint32_t gt1 = t1_b + rm;
        if (gt0 < T) {
            if (row0 < N) {
                store_elem<OutT>(y_out, static_cast<size_t>(gt0) * N + row0, acc00[i], accumulate);
            }
            if (row1 < N) {
                store_elem<OutT>(y_out, static_cast<size_t>(gt0) * N + row1, acc01[i], accumulate);
            }
        }
        if (gt1 < T) {
            if (row0 < N) {
                store_elem<OutT>(y_out, static_cast<size_t>(gt1) * N + row0, acc10[i], accumulate);
            }
            if (row1 < N) {
                store_elem<OutT>(y_out, static_cast<size_t>(gt1) * N + row1, acc11[i], accumulate);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Global Kernels — Single GEMM
// ---------------------------------------------------------------------------
template <typename Trait, typename OutT>
__launch_bounds__(128)
__global__ void k_gemm_decode_t1(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    float* __restrict__ partials,
    uint32_t N,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t split_k,
    bool accumulate) {
    __shared__ float lds_red[4][32];
    run_gemm_decode_t1_body<Trait, OutT>(
        w_data, x_f16, y_out, partials, N, K, n_col_tiles,
        blockIdx.x, blockIdx.y, split_k, accumulate, lds_red);
}

template <typename Trait, typename OutT>
__launch_bounds__(64)
__global__ void k_gemm_decode_wmma(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    float* __restrict__ partials,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t split_k,
    bool accumulate) {
    __shared__ float lds_red[16][32];
    run_gemm_decode_wmma_body<Trait, OutT>(
        w_data, x_f16, y_out, partials, N, K, T, n_col_tiles,
        blockIdx.x, blockIdx.y, split_k, accumulate, lds_red);
}

template <typename Trait, typename OutT>
__launch_bounds__(128)
__global__ void k_gemm_prefill_wmma(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    bool accumulate) {
    __shared__ _Float16 lds_x[64][40];
    __shared__ _Float16 lds_w[64][40];
    run_gemm_prefill_wmma_body<Trait, OutT>(
        w_data, x_f16, y_out, N, K, T, n_row_tiles, n_col_tiles,
        blockIdx.x, blockIdx.y, accumulate, lds_x, lds_w);
}

// ---------------------------------------------------------------------------
// Global Kernels — Homogeneous Single-Launch Fused SwiGLU
// ---------------------------------------------------------------------------
template <typename Trait>
__launch_bounds__(128)
__global__ void k_swiglu_decode_t1(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    float* __restrict__ partials_gate,
    float* __restrict__ partials_up,
    uint32_t N,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t split_k) {
    __shared__ float lds_g[4][32];
    __shared__ float lds_u[4][32];

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_tile  = blockIdx.x;
    const uint32_t split_idx = blockIdx.y;

    const uint32_t kt_begin = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end   = ((split_idx + 1u) * n_col_tiles) / split_k;

    const size_t rt_off = static_cast<size_t>(row_tile) * n_col_tiles * Trait::kTileBytes;
    const uint8_t* gate_base = w_gate + rt_off;
    const uint8_t* up_base   = w_up + rt_off;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll 1
    for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 4u) {
        const size_t t_off = static_cast<size_t>(kt) * Trait::kTileBytes;
        const uint32_t k0  = kt * kTileCols;
        acc_g += Trait::dot_tile_t1(gate_base + t_off, lane, x_f16, K, k0);
        acc_u += Trait::dot_tile_t1(up_base + t_off, lane, x_f16, K, k0);
    }

    lds_g[wave_id][lane] = acc_g;
    lds_u[wave_id][lane] = acc_u;
    __syncthreads();

    if (wave_id == 0u) {
        const float sum_g = (lds_g[0][lane] + lds_g[1][lane]) + (lds_g[2][lane] + lds_g[3][lane]);
        const float sum_u = (lds_u[0][lane] + lds_u[1][lane]) + (lds_u[2][lane] + lds_u[3][lane]);
        const uint32_t row = row_tile * kTileRows + lane;
        if (row < N) {
            if (split_k > 1u) {
                const size_t idx = static_cast<size_t>(split_idx) * N + row;
                partials_gate[idx] = sum_g;
                partials_up[idx]   = sum_u;
            } else {
                y_f16[row] = f32_to_u16_f16(silu_f32(sum_g) * sum_u);
            }
        }
    }
}

template <typename Trait>
__launch_bounds__(64)
__global__ void k_swiglu_decode_wmma(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    float* __restrict__ partials_gate,
    float* __restrict__ partials_up,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t split_k) {
    __shared__ float lds_g[16][32];
    __shared__ float lds_u[16][32];

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_tile  = blockIdx.x;
    const uint32_t split_idx = blockIdx.y;

    const uint32_t kt_begin = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end   = ((split_idx + 1u) * n_col_tiles) / split_k;

    const size_t rt_off = static_cast<size_t>(row_tile) * n_col_tiles * Trait::kTileBytes;
    const uint8_t* gate_base = w_gate + rt_off;
    const uint8_t* up_base   = w_up + rt_off;

    Float8 g_top = wmma_zero_acc();
    Float8 g_bot = wmma_zero_acc();
    Float8 u_top = wmma_zero_acc();
    Float8 u_bot = wmma_zero_acc();

    for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 2u) {
        const size_t t_off = static_cast<size_t>(kt) * Trait::kTileBytes;
        const uint8_t* g_ptr = gate_base + t_off;
        const uint8_t* u_ptr = up_base + t_off;
        const typename Trait::TileHeader hg = Trait::load_header(g_ptr, lane);
        const typename Trait::TileHeader hu = Trait::load_header(u_ptr, lane);

        #pragma unroll
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const typename Trait::Chunk32 cg = Trait::load_chunk32(g_ptr, hg, lane, sb);
            const typename Trait::Chunk32 cu = Trait::load_chunk32(u_ptr, hu, lane, sb);
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const WmmaFragAB a_frag =
                    wmma_load_a_global(x_f16, T, K, kt * kTileCols + sb * 32u + h * 16u, lane);
                _Float16 w16[16];
                WmmaFragAB b_top{};
                WmmaFragAB b_bot{};

                Trait::decode_half16_f16(cg, h, w16);
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                g_top = wmma_f32_16x16x16_f16(a_frag, b_top, g_top);
                g_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, g_bot);

                Trait::decode_half16_f16(cu, h, w16);
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                u_top = wmma_f32_16x16x16_f16(a_frag, b_top, u_top);
                u_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, u_bot);
            }
        }
    }

    const uint32_t col = wmma_out_col(lane);
    if (wave_id == 1u) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            lds_g[t][col]       = g_top[i];
            lds_g[t][col + 16u] = g_bot[i];
            lds_u[t][col]       = u_top[i];
            lds_u[t][col + 16u] = u_bot[i];
        }
    }
    __syncthreads();

    if (wave_id == 0u) {
        const uint32_t row_top = row_tile * kTileRows + col;
        const uint32_t row_bot = row_top + 16u;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t t = wmma_out_row(lane, i);
            if (t < T) {
                const float vg_top = g_top[i] + lds_g[t][col];
                const float vu_top = u_top[i] + lds_u[t][col];
                const float vg_bot = g_bot[i] + lds_g[t][col + 16u];
                const float vu_bot = u_bot[i] + lds_u[t][col + 16u];
                if (row_top < N) {
                    if (split_k > 1u) {
                        const size_t idx = (static_cast<size_t>(split_idx) * T + t) * N + row_top;
                        partials_gate[idx] = vg_top;
                        partials_up[idx]   = vu_top;
                    } else {
                        y_f16[static_cast<size_t>(t) * N + row_top] = f32_to_u16_f16(silu_f32(vg_top) * vu_top);
                    }
                }
                if (row_bot < N) {
                    if (split_k > 1u) {
                        const size_t idx = (static_cast<size_t>(split_idx) * T + t) * N + row_bot;
                        partials_gate[idx] = vg_bot;
                        partials_up[idx]   = vu_bot;
                    } else {
                        y_f16[static_cast<size_t>(t) * N + row_bot] = f32_to_u16_f16(silu_f32(vg_bot) * vu_bot);
                    }
                }
            }
        }
    }
}

// Prefill fused homogeneous SwiGLU (BM=32, BN=64, BK=32, 4 waves = 128 threads, 7.5 KiB LDS, 32 acc VGPRs).
template <typename Trait>
__launch_bounds__(128)
__global__ void k_swiglu_prefill_wmma(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles) {
    __shared__ _Float16 lds_x[32][40];
    __shared__ _Float16 lds_w[64][40];

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u; // 0: tokens 0..15, 1: tokens 16..31
    const uint32_t wave_n  = wave_id & 1u;  // 0: rows   0..31, 1: rows   32..63

    const uint32_t t_base = blockIdx.y * 32u;
    const uint32_t r_base = blockIdx.x * 64u;

    const uint32_t dec_rt       = blockIdx.x * 2u + (wave_id >> 1u);
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);

    Float8 acc_g0 = wmma_zero_acc();
    Float8 acc_g1 = wmma_zero_acc();
    Float8 acc_u0 = wmma_zero_acc();
    Float8 acc_u1 = wmma_zero_acc();

    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        const size_t tile_off = (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes;
        const uint8_t* g_ptr = valid_dec_rt ? (w_gate + tile_off) : nullptr;
        const uint8_t* u_ptr = valid_dec_rt ? (w_up + tile_off) : nullptr;
        typename Trait::TileHeader hg{};
        typename Trait::TileHeader hu{};
        if (valid_dec_rt) {
            hg = Trait::load_header(g_ptr, lane);
            hu = Trait::load_header(u_ptr, lane);
        }

        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            // Load X once, reuse for both gate and up!
            coop_load_x_tile_32<32u>(x_f16, T, K, t_base, ct * kTileCols + sb * 32u, lds_x);
            coop_decode_w_tile_64x32<Trait>(g_ptr, hg, valid_dec_rt, sb, wave_id, lane, lds_w);
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0; ks < 2u; ++ks) {
                const uint32_t k_off = ks * 16u;
                const WmmaFragAB a  = wmma_load_frag_lds(&lds_x[wave_m * 16u][k_off], 40u, lane);
                const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 40u, lane);
                const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                acc_g0 = wmma_f32_16x16x16_f16(a, b0, acc_g0);
                acc_g1 = wmma_f32_16x16x16_f16(a, b1, acc_g1);
            }
            __syncthreads();

            coop_decode_w_tile_64x32<Trait>(u_ptr, hu, valid_dec_rt, sb, wave_id, lane, lds_w);
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0; ks < 2u; ++ks) {
                const uint32_t k_off = ks * 16u;
                const WmmaFragAB a  = wmma_load_frag_lds(&lds_x[wave_m * 16u][k_off], 40u, lane);
                const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 40u, lane);
                const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                acc_u0 = wmma_f32_16x16x16_f16(a, b0, acc_u0);
                acc_u1 = wmma_f32_16x16x16_f16(a, b1, acc_u1);
            }
            __syncthreads();
        }
    }

    const uint32_t col  = wmma_out_col(lane);
    const uint32_t row0 = r_base + wave_n * 32u + col;
    const uint32_t row1 = row0 + 16u;
    const uint32_t t0_b = t_base + wave_m * 16u;

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t gt = t0_b + wmma_out_row(lane, i);
        if (gt < T) {
            if (row0 < N) {
                y_f16[static_cast<size_t>(gt) * N + row0] = f32_to_u16_f16(silu_f32(acc_g0[i]) * acc_u0[i]);
            }
            if (row1 < N) {
                y_f16[static_cast<size_t>(gt) * N + row1] = f32_to_u16_f16(silu_f32(acc_g1[i]) * acc_u1[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Global Kernels — Homogeneous Single-Launch Fused Q+K+V(+gate)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t select_qkvg_mat(
    const detail::QkvgLaunchPack& pack,
    uint32_t wg_tile) {
    uint32_t mat_id = 0u;
    for (uint32_t m = 1u; m < pack.n_mats; ++m) {
        if (wg_tile >= pack.mats[m].tile_offset) {
            mat_id = m;
        }
    }
    return mat_id;
}

template <typename Trait>
__launch_bounds__(128)
__global__ void k_qkvg_decode_t1(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ float lds_red[4][32];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_decode_t1_body<Trait, uint16_t>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.partials,
        mat.rows,
        pack.K,
        pack.n_col_tiles,
        local_tile,
        blockIdx.y,
        pack.split_k,
        false,
        lds_red);
}

template <typename Trait>
__launch_bounds__(64)
__global__ void k_qkvg_decode_wmma(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ float lds_red[16][32];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_decode_wmma_body<Trait, uint16_t>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.partials,
        mat.rows,
        pack.K,
        pack.T,
        pack.n_col_tiles,
        local_tile,
        blockIdx.y,
        pack.split_k,
        false,
        lds_red);
}

template <typename Trait>
__launch_bounds__(128)
__global__ void k_qkvg_prefill_wmma(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ _Float16 lds_x[64][40];
    __shared__ _Float16 lds_w[64][40];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_prefill_wmma_body<Trait, uint16_t>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.rows,
        pack.K,
        pack.T,
        mat.row_tiles,
        pack.n_col_tiles,
        local_tile,
        blockIdx.y,
        false,
        lds_x,
        lds_w);
}

// ---------------------------------------------------------------------------
// Global Kernel — Repacked Embedding Lookup directly into FP32 Residual Stream
// ---------------------------------------------------------------------------
template <typename Trait>
__launch_bounds__(32)
__global__ void k_embed_lookup(
    const uint8_t* __restrict__ w_embd,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out_f32,
    uint32_t vocab_size,
    uint32_t K,
    uint32_t n_col_tiles,
    float scale) {
    const uint32_t ct   = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane >= 16u) {
        return;
    }

    const int32_t tok = token_ids[t];
    float vals[16];
    if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size) {
        const uint32_t rt   = static_cast<uint32_t>(tok) >> 5u;
        const uint32_t r_in = static_cast<uint32_t>(tok) & 31u;
        const uint8_t* tile_ptr =
            w_embd + (static_cast<size_t>(rt) * n_col_tiles + ct) * Trait::kTileBytes;
        const typename Trait::TileHeader hdr = Trait::load_header(tile_ptr, r_in);
        Trait::decode_16_f32(tile_ptr, hdr, r_in, lane, vals);
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            vals[i] = 0.0f;
        }
    }

    const uint32_t k0 = ct * kTileCols + lane * 16u;
    float* dst = out_f32 + static_cast<size_t>(t) * K;
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
        if (k0 + i < K) {
            dst[k0 + i] = vals[i] * scale;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Quant Host Launchers & Registry Instantiation Helper
// ---------------------------------------------------------------------------
template <typename Trait, typename OutT>
core::Status launch_trait_gemm(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    OutT* y_out,
    uint32_t T,
    float* scratch_partials,
    uint32_t split_k,
    bool accumulate) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* w_ptr = static_cast<const uint8_t*>(W.data);
    const auto* x_ptr = static_cast<const _Float16*>(x_f16);
    const uint32_t n_row_tiles = W.tile_rows_count();
    const uint32_t n_col_tiles = W.tile_cols_count();

    if (T == 1u) {
        hipLaunchKernelGGL(
            (k_gemm_decode_t1<Trait, OutT>),
            dim3(n_row_tiles, split_k),
            dim3(128u),
            0,
            stream.native_handle(),
            w_ptr, x_ptr, y_out, scratch_partials,
            W.rows, W.cols, n_col_tiles, split_k, accumulate);
        return detail_launch::check_hip_launch("k_gemm_decode_t1");
    }
    if (T <= 16u) {
        hipLaunchKernelGGL(
            (k_gemm_decode_wmma<Trait, OutT>),
            dim3(n_row_tiles, split_k),
            dim3(64u),
            0,
            stream.native_handle(),
            w_ptr, x_ptr, y_out, scratch_partials,
            W.rows, W.cols, T, n_col_tiles, split_k, accumulate);
        return detail_launch::check_hip_launch("k_gemm_decode_wmma");
    }
    const uint32_t grid_x = (W.rows + 63u) / 64u;
    const uint32_t grid_y = (T + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_gemm_prefill_wmma<Trait, OutT>),
        dim3(grid_x, grid_y),
        dim3(128u),
        0,
        stream.native_handle(),
        w_ptr, x_ptr, y_out,
        W.rows, W.cols, T, n_row_tiles, n_col_tiles, accumulate);
    return detail_launch::check_hip_launch("k_gemm_prefill_wmma");
}

template <typename Trait>
core::Status launch_trait_gemm_f32(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    float* scratch_partials,
    uint32_t split_k,
    bool accumulate) {
    return launch_trait_gemm<Trait, float>(
        stream, W, x_f16, y_f32, T, scratch_partials, split_k, accumulate);
}

template <typename Trait>
core::Status launch_trait_gemm_f16(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    void* y_f16,
    uint32_t T,
    float* scratch_partials,
    uint32_t split_k,
    bool accumulate) {
    return launch_trait_gemm<Trait, uint16_t>(
        stream, W, x_f16, static_cast<uint16_t*>(y_f16), T, scratch_partials, split_k, accumulate);
}

template <typename Trait>
core::Status launch_trait_swiglu_f16(
    const runtime::HipStream& stream,
    const WeightTensor& W_gate,
    const WeightTensor& W_up,
    const void* x_f16,
    void* y_f16,
    uint32_t T,
    float* scratch_partials,
    uint32_t split_k) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* wg_ptr = static_cast<const uint8_t*>(W_gate.data);
    const auto* wu_ptr = static_cast<const uint8_t*>(W_up.data);
    const auto* x_ptr  = static_cast<const _Float16*>(x_f16);
    auto*       y_ptr  = static_cast<uint16_t*>(y_f16);
    const uint32_t n_row_tiles = W_gate.tile_rows_count();
    const uint32_t n_col_tiles = W_gate.tile_cols_count();

    float* p_gate = scratch_partials;
    float* p_up   = nullptr;
    if (split_k > 1u) {
        const size_t one_bytes = static_cast<size_t>(align_up_256(
            static_cast<uint64_t>(split_k) * T * W_gate.rows * sizeof(float)));
        p_up = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_partials) + one_bytes);
    }

    if (T == 1u) {
        hipLaunchKernelGGL(
            (k_swiglu_decode_t1<Trait>),
            dim3(n_row_tiles, split_k),
            dim3(128u),
            0,
            stream.native_handle(),
            wg_ptr, wu_ptr, x_ptr, y_ptr, p_gate, p_up,
            W_gate.rows, W_gate.cols, n_col_tiles, split_k);
        return detail_launch::check_hip_launch("k_swiglu_decode_t1");
    }
    if (T <= 16u) {
        hipLaunchKernelGGL(
            (k_swiglu_decode_wmma<Trait>),
            dim3(n_row_tiles, split_k),
            dim3(64u),
            0,
            stream.native_handle(),
            wg_ptr, wu_ptr, x_ptr, y_ptr, p_gate, p_up,
            W_gate.rows, W_gate.cols, T, n_col_tiles, split_k);
        return detail_launch::check_hip_launch("k_swiglu_decode_wmma");
    }
    const uint32_t grid_x = (W_gate.rows + 63u) / 64u;
    const uint32_t grid_y = (T + 31u) / 32u;
    hipLaunchKernelGGL(
        (k_swiglu_prefill_wmma<Trait>),
        dim3(grid_x, grid_y),
        dim3(128u),
        0,
        stream.native_handle(),
        wg_ptr, wu_ptr, x_ptr, y_ptr,
        W_gate.rows, W_gate.cols, T, n_row_tiles, n_col_tiles);
    return detail_launch::check_hip_launch("k_swiglu_prefill_wmma");
}

template <typename Trait>
core::Status launch_trait_qkvg_f16(
    const runtime::HipStream& stream,
    const detail::QkvgLaunchPack& pack,
    const void* x_f16) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* x_ptr = static_cast<const _Float16*>(x_f16);
    if (pack.T == 1u) {
        hipLaunchKernelGGL(
            (k_qkvg_decode_t1<Trait>),
            dim3(pack.total_row_tiles, pack.split_k),
            dim3(128u),
            0,
            stream.native_handle(),
            pack, x_ptr);
        return detail_launch::check_hip_launch("k_qkvg_decode_t1");
    }
    if (pack.T <= 16u) {
        hipLaunchKernelGGL(
            (k_qkvg_decode_wmma<Trait>),
            dim3(pack.total_row_tiles, pack.split_k),
            dim3(64u),
            0,
            stream.native_handle(),
            pack, x_ptr);
        return detail_launch::check_hip_launch("k_qkvg_decode_wmma");
    }
    const uint32_t grid_y = (pack.T + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_qkvg_prefill_wmma<Trait>),
        dim3(pack.total_pref_tiles, grid_y),
        dim3(128u),
        0,
        stream.native_handle(),
        pack, x_ptr);
    return detail_launch::check_hip_launch("k_qkvg_prefill_wmma");
}

template <typename Trait>
core::Status launch_trait_embed_lookup(
    const runtime::HipStream& stream,
    const WeightTensor& W_embd,
    const int32_t* token_ids_dev,
    uint32_t T,
    float* out_f32,
    float scale) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        (k_embed_lookup<Trait>),
        dim3(W_embd.tile_cols_count(), T),
        dim3(32u),
        0,
        stream.native_handle(),
        static_cast<const uint8_t*>(W_embd.data),
        token_ids_dev,
        out_f32,
        W_embd.rows,
        W_embd.cols,
        W_embd.tile_cols_count(),
        scale);
    return detail_launch::check_hip_launch("k_embed_lookup");
}

template <typename Trait>
const detail::QuantKernelOps* make_trait_ops() noexcept {
    static const detail::QuantKernelOps kOps = {
        Trait::kQuantId,
        &launch_trait_gemm_f32<Trait>,
        &launch_trait_gemm_f16<Trait>,
        &launch_trait_swiglu_f16<Trait>,
        &launch_trait_qkvg_f16<Trait>,
        &launch_trait_embed_lookup<Trait>,
    };
    return &kOps;
}

} // namespace valinor::engine::kernels::device
