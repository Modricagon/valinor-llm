#pragma once

#include "kernels/wmma_adapter.cuh"
#include "quant_registry.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace valinor::engine::kernels::device {

// SFINAE trait detector for RDNA 4 (gfx12) native OCP FP8 prefill WMMA support.
template <typename Trait, typename = void>
struct has_gfx12_fp8 : std::false_type {};

template <typename Trait>
struct has_gfx12_fp8<Trait, std::void_t<decltype(Trait::kSupportsGfx12Fp8)>>
    : std::bool_constant<Trait::kSupportsGfx12Fp8> {};

template <typename Trait>
inline constexpr bool has_gfx12_fp8_v = has_gfx12_fp8<Trait>::value;

// Bank-conflict-free XOR swizzle on 8-byte (uint2) chunks inside a 32-byte LDS row:
//   4 consecutive rows span all 32 LDS banks; XORing chunk8 with ((row >> 2) & 3)
//   maps all 16 lanes in each half-wave to 16 distinct bank pairs (0-way bank conflicts).
__device__ __forceinline__ uint32_t gfx12_fp8_swiz8(uint32_t row, uint32_t c8) {
    return c8 ^ ((row >> 2u) & 3u);
}

// ---------------------------------------------------------------------------
// 1. Single-Matrix RDNA 4 Native OCP FP8 WMMA Prefill GEMM (128x128x32 DB)
//    - 256 threads (4x2 waves, wave tile = 32 M x 64 N -> 64 acc VGPRs)
//    - 16 KiB XOR-swizzled double-buffered LDS + lds_barrier() + 2D L2 swizzle
//    - Software-pipelined global prefetch overlapped with v_wmma_f32_16x16x16_fp8_fp8
//    - Supports both FP32 and FP16 output, accumulate=true/false, and partial N/T tails
// ---------------------------------------------------------------------------
template <typename Trait, bool kOutF16, bool kAccumulate>
__launch_bounds__(256, 2)
__global__ void k_gemm_prefill_gfx12_fp8_128x128(
    const uint8_t* __restrict__ W_planar,
    const uint8_t* __restrict__ x_fp8,
    const float*   __restrict__ sx_tok,
    void*          __restrict__ Y_out,
    uint32_t T,
    uint32_t N,
    uint32_t K,
    uint32_t padded_rows,
    float w_scale,
    float inv_w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t grid_m = (N + 127u) >> 7u;
    const uint32_t grid_n = (T + 127u) >> 7u;
    constexpr uint32_t kGroupM = 8u;
    const uint32_t linear_bid       = blockIdx.y * grid_m + blockIdx.x;
    const uint32_t num_pid_in_group = kGroupM * grid_n;
    const uint32_t group_id         = linear_bid / num_pid_in_group;
    const uint32_t first_pid_m      = group_id * kGroupM;
    const uint32_t group_size_m     = (first_pid_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_pid_m);
    const uint32_t rem              = linear_bid - group_id * num_pid_in_group;
    const uint32_t pid_m            = first_pid_m + (rem % group_size_m);
    const uint32_t pid_n            = rem / group_size_m;

    const uint32_t n_block = pid_m << 7u;
    const uint32_t t_block = pid_n << 7u;
    const uint32_t k_tiles = K >> 8u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t w_m  = wid >> 1u; // 0..3 -> 32 rows each
    const uint32_t w_n  = wid & 1u;  // 0..1 -> 64 tokens each
    const uint32_t half = lane >> 4u;
    const uint32_t r16  = lane & 15u;

    __shared__ uint2 smem_w[2][128][4];
    __shared__ uint2 smem_x[2][128][4];

    Float8 acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = wmma_zero_acc();
        }
    }

    const uint32_t w_r       = tid >> 1u; // 0..127
    const uint32_t w_seg     = tid & 1u;  // 0..1 (16 weights/thread)
    const uint32_t w_row_abs = n_block + w_r;
    const bool     w_valid   = (w_row_abs < padded_rows);
    const uint32_t w_rt      = w_row_abs >> 5u;
    const uint32_t w_rl      = w_row_abs & 31u;
    const uint8_t* w_base    = w_valid
                                   ? (W_planar + static_cast<size_t>(w_rt) * k_tiles * Trait::kTileBytes)
                                   : nullptr;

    const uint32_t t_g_load  = t_block + w_r;
    const uint8_t* x_row_ptr = (t_g_load < T) ? (x_fp8 + static_cast<size_t>(t_g_load) * K) : nullptr;

    const uint32_t ws0 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 0u);
    const uint32_t ws1 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 1u);

    const uint32_t row0  = w_m * 32u + r16;
    const uint32_t row1  = row0 + 16u;
    const uint32_t wr_c0 = gfx12_fp8_swiz8(row0, half);
    const uint32_t wr_c1 = gfx12_fp8_swiz8(row0, 2u + half);

    // Prologue: step 0
    const uint8_t* tp = w_base;
    typename Trait::TileHeader hdr{};
    {
        uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
        if (w_valid) {
            const auto raw_h = Trait::prefetch_raw_hdr_fp8(tp, w_rl);
            hdr              = Trait::unpack_hdr_fp8(raw_h, w_scale);
            const auto raw_q = Trait::prefetch_raw_16_fp8(tp, w_rl, w_seg);
            w_fp8            = Trait::decode_raw_16_fp8(raw_q, hdr, w_seg, w_scale);
        }
        smem_w[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
        smem_w[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);

        const uint4 xv = (x_row_ptr != nullptr)
                             ? *reinterpret_cast<const uint4*>(x_row_ptr + w_seg * 16u)
                             : make_uint4(0u, 0u, 0u, 0u);
        smem_x[0][w_r][ws0] = make_uint2(xv.x, xv.y);
        smem_x[0][w_r][ws1] = make_uint2(xv.z, xv.w);
    }
    lds_barrier();

    uint32_t cur = 0u;
    const uint32_t total_sb = k_tiles * 8u;
    for (uint32_t sb_abs = 0u; sb_abs < total_sb; ++sb_abs) {
        const uint32_t nxt        = cur ^ 1u;
        const uint32_t nxt_sb_abs = sb_abs + 1u;
        const bool     has_next   = (nxt_sb_abs < total_sb);
        const uint32_t n_sb       = nxt_sb_abs & 7u;
        const bool     new_kt     = (n_sb == 0u);

        // 1. Issue global prefetches for next K-step BEFORE WMMA
        typename Trait::RawHdrFp8 next_hdr{};
        typename Trait::Raw16Fp8  next_raw{};
        uint4 next_xv = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (w_valid) {
                if (new_kt) {
                    tp       = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                    next_hdr = Trait::prefetch_raw_hdr_fp8(tp, w_rl);
                }
                next_raw = Trait::prefetch_raw_16_fp8(tp, w_rl, n_sb * 2u + w_seg);
            }
            if (x_row_ptr != nullptr) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + w_seg * 16u);
            }
        }

        // 2. Execute 2 K-steps (16 FP8 WMMAs/wave) on current LDS buffer
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
            const uint2    a0u = smem_w[cur][row0][wc];
            const uint2    a1u = smem_w[cur][row1][wc];
            const Int32x2  a0  = {static_cast<int32_t>(a0u.x), static_cast<int32_t>(a0u.y)};
            const Int32x2  a1  = {static_cast<int32_t>(a1u.x), static_cast<int32_t>(a1u.y)};
            Int32x2 b[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t tok = w_n * 64u + ni * 16u + r16;
                const uint2    bu  = smem_x[cur][tok][wc];
                b[ni] = {static_cast<int32_t>(bu.x), static_cast<int32_t>(bu.y)};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[0][ni] = wmma_f32_16x16x16_fp8_fp8(a0, b[ni], acc[0][ni]);
                acc[1][ni] = wmma_f32_16x16x16_fp8_fp8(a1, b[ni], acc[1][ni]);
            }
        }

        // 3. Decode prefetched weights to FP8 & write next LDS tile
        if (has_next) {
            uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
            if (w_valid) {
                if (new_kt) {
                    hdr = Trait::unpack_hdr_fp8(next_hdr, w_scale);
                }
                w_fp8 = Trait::decode_raw_16_fp8(next_raw, hdr, n_sb * 2u + w_seg, w_scale);
            }
            smem_w[nxt][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
            smem_w[nxt][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
            smem_x[nxt][w_r][ws0] = make_uint2(next_xv.x, next_xv.y);
            smem_x[nxt][w_r][ws1] = make_uint2(next_xv.z, next_xv.w);
        }

        lds_barrier();
        cur = nxt;
    }

    // Epilogue: single rescale per output element across the entire K dimension
    const uint32_t row_off = half << 3u;
    const uint32_t n0      = n_block + w_m * 32u + row_off;
    const uint32_t n1      = n0 + 16u;

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t t_g = t_block + w_n * 64u + ni * 16u + r16;
        if (t_g < T) {
            const float scale = sx_tok[t_g] * inv_w_scale;
            const size_t y_base = static_cast<size_t>(t_g) * N;
            if constexpr (kOutF16) {
                auto* y16 = static_cast<uint16_t*>(Y_out);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (n0 + e < N) {
                        float v = acc[0][ni][e] * scale;
                        if constexpr (kAccumulate) {
                            v += u16_f16_to_f32(y16[y_base + n0 + e]);
                        }
                        y16[y_base + n0 + e] = f32_to_u16_f16(v);
                    }
                    if (n1 + e < N) {
                        float v = acc[1][ni][e] * scale;
                        if constexpr (kAccumulate) {
                            v += u16_f16_to_f32(y16[y_base + n1 + e]);
                        }
                        y16[y_base + n1 + e] = f32_to_u16_f16(v);
                    }
                }
            } else {
                auto* y32 = static_cast<float*>(Y_out);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (n0 + e < N) {
                        const float v = acc[0][ni][e] * scale;
                        if constexpr (kAccumulate) {
                            y32[y_base + n0 + e] += v;
                        } else {
                            y32[y_base + n0 + e] = v;
                        }
                    }
                    if (n1 + e < N) {
                        const float v = acc[1][ni][e] * scale;
                        if constexpr (kAccumulate) {
                            y32[y_base + n1 + e] += v;
                        } else {
                            y32[y_base + n1 + e] = v;
                        }
                    }
                }
            }
        }
    }
#else
    (void)W_planar; (void)x_fp8; (void)sx_tok; (void)Y_out;
    (void)T; (void)N; (void)K; (void)padded_rows; (void)w_scale; (void)inv_w_scale;
#endif
}

// ---------------------------------------------------------------------------
// 2. Fused SwiGLU RDNA 4 Native OCP FP8 WMMA Prefill Kernel (64x128x32 DB)
//    - BM=64 channels x BN=128 tokens -> 128x weight reuse & 4x X-fragment reuse
//    - 256 threads (2 M-waves x 4 N-waves, wave = 32x32, acc_g[2][2] + acc_u[2][2] = 64 VGPRs)
//    - Threads 0..127 load W_gate, threads 128..255 load W_up (0 warp divergence, 1 hdr/thread)
//    - 16 KiB XOR-swizzled double-buffered LDS + lds_barrier() + 2D L2 swizzle
//    - Computes silu_f32(gate) * up directly in registers -> 0 intermediate DRAM traffic!
// ---------------------------------------------------------------------------
template <typename Trait>
__launch_bounds__(256, 2)
__global__ void k_swiglu_prefill_gfx12_fp8_64x128(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ x_fp8,
    const float*   __restrict__ sx_tok,
    uint16_t*      __restrict__ Y_f16,
    uint32_t T,
    uint32_t N,
    uint32_t K,
    uint32_t padded_rows,
    float wg_scale,
    float inv_wg_scale,
    float wu_scale,
    float inv_wu_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t grid_m = (N + 63u) >> 6u;
    const uint32_t grid_n = (T + 127u) >> 7u;
    constexpr uint32_t kGroupM = 8u;
    const uint32_t linear_bid       = blockIdx.y * grid_m + blockIdx.x;
    const uint32_t num_pid_in_group = kGroupM * grid_n;
    const uint32_t group_id         = linear_bid / num_pid_in_group;
    const uint32_t first_pid_m      = group_id * kGroupM;
    const uint32_t group_size_m     = (first_pid_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_pid_m);
    const uint32_t rem              = linear_bid - group_id * num_pid_in_group;
    const uint32_t pid_m            = first_pid_m + (rem % group_size_m);
    const uint32_t pid_n            = rem / group_size_m;

    const uint32_t n_block = pid_m << 6u;
    const uint32_t t_block = pid_n << 7u;
    const uint32_t k_tiles = K >> 8u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t w_m  = wid >> 2u; // 0..1 -> 32 rows each
    const uint32_t w_n  = wid & 3u;  // 0..3 -> 32 tokens each
    const uint32_t half = lane >> 4u;
    const uint32_t r16  = lane & 15u;

    __shared__ uint2 smem_wg[2][64][4];
    __shared__ uint2 smem_wu[2][64][4];
    __shared__ uint2 smem_x[2][128][4];

    Float8 acc_g[2][2];
    Float8 acc_u[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc_g[mi][ni] = wmma_zero_acc();
            acc_u[mi][ni] = wmma_zero_acc();
        }
    }

    const bool     is_up     = (tid >= 128u);
    const uint32_t w_tid     = tid & 127u;
    const uint32_t w_r       = w_tid >> 1u; // 0..63
    const uint32_t w_seg     = w_tid & 1u;  // 0..1
    const uint32_t w_row_abs = n_block + w_r;
    const bool     w_valid   = (w_row_abs < padded_rows);
    const uint32_t w_rt      = w_row_abs >> 5u;
    const uint32_t w_rl      = w_row_abs & 31u;
    const uint8_t* w_src     = is_up ? W_up : W_gate;
    const float    w_scale   = is_up ? wu_scale : wg_scale;
    const uint8_t* w_base    = w_valid
                                   ? (w_src + static_cast<size_t>(w_rt) * k_tiles * Trait::kTileBytes)
                                   : nullptr;

    const uint32_t ws0 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 0u);
    const uint32_t ws1 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 1u);

    const uint32_t x_r       = tid >> 1u; // 0..127
    const uint32_t x_seg     = tid & 1u;  // 0..1
    const uint32_t xs0       = gfx12_fp8_swiz8(x_r, x_seg * 2u + 0u);
    const uint32_t xs1       = gfx12_fp8_swiz8(x_r, x_seg * 2u + 1u);
    const uint32_t t_g_load  = t_block + x_r;
    const uint8_t* x_row_ptr = (t_g_load < T) ? (x_fp8 + static_cast<size_t>(t_g_load) * K) : nullptr;

    const uint32_t row0  = w_m * 32u + r16;
    const uint32_t row1  = row0 + 16u;
    const uint32_t tok0  = w_n * 32u + r16;
    const uint32_t tok1  = tok0 + 16u;
    const uint32_t wr_c0 = gfx12_fp8_swiz8(row0, half);
    const uint32_t wr_c1 = gfx12_fp8_swiz8(row0, 2u + half);

    // Prologue: step 0
    const uint8_t* tp = w_base;
    typename Trait::TileHeader hdr{};
    {
        uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
        if (w_valid) {
            const auto raw_h = Trait::prefetch_raw_hdr_fp8(tp, w_rl);
            hdr              = Trait::unpack_hdr_fp8(raw_h, w_scale);
            const auto raw_q = Trait::prefetch_raw_16_fp8(tp, w_rl, w_seg);
            w_fp8            = Trait::decode_raw_16_fp8(raw_q, hdr, w_seg, w_scale);
        }
        if (is_up) {
            smem_wu[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
            smem_wu[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
        } else {
            smem_wg[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
            smem_wg[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
        }
        const uint4 xv = (x_row_ptr != nullptr)
                             ? *reinterpret_cast<const uint4*>(x_row_ptr + x_seg * 16u)
                             : make_uint4(0u, 0u, 0u, 0u);
        smem_x[0][x_r][xs0] = make_uint2(xv.x, xv.y);
        smem_x[0][x_r][xs1] = make_uint2(xv.z, xv.w);
    }
    lds_barrier();

    uint32_t cur = 0u;
    const uint32_t total_sb = k_tiles * 8u;
    for (uint32_t sb_abs = 0u; sb_abs < total_sb; ++sb_abs) {
        const uint32_t nxt        = cur ^ 1u;
        const uint32_t nxt_sb_abs = sb_abs + 1u;
        const bool     has_next   = (nxt_sb_abs < total_sb);
        const uint32_t n_sb       = nxt_sb_abs & 7u;
        const bool     new_kt     = (n_sb == 0u);

        typename Trait::RawHdrFp8 next_hdr{};
        typename Trait::Raw16Fp8  next_raw{};
        uint4 next_xv = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (w_valid) {
                if (new_kt) {
                    tp       = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                    next_hdr = Trait::prefetch_raw_hdr_fp8(tp, w_rl);
                }
                next_raw = Trait::prefetch_raw_16_fp8(tp, w_rl, n_sb * 2u + w_seg);
            }
            if (x_row_ptr != nullptr) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + x_seg * 16u);
            }
        }

        // Execute 2 K-steps (16 FP8 WMMAs/wave: 8 gate + 8 up)
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
            const uint2    g0u = smem_wg[cur][row0][wc];
            const uint2    g1u = smem_wg[cur][row1][wc];
            const uint2    u0u = smem_wu[cur][row0][wc];
            const uint2    u1u = smem_wu[cur][row1][wc];
            const uint2    b0u = smem_x[cur][tok0][wc];
            const uint2    b1u = smem_x[cur][tok1][wc];
            const Int32x2  ag0 = {static_cast<int32_t>(g0u.x), static_cast<int32_t>(g0u.y)};
            const Int32x2  ag1 = {static_cast<int32_t>(g1u.x), static_cast<int32_t>(g1u.y)};
            const Int32x2  au0 = {static_cast<int32_t>(u0u.x), static_cast<int32_t>(u0u.y)};
            const Int32x2  au1 = {static_cast<int32_t>(u1u.x), static_cast<int32_t>(u1u.y)};
            const Int32x2  b0  = {static_cast<int32_t>(b0u.x), static_cast<int32_t>(b0u.y)};
            const Int32x2  b1  = {static_cast<int32_t>(b1u.x), static_cast<int32_t>(b1u.y)};
            acc_g[0][0] = wmma_f32_16x16x16_fp8_fp8(ag0, b0, acc_g[0][0]);
            acc_g[1][0] = wmma_f32_16x16x16_fp8_fp8(ag1, b0, acc_g[1][0]);
            acc_u[0][0] = wmma_f32_16x16x16_fp8_fp8(au0, b0, acc_u[0][0]);
            acc_u[1][0] = wmma_f32_16x16x16_fp8_fp8(au1, b0, acc_u[1][0]);
            acc_g[0][1] = wmma_f32_16x16x16_fp8_fp8(ag0, b1, acc_g[0][1]);
            acc_g[1][1] = wmma_f32_16x16x16_fp8_fp8(ag1, b1, acc_g[1][1]);
            acc_u[0][1] = wmma_f32_16x16x16_fp8_fp8(au0, b1, acc_u[0][1]);
            acc_u[1][1] = wmma_f32_16x16x16_fp8_fp8(au1, b1, acc_u[1][1]);
        }

        if (has_next) {
            uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
            if (w_valid) {
                if (new_kt) {
                    hdr = Trait::unpack_hdr_fp8(next_hdr, w_scale);
                }
                w_fp8 = Trait::decode_raw_16_fp8(next_raw, hdr, n_sb * 2u + w_seg, w_scale);
            }
            if (is_up) {
                smem_wu[nxt][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
                smem_wu[nxt][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
            } else {
                smem_wg[nxt][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
                smem_wg[nxt][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
            }
            smem_x[nxt][x_r][xs0] = make_uint2(next_xv.x, next_xv.y);
            smem_x[nxt][x_r][xs1] = make_uint2(next_xv.z, next_xv.w);
        }

        lds_barrier();
        cur = nxt;
    }

    // Epilogue: fused SiLU(gate) * up -> FP16
    const uint32_t row_off = half << 3u;
    const uint32_t n0      = n_block + w_m * 32u + row_off;
    const uint32_t n1      = n0 + 16u;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t t_g = t_block + w_n * 32u + ni * 16u + r16;
        if (t_g < T) {
            const float sx = sx_tok[t_g];
            const float sg = sx * inv_wg_scale;
            const float su = sx * inv_wu_scale;
            const size_t y_base = static_cast<size_t>(t_g) * N;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (n0 + e < N) {
                    const float g = acc_g[0][ni][e] * sg;
                    const float u = acc_u[0][ni][e] * su;
                    Y_f16[y_base + n0 + e] = f32_to_u16_f16(silu_f32(g) * u);
                }
                if (n1 + e < N) {
                    const float g = acc_g[1][ni][e] * sg;
                    const float u = acc_u[1][ni][e] * su;
                    Y_f16[y_base + n1 + e] = f32_to_u16_f16(silu_f32(g) * u);
                }
            }
        }
    }
#else
    (void)W_gate; (void)W_up; (void)x_fp8; (void)sx_tok; (void)Y_f16;
    (void)T; (void)N; (void)K; (void)padded_rows;
    (void)wg_scale; (void)inv_wg_scale; (void)wu_scale; (void)inv_wu_scale;
#endif
}

// ---------------------------------------------------------------------------
// 3. Fused Q+K+V(+Gate) RDNA 4 Native OCP FP8 WMMA Prefill Kernel (128x128x32 DB)
//    - Single launch sharing one x_fp8 + sx_tok quantize pass across up to 4 matrices
//    - Uses identical 128x128 double-buffered XOR-swizzled FP8 engine
// ---------------------------------------------------------------------------
template <typename Trait>
__launch_bounds__(256, 2)
__global__ void k_qkvg_prefill_gfx12_fp8_128x128(
    detail::QkvgLaunchPack pack,
    const uint8_t* __restrict__ x_fp8,
    const float*   __restrict__ sx_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t grid_m = pack.total_pref128_tiles;
    const uint32_t grid_n = (pack.T + 127u) >> 7u;
    constexpr uint32_t kGroupM = 8u;
    const uint32_t linear_bid       = blockIdx.y * grid_m + blockIdx.x;
    const uint32_t num_pid_in_group = kGroupM * grid_n;
    const uint32_t group_id         = linear_bid / num_pid_in_group;
    const uint32_t first_pid_m      = group_id * kGroupM;
    const uint32_t group_size_m     = (first_pid_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_pid_m);
    const uint32_t rem              = linear_bid - group_id * num_pid_in_group;
    const uint32_t pid_m            = first_pid_m + (rem % group_size_m);
    const uint32_t pid_n            = rem / group_size_m;

    uint32_t mat_id = 0u;
    for (uint32_t m = 1u; m < pack.n_mats; ++m) {
        if (pid_m >= pack.mats[m].tile128_offset) {
            mat_id = m;
        }
    }
    const auto& mat           = pack.mats[mat_id];
    const uint32_t local_blk  = pid_m - mat.tile128_offset;
    const uint32_t n_block    = local_blk << 7u;
    const uint32_t t_block    = pid_n << 7u;
    const uint32_t T          = pack.T;
    const uint32_t N          = mat.rows;
    const uint32_t K          = pack.K;
    const uint32_t k_tiles    = pack.n_col_tiles;
    const uint32_t padded_row = mat.row_tiles * kTileRows;
    const auto*    W_planar   = static_cast<const uint8_t*>(mat.data);
    auto*          Y_f16      = static_cast<uint16_t*>(mat.y_out);
    const float    w_scale    = (Trait::kQuantId == QuantId::FP8 || mat.fp8_w_scale <= 0.0f) ? 1.0f : mat.fp8_w_scale;
    const float    inv_w_s    = 1.0f / w_scale;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t w_m  = wid >> 1u;
    const uint32_t w_n  = wid & 1u;
    const uint32_t half = lane >> 4u;
    const uint32_t r16  = lane & 15u;

    __shared__ uint2 smem_w[2][128][4];
    __shared__ uint2 smem_x[2][128][4];

    Float8 acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = wmma_zero_acc();
        }
    }

    const uint32_t w_r       = tid >> 1u;
    const uint32_t w_seg     = tid & 1u;
    const uint32_t w_row_abs = n_block + w_r;
    const bool     w_valid   = (w_row_abs < padded_row);
    const uint32_t w_rt      = w_row_abs >> 5u;
    const uint32_t w_rl      = w_row_abs & 31u;
    const uint8_t* w_base    = w_valid
                                   ? (W_planar + static_cast<size_t>(w_rt) * k_tiles * Trait::kTileBytes)
                                   : nullptr;

    const uint32_t t_g_load  = t_block + w_r;
    const uint8_t* x_row_ptr = (t_g_load < T) ? (x_fp8 + static_cast<size_t>(t_g_load) * K) : nullptr;

    const uint32_t ws0 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 0u);
    const uint32_t ws1 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 1u);

    const uint32_t row0  = w_m * 32u + r16;
    const uint32_t row1  = row0 + 16u;
    const uint32_t wr_c0 = gfx12_fp8_swiz8(row0, half);
    const uint32_t wr_c1 = gfx12_fp8_swiz8(row0, 2u + half);

    const uint8_t* tp = w_base;
    typename Trait::TileHeader hdr{};
    {
        uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
        if (w_valid) {
            const auto raw_h = Trait::prefetch_raw_hdr_fp8(tp, w_rl);
            hdr              = Trait::unpack_hdr_fp8(raw_h, w_scale);
            const auto raw_q = Trait::prefetch_raw_16_fp8(tp, w_rl, w_seg);
            w_fp8            = Trait::decode_raw_16_fp8(raw_q, hdr, w_seg, w_scale);
        }
        smem_w[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
        smem_w[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);

        const uint4 xv = (x_row_ptr != nullptr)
                             ? *reinterpret_cast<const uint4*>(x_row_ptr + w_seg * 16u)
                             : make_uint4(0u, 0u, 0u, 0u);
        smem_x[0][w_r][ws0] = make_uint2(xv.x, xv.y);
        smem_x[0][w_r][ws1] = make_uint2(xv.z, xv.w);
    }
    lds_barrier();

    uint32_t cur = 0u;
    const uint32_t total_sb = k_tiles * 8u;
    for (uint32_t sb_abs = 0u; sb_abs < total_sb; ++sb_abs) {
        const uint32_t nxt        = cur ^ 1u;
        const uint32_t nxt_sb_abs = sb_abs + 1u;
        const bool     has_next   = (nxt_sb_abs < total_sb);
        const uint32_t n_sb       = nxt_sb_abs & 7u;
        const bool     new_kt     = (n_sb == 0u);

        typename Trait::RawHdrFp8 next_hdr{};
        typename Trait::Raw16Fp8  next_raw{};
        uint4 next_xv = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (w_valid) {
                if (new_kt) {
                    tp       = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                    next_hdr = Trait::prefetch_raw_hdr_fp8(tp, w_rl);
                }
                next_raw = Trait::prefetch_raw_16_fp8(tp, w_rl, n_sb * 2u + w_seg);
            }
            if (x_row_ptr != nullptr) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + w_seg * 16u);
            }
        }

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
            const uint2    a0u = smem_w[cur][row0][wc];
            const uint2    a1u = smem_w[cur][row1][wc];
            const Int32x2  a0  = {static_cast<int32_t>(a0u.x), static_cast<int32_t>(a0u.y)};
            const Int32x2  a1  = {static_cast<int32_t>(a1u.x), static_cast<int32_t>(a1u.y)};
            Int32x2 b[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t tok = w_n * 64u + ni * 16u + r16;
                const uint2    bu  = smem_x[cur][tok][wc];
                b[ni] = {static_cast<int32_t>(bu.x), static_cast<int32_t>(bu.y)};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[0][ni] = wmma_f32_16x16x16_fp8_fp8(a0, b[ni], acc[0][ni]);
                acc[1][ni] = wmma_f32_16x16x16_fp8_fp8(a1, b[ni], acc[1][ni]);
            }
        }

        if (has_next) {
            uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
            if (w_valid) {
                if (new_kt) {
                    hdr = Trait::unpack_hdr_fp8(next_hdr, w_scale);
                }
                w_fp8 = Trait::decode_raw_16_fp8(next_raw, hdr, n_sb * 2u + w_seg, w_scale);
            }
            smem_w[nxt][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
            smem_w[nxt][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
            smem_x[nxt][w_r][ws0] = make_uint2(next_xv.x, next_xv.y);
            smem_x[nxt][w_r][ws1] = make_uint2(next_xv.z, next_xv.w);
        }

        lds_barrier();
        cur = nxt;
    }

    const uint32_t row_off = half << 3u;
    const uint32_t n0      = n_block + w_m * 32u + row_off;
    const uint32_t n1      = n0 + 16u;

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t t_g = t_block + w_n * 64u + ni * 16u + r16;
        if (t_g < T) {
            const float scale = sx_tok[t_g] * inv_w_s;
            const size_t y_base = static_cast<size_t>(t_g) * N;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (n0 + e < N) {
                    Y_f16[y_base + n0 + e] = f32_to_u16_f16(acc[0][ni][e] * scale);
                }
                if (n1 + e < N) {
                    Y_f16[y_base + n1 + e] = f32_to_u16_f16(acc[1][ni][e] * scale);
                }
            }
        }
    }
#else
    (void)pack; (void)x_fp8; (void)sx_tok;
#endif
}

// ---------------------------------------------------------------------------
// Host-side launchers registered into QuantKernelOps for has_gfx12_fp8_v<Trait>
// ---------------------------------------------------------------------------
template <typename Trait>
inline core::Status launch_gemm_f32_gfx12_fp8_impl(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const uint8_t* x_fp8,
    const float* sx_tok,
    float* y_f32,
    uint32_t T,
    bool accumulate) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const float w_scale = (Trait::kQuantId == QuantId::FP8 || W.fp8_w_scale <= 0.0f) ? 1.0f : W.fp8_w_scale;
    const float inv_ws  = 1.0f / w_scale;
    const dim3  grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
    const dim3  block(256u);
    if (accumulate) {
        hipLaunchKernelGGL(
            (k_gemm_prefill_gfx12_fp8_128x128<Trait, false, true>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, static_cast<void*>(y_f32),
            T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws);
    } else {
        hipLaunchKernelGGL(
            (k_gemm_prefill_gfx12_fp8_128x128<Trait, false, false>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, static_cast<void*>(y_f32),
            T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return core::Status::Error(core::ErrorCode::InternalError, hipGetErrorString(err));
    }
    return core::Status::Ok();
}

template <typename Trait>
inline core::Status launch_gemm_f16_gfx12_fp8_impl(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const uint8_t* x_fp8,
    const float* sx_tok,
    void* y_f16,
    uint32_t T,
    bool accumulate) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const float w_scale = (Trait::kQuantId == QuantId::FP8 || W.fp8_w_scale <= 0.0f) ? 1.0f : W.fp8_w_scale;
    const float inv_ws  = 1.0f / w_scale;
    const dim3  grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
    const dim3  block(256u);
    if (accumulate) {
        hipLaunchKernelGGL(
            (k_gemm_prefill_gfx12_fp8_128x128<Trait, true, true>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, y_f16,
            T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws);
    } else {
        hipLaunchKernelGGL(
            (k_gemm_prefill_gfx12_fp8_128x128<Trait, true, false>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, y_f16,
            T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return core::Status::Error(core::ErrorCode::InternalError, hipGetErrorString(err));
    }
    return core::Status::Ok();
}

template <typename Trait>
inline core::Status launch_swiglu_f16_gfx12_fp8_impl(
    const runtime::HipStream& stream,
    const WeightTensor& W_gate,
    const WeightTensor& W_up,
    const uint8_t* x_fp8,
    const float* sx_tok,
    void* y_f16,
    uint32_t T) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const float wg_s   = (Trait::kQuantId == QuantId::FP8 || W_gate.fp8_w_scale <= 0.0f) ? 1.0f : W_gate.fp8_w_scale;
    const float wu_s   = (Trait::kQuantId == QuantId::FP8 || W_up.fp8_w_scale <= 0.0f) ? 1.0f : W_up.fp8_w_scale;
    const dim3  grid((W_gate.rows + 63u) / 64u, (T + 127u) / 128u);
    const dim3  block(256u);
    hipLaunchKernelGGL(
        (k_swiglu_prefill_gfx12_fp8_64x128<Trait>),
        grid, block, 0, stream.native_handle(),
        static_cast<const uint8_t*>(W_gate.data),
        static_cast<const uint8_t*>(W_up.data),
        x_fp8, sx_tok, static_cast<uint16_t*>(y_f16),
        T, W_gate.rows, W_gate.cols, W_gate.padded_rows,
        wg_s, 1.0f / wg_s, wu_s, 1.0f / wu_s);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return core::Status::Error(core::ErrorCode::InternalError, hipGetErrorString(err));
    }
    return core::Status::Ok();
}

template <typename Trait>
inline core::Status launch_qkvg_f16_gfx12_fp8_impl(
    const runtime::HipStream& stream,
    const detail::QkvgLaunchPack& pack,
    const uint8_t* x_fp8,
    const float* sx_tok) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const dim3 grid(pack.total_pref128_tiles, (pack.T + 127u) / 128u);
    const dim3 block(256u);
    hipLaunchKernelGGL(
        (k_qkvg_prefill_gfx12_fp8_128x128<Trait>),
        grid, block, 0, stream.native_handle(),
        pack, x_fp8, sx_tok);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return core::Status::Error(core::ErrorCode::InternalError, hipGetErrorString(err));
    }
    return core::Status::Ok();
}

} // namespace valinor::engine::kernels::device
