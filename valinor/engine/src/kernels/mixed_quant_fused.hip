#include "gemm_engine.cuh"
#include "quant_registry.hpp"
#include "quants/all_traits.cuh"

namespace valinor::engine::kernels::detail {

namespace {

using namespace device;

// ---------------------------------------------------------------------------
// Workgroup-Uniform Single-Matrix Accumulation Functors for Mixed-Quant SwiGLU
// ---------------------------------------------------------------------------
struct AccumT1Fn {
    const uint8_t* __restrict__ w_data;
    const _Float16* __restrict__ x_f16;
    uint32_t K;
    uint32_t n_col_tiles;
    uint32_t row_tile;
    uint32_t kt_begin;
    uint32_t kt_end;
    uint32_t wave_id;
    uint32_t lane;

    template <typename Trait>
    __device__ __forceinline__ float operator()() const {
        const uint8_t* base =
            w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;
        float acc = 0.0f;
        for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 4u) {
            acc += Trait::dot_tile_t1(base + static_cast<size_t>(kt) * Trait::kTileBytes, lane, x_f16, K, kt * kTileCols);
        }
        return acc;
    }
};

struct AccumWmmaFn {
    const uint8_t* __restrict__ w_data;
    const _Float16* __restrict__ x_f16;
    uint32_t K;
    uint32_t T;
    uint32_t n_col_tiles;
    uint32_t row_tile;
    uint32_t kt_begin;
    uint32_t kt_end;
    uint32_t wave_id;
    uint32_t lane;
    Float8&  acc_top;
    Float8&  acc_bot;

    template <typename Trait>
    __device__ __forceinline__ void operator()() const {
        const uint8_t* base =
            w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;
        #pragma unroll 1
        for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 2u) {
            const uint8_t* tile_ptr = base + static_cast<size_t>(kt) * Trait::kTileBytes;
            const typename Trait::TileHeader hdr = Trait::load_header(tile_ptr, lane);
            #pragma unroll 1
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
    }
};

struct AccumPrefill32x64Fn {
    const uint8_t* __restrict__ w_data;
    const _Float16* __restrict__ x_f16;
    uint32_t  K;
    uint32_t  T;
    uint32_t  n_row_tiles;
    uint32_t  n_col_tiles;
    uint32_t  pref_n_tile;
    uint32_t  t_base;
    uint32_t  wave_id;
    uint32_t  lane;
    _Float16  (&lds_x)[32][40];
    _Float16  (&lds_w)[64][40];
    Float8&   acc0;
    Float8&   acc1;

    template <typename Trait>
    __device__ __forceinline__ void operator()() const {
        const uint32_t wave_m       = wave_id >> 1u;
        const uint32_t wave_n       = wave_id & 1u;
        const uint32_t dec_rt       = pref_n_tile * 2u + (wave_id >> 1u);
        const bool     valid_dec_rt = (dec_rt < n_row_tiles);

        #pragma unroll 1
        for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
            const uint8_t* tile_ptr =
                valid_dec_rt
                    ? (w_data + (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes)
                    : nullptr;
            typename Trait::TileHeader hdr{};
            if (valid_dec_rt) {
                hdr = Trait::load_header(tile_ptr, lane);
            }
            #pragma unroll 1
            for (uint32_t sb = 0; sb < 8u; ++sb) {
                coop_load_x_tile_32<32u>(x_f16, T, K, t_base, ct * kTileCols + sb * 32u, lds_x);
                coop_decode_w_tile_64x32<Trait>(tile_ptr, hdr, valid_dec_rt, sb, wave_id, lane, lds_w);
                __syncthreads();

                #pragma unroll
                for (uint32_t ks = 0; ks < 2u; ++ks) {
                    const uint32_t k_off = ks * 16u;
                    const WmmaFragAB a  = wmma_load_frag_lds(&lds_x[wave_m * 16u][k_off], 40u, lane);
                    const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 40u, lane);
                    const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                    acc0 = wmma_f32_16x16x16_f16(a, b0, acc0);
                    acc1 = wmma_f32_16x16x16_f16(a, b1, acc1);
                }
                __syncthreads();
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Mixed-Quant Single-Launch Fused SwiGLU Kernels (2-Pass Single-Switch!)
// ---------------------------------------------------------------------------
__launch_bounds__(128)
__global__ void k_mixed_swiglu_decode_t1(
    const uint8_t* __restrict__ w_gate,
    QuantId q_gate,
    const uint8_t* __restrict__ w_up,
    QuantId q_up,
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
    const uint32_t kt_begin  = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end    = ((split_idx + 1u) * n_col_tiles) / split_k;

    #pragma unroll 1
    for (uint32_t pass = 0; pass < 2u; ++pass) {
        const QuantId  q = (pass == 0u) ? q_gate : q_up;
        const uint8_t* w = (pass == 0u) ? w_gate : w_up;
        const float acc = dispatch_quant_f32(
            q, AccumT1Fn{w, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane});
        if (pass == 0u) {
            lds_g[wave_id][lane] = acc;
        } else {
            lds_u[wave_id][lane] = acc;
        }
    }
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

__launch_bounds__(64)
__global__ void k_mixed_swiglu_decode_wmma(
    const uint8_t* __restrict__ w_gate,
    QuantId q_gate,
    const uint8_t* __restrict__ w_up,
    QuantId q_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    float* __restrict__ partials_gate,
    float* __restrict__ partials_up,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t split_k) {
    __shared__ float lds_red[16][32];
    __shared__ float lds_gate[16][32];

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_tile  = blockIdx.x;
    const uint32_t split_idx = blockIdx.y;
    const uint32_t kt_begin  = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end    = ((split_idx + 1u) * n_col_tiles) / split_k;
    const uint32_t col       = wmma_out_col(lane);

    #pragma unroll 1
    for (uint32_t pass = 0; pass < 2u; ++pass) {
        const QuantId  q = (pass == 0u) ? q_gate : q_up;
        const uint8_t* w = (pass == 0u) ? w_gate : w_up;
        Float8 acc_top = wmma_zero_acc();
        Float8 acc_bot = wmma_zero_acc();
        dispatch_quant_void(
            q, AccumWmmaFn{w, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot});

        if (wave_id == 1u) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t t = wmma_out_row(lane, i);
                lds_red[t][col]       = acc_top[i];
                lds_red[t][col + 16u] = acc_bot[i];
            }
        }
        __syncthreads();

        if (pass == 0u) {
            if (wave_id == 0u) {
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const uint32_t t = wmma_out_row(lane, i);
                    lds_gate[t][col]       = acc_top[i] + lds_red[t][col];
                    lds_gate[t][col + 16u] = acc_bot[i] + lds_red[t][col + 16u];
                }
            }
            __syncthreads();
        } else if (wave_id == 0u) {
            const uint32_t row_top = row_tile * kTileRows + col;
            const uint32_t row_bot = row_top + 16u;
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t t = wmma_out_row(lane, i);
                if (t < T) {
                    const float vg_top = lds_gate[t][col];
                    const float vu_top = acc_top[i] + lds_red[t][col];
                    const float vg_bot = lds_gate[t][col + 16u];
                    const float vu_bot = acc_bot[i] + lds_red[t][col + 16u];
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
}

__launch_bounds__(128)
__global__ void k_mixed_swiglu_prefill_wmma(
    const uint8_t* __restrict__ w_gate,
    QuantId q_gate,
    const uint8_t* __restrict__ w_up,
    QuantId q_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles) {
    __shared__ _Float16 lds_x[32][40];
    __shared__ _Float16 lds_w[64][40];
    __shared__ float    lds_gate[32][64];

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u;
    const uint32_t wave_n  = wave_id & 1u;
    const uint32_t t_base  = blockIdx.y * 32u;
    const uint32_t r_base  = blockIdx.x * 64u;
    const uint32_t col     = wmma_out_col(lane);
    const uint32_t l_row0  = wave_n * 32u + col;
    const uint32_t l_row1  = l_row0 + 16u;

    #pragma unroll 1
    for (uint32_t pass = 0; pass < 2u; ++pass) {
        const QuantId  q = (pass == 0u) ? q_gate : q_up;
        const uint8_t* w = (pass == 0u) ? w_gate : w_up;
        Float8 acc0 = wmma_zero_acc();
        Float8 acc1 = wmma_zero_acc();
        dispatch_quant_void(
            q, AccumPrefill32x64Fn{w, x_f16, K, T, n_row_tiles, n_col_tiles, blockIdx.x, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1});

        if (pass == 0u) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t lt = wave_m * 16u + wmma_out_row(lane, i);
                lds_gate[lt][l_row0] = acc0[i];
                lds_gate[lt][l_row1] = acc1[i];
            }
        } else {
            const uint32_t row0 = r_base + l_row0;
            const uint32_t row1 = r_base + l_row1;
            const uint32_t t0_b = t_base + wave_m * 16u;
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t lt = wave_m * 16u + wmma_out_row(lane, i);
                const uint32_t gt = t0_b + wmma_out_row(lane, i);
                if (gt < T) {
                    if (row0 < N) {
                        y_f16[static_cast<size_t>(gt) * N + row0] =
                            f32_to_u16_f16(silu_f32(lds_gate[lt][l_row0]) * acc0[i]);
                    }
                    if (row1 < N) {
                        y_f16[static_cast<size_t>(gt) * N + row1] =
                            f32_to_u16_f16(silu_f32(lds_gate[lt][l_row1]) * acc1[i]);
                    }
                }
            }
        }
    }
}

} // namespace

core::Status launch_mixed_swiglu_f16(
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
            k_mixed_swiglu_decode_t1,
            dim3(n_row_tiles, split_k),
            dim3(128u),
            0,
            stream.native_handle(),
            wg_ptr, W_gate.quant, wu_ptr, W_up.quant, x_ptr, y_ptr, p_gate, p_up,
            W_gate.rows, W_gate.cols, n_col_tiles, split_k);
        return device::detail_launch::check_hip_launch("k_mixed_swiglu_decode_t1");
    }
    if (T <= 16u) {
        hipLaunchKernelGGL(
            k_mixed_swiglu_decode_wmma,
            dim3(n_row_tiles, split_k),
            dim3(64u),
            0,
            stream.native_handle(),
            wg_ptr, W_gate.quant, wu_ptr, W_up.quant, x_ptr, y_ptr, p_gate, p_up,
            W_gate.rows, W_gate.cols, T, n_col_tiles, split_k);
        return device::detail_launch::check_hip_launch("k_mixed_swiglu_decode_wmma");
    }
    const uint32_t grid_x = (W_gate.rows + 63u) / 64u;
    const uint32_t grid_y = (T + 31u) / 32u;
    hipLaunchKernelGGL(
        k_mixed_swiglu_prefill_wmma,
        dim3(grid_x, grid_y),
        dim3(128u),
        0,
        stream.native_handle(),
        wg_ptr, W_gate.quant, wu_ptr, W_up.quant, x_ptr, y_ptr,
        W_gate.rows, W_gate.cols, T, n_row_tiles, n_col_tiles);
    return device::detail_launch::check_hip_launch("k_mixed_swiglu_prefill_wmma");
}

} // namespace valinor::engine::kernels::detail
