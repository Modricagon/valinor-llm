#include "gemm_engine.cuh"
#include "quant_registry.hpp"

#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
#include "quants/trait_q4k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
#include "quants/trait_q5k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
#include "quants/trait_q6k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
#include "quants/trait_q8_0.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
#include "quants/trait_bf16.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
#include "quants/trait_f16.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
#include "quants/trait_q2k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
#include "quants/trait_q3k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
#include "quants/trait_q2_0.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
#include "quants/trait_q4_0.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
#include "quants/trait_q5_0.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
#include "quants/trait_mxfp4.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
#include "quants/trait_nvfp4.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
#include "quants/trait_fp8.cuh"
#endif

namespace valinor::engine::kernels::detail {

namespace {

using namespace device;

// ---------------------------------------------------------------------------
// Workgroup-Uniform Single-Matrix Accumulation Helpers for Mixed-Quant SwiGLU
// ---------------------------------------------------------------------------
template <typename Trait>
__device__ __forceinline__ float accum_single_t1_slice(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    uint32_t kt_begin,
    uint32_t kt_end,
    uint32_t wave_id,
    uint32_t lane) {
    const uint8_t* base =
        w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;
    float acc = 0.0f;
    for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 4u) {
        acc += Trait::dot_tile_t1(base + static_cast<size_t>(kt) * Trait::kTileBytes, lane, x_f16, K, kt * kTileCols);
    }
    return acc;
}

__device__ __forceinline__ float dispatch_accum_t1(
    QuantId quant,
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    uint32_t kt_begin,
    uint32_t kt_end,
    uint32_t wave_id,
    uint32_t lane) {
    switch (quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K:
            return accum_single_t1_slice<TraitQ4K>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K:
            return accum_single_t1_slice<TraitQ5K>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K:
            return accum_single_t1_slice<TraitQ6K>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0:
            return accum_single_t1_slice<TraitQ8_0>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16:
            return accum_single_t1_slice<TraitBF16>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:
            return accum_single_t1_slice<TraitF16>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:
            return accum_single_t1_slice<TraitQ2K>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:
            return accum_single_t1_slice<TraitQ3K>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:
            return accum_single_t1_slice<TraitQ2_0>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:
            return accum_single_t1_slice<TraitQ4_0>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:
            return accum_single_t1_slice<TraitQ5_0>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4:
            return accum_single_t1_slice<TraitMXFP4>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4:
            return accum_single_t1_slice<TraitNVFP4>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:
            return accum_single_t1_slice<TraitFP8>(w_data, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
#endif
        default:
            return 0.0f;
    }
}

template <typename Trait>
__device__ __forceinline__ void accum_single_wmma_slice(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    uint32_t kt_begin,
    uint32_t kt_end,
    uint32_t wave_id,
    uint32_t lane,
    Float8& acc_top,
    Float8& acc_bot) {
    const uint8_t* base =
        w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;
    for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 2u) {
        const uint8_t* tile_ptr = base + static_cast<size_t>(kt) * Trait::kTileBytes;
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
}

__device__ __forceinline__ void dispatch_accum_wmma(
    QuantId quant,
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    uint32_t kt_begin,
    uint32_t kt_end,
    uint32_t wave_id,
    uint32_t lane,
    Float8& acc_top,
    Float8& acc_bot) {
    switch (quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K:
            accum_single_wmma_slice<TraitQ4K>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K:
            accum_single_wmma_slice<TraitQ5K>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K:
            accum_single_wmma_slice<TraitQ6K>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0:
            accum_single_wmma_slice<TraitQ8_0>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16:
            accum_single_wmma_slice<TraitBF16>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:
            accum_single_wmma_slice<TraitF16>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:
            accum_single_wmma_slice<TraitQ2K>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:
            accum_single_wmma_slice<TraitQ3K>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:
            accum_single_wmma_slice<TraitQ2_0>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:
            accum_single_wmma_slice<TraitQ4_0>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:
            accum_single_wmma_slice<TraitQ5_0>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4:
            accum_single_wmma_slice<TraitMXFP4>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4:
            accum_single_wmma_slice<TraitNVFP4>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:
            accum_single_wmma_slice<TraitFP8>(w_data, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, acc_top, acc_bot);
            return;
#endif
        default:
            return;
    }
}

template <typename Trait>
__device__ __forceinline__ void accum_prefill_32x64_single(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t pref_n_tile,
    uint32_t t_base,
    uint32_t wave_id,
    uint32_t lane,
    _Float16 lds_x[32][40],
    _Float16 lds_w[64][40],
    Float8& acc0,
    Float8& acc1) {
    const uint32_t wave_m       = wave_id >> 1u;
    const uint32_t wave_n       = wave_id & 1u;
    const uint32_t dec_rt       = pref_n_tile * 2u + (wave_id >> 1u);
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);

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

__device__ __forceinline__ void dispatch_accum_prefill_32x64(
    QuantId quant,
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t pref_n_tile,
    uint32_t t_base,
    uint32_t wave_id,
    uint32_t lane,
    _Float16 lds_x[32][40],
    _Float16 lds_w[64][40],
    Float8& acc0,
    Float8& acc1) {
    switch (quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K:
            accum_prefill_32x64_single<TraitQ4K>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K:
            accum_prefill_32x64_single<TraitQ5K>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K:
            accum_prefill_32x64_single<TraitQ6K>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0:
            accum_prefill_32x64_single<TraitQ8_0>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16:
            accum_prefill_32x64_single<TraitBF16>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:
            accum_prefill_32x64_single<TraitF16>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:
            accum_prefill_32x64_single<TraitQ2K>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:
            accum_prefill_32x64_single<TraitQ3K>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:
            accum_prefill_32x64_single<TraitQ2_0>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:
            accum_prefill_32x64_single<TraitQ4_0>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:
            accum_prefill_32x64_single<TraitQ5_0>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4:
            accum_prefill_32x64_single<TraitMXFP4>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4:
            accum_prefill_32x64_single<TraitNVFP4>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:
            accum_prefill_32x64_single<TraitFP8>(w_data, x_f16, K, T, n_row_tiles, n_col_tiles, pref_n_tile, t_base, wave_id, lane, lds_x, lds_w, acc0, acc1);
            return;
#endif
        default:
            return;
    }
}

// ---------------------------------------------------------------------------
// Mixed-Quant Single-Launch Fused SwiGLU Kernels (Zero Warp Divergence!)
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

    const float acc_g = dispatch_accum_t1(q_gate, w_gate, x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);
    const float acc_u = dispatch_accum_t1(q_up,   w_up,   x_f16, K, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane);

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
    __shared__ float lds_g[16][32];
    __shared__ float lds_u[16][32];

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_tile  = blockIdx.x;
    const uint32_t split_idx = blockIdx.y;
    const uint32_t kt_begin  = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end    = ((split_idx + 1u) * n_col_tiles) / split_k;

    Float8 g_top = wmma_zero_acc();
    Float8 g_bot = wmma_zero_acc();
    Float8 u_top = wmma_zero_acc();
    Float8 u_bot = wmma_zero_acc();

    dispatch_accum_wmma(q_gate, w_gate, x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, g_top, g_bot);
    dispatch_accum_wmma(q_up,   w_up,   x_f16, K, T, n_col_tiles, row_tile, kt_begin, kt_end, wave_id, lane, u_top, u_bot);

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

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u;
    const uint32_t wave_n  = wave_id & 1u;
    const uint32_t t_base  = blockIdx.y * 32u;
    const uint32_t r_base  = blockIdx.x * 64u;

    Float8 acc_g0 = wmma_zero_acc();
    Float8 acc_g1 = wmma_zero_acc();
    Float8 acc_u0 = wmma_zero_acc();
    Float8 acc_u1 = wmma_zero_acc();

    dispatch_accum_prefill_32x64(
        q_gate, w_gate, x_f16, K, T, n_row_tiles, n_col_tiles, blockIdx.x, t_base, wave_id, lane, lds_x, lds_w, acc_g0, acc_g1);
    dispatch_accum_prefill_32x64(
        q_up,   w_up,   x_f16, K, T, n_row_tiles, n_col_tiles, blockIdx.x, t_base, wave_id, lane, lds_x, lds_w, acc_u0, acc_u1);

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
// Mixed-Quant Single-Launch Fused Q+K+V(+gate) Kernels (Workgroup-Uniform!)
// ---------------------------------------------------------------------------
__launch_bounds__(128)
__global__ void k_mixed_qkvg_decode_t1(
    QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ float lds_red[4][32];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    const auto*    w_ptr      = static_cast<const uint8_t*>(mat.data);
    auto*          y_ptr      = static_cast<uint16_t*>(mat.y_out);

    switch (mat.quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K:
            run_gemm_decode_t1_body<TraitQ4K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K:
            run_gemm_decode_t1_body<TraitQ5K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K:
            run_gemm_decode_t1_body<TraitQ6K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0:
            run_gemm_decode_t1_body<TraitQ8_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16:
            run_gemm_decode_t1_body<TraitBF16, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:
            run_gemm_decode_t1_body<TraitF16, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:
            run_gemm_decode_t1_body<TraitQ2K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:
            run_gemm_decode_t1_body<TraitQ3K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:
            run_gemm_decode_t1_body<TraitQ2_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:
            run_gemm_decode_t1_body<TraitQ4_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:
            run_gemm_decode_t1_body<TraitQ5_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4:
            run_gemm_decode_t1_body<TraitMXFP4, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4:
            run_gemm_decode_t1_body<TraitNVFP4, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:
            run_gemm_decode_t1_body<TraitFP8, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
        default:
            return;
    }
}

__launch_bounds__(128)
__global__ void k_mixed_qkvg_decode_wmma(
    QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ float lds_red[3][16][32];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    const auto*    w_ptr      = static_cast<const uint8_t*>(mat.data);
    auto*          y_ptr      = static_cast<uint16_t*>(mat.y_out);

    switch (mat.quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K:
            run_gemm_decode_wmma_body<TraitQ4K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K:
            run_gemm_decode_wmma_body<TraitQ5K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K:
            run_gemm_decode_wmma_body<TraitQ6K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0:
            run_gemm_decode_wmma_body<TraitQ8_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16:
            run_gemm_decode_wmma_body<TraitBF16, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:
            run_gemm_decode_wmma_body<TraitF16, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:
            run_gemm_decode_wmma_body<TraitQ2K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:
            run_gemm_decode_wmma_body<TraitQ3K, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:
            run_gemm_decode_wmma_body<TraitQ2_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:
            run_gemm_decode_wmma_body<TraitQ4_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:
            run_gemm_decode_wmma_body<TraitQ5_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4:
            run_gemm_decode_wmma_body<TraitMXFP4, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4:
            run_gemm_decode_wmma_body<TraitNVFP4, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:
            run_gemm_decode_wmma_body<TraitFP8, uint16_t>(w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, false, lds_red);
            return;
#endif
        default:
            return;
    }
}

__launch_bounds__(128)
__global__ void k_mixed_qkvg_prefill_wmma(
    QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ _Float16 lds_x[64][40];
    __shared__ _Float16 lds_w[64][40];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    const auto*    w_ptr      = static_cast<const uint8_t*>(mat.data);
    auto*          y_ptr      = static_cast<uint16_t*>(mat.y_out);

    switch (mat.quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K:
            run_gemm_prefill_wmma_body<TraitQ4K, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K:
            run_gemm_prefill_wmma_body<TraitQ5K, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K:
            run_gemm_prefill_wmma_body<TraitQ6K, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0:
            run_gemm_prefill_wmma_body<TraitQ8_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16:
            run_gemm_prefill_wmma_body<TraitBF16, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:
            run_gemm_prefill_wmma_body<TraitF16, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:
            run_gemm_prefill_wmma_body<TraitQ2K, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:
            run_gemm_prefill_wmma_body<TraitQ3K, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:
            run_gemm_prefill_wmma_body<TraitQ2_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:
            run_gemm_prefill_wmma_body<TraitQ4_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:
            run_gemm_prefill_wmma_body<TraitQ5_0, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4:
            run_gemm_prefill_wmma_body<TraitMXFP4, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4:
            run_gemm_prefill_wmma_body<TraitNVFP4, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:
            run_gemm_prefill_wmma_body<TraitFP8, uint16_t>(w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, false, lds_x, lds_w);
            return;
#endif
        default:
            return;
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

core::Status launch_mixed_qkvg_f16(
    const runtime::HipStream& stream,
    const QkvgLaunchPack& pack,
    const void* x_f16) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* x_ptr = static_cast<const _Float16*>(x_f16);
    if (pack.T == 1u) {
        hipLaunchKernelGGL(
            k_mixed_qkvg_decode_t1,
            dim3(pack.total_row_tiles, pack.split_k),
            dim3(128u),
            0,
            stream.native_handle(),
            pack, x_ptr);
        return device::detail_launch::check_hip_launch("k_mixed_qkvg_decode_t1");
    }
    if (pack.T <= 16u) {
        hipLaunchKernelGGL(
            k_mixed_qkvg_decode_wmma,
            dim3(pack.total_row_tiles, pack.split_k),
            dim3(128u),
            0,
            stream.native_handle(),
            pack, x_ptr);
        return device::detail_launch::check_hip_launch("k_mixed_qkvg_decode_wmma");
    }
    const uint32_t grid_y = (pack.T + 63u) / 64u;
    hipLaunchKernelGGL(
        k_mixed_qkvg_prefill_wmma,
        dim3(pack.total_pref_tiles, grid_y),
        dim3(128u),
        0,
        stream.native_handle(),
        pack, x_ptr);
    return device::detail_launch::check_hip_launch("k_mixed_qkvg_prefill_wmma");
}

} // namespace valinor::engine::kernels::detail
