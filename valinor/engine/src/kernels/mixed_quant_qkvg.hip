#include "gemm_engine.cuh"
#include "quant_registry.hpp"
#include "quants/all_traits.cuh"

namespace valinor::engine::kernels::detail {

namespace {

using namespace device;

struct QkvgDecodeT1Fn {
    const uint8_t* __restrict__ w_ptr;
    const _Float16* __restrict__ x_f16;
    uint16_t* __restrict__ y_ptr;
    float* __restrict__ partials;
    uint32_t rows;
    uint32_t K;
    uint32_t n_col_tiles;
    uint32_t local_tile;
    uint32_t split_idx;
    uint32_t split_k;
    float    (&lds_red)[4][32];

    template <typename Trait>
    __device__ __forceinline__ void operator()() const {
        run_gemm_decode_t1_body<Trait, uint16_t>(
            w_ptr, x_f16, y_ptr, partials, rows, K, n_col_tiles, local_tile, split_idx, split_k, false, lds_red);
    }
};

struct QkvgDecodeWmmaFn {
    const uint8_t* __restrict__ w_ptr;
    const _Float16* __restrict__ x_f16;
    uint16_t* __restrict__ y_ptr;
    float* __restrict__ partials;
    uint32_t rows;
    uint32_t K;
    uint32_t T;
    uint32_t n_col_tiles;
    uint32_t local_tile;
    uint32_t split_idx;
    uint32_t split_k;
    float    (&lds_red)[4][16][32];

    template <typename Trait>
    __device__ __forceinline__ void operator()() const {
        run_gemm_decode_wmma_body<Trait, uint16_t>(
            w_ptr, x_f16, y_ptr, partials, rows, K, T, n_col_tiles, local_tile, split_idx, split_k, false, lds_red);
    }
};

struct QkvgPrefillWmmaFn {
    const uint8_t* __restrict__ w_ptr;
    const _Float16* __restrict__ x_f16;
    uint16_t* __restrict__ y_ptr;
    uint32_t  rows;
    uint32_t  K;
    uint32_t  T;
    uint32_t  row_tiles;
    uint32_t  n_col_tiles;
    uint32_t  local_tile;
    uint32_t  pref_m_tile;
    _Float16  (&lds_x)[64][40];
    _Float16  (&lds_w)[64][40];

    template <typename Trait>
    __device__ __forceinline__ void operator()() const {
        run_gemm_prefill_wmma_body<Trait, uint16_t>(
            w_ptr, x_f16, y_ptr, rows, K, T, row_tiles, n_col_tiles, local_tile, pref_m_tile, false, lds_x, lds_w);
    }
};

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

    dispatch_quant_void(
        mat.quant,
        QkvgDecodeT1Fn{w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, lds_red});
}

__launch_bounds__(128)
__global__ void k_mixed_qkvg_decode_wmma(
    QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ float lds_red[4][16][32];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    const auto*    w_ptr      = static_cast<const uint8_t*>(mat.data);
    auto*          y_ptr      = static_cast<uint16_t*>(mat.y_out);

    dispatch_quant_void(
        mat.quant,
        QkvgDecodeWmmaFn{w_ptr, x_f16, y_ptr, mat.partials, mat.rows, pack.K, pack.T, pack.n_col_tiles, local_tile, blockIdx.y, pack.split_k, lds_red});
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

    dispatch_quant_void(
        mat.quant,
        QkvgPrefillWmmaFn{w_ptr, x_f16, y_ptr, mat.rows, pack.K, pack.T, mat.row_tiles, pack.n_col_tiles, local_tile, blockIdx.y, lds_x, lds_w});
}

} // namespace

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
