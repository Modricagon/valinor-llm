#include "quant_registry.hpp"
#include "wmma_adapter.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace valinor::engine::kernels::detail {

namespace {

constexpr uint32_t kReduceThreads = 256u;

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_f32(
    const float* __restrict__ partials,
    float* __restrict__ y_f32,
    uint32_t total_elems,
    uint32_t split_k,
    bool accumulate) {
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (uint32_t s = 0; s < split_k; ++s) {
        sum += partials[static_cast<size_t>(s) * total_elems + idx];
    }
    if (accumulate) {
        y_f32[idx] += sum;
    } else {
        y_f32[idx] = sum;
    }
}

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_f16(
    const float* __restrict__ partials,
    uint16_t* __restrict__ y_f16,
    uint32_t total_elems,
    uint32_t split_k,
    bool accumulate) {
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (uint32_t s = 0; s < split_k; ++s) {
        sum += partials[static_cast<size_t>(s) * total_elems + idx];
    }
    if (accumulate) {
        sum += device::u16_f16_to_f32(y_f16[idx]);
    }
    y_f16[idx] = device::f32_to_u16_f16(sum);
}

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_swiglu_f16(
    const float* __restrict__ partials_gate,
    const float* __restrict__ partials_up,
    uint16_t* __restrict__ y_f16,
    uint32_t total_elems,
    uint32_t split_k) {
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum_g = 0.0f;
    float sum_u = 0.0f;
    for (uint32_t s = 0; s < split_k; ++s) {
        const size_t off = static_cast<size_t>(s) * total_elems + idx;
        sum_g += partials_gate[off];
        sum_u += partials_up[off];
    }
    y_f16[idx] = device::f32_to_u16_f16(device::silu_f32(sum_g) * sum_u);
}

__launch_bounds__(kReduceThreads)
__global__ void k_splitk_reduce_qkvg_f16(QkvgLaunchPack pack) {
    const uint32_t mat_id = blockIdx.y;
    if (mat_id >= pack.n_mats) {
        return;
    }
    const auto& mat = pack.mats[mat_id];
    const uint32_t total_elems = pack.T * mat.rows;
    const uint32_t idx = blockIdx.x * kReduceThreads + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (uint32_t s = 0; s < pack.split_k; ++s) {
        sum += mat.partials[static_cast<size_t>(s) * total_elems + idx];
    }
    static_cast<uint16_t*>(mat.y_out)[idx] = device::f32_to_u16_f16(sum);
}

core::Status check_err(const char* name) {
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(name);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

} // namespace

core::Status launch_splitk_reduce_f32(
    const runtime::HipStream& stream,
    const float* partials,
    float* y_f32,
    uint32_t T,
    uint32_t N,
    uint32_t split_k,
    bool accumulate) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t total = T * N;
    const uint32_t grid  = (total + kReduceThreads - 1u) / kReduceThreads;
    hipLaunchKernelGGL(
        k_splitk_reduce_f32,
        dim3(grid),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        partials, y_f32, total, split_k, accumulate);
    return check_err("k_splitk_reduce_f32");
}

core::Status launch_splitk_reduce_f16(
    const runtime::HipStream& stream,
    const float* partials,
    void* y_f16,
    uint32_t T,
    uint32_t N,
    uint32_t split_k,
    bool accumulate) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t total = T * N;
    const uint32_t grid  = (total + kReduceThreads - 1u) / kReduceThreads;
    hipLaunchKernelGGL(
        k_splitk_reduce_f16,
        dim3(grid),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        partials, static_cast<uint16_t*>(y_f16), total, split_k, accumulate);
    return check_err("k_splitk_reduce_f16");
}

core::Status launch_splitk_reduce_swiglu_f16(
    const runtime::HipStream& stream,
    const float* partials_gate,
    const float* partials_up,
    void* y_f16,
    uint32_t T,
    uint32_t N,
    uint32_t split_k) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t total = T * N;
    const uint32_t grid  = (total + kReduceThreads - 1u) / kReduceThreads;
    hipLaunchKernelGGL(
        k_splitk_reduce_swiglu_f16,
        dim3(grid),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        partials_gate, partials_up, static_cast<uint16_t*>(y_f16), total, split_k);
    return check_err("k_splitk_reduce_swiglu_f16");
}

core::Status launch_splitk_reduce_qkvg_f16(
    const runtime::HipStream& stream,
    const QkvgLaunchPack& pack) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    uint32_t max_elems = 0;
    for (uint32_t m = 0; m < pack.n_mats; ++m) {
        const uint32_t e = pack.T * pack.mats[m].rows;
        if (e > max_elems) {
            max_elems = e;
        }
    }
    const uint32_t grid_x = (max_elems + kReduceThreads - 1u) / kReduceThreads;
    hipLaunchKernelGGL(
        k_splitk_reduce_qkvg_f16,
        dim3(grid_x, pack.n_mats),
        dim3(kReduceThreads),
        0,
        stream.native_handle(),
        pack);
    return check_err("k_splitk_reduce_qkvg_f16");
}

} // namespace valinor::engine::kernels::detail
