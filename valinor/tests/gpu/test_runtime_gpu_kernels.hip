#include "test_runtime_gpu_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor test GPU kernels must be Wave32");
#endif

namespace valinor::test::gpu {

namespace {

constexpr uint32_t kBlockSize = 256;

__launch_bounds__(kBlockSize)
__global__ void k_step_params_transform(
    const engine::runtime::StepParams* __restrict__ params,
    const float* __restrict__ in_buf,
    float* __restrict__ out_buf,
    uint32_t count) {
    const uint32_t idx = blockIdx.x * kBlockSize + threadIdx.x;
    if (idx < count) {
        const float scale = 1.0f + params->temperature;
        const float bias  = static_cast<float>(params->pos + params->n_kv + params->loop_iter) * 0.001f +
                            static_cast<float>(idx & 15u) * 0.25f;
        out_buf[idx] = in_buf[idx] * scale + bias;
    }
}

__launch_bounds__(32)
__global__ void k_step_params_publish_mailbox(
    const engine::runtime::StepParams* __restrict__ params) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && params->mailbox_dev != nullptr) {
        auto* mb = params->mailbox_dev;
        mb->accepted_tokens[0] = static_cast<int32_t>(params->pos);
        mb->accepted_slots[0]  = static_cast<int32_t>(params->n_kv);
        engine::runtime::mailbox_publish_device(
            mb,
            params->step_seq,
            1u,
            static_cast<int32_t>(params->pos),
            params->use_grammar_mask);
    }
}

// Deterministic synthetic matrix element W[k, j] so CPU reference and GPU agree identically
__device__ __forceinline__ float synthetic_weight(uint32_t k, uint32_t j) {
    const uint32_t mix = (k * 2654435761u) ^ (j * 2246822519u);
    const int32_t  s   = static_cast<int32_t>(mix & 0xFFu) - 128;
    return static_cast<float>(s) * (1.0f / 2048.0f);
}

__launch_bounds__(kBlockSize)
__global__ void k_compute_shard_partial_f32(
    const float* __restrict__ x,
    uint32_t shard_start,
    uint32_t shard_end,
    uint32_t out_dim,
    float* __restrict__ partial_out) {
    const uint32_t j = blockIdx.x * kBlockSize + threadIdx.x;
    if (j >= out_dim) {
        return;
    }
    float acc = 0.0f;
    for (uint32_t k = shard_start; k < shard_end; ++k) {
        acc += x[k] * synthetic_weight(k, j);
    }
    partial_out[j] = acc;
}

__launch_bounds__(kBlockSize)
__global__ void k_compute_shard_partial_f16(
    const float* __restrict__ x,
    uint32_t shard_start,
    uint32_t shard_end,
    uint32_t out_dim,
    __half* __restrict__ partial_out) {
    const uint32_t j = blockIdx.x * kBlockSize + threadIdx.x;
    if (j >= out_dim) {
        return;
    }
    float acc = 0.0f;
    for (uint32_t k = shard_start; k < shard_end; ++k) {
        acc += x[k] * synthetic_weight(k, j);
    }
    partial_out[j] = __float2half_rn(acc);
}

core::Status check_hip_err(const char* op) {
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(op);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

} // namespace

core::Status launch_step_params_transform(
    const engine::runtime::StepParams* params_dev,
    const float* in_dev,
    float* out_dev,
    uint32_t count,
    const engine::runtime::HipStream& stream) {
    auto guard = engine::runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t grid = (count + kBlockSize - 1u) / kBlockSize;
    hipLaunchKernelGGL(
        k_step_params_transform,
        dim3(grid),
        dim3(kBlockSize),
        0,
        stream.native_handle(),
        params_dev,
        in_dev,
        out_dev,
        count);
    return check_hip_err("k_step_params_transform");
}

core::Status launch_step_params_publish_mailbox(
    const engine::runtime::StepParams* params_dev,
    const engine::runtime::HipStream& stream) {
    auto guard = engine::runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_step_params_publish_mailbox,
        dim3(1),
        dim3(32),
        0,
        stream.native_handle(),
        params_dev);
    return check_hip_err("k_step_params_publish_mailbox");
}

core::Status launch_compute_shard_partial_f32(
    const float* x_dev,
    uint32_t shard_start,
    uint32_t shard_end,
    uint32_t out_dim,
    float* partial_out_dev,
    const engine::runtime::HipStream& stream) {
    auto guard = engine::runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t grid = (out_dim + kBlockSize - 1u) / kBlockSize;
    hipLaunchKernelGGL(
        k_compute_shard_partial_f32,
        dim3(grid),
        dim3(kBlockSize),
        0,
        stream.native_handle(),
        x_dev,
        shard_start,
        shard_end,
        out_dim,
        partial_out_dev);
    return check_hip_err("k_compute_shard_partial_f32");
}

core::Status launch_compute_shard_partial_f16(
    const float* x_dev,
    uint32_t shard_start,
    uint32_t shard_end,
    uint32_t out_dim,
    uint16_t* partial_out_dev,
    const engine::runtime::HipStream& stream) {
    auto guard = engine::runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t grid = (out_dim + kBlockSize - 1u) / kBlockSize;
    hipLaunchKernelGGL(
        k_compute_shard_partial_f16,
        dim3(grid),
        dim3(kBlockSize),
        0,
        stream.native_handle(),
        x_dev,
        shard_start,
        shard_end,
        out_dim,
        reinterpret_cast<__half*>(partial_out_dev));
    return check_hip_err("k_compute_shard_partial_f16");
}

} // namespace valinor::test::gpu
