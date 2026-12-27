#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/runtime/tp_world.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif

namespace valinor::engine::runtime::detail {

namespace {

constexpr uint32_t kReduceBlockSize = 256;

__launch_bounds__(kReduceBlockSize)
__global__ void k_tp_allreduce_sum_f32(
    const float* const* __restrict__ peer_ptrs,
    uint32_t world_size,
    float* __restrict__ out,
    uint32_t count) {
    const uint32_t idx = blockIdx.x * kReduceBlockSize + threadIdx.x;
    if (idx >= count) {
        return;
    }
    float acc = 0.0f;
    for (uint32_t r = 0; r < world_size; ++r) {
        acc += peer_ptrs[r][idx];
    }
    out[idx] = acc;
}

__launch_bounds__(kReduceBlockSize)
__global__ void k_tp_allreduce_sum_f16(
    const __half* const* __restrict__ peer_ptrs,
    uint32_t world_size,
    __half* __restrict__ out,
    uint32_t count) {
    const uint32_t idx = blockIdx.x * kReduceBlockSize + threadIdx.x;
    if (idx >= count) {
        return;
    }
    float acc = 0.0f;
    for (uint32_t r = 0; r < world_size; ++r) {
        acc += __half2float(peer_ptrs[r][idx]);
    }
    out[idx] = __float2half_rn(acc);
}

__launch_bounds__(32)
__global__ void k_mailbox_publish(
    CoherentMailbox* __restrict__ mailbox,
    uint64_t seq,
    uint32_t accepted_count,
    int32_t next_anchor_id,
    uint32_t flags,
    const int32_t* __restrict__ tokens_dev,
    const int32_t* __restrict__ slots_dev) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const uint32_t n = accepted_count <= CoherentMailbox::kMaxAcceptedTokens
                           ? accepted_count
                           : CoherentMailbox::kMaxAcceptedTokens;
    if (tokens_dev != nullptr) {
        for (uint32_t i = 0; i < n; ++i) {
            mailbox->accepted_tokens[i] = tokens_dev[i];
        }
    }
    if (slots_dev != nullptr) {
        for (uint32_t i = 0; i < n; ++i) {
            mailbox->accepted_slots[i] = slots_dev[i];
        }
    }
    mailbox_publish_device(mailbox, seq, n, next_anchor_id, flags);
}

core::Status check_launch_error(const char* name) {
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

core::Status launch_tp_allreduce_sum_f32(
    const float* const* peer_ptrs_dev,
    uint32_t world_size,
    float* out_dev,
    uint32_t count,
    const HipStream& stream) {
    if (count == 0) {
        return core::Status::Ok();
    }
    auto guard = HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t grid = (count + kReduceBlockSize - 1u) / kReduceBlockSize;
    hipLaunchKernelGGL(
        k_tp_allreduce_sum_f32,
        dim3(grid),
        dim3(kReduceBlockSize),
        0,
        stream.native_handle(),
        peer_ptrs_dev,
        world_size,
        out_dev,
        count);
    return check_launch_error("k_tp_allreduce_sum_f32");
}

core::Status launch_tp_allreduce_sum_f16(
    const uint16_t* const* peer_ptrs_dev,
    uint32_t world_size,
    uint16_t* out_dev,
    uint32_t count,
    const HipStream& stream) {
    if (count == 0) {
        return core::Status::Ok();
    }
    auto guard = HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t grid = (count + kReduceBlockSize - 1u) / kReduceBlockSize;
    hipLaunchKernelGGL(
        k_tp_allreduce_sum_f16,
        dim3(grid),
        dim3(kReduceBlockSize),
        0,
        stream.native_handle(),
        reinterpret_cast<const __half* const*>(peer_ptrs_dev),
        world_size,
        reinterpret_cast<__half*>(out_dev),
        count);
    return check_launch_error("k_tp_allreduce_sum_f16");
}

core::Status launch_mailbox_publish(
    void* mailbox_dev,
    uint64_t seq,
    uint32_t accepted_count,
    int32_t next_anchor_id,
    uint32_t flags,
    const int32_t* tokens_dev,
    const int32_t* slots_dev,
    const HipStream& stream) {
    if (mailbox_dev == nullptr || !stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_mailbox_publish invalid args");
    }
    auto guard = HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_mailbox_publish,
        dim3(1),
        dim3(32),
        0,
        stream.native_handle(),
        static_cast<CoherentMailbox*>(mailbox_dev),
        seq,
        accepted_count,
        next_anchor_id,
        flags,
        tokens_dev,
        slots_dev);
    return check_launch_error("k_mailbox_publish");
}

} // namespace valinor::engine::runtime::detail
