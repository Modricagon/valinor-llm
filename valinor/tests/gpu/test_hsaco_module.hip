#include <hip/hip_runtime.h>

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Tier-3 test module must be Wave32");
#endif

extern "C" __launch_bounds__(64) __global__ void k_hsaco_scale_add(
    float* __restrict__ data,
    float scale,
    float bias,
    uint32_t n) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = data[idx] * scale + bias;
    }
}
