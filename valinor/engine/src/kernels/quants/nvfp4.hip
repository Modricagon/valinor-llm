#include "kernels/gemm_engine.cuh"
#include "trait_nvfp4.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_nvfp4() noexcept {
    return device::make_trait_ops<device::TraitNVFP4>();
}

} // namespace valinor::engine::kernels::detail
