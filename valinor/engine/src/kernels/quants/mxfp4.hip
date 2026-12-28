#include "kernels/gemm_engine.cuh"
#include "trait_mxfp4.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_mxfp4() noexcept {
    return device::make_trait_ops<device::TraitMXFP4>();
}

} // namespace valinor::engine::kernels::detail
