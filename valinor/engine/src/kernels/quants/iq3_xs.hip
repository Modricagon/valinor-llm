#include "kernels/gemm_engine.cuh"
#include "trait_iq3_xs.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq3_xs() noexcept {
    return device::make_trait_ops<device::TraitIQ3XS>();
}

} // namespace valinor::engine::kernels::detail
