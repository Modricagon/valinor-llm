#include "kernels/gemm_engine.cuh"
#include "trait_iq4_xs.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq4_xs() noexcept {
    return device::make_trait_ops<device::TraitIQ4XS>();
}

} // namespace valinor::engine::kernels::detail
