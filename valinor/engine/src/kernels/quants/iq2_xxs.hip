#include "kernels/gemm_engine.cuh"
#include "trait_iq2_xxs.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq2_xxs() noexcept {
    return device::make_trait_ops<device::TraitIQ2XXS>();
}

} // namespace valinor::engine::kernels::detail
