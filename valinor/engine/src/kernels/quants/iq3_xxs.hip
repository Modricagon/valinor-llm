#include "kernels/gemm_engine.cuh"
#include "trait_iq3_xxs.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq3_xxs() noexcept {
    return device::make_trait_ops<device::TraitIQ3XXS>();
}

} // namespace valinor::engine::kernels::detail
