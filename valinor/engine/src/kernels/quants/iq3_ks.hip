#include "kernels/gemm_engine.cuh"
#include "trait_iq3_ks.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq3_ks() noexcept {
    return device::make_trait_ops<device::TraitIQ3KS>();
}

} // namespace valinor::engine::kernels::detail
