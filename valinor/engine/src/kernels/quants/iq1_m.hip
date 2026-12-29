#include "kernels/gemm_engine.cuh"
#include "trait_iq1_m.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq1_m() noexcept {
    return device::make_trait_ops<device::TraitIQ1M>();
}

} // namespace valinor::engine::kernels::detail
