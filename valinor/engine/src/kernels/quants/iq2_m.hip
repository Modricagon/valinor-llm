#include "kernels/gemm_engine.cuh"
#include "trait_iq2_m.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq2_m() noexcept {
    return device::make_trait_ops<device::TraitIQ2M>();
}

} // namespace valinor::engine::kernels::detail
