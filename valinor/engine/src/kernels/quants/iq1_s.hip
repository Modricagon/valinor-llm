#include "kernels/gemm_engine.cuh"
#include "trait_iq1_s.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq1_s() noexcept {
    return device::make_trait_ops<device::TraitIQ1S>();
}

} // namespace valinor::engine::kernels::detail
