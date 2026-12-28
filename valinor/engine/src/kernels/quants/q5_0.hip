#include "kernels/gemm_engine.cuh"
#include "trait_q5_0.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_q5_0() noexcept {
    return device::make_trait_ops<device::TraitQ5_0>();
}

} // namespace valinor::engine::kernels::detail
