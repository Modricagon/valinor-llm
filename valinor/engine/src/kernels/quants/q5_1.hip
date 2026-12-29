#include "kernels/gemm_engine.cuh"
#include "trait_q5_1.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_q5_1() noexcept {
    return device::make_trait_ops<device::TraitQ5_1>();
}

} // namespace valinor::engine::kernels::detail
