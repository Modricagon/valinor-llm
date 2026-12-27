#include "kernels/gemm_engine.cuh"
#include "trait_q8_0.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_q8_0() noexcept {
    return device::make_trait_ops<device::TraitQ8_0>();
}

} // namespace valinor::engine::kernels::detail
