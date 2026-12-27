#include "kernels/gemm_engine.cuh"
#include "trait_q5k.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_q5k() noexcept {
    return device::make_trait_ops<device::TraitQ5K>();
}

} // namespace valinor::engine::kernels::detail
