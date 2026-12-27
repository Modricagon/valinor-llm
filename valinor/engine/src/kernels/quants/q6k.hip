#include "kernels/gemm_engine.cuh"
#include "trait_q6k.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_q6k() noexcept {
    return device::make_trait_ops<device::TraitQ6K>();
}

} // namespace valinor::engine::kernels::detail
