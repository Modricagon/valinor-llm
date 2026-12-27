#include "kernels/gemm_engine.cuh"
#include "trait_q4k.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_q4k() noexcept {
    return device::make_trait_ops<device::TraitQ4K>();
}

} // namespace valinor::engine::kernels::detail
