#include "kernels/gemm_engine.cuh"
#include "trait_q3k.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_q3k() noexcept {
    return device::make_trait_ops<device::TraitQ3K>();
}

} // namespace valinor::engine::kernels::detail
