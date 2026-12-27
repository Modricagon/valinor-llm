#include "kernels/gemm_engine.cuh"
#include "trait_bf16.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_bf16() noexcept {
    return device::make_trait_ops<device::TraitBF16>();
}

} // namespace valinor::engine::kernels::detail
