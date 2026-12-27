#include "kernels/gemm_engine.cuh"
#include "trait_f16.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_f16() noexcept {
    return device::make_trait_ops<device::TraitF16>();
}

} // namespace valinor::engine::kernels::detail
