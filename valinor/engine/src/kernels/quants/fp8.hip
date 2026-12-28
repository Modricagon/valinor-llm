#include "kernels/gemm_engine.cuh"
#include "trait_fp8.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_fp8() noexcept {
    return device::make_trait_ops<device::TraitFP8>();
}

} // namespace valinor::engine::kernels::detail
