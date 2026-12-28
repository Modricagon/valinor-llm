#include "kernels/gemm_engine.cuh"
#include "trait_iq3_k.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq3_k() noexcept {
    return device::make_trait_ops<device::TraitIQ3K>();
}

} // namespace valinor::engine::kernels::detail
