#include "kernels/gemm_engine.cuh"
#include "trait_iq5_k.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq5_k() noexcept {
    return device::make_trait_ops<device::TraitIQ5K>();
}

} // namespace valinor::engine::kernels::detail
