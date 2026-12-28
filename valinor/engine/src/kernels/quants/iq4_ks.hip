#include "kernels/gemm_engine.cuh"
#include "trait_iq4_ks.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq4_ks() noexcept {
    return device::make_trait_ops<device::TraitIQ4KS>();
}

} // namespace valinor::engine::kernels::detail
