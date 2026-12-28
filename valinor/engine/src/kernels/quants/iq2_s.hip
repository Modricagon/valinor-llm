#include "kernels/gemm_engine.cuh"
#include "trait_iq2_s.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq2_s() noexcept {
    return device::make_trait_ops<device::TraitIQ2S>();
}

} // namespace valinor::engine::kernels::detail
