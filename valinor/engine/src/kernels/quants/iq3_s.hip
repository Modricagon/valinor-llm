#include "kernels/gemm_engine.cuh"
#include "trait_iq3_s.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_iq3_s() noexcept {
    return device::make_trait_ops<device::TraitIQ3S>();
}

} // namespace valinor::engine::kernels::detail
