#include "kernels/gemm_engine.cuh"
#include "trait_q2k.cuh"

namespace valinor::engine::kernels::detail {

const QuantKernelOps* get_quant_ops_q2k() noexcept {
    return device::make_trait_ops<device::TraitQ2K>();
}

} // namespace valinor::engine::kernels::detail
