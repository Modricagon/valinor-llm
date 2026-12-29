#pragma once

#include "valinor/engine/kernels/weight_tensor.hpp"

#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
#include "trait_q4k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
#include "trait_q5k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
#include "trait_q6k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
#include "trait_q8_0.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
#include "trait_bf16.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
#include "trait_f16.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
#include "trait_q2k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
#include "trait_q3k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
#include "trait_q2_0.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
#include "trait_q4_0.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
#include "trait_q5_0.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
#include "trait_mxfp4.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
#include "trait_nvfp4.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
#include "trait_fp8.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XXS) && VALINOR_QUANT_ENABLE_IQ2_XXS
#include "trait_iq2_xxs.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XS) && VALINOR_QUANT_ENABLE_IQ2_XS
#include "trait_iq2_xs.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_S) && VALINOR_QUANT_ENABLE_IQ2_S
#include "trait_iq2_s.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_M) && VALINOR_QUANT_ENABLE_IQ2_M
#include "trait_iq2_m.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XXS) && VALINOR_QUANT_ENABLE_IQ3_XXS
#include "trait_iq3_xxs.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XS) && VALINOR_QUANT_ENABLE_IQ3_XS
#include "trait_iq3_xs.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_S) && VALINOR_QUANT_ENABLE_IQ3_S
#include "trait_iq3_s.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_K) && VALINOR_QUANT_ENABLE_IQ3_K
#include "trait_iq3_k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_KS) && VALINOR_QUANT_ENABLE_IQ3_KS
#include "trait_iq3_ks.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_NL) && VALINOR_QUANT_ENABLE_IQ4_NL
#include "trait_iq4_nl.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_XS) && VALINOR_QUANT_ENABLE_IQ4_XS
#include "trait_iq4_xs.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_K) && VALINOR_QUANT_ENABLE_IQ4_K
#include "trait_iq4_k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_KS) && VALINOR_QUANT_ENABLE_IQ4_KS
#include "trait_iq4_ks.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ5_K) && VALINOR_QUANT_ENABLE_IQ5_K
#include "trait_iq5_k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ6_K) && VALINOR_QUANT_ENABLE_IQ6_K
#include "trait_iq6_k.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_1) && VALINOR_QUANT_ENABLE_Q4_1
#include "trait_q4_1.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_1) && VALINOR_QUANT_ENABLE_Q5_1
#include "trait_q5_1.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_S) && VALINOR_QUANT_ENABLE_IQ1_S
#include "trait_iq1_s.cuh"
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_M) && VALINOR_QUANT_ENABLE_IQ1_M
#include "trait_iq1_m.cuh"
#endif

namespace valinor::engine::kernels::device {

template <typename Fn>
__device__ __forceinline__ void dispatch_quant_void(QuantId quant, Fn&& fn) {
    switch (quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K:    fn.template operator()<TraitQ4K>();    return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K:    fn.template operator()<TraitQ5K>();    return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K:    fn.template operator()<TraitQ6K>();    return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0:    fn.template operator()<TraitQ8_0>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16:    fn.template operator()<TraitBF16>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:     fn.template operator()<TraitF16>();    return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:    fn.template operator()<TraitQ2K>();    return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:    fn.template operator()<TraitQ3K>();    return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:    fn.template operator()<TraitQ2_0>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:    fn.template operator()<TraitQ4_0>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:    fn.template operator()<TraitQ5_0>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4:   fn.template operator()<TraitMXFP4>();  return;
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4:   fn.template operator()<TraitNVFP4>();  return;
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:     fn.template operator()<TraitFP8>();    return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XXS) && VALINOR_QUANT_ENABLE_IQ2_XXS
        case QuantId::IQ2_XXS: fn.template operator()<TraitIQ2XXS>(); return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XS) && VALINOR_QUANT_ENABLE_IQ2_XS
        case QuantId::IQ2_XS:  fn.template operator()<TraitIQ2XS>();  return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_S) && VALINOR_QUANT_ENABLE_IQ2_S
        case QuantId::IQ2_S:   fn.template operator()<TraitIQ2S>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_M) && VALINOR_QUANT_ENABLE_IQ2_M
        case QuantId::IQ2_M:   fn.template operator()<TraitIQ2M>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XXS) && VALINOR_QUANT_ENABLE_IQ3_XXS
        case QuantId::IQ3_XXS: fn.template operator()<TraitIQ3XXS>(); return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XS) && VALINOR_QUANT_ENABLE_IQ3_XS
        case QuantId::IQ3_XS:  fn.template operator()<TraitIQ3XS>();  return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_S) && VALINOR_QUANT_ENABLE_IQ3_S
        case QuantId::IQ3_S:   fn.template operator()<TraitIQ3S>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_K) && VALINOR_QUANT_ENABLE_IQ3_K
        case QuantId::IQ3_K:   fn.template operator()<TraitIQ3K>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_KS) && VALINOR_QUANT_ENABLE_IQ3_KS
        case QuantId::IQ3_KS:  fn.template operator()<TraitIQ3KS>();  return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_NL) && VALINOR_QUANT_ENABLE_IQ4_NL
        case QuantId::IQ4_NL:  fn.template operator()<TraitIQ4NL>();  return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_XS) && VALINOR_QUANT_ENABLE_IQ4_XS
        case QuantId::IQ4_XS:  fn.template operator()<TraitIQ4XS>();  return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_K) && VALINOR_QUANT_ENABLE_IQ4_K
        case QuantId::IQ4_K:   fn.template operator()<TraitIQ4K>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_KS) && VALINOR_QUANT_ENABLE_IQ4_KS
        case QuantId::IQ4_KS:  fn.template operator()<TraitIQ4KS>();  return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ5_K) && VALINOR_QUANT_ENABLE_IQ5_K
        case QuantId::IQ5_K:   fn.template operator()<TraitIQ5K>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ6_K) && VALINOR_QUANT_ENABLE_IQ6_K
        case QuantId::IQ6_K:   fn.template operator()<TraitIQ6K>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_1) && VALINOR_QUANT_ENABLE_Q4_1
        case QuantId::Q4_1:    fn.template operator()<TraitQ4_1>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_1) && VALINOR_QUANT_ENABLE_Q5_1
        case QuantId::Q5_1:    fn.template operator()<TraitQ5_1>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_S) && VALINOR_QUANT_ENABLE_IQ1_S
        case QuantId::IQ1_S:   fn.template operator()<TraitIQ1S>();   return;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_M) && VALINOR_QUANT_ENABLE_IQ1_M
        case QuantId::IQ1_M:   fn.template operator()<TraitIQ1M>();   return;
#endif
        default:
            return;
    }
}

template <typename Fn>
__device__ __forceinline__ float dispatch_quant_f32(QuantId quant, Fn&& fn) {
    switch (quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K:    return fn.template operator()<TraitQ4K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K:    return fn.template operator()<TraitQ5K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K:    return fn.template operator()<TraitQ6K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0:    return fn.template operator()<TraitQ8_0>();
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16:    return fn.template operator()<TraitBF16>();
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:     return fn.template operator()<TraitF16>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:    return fn.template operator()<TraitQ2K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:    return fn.template operator()<TraitQ3K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:    return fn.template operator()<TraitQ2_0>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:    return fn.template operator()<TraitQ4_0>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:    return fn.template operator()<TraitQ5_0>();
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4:   return fn.template operator()<TraitMXFP4>();
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4:   return fn.template operator()<TraitNVFP4>();
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:     return fn.template operator()<TraitFP8>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XXS) && VALINOR_QUANT_ENABLE_IQ2_XXS
        case QuantId::IQ2_XXS: return fn.template operator()<TraitIQ2XXS>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XS) && VALINOR_QUANT_ENABLE_IQ2_XS
        case QuantId::IQ2_XS:  return fn.template operator()<TraitIQ2XS>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_S) && VALINOR_QUANT_ENABLE_IQ2_S
        case QuantId::IQ2_S:   return fn.template operator()<TraitIQ2S>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_M) && VALINOR_QUANT_ENABLE_IQ2_M
        case QuantId::IQ2_M:   return fn.template operator()<TraitIQ2M>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XXS) && VALINOR_QUANT_ENABLE_IQ3_XXS
        case QuantId::IQ3_XXS: return fn.template operator()<TraitIQ3XXS>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XS) && VALINOR_QUANT_ENABLE_IQ3_XS
        case QuantId::IQ3_XS:  return fn.template operator()<TraitIQ3XS>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_S) && VALINOR_QUANT_ENABLE_IQ3_S
        case QuantId::IQ3_S:   return fn.template operator()<TraitIQ3S>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_K) && VALINOR_QUANT_ENABLE_IQ3_K
        case QuantId::IQ3_K:   return fn.template operator()<TraitIQ3K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_KS) && VALINOR_QUANT_ENABLE_IQ3_KS
        case QuantId::IQ3_KS:  return fn.template operator()<TraitIQ3KS>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_NL) && VALINOR_QUANT_ENABLE_IQ4_NL
        case QuantId::IQ4_NL:  return fn.template operator()<TraitIQ4NL>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_XS) && VALINOR_QUANT_ENABLE_IQ4_XS
        case QuantId::IQ4_XS:  return fn.template operator()<TraitIQ4XS>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_K) && VALINOR_QUANT_ENABLE_IQ4_K
        case QuantId::IQ4_K:   return fn.template operator()<TraitIQ4K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_KS) && VALINOR_QUANT_ENABLE_IQ4_KS
        case QuantId::IQ4_KS:  return fn.template operator()<TraitIQ4KS>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ5_K) && VALINOR_QUANT_ENABLE_IQ5_K
        case QuantId::IQ5_K:   return fn.template operator()<TraitIQ5K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ6_K) && VALINOR_QUANT_ENABLE_IQ6_K
        case QuantId::IQ6_K:   return fn.template operator()<TraitIQ6K>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_1) && VALINOR_QUANT_ENABLE_Q4_1
        case QuantId::Q4_1:    return fn.template operator()<TraitQ4_1>();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_1) && VALINOR_QUANT_ENABLE_Q5_1
        case QuantId::Q5_1:    return fn.template operator()<TraitQ5_1>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_S) && VALINOR_QUANT_ENABLE_IQ1_S
        case QuantId::IQ1_S:   return fn.template operator()<TraitIQ1S>();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_M) && VALINOR_QUANT_ENABLE_IQ1_M
        case QuantId::IQ1_M:   return fn.template operator()<TraitIQ1M>();
#endif
        default:
            return 0.0f;
    }
}

} // namespace valinor::engine::kernels::device
