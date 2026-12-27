#pragma once

#include "valinor/engine/kernels/kv_layout.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif
#if !defined(__GFX11__) && !defined(__GFX12__)
#error "Valinor Native GPU kernels target RDNA3 (__GFX11__) and RDNA4 (__GFX12__) Wave32 only (ADR-0003)"
#endif
#endif

namespace valinor::engine::kernels::device {

__device__ __forceinline__ float kv_u16_f16_to_f32(uint16_t bits) {
    __half h{};
    __builtin_memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

__device__ __forceinline__ uint16_t kv_f32_to_u16_f16(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    __builtin_memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
}

__device__ __forceinline__ uint16_t kv_safe_scale_f16_dev(float scale, bool has_nonzero_range) {
    uint16_t bits = kv_f32_to_u16_f16(scale);
    if (has_nonzero_range && ((bits & 0x7FFFu) == 0u)) {
        bits = 0x0001u;
    }
    return bits;
}

__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24u;
    const uint32_t exp  = (static_cast<uint32_t>(bits) >> 3u) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(bits) & 0x07u;

    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const float val = static_cast<float>(mant) * (1.0f / 512.0f);
            __builtin_memcpy(&u, &val, sizeof(u));
            u |= sign;
        }
    } else if (exp == 15u && mant == 7u) {
        u = sign | 0x7FC00000u;
    } else {
        u = sign | ((exp + 120u) << 23u) | (mant << 20u);
    }

    float out = 0.0f;
    __builtin_memcpy(&out, &u, sizeof(out));
    return out;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_dev(float value) {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &value, sizeof(u));
    const uint8_t  sign  = static_cast<uint8_t>((u >> 24u) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    if (abs_u >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }

    float ax = 0.0f;
    __builtin_memcpy(&ax, &abs_u, sizeof(ax));
    if (ax < (1.0f / 64.0f)) {
        const float    scaled  = ax * 512.0f;
        const uint32_t floor_q = static_cast<uint32_t>(scaled);
        const float    frac    = scaled - static_cast<float>(floor_q);
        const bool     up      = (frac > 0.5f) || (frac == 0.5f && ((floor_q & 1u) != 0u));
        const uint32_t q       = floor_q + (up ? 1u : 0u);
        if (q >= 8u) {
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | q);
    }

    const int32_t  exp_unbiased = static_cast<int32_t>((abs_u >> 23u) & 0xFFu) - 127;
    uint32_t       e            = static_cast<uint32_t>(exp_unbiased + 7);
    uint32_t       m            = (abs_u >> 20u) & 0x07u;
    const uint32_t rem          = abs_u & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && ((m & 1u) != 0u))) {
        ++m;
        if (m == 8u) {
            m = 0u;
            ++e;
        }
    }
    if (e > 15u || (e == 15u && m == 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (e << 3u) | m);
}

// Wave32 register-only butterfly reductions (ADR-0003: Wave32-only)
__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ float wave32_min(float v) {
    v = fminf(v, __shfl_xor(v, 16));
    v = fminf(v, __shfl_xor(v, 8));
    v = fminf(v, __shfl_xor(v, 4));
    v = fminf(v, __shfl_xor(v, 2));
    v = fminf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ uint32_t kv_tok_lo_bytes_dev(KvDtype dtype, uint32_t head_dim) {
    switch (dtype) {
        case KvDtype::F16: return head_dim * 2u;
        case KvDtype::Fp8: return head_dim;
        case KvDtype::Q8:  return head_dim;
        default:           return head_dim >> 1u;
    }
}

__device__ __forceinline__ uint32_t kv_tok_hi_bytes_dev(KvDtype dtype, uint32_t head_dim) {
    if (dtype == KvDtype::Q6) {
        return head_dim >> 2u;
    }
    if (dtype == KvDtype::Q5) {
        return head_dim >> 3u;
    }
    return 0u;
}

__device__ __forceinline__ uint32_t kv_tok_scale_bytes_dev(KvDtype dtype, uint32_t head_dim) {
    const uint32_t n_sub = head_dim >> 5u;
    switch (dtype) {
        case KvDtype::F16: return 0u;
        case KvDtype::Fp8: return n_sub * 2u;
        case KvDtype::Q8:  return n_sub * 2u;
        default:           return n_sub * 4u;
    }
}

__device__ __forceinline__ uint32_t kv_head_block_bytes_dev(KvDtype dtype, uint32_t head_dim) {
    const uint32_t lo = kKvBlockSize * kv_tok_lo_bytes_dev(dtype, head_dim);
    const uint32_t hi = kKvBlockSize * kv_tok_hi_bytes_dev(dtype, head_dim);
    const uint32_t sc = kKvBlockSize * kv_tok_scale_bytes_dev(dtype, head_dim);
    return lo + hi + sc;
}

__device__ __forceinline__ uint64_t kv_head_base_offset_dev(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t phys_blk,
    uint32_t h_kv) {
    const uint64_t hb = static_cast<uint64_t>(kv_head_block_bytes_dev(dtype, head_dim));
    return (static_cast<uint64_t>(phys_blk) * static_cast<uint64_t>(n_head_kv) +
            static_cast<uint64_t>(h_kv)) *
           hb;
}

// Compile-time specialized inline dequantization for one lane (0..31) in sub-block `sb`
// of token `tok_in_blk` (0..15) inside head-block `head_base`.
template <KvDtype D>
__device__ __forceinline__ float kv_dequant_lane_dev(
    const uint8_t* __restrict__ head_base,
    uint32_t head_dim,
    uint32_t tok_in_blk,
    uint32_t sb,
    uint32_t lane) {
    if constexpr (D == KvDtype::F16) {
        const auto* lo = reinterpret_cast<const uint16_t*>(
            head_base + static_cast<size_t>(tok_in_blk) * (head_dim * 2u));
        return kv_u16_f16_to_f32(lo[(sb << 5u) + lane]);
    } else if constexpr (D == KvDtype::Fp8) {
        const uint8_t*  lo = head_base + static_cast<size_t>(tok_in_blk) * head_dim;
        const uint32_t  n_sub = head_dim >> 5u;
        const auto*     sc = reinterpret_cast<const uint16_t*>(
            head_base + static_cast<size_t>(kKvBlockSize) * head_dim +
            static_cast<size_t>(tok_in_blk) * n_sub * 2u);
        const float d = kv_u16_f16_to_f32(sc[sb]);
        return d * fp8_e4m3_to_f32_dev(lo[(sb << 5u) + lane]);
    } else if constexpr (D == KvDtype::Q8) {
        const auto*     lo = reinterpret_cast<const int8_t*>(
            head_base + static_cast<size_t>(tok_in_blk) * head_dim);
        const uint32_t  n_sub = head_dim >> 5u;
        const auto*     sc = reinterpret_cast<const uint16_t*>(
            head_base + static_cast<size_t>(kKvBlockSize) * head_dim +
            static_cast<size_t>(tok_in_blk) * n_sub * 2u);
        const float d = kv_u16_f16_to_f32(sc[sb]);
        return d * static_cast<float>(lo[(sb << 5u) + lane]);
    } else if constexpr (D == KvDtype::Q4) {
        const uint32_t lo_tok = head_dim >> 1u;
        const uint8_t* lo     = head_base + static_cast<size_t>(tok_in_blk) * lo_tok;
        const uint32_t n_sub  = head_dim >> 5u;
        const auto*    sc = reinterpret_cast<const uint32_t*>(
            head_base + static_cast<size_t>(kKvBlockSize) * lo_tok +
            static_cast<size_t>(tok_in_blk) * n_sub * 4u);
        const uint32_t sc_pair = sc[sb];
        const float    d       = kv_u16_f16_to_f32(static_cast<uint16_t>(sc_pair & 0xFFFFu));
        const float    min_v   = kv_u16_f16_to_f32(static_cast<uint16_t>(sc_pair >> 16u));
        const uint8_t  packed  = lo[(sb << 4u) + (lane >> 1u)];
        const uint32_t q       = (static_cast<uint32_t>(packed) >> ((lane & 1u) << 2u)) & 0x0Fu;
        return fmaf(d, static_cast<float>(q), min_v);
    } else if constexpr (D == KvDtype::Q5) {
        const uint32_t lo_tok = head_dim >> 1u;
        const uint32_t hi_tok = head_dim >> 3u;
        const uint8_t* lo     = head_base + static_cast<size_t>(tok_in_blk) * lo_tok;
        const auto*    hi     = reinterpret_cast<const uint32_t*>(
            head_base + static_cast<size_t>(kKvBlockSize) * lo_tok +
            static_cast<size_t>(tok_in_blk) * hi_tok);
        const uint32_t n_sub = head_dim >> 5u;
        const auto*    sc    = reinterpret_cast<const uint32_t*>(
            head_base + static_cast<size_t>(kKvBlockSize) * (lo_tok + hi_tok) +
            static_cast<size_t>(tok_in_blk) * n_sub * 4u);
        const uint32_t sc_pair = sc[sb];
        const float    d       = kv_u16_f16_to_f32(static_cast<uint16_t>(sc_pair & 0xFFFFu));
        const float    min_v   = kv_u16_f16_to_f32(static_cast<uint16_t>(sc_pair >> 16u));
        const uint8_t  packed  = lo[(sb << 4u) + (lane >> 1u)];
        uint32_t       q       = (static_cast<uint32_t>(packed) >> ((lane & 1u) << 2u)) & 0x0Fu;
        q |= ((hi[sb] >> lane) & 1u) << 4u;
        return fmaf(d, static_cast<float>(q), min_v);
    } else { // KvDtype::Q6
        const uint32_t lo_tok = head_dim >> 1u;
        const uint32_t hi_tok = head_dim >> 2u;
        const uint8_t* lo     = head_base + static_cast<size_t>(tok_in_blk) * lo_tok;
        const auto*    hi     = reinterpret_cast<const uint2*>(
            head_base + static_cast<size_t>(kKvBlockSize) * lo_tok +
            static_cast<size_t>(tok_in_blk) * hi_tok);
        const uint32_t n_sub = head_dim >> 5u;
        const auto*    sc    = reinterpret_cast<const uint32_t*>(
            head_base + static_cast<size_t>(kKvBlockSize) * (lo_tok + hi_tok) +
            static_cast<size_t>(tok_in_blk) * n_sub * 4u);
        const uint32_t sc_pair = sc[sb];
        const float    d       = kv_u16_f16_to_f32(static_cast<uint16_t>(sc_pair & 0xFFFFu));
        const float    min_v   = kv_u16_f16_to_f32(static_cast<uint16_t>(sc_pair >> 16u));
        const uint8_t  packed  = lo[(sb << 4u) + (lane >> 1u)];
        uint32_t       q       = (static_cast<uint32_t>(packed) >> ((lane & 1u) << 2u)) & 0x0Fu;
        const uint2    hi2     = hi[sb];
        const uint32_t hi_word = (lane < 16u) ? hi2.x : hi2.y;
        const uint32_t hi_bits = (hi_word >> ((lane & 15u) << 1u)) & 3u;
        q |= (hi_bits << 4u);
        return fmaf(d, static_cast<float>(q), min_v);
    }
}

// Cooperative 32-lane Wave32 quantizer for 1 sub-block `sb` (32 elements -> 32 lanes).
__device__ __forceinline__ void kv_quantize_subblock_wave32_dev(
    KvDtype dtype,
    uint8_t* __restrict__ head_base,
    uint32_t head_dim,
    uint32_t tok_in_blk,
    uint32_t sb,
    uint32_t lane,
    float val) {
    const uint32_t n_sub = head_dim >> 5u;
    switch (dtype) {
        case KvDtype::F16: {
            auto* lo = reinterpret_cast<uint16_t*>(
                head_base + static_cast<size_t>(tok_in_blk) * (head_dim * 2u));
            lo[(sb << 5u) + lane] = kv_f32_to_u16_f16(val);
            return;
        }
        case KvDtype::Fp8: {
            const float    amax = wave32_max(fabsf(val));
            const uint16_t d_h  = kv_safe_scale_f16_dev(amax * (1.0f / 448.0f), amax > 0.0f);
            const float    d    = kv_u16_f16_to_f32(d_h);
            const float    inv  = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t*       lo   = head_base + static_cast<size_t>(tok_in_blk) * head_dim;
            lo[(sb << 5u) + lane] = f32_to_fp8_e4m3_dev(val * inv);
            if (lane == 0u) {
                auto* sc = reinterpret_cast<uint16_t*>(
                    head_base + static_cast<size_t>(kKvBlockSize) * head_dim +
                    static_cast<size_t>(tok_in_blk) * n_sub * 2u);
                sc[sb] = d_h;
            }
            return;
        }
        case KvDtype::Q8: {
            const float    amax = wave32_max(fabsf(val));
            const uint16_t d_h  = kv_safe_scale_f16_dev(amax * (1.0f / 127.0f), amax > 0.0f);
            const float    d    = kv_u16_f16_to_f32(d_h);
            const float    inv  = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int            qi   = static_cast<int>(nearbyintf(val * inv));
            qi                  = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
            auto*          lo   = reinterpret_cast<int8_t*>(
                head_base + static_cast<size_t>(tok_in_blk) * head_dim);
            lo[(sb << 5u) + lane] = static_cast<int8_t>(qi);
            if (lane == 0u) {
                auto* sc = reinterpret_cast<uint16_t*>(
                    head_base + static_cast<size_t>(kKvBlockSize) * head_dim +
                    static_cast<size_t>(tok_in_blk) * n_sub * 2u);
                sc[sb] = d_h;
            }
            return;
        }
        default: { // Q6, Q5, Q4 asymmetric (scale, min)
            const int      qmax    = (dtype == KvDtype::Q6) ? 63 : ((dtype == KvDtype::Q5) ? 31 : 15);
            const float    vmin    = wave32_min(val);
            const float    vmax    = wave32_max(val);
            const uint16_t min_h   = kv_f32_to_u16_f16(vmin);
            const float    min_val = kv_u16_f16_to_f32(min_h);
            const float    span    = fmaxf(vmax - min_val, 0.0f);
            const uint16_t d_h     = kv_safe_scale_f16_dev(span / static_cast<float>(qmax), span > 0.0f);
            const float    d       = kv_u16_f16_to_f32(d_h);
            const float    inv     = (d > 0.0f) ? (1.0f / d) : 0.0f;

            int qi = static_cast<int>(nearbyintf((val - min_val) * inv));
            qi     = (qi < 0) ? 0 : ((qi > qmax) ? qmax : qi);
            const uint32_t q = static_cast<uint32_t>(qi);

            const uint32_t lo_tok = head_dim >> 1u;
            const uint32_t hi_tok = kv_tok_hi_bytes_dev(dtype, head_dim);
            uint8_t*       lo     = head_base + static_cast<size_t>(tok_in_blk) * lo_tok;

            const uint32_t peer_q  = __shfl_xor(q, 1);
            const uint32_t lo_byte = (q & 0x0Fu) | ((peer_q & 0x0Fu) << 4u);
            if ((lane & 1u) == 0u) {
                lo[(sb << 4u) + (lane >> 1u)] = static_cast<uint8_t>(lo_byte);
            }

            if (dtype == KvDtype::Q5) {
                const uint32_t hi1 = static_cast<uint32_t>(__ballot(((q >> 4u) & 1u) != 0u));
                if (lane == 0u) {
                    auto* hi = reinterpret_cast<uint32_t*>(
                        head_base + static_cast<size_t>(kKvBlockSize) * lo_tok +
                        static_cast<size_t>(tok_in_blk) * hi_tok);
                    hi[sb] = hi1;
                }
            } else if (dtype == KvDtype::Q6) {
                const uint32_t hi2  = (q >> 4u) & 3u;
                const uint32_t pair = hi2 | (__shfl_xor(hi2, 1) << 2u);
                const uint32_t quad = pair | (__shfl_xor(pair, 2) << 4u);
                if ((lane & 3u) == 0u) {
                    uint8_t* hi = head_base + static_cast<size_t>(kKvBlockSize) * lo_tok +
                                  static_cast<size_t>(tok_in_blk) * hi_tok;
                    hi[(sb << 3u) + (lane >> 2u)] = static_cast<uint8_t>(quad & 0xFFu);
                }
            }

            if (lane == 0u) {
                auto* sc = reinterpret_cast<uint32_t*>(
                    head_base + static_cast<size_t>(kKvBlockSize) * (lo_tok + hi_tok) +
                    static_cast<size_t>(tok_in_blk) * n_sub * 4u);
                sc[sb] = static_cast<uint32_t>(d_h) | (static_cast<uint32_t>(min_h) << 16u);
            }
            return;
        }
    }
}

} // namespace valinor::engine::kernels::device
