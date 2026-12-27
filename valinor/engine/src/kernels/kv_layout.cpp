#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <string>

namespace valinor::engine::kernels {

namespace {

inline bool valid_kv_geom(KvDtype dtype, uint32_t head_dim) noexcept {
    return is_valid_kv_dtype(dtype) && head_dim > 0u && (head_dim % kKvSubBlock) == 0u;
}

inline void write_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline void write_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint16_t safe_scale_f16(float scale, bool has_nonzero_range) noexcept {
    uint16_t bits = f32_to_f16(scale);
    if (has_nonzero_range && (bits & 0x7FFFu) == 0u) {
        bits = 0x0001u; // Smallest positive FP16 subnormal (2^-24) prevents collapse to zero
    }
    return bits;
}

} // namespace

std::string_view kv_dtype_name(KvDtype dtype) noexcept {
    switch (dtype) {
        case KvDtype::F16: return "f16";
        case KvDtype::Fp8: return "fp8";
        case KvDtype::Q8:  return "q8";
        case KvDtype::Q6:  return "q6";
        case KvDtype::Q5:  return "q5";
        case KvDtype::Q4:  return "q4";
        default:           return "unknown";
    }
}

KvDtype parse_kv_dtype(std::string_view name) noexcept {
    std::string low;
    low.reserve(name.size());
    for (unsigned char c : name) {
        low.push_back(static_cast<char>(std::tolower(c)));
    }
    if (low == "f16" || low == "fp16") {
        return KvDtype::F16;
    }
    if (low == "fp8" || low == "fp8_e4m3" || low == "e4m3") {
        return KvDtype::Fp8;
    }
    if (low == "q8" || low == "q8_0") {
        return KvDtype::Q8;
    }
    if (low == "q6") {
        return KvDtype::Q6;
    }
    if (low == "q5") {
        return KvDtype::Q5;
    }
    if (low == "q4") {
        return KvDtype::Q4;
    }
    return KvDtype::Unknown;
}

float kv_dtype_bits_per_weight(KvDtype dtype) noexcept {
    switch (dtype) {
        case KvDtype::F16: return 16.0f;
        case KvDtype::Fp8: return 8.5f;
        case KvDtype::Q8:  return 8.5f;
        case KvDtype::Q6:  return 7.0f;
        case KvDtype::Q5:  return 6.0f;
        case KvDtype::Q4:  return 5.0f;
        default:           return 0.0f;
    }
}

uint32_t kv_token_lo_bytes(KvDtype dtype, uint32_t head_dim) noexcept {
    if (!valid_kv_geom(dtype, head_dim)) {
        return 0u;
    }
    switch (dtype) {
        case KvDtype::F16: return head_dim * 2u;
        case KvDtype::Fp8: return head_dim;
        case KvDtype::Q8:  return head_dim;
        case KvDtype::Q6:  return head_dim / 2u;
        case KvDtype::Q5:  return head_dim / 2u;
        case KvDtype::Q4:  return head_dim / 2u;
        default:           return 0u;
    }
}

uint32_t kv_token_hi_bytes(KvDtype dtype, uint32_t head_dim) noexcept {
    if (!valid_kv_geom(dtype, head_dim)) {
        return 0u;
    }
    switch (dtype) {
        case KvDtype::Q6: return head_dim / 4u;
        case KvDtype::Q5: return head_dim / 8u;
        default:          return 0u;
    }
}

uint32_t kv_scale_elem_bytes(KvDtype dtype) noexcept {
    switch (dtype) {
        case KvDtype::F16: return 0u;
        case KvDtype::Fp8: return 2u; // half scale
        case KvDtype::Q8:  return 2u; // half symmetric scale
        case KvDtype::Q6:  return 4u; // half2 (scale, min)
        case KvDtype::Q5:  return 4u; // half2 (scale, min)
        case KvDtype::Q4:  return 4u; // half2 (scale, min)
        default:           return 0u;
    }
}

uint32_t kv_token_scale_bytes(KvDtype dtype, uint32_t head_dim) noexcept {
    if (!valid_kv_geom(dtype, head_dim)) {
        return 0u;
    }
    return (head_dim / kKvSubBlock) * kv_scale_elem_bytes(dtype);
}

uint32_t kv_payload_slab_bytes(KvDtype dtype, uint32_t head_dim) noexcept {
    if (!valid_kv_geom(dtype, head_dim)) {
        return 0u;
    }
    const uint32_t lo_slab = kKvBlockSize * kv_token_lo_bytes(dtype, head_dim);
    const uint32_t hi_slab = kKvBlockSize * kv_token_hi_bytes(dtype, head_dim);
    return lo_slab + hi_slab;
}

uint32_t kv_scale_slab_bytes(KvDtype dtype, uint32_t head_dim) noexcept {
    if (!valid_kv_geom(dtype, head_dim)) {
        return 0u;
    }
    return kKvBlockSize * kv_token_scale_bytes(dtype, head_dim);
}

uint32_t kv_head_block_bytes(KvDtype dtype, uint32_t head_dim) noexcept {
    if (!valid_kv_geom(dtype, head_dim)) {
        return 0u;
    }
    return kv_payload_slab_bytes(dtype, head_dim) + kv_scale_slab_bytes(dtype, head_dim);
}

uint64_t kv_block_bytes(KvDtype dtype, uint32_t n_head_kv, uint32_t head_dim) noexcept {
    if (n_head_kv == 0u || !valid_kv_geom(dtype, head_dim)) {
        return 0u;
    }
    return static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(kv_head_block_bytes(dtype, head_dim));
}

uint64_t kv_payload_offset(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block) noexcept {
    if (n_head_kv == 0u || head_idx >= n_head_kv || tok_in_block >= kKvBlockSize || !valid_kv_geom(dtype, head_dim)) {
        return 0u;
    }
    const uint64_t head_base =
        static_cast<uint64_t>(block_id) * kv_block_bytes(dtype, n_head_kv, head_dim) +
        static_cast<uint64_t>(head_idx) * static_cast<uint64_t>(kv_head_block_bytes(dtype, head_dim));
    return head_base + static_cast<uint64_t>(tok_in_block) * static_cast<uint64_t>(kv_token_lo_bytes(dtype, head_dim));
}

uint64_t kv_hi_payload_offset(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block) noexcept {
    const uint32_t hi_tok = kv_token_hi_bytes(dtype, head_dim);
    if (hi_tok == 0u || n_head_kv == 0u || head_idx >= n_head_kv || tok_in_block >= kKvBlockSize) {
        return 0u;
    }
    const uint64_t head_base =
        static_cast<uint64_t>(block_id) * kv_block_bytes(dtype, n_head_kv, head_dim) +
        static_cast<uint64_t>(head_idx) * static_cast<uint64_t>(kv_head_block_bytes(dtype, head_dim));
    const uint64_t lo_slab = static_cast<uint64_t>(kKvBlockSize) * static_cast<uint64_t>(kv_token_lo_bytes(dtype, head_dim));
    return head_base + lo_slab + static_cast<uint64_t>(tok_in_block) * static_cast<uint64_t>(hi_tok);
}

uint64_t kv_scale_offset(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block) noexcept {
    const uint32_t sc_tok = kv_token_scale_bytes(dtype, head_dim);
    if (sc_tok == 0u || n_head_kv == 0u || head_idx >= n_head_kv || tok_in_block >= kKvBlockSize) {
        return 0u;
    }
    const uint64_t head_base =
        static_cast<uint64_t>(block_id) * kv_block_bytes(dtype, n_head_kv, head_dim) +
        static_cast<uint64_t>(head_idx) * static_cast<uint64_t>(kv_head_block_bytes(dtype, head_dim));
    return head_base +
           static_cast<uint64_t>(kv_payload_slab_bytes(dtype, head_dim)) +
           static_cast<uint64_t>(tok_in_block) * static_cast<uint64_t>(sc_tok);
}

float fp8_e4m3_to_f32(uint8_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24u;
    const uint32_t exp  = (static_cast<uint32_t>(bits) >> 3u) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(bits) & 0x07u;

    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const float val = static_cast<float>(mant) * (1.0f / 512.0f);
            std::memcpy(&u, &val, sizeof(u));
            u |= sign;
        }
    } else if (exp == 15u && mant == 7u) {
        u = sign | 0x7FC00000u; // Quiet NaN
    } else {
        u = sign | ((exp + 120u) << 23u) | (mant << 20u);
    }

    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

uint8_t f32_to_fp8_e4m3(float value) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &value, sizeof(u));
    const uint8_t  sign  = static_cast<uint8_t>((u >> 24u) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu); // NaN
    }
    if (abs_u >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu); // Saturate to +/-448.0
    }

    float ax = 0.0f;
    std::memcpy(&ax, &abs_u, sizeof(ax));
    if (ax < (1.0f / 64.0f)) {
        const float    scaled  = ax * 512.0f;
        const uint32_t floor_q = static_cast<uint32_t>(scaled);
        const float    frac    = scaled - static_cast<float>(floor_q);
        const bool     up      = (frac > 0.5f) || (frac == 0.5f && ((floor_q & 1u) != 0u));
        const uint32_t q       = floor_q + (up ? 1u : 0u);
        if (q >= 8u) {
            return static_cast<uint8_t>(sign | 0x08u); // Rounds to smallest normal 2^-6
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

core::Status kv_quantize_vec_cpu(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block,
    std::span<const float> src_vec,
    std::span<uint8_t> pool_bytes) {
    if (!valid_kv_geom(dtype, head_dim) || n_head_kv == 0u || head_idx >= n_head_kv || tok_in_block >= kKvBlockSize) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_quantize_vec_cpu: invalid geometry or index");
    }
    if (src_vec.size() < head_dim) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_quantize_vec_cpu: src_vec shorter than head_dim");
    }
    const uint64_t blk_bytes = kv_block_bytes(dtype, n_head_kv, head_dim);
    const uint64_t req_bytes = static_cast<uint64_t>(block_id + 1u) * blk_bytes;
    if (pool_bytes.size() < req_bytes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_quantize_vec_cpu: pool buffer too small");
    }

    uint8_t* lo_ptr = pool_bytes.data() + kv_payload_offset(dtype, n_head_kv, head_dim, block_id, head_idx, tok_in_block);
    uint8_t* hi_ptr = (kv_token_hi_bytes(dtype, head_dim) > 0u)
                          ? (pool_bytes.data() + kv_hi_payload_offset(dtype, n_head_kv, head_dim, block_id, head_idx, tok_in_block))
                          : nullptr;
    uint8_t* sc_ptr = (kv_token_scale_bytes(dtype, head_dim) > 0u)
                          ? (pool_bytes.data() + kv_scale_offset(dtype, n_head_kv, head_dim, block_id, head_idx, tok_in_block))
                          : nullptr;

    const uint32_t n_sub = head_dim / kKvSubBlock;

    switch (dtype) {
        case KvDtype::F16: {
            for (uint32_t d = 0; d < head_dim; ++d) {
                write_le16(lo_ptr + static_cast<size_t>(d) * 2u, f32_to_f16(src_vec[d]));
            }
            return core::Status::Ok();
        }
        case KvDtype::Fp8: {
            for (uint32_t sb = 0; sb < n_sub; ++sb) {
                const float* x = src_vec.data() + static_cast<size_t>(sb) * kKvSubBlock;
                float amax = 0.0f;
                for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                    amax = std::max(amax, std::fabs(x[i]));
                }
                const uint16_t d_h = safe_scale_f16(amax / 448.0f, amax > 0.0f);
                const float    d   = f16_to_f32(d_h);
                const float    inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                write_le16(sc_ptr + static_cast<size_t>(sb) * 2u, d_h);
                uint8_t* dst = lo_ptr + static_cast<size_t>(sb) * kKvSubBlock;
                for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                    dst[i] = f32_to_fp8_e4m3(x[i] * inv);
                }
            }
            return core::Status::Ok();
        }
        case KvDtype::Q8: {
            for (uint32_t sb = 0; sb < n_sub; ++sb) {
                const float* x = src_vec.data() + static_cast<size_t>(sb) * kKvSubBlock;
                float amax = 0.0f;
                for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                    amax = std::max(amax, std::fabs(x[i]));
                }
                const uint16_t d_h = safe_scale_f16(amax / 127.0f, amax > 0.0f);
                const float    d   = f16_to_f32(d_h);
                const float    inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                write_le16(sc_ptr + static_cast<size_t>(sb) * 2u, d_h);
                auto* dst = reinterpret_cast<int8_t*>(lo_ptr + static_cast<size_t>(sb) * kKvSubBlock);
                for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                    const int q = std::clamp(static_cast<int>(std::nearbyint(x[i] * inv)), -127, 127);
                    dst[i] = static_cast<int8_t>(q);
                }
            }
            return core::Status::Ok();
        }
        case KvDtype::Q6:
        case KvDtype::Q5:
        case KvDtype::Q4:
        default: {
            const int qmax = (dtype == KvDtype::Q6) ? 63 : ((dtype == KvDtype::Q5) ? 31 : 15);
            for (uint32_t sb = 0; sb < n_sub; ++sb) {
                const float* x = src_vec.data() + static_cast<size_t>(sb) * kKvSubBlock;
                float vmin = x[0];
                float vmax = x[0];
                for (uint32_t i = 1; i < kKvSubBlock; ++i) {
                    vmin = std::min(vmin, x[i]);
                    vmax = std::max(vmax, x[i]);
                }
                const uint16_t min_h   = f32_to_f16(vmin);
                const float    min_val = f16_to_f32(min_h);
                const float    span    = std::max(vmax - min_val, 0.0f);
                const uint16_t d_h     = safe_scale_f16(span / static_cast<float>(qmax), span > 0.0f);
                const float    d       = f16_to_f32(d_h);
                const float    inv     = (d > 0.0f) ? (1.0f / d) : 0.0f;

                write_le16(sc_ptr + static_cast<size_t>(sb) * 4u + 0u, d_h);
                write_le16(sc_ptr + static_cast<size_t>(sb) * 4u + 2u, min_h);

                uint32_t q[kKvSubBlock];
                for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                    const int qi = std::clamp(static_cast<int>(std::nearbyint((x[i] - min_val) * inv)), 0, qmax);
                    q[i] = static_cast<uint32_t>(qi);
                }

                uint8_t* dst_lo = lo_ptr + static_cast<size_t>(sb) * 16u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    dst_lo[j] = static_cast<uint8_t>((q[2u * j] & 0x0Fu) | ((q[2u * j + 1u] & 0x0Fu) << 4u));
                }

                if (dtype == KvDtype::Q5) {
                    uint32_t hi1 = 0u;
                    for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                        hi1 |= ((q[i] >> 4u) & 1u) << i;
                    }
                    write_le32(hi_ptr + static_cast<size_t>(sb) * 4u, hi1);
                } else if (dtype == KvDtype::Q6) {
                    uint8_t* dst_hi = hi_ptr + static_cast<size_t>(sb) * 8u;
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const uint32_t b =
                            (((q[4u * j + 0u] >> 4u) & 3u) << 0u) |
                            (((q[4u * j + 1u] >> 4u) & 3u) << 2u) |
                            (((q[4u * j + 2u] >> 4u) & 3u) << 4u) |
                            (((q[4u * j + 3u] >> 4u) & 3u) << 6u);
                        dst_hi[j] = static_cast<uint8_t>(b);
                    }
                }
            }
            return core::Status::Ok();
        }
    }
}

core::Status kv_dequantize_vec_cpu(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block,
    std::span<const uint8_t> pool_bytes,
    std::span<float> dst_vec) {
    if (!valid_kv_geom(dtype, head_dim) || n_head_kv == 0u || head_idx >= n_head_kv || tok_in_block >= kKvBlockSize) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_dequantize_vec_cpu: invalid geometry or index");
    }
    if (dst_vec.size() < head_dim) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_dequantize_vec_cpu: dst_vec shorter than head_dim");
    }
    const uint64_t blk_bytes = kv_block_bytes(dtype, n_head_kv, head_dim);
    const uint64_t req_bytes = static_cast<uint64_t>(block_id + 1u) * blk_bytes;
    if (pool_bytes.size() < req_bytes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_dequantize_vec_cpu: pool buffer too small");
    }

    const uint8_t* lo_ptr = pool_bytes.data() + kv_payload_offset(dtype, n_head_kv, head_dim, block_id, head_idx, tok_in_block);
    const uint8_t* hi_ptr = (kv_token_hi_bytes(dtype, head_dim) > 0u)
                                ? (pool_bytes.data() + kv_hi_payload_offset(dtype, n_head_kv, head_dim, block_id, head_idx, tok_in_block))
                                : nullptr;
    const uint8_t* sc_ptr = (kv_token_scale_bytes(dtype, head_dim) > 0u)
                                ? (pool_bytes.data() + kv_scale_offset(dtype, n_head_kv, head_dim, block_id, head_idx, tok_in_block))
                                : nullptr;

    const uint32_t n_sub = head_dim / kKvSubBlock;

    switch (dtype) {
        case KvDtype::F16: {
            for (uint32_t d = 0; d < head_dim; ++d) {
                dst_vec[d] = f16_to_f32(read_le16(lo_ptr + static_cast<size_t>(d) * 2u));
            }
            return core::Status::Ok();
        }
        case KvDtype::Fp8: {
            for (uint32_t sb = 0; sb < n_sub; ++sb) {
                const float    d   = f16_to_f32(read_le16(sc_ptr + static_cast<size_t>(sb) * 2u));
                const uint8_t* src = lo_ptr + static_cast<size_t>(sb) * kKvSubBlock;
                float*         dst = dst_vec.data() + static_cast<size_t>(sb) * kKvSubBlock;
                for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                    dst[i] = d * fp8_e4m3_to_f32(src[i]);
                }
            }
            return core::Status::Ok();
        }
        case KvDtype::Q8: {
            for (uint32_t sb = 0; sb < n_sub; ++sb) {
                const float   d   = f16_to_f32(read_le16(sc_ptr + static_cast<size_t>(sb) * 2u));
                const auto*   src = reinterpret_cast<const int8_t*>(lo_ptr + static_cast<size_t>(sb) * kKvSubBlock);
                float*        dst = dst_vec.data() + static_cast<size_t>(sb) * kKvSubBlock;
                for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                    dst[i] = d * static_cast<float>(src[i]);
                }
            }
            return core::Status::Ok();
        }
        case KvDtype::Q6:
        case KvDtype::Q5:
        case KvDtype::Q4:
        default: {
            for (uint32_t sb = 0; sb < n_sub; ++sb) {
                const float    d      = f16_to_f32(read_le16(sc_ptr + static_cast<size_t>(sb) * 4u + 0u));
                const float    min_v  = f16_to_f32(read_le16(sc_ptr + static_cast<size_t>(sb) * 4u + 2u));
                const uint8_t* src_lo = lo_ptr + static_cast<size_t>(sb) * 16u;
                float*         dst    = dst_vec.data() + static_cast<size_t>(sb) * kKvSubBlock;
                const uint32_t hi1    = (dtype == KvDtype::Q5) ? read_le32(hi_ptr + static_cast<size_t>(sb) * 4u) : 0u;
                const uint8_t* src_hi = (dtype == KvDtype::Q6) ? (hi_ptr + static_cast<size_t>(sb) * 8u) : nullptr;
                for (uint32_t i = 0; i < kKvSubBlock; ++i) {
                    uint32_t q = (src_lo[i >> 1u] >> ((i & 1u) << 2u)) & 0x0Fu;
                    if (dtype == KvDtype::Q5) {
                        q |= ((hi1 >> i) & 1u) << 4u;
                    } else if (dtype == KvDtype::Q6) {
                        const uint32_t hi2 = (src_hi[i >> 2u] >> ((i & 3u) << 1u)) & 3u;
                        q |= hi2 << 4u;
                    }
                    dst[i] = d * static_cast<float>(q) + min_v;
                }
            }
            return core::Status::Ok();
        }
    }
}

core::Status kv_copy_slot_cpu(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t src_block_id,
    uint32_t src_tok_in_block,
    uint32_t dst_block_id,
    uint32_t dst_tok_in_block,
    uint32_t head_idx,
    std::span<uint8_t> pool_bytes) {
    if (!valid_kv_geom(dtype, head_dim) || n_head_kv == 0u || head_idx >= n_head_kv ||
        src_tok_in_block >= kKvBlockSize || dst_tok_in_block >= kKvBlockSize) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_copy_slot_cpu: invalid geometry or index");
    }
    const uint64_t blk_bytes = kv_block_bytes(dtype, n_head_kv, head_dim);
    const uint64_t max_blk   = std::max(src_block_id, dst_block_id);
    if (pool_bytes.size() < (max_blk + 1u) * blk_bytes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_copy_slot_cpu: pool buffer too small");
    }
    if (src_block_id == dst_block_id && src_tok_in_block == dst_tok_in_block) {
        return core::Status::Ok();
    }

    const uint32_t lo_bytes = kv_token_lo_bytes(dtype, head_dim);
    std::memmove(
        pool_bytes.data() + kv_payload_offset(dtype, n_head_kv, head_dim, dst_block_id, head_idx, dst_tok_in_block),
        pool_bytes.data() + kv_payload_offset(dtype, n_head_kv, head_dim, src_block_id, head_idx, src_tok_in_block),
        lo_bytes);

    const uint32_t hi_bytes = kv_token_hi_bytes(dtype, head_dim);
    if (hi_bytes > 0u) {
        std::memmove(
            pool_bytes.data() + kv_hi_payload_offset(dtype, n_head_kv, head_dim, dst_block_id, head_idx, dst_tok_in_block),
            pool_bytes.data() + kv_hi_payload_offset(dtype, n_head_kv, head_dim, src_block_id, head_idx, src_tok_in_block),
            hi_bytes);
    }

    const uint32_t sc_bytes = kv_token_scale_bytes(dtype, head_dim);
    if (sc_bytes > 0u) {
        std::memmove(
            pool_bytes.data() + kv_scale_offset(dtype, n_head_kv, head_dim, dst_block_id, head_idx, dst_tok_in_block),
            pool_bytes.data() + kv_scale_offset(dtype, n_head_kv, head_dim, src_block_id, head_idx, src_tok_in_block),
            sc_bytes);
    }

    return core::Status::Ok();
}

} // namespace valinor::engine::kernels
