#pragma once

#include "valinor/core/result.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace valinor::engine::kernels {

// Canonical Split-Scale Planar Paged KV Cache geometry (ADR-0005).
inline constexpr uint32_t kKvBlockSize = 16; // Tokens per physical page
inline constexpr uint32_t kKvSubBlock  = 32; // Elements per quantization sub-block along head_dim
inline constexpr uint32_t kKvSlabAlign = 16; // 16-byte coalesced load alignment (uint4 / global_load_dwordx4)

// Curated 6-type KV cache Pareto frontier (ADR-0005).
// K and V reside in independent physical pools sharing one logical BLOCK_SIZE=16 block table,
// supporting all 36 independent (K_T, V_T) combinations.
enum class KvDtype : uint8_t {
    F16     = 0, // 16.0 bpw (2 B/elem payload, 0 scale bytes)
    Fp8     = 1, //  8.5 bpw (1 B/elem OCP E4M3FN [-448, 448] + half scale per 32 elems)
    Q8      = 2, //  8.5 bpw (1 B/elem signed INT8 [-127, 127] + half scale per 32 elems)
    Q6      = 3, //  7.0 bpw (planar lo4 + hi2 + asymmetric half2 (scale, min) per 32 elems)
    Q5      = 4, //  6.0 bpw (planar lo4 + hi1 + asymmetric half2 (scale, min) per 32 elems)
    Q4      = 5, //  5.0 bpw (planar lo4 + asymmetric half2 (scale, min) per 32 elems)
    Unknown = 255,
};

inline constexpr std::array<KvDtype, 6> kAllKvDtypes = {
    KvDtype::F16,
    KvDtype::Fp8,
    KvDtype::Q8,
    KvDtype::Q6,
    KvDtype::Q5,
    KvDtype::Q4,
};

[[nodiscard]] std::string_view kv_dtype_name(KvDtype dtype) noexcept;
[[nodiscard]] KvDtype          parse_kv_dtype(std::string_view name) noexcept;
[[nodiscard]] constexpr bool   is_valid_kv_dtype(KvDtype dtype) noexcept {
    return static_cast<uint8_t>(dtype) <= static_cast<uint8_t>(KvDtype::Q4);
}
[[nodiscard]] float            kv_dtype_bits_per_weight(KvDtype dtype) noexcept;

// Pure-C++ layout geometry helpers (Zone 1 testable).
// All slab sizes and primary payload/scale offsets are guaranteed 16-byte aligned for head_dim % 32 == 0.
[[nodiscard]] uint32_t kv_token_lo_bytes(KvDtype dtype, uint32_t head_dim) noexcept;
[[nodiscard]] uint32_t kv_token_hi_bytes(KvDtype dtype, uint32_t head_dim) noexcept;
[[nodiscard]] uint32_t kv_scale_elem_bytes(KvDtype dtype) noexcept;
[[nodiscard]] uint32_t kv_token_scale_bytes(KvDtype dtype, uint32_t head_dim) noexcept;
[[nodiscard]] uint32_t kv_payload_slab_bytes(KvDtype dtype, uint32_t head_dim) noexcept;
[[nodiscard]] uint32_t kv_scale_slab_bytes(KvDtype dtype, uint32_t head_dim) noexcept;
[[nodiscard]] uint32_t kv_head_block_bytes(KvDtype dtype, uint32_t head_dim) noexcept;
[[nodiscard]] uint64_t kv_block_bytes(KvDtype dtype, uint32_t n_head_kv, uint32_t head_dim) noexcept;

// Primary 16B-aligned payload offset for (block_id, head_idx, tok_in_block).
[[nodiscard]] uint64_t kv_payload_offset(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block) noexcept;

// Secondary high-bit plane offset for Q6 (hi2) and Q5 (hi1); returns 0 for other dtypes.
[[nodiscard]] uint64_t kv_hi_payload_offset(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block) noexcept;

// Scale slab offset for (block_id, head_idx, tok_in_block); returns 0 for F16.
[[nodiscard]] uint64_t kv_scale_offset(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block) noexcept;

// Exact OCP FP8 E4M3FN ([-448, 448], no Inf, 0x7F/0xFF NaN) scalar conversions (CPU == GPU bit-exact).
[[nodiscard]] float   fp8_e4m3_to_f32(uint8_t bits) noexcept;
[[nodiscard]] uint8_t f32_to_fp8_e4m3(float value) noexcept;

// Pure-C++ CPU reference encode/decode/copy operating on a split-scale planar paged KV pool.
[[nodiscard]] core::Status kv_quantize_vec_cpu(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block,
    std::span<const float> src_vec,
    std::span<uint8_t> pool_bytes);

[[nodiscard]] core::Status kv_dequantize_vec_cpu(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t block_id,
    uint32_t head_idx,
    uint32_t tok_in_block,
    std::span<const uint8_t> pool_bytes,
    std::span<float> dst_vec);

[[nodiscard]] core::Status kv_copy_slot_cpu(
    KvDtype dtype,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t src_block_id,
    uint32_t src_tok_in_block,
    uint32_t dst_block_id,
    uint32_t dst_tok_in_block,
    uint32_t head_idx,
    std::span<uint8_t> pool_bytes);

} // namespace valinor::engine::kernels
