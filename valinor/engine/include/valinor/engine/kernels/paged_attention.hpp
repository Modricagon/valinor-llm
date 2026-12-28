#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace valinor::engine::kernels {

// ---------------------------------------------------------------------------
// Paged Split-Scale BLOCK_SIZE=16 FlashAttention across all 36 (K_T, V_T) pairs
// ---------------------------------------------------------------------------
struct PagedAttentionParams {
    const void*                q_f16            = nullptr; // [T, n_head_q, head_dim] FP16
    const void*                k_pool           = nullptr; // Paged K pool (k_dtype)
    const void*                v_pool           = nullptr; // Paged V pool (v_dtype)
    const void*                gate_f16_opt     = nullptr; // Optional [T, n_head_q, head_dim] FP16: fused out *= sigmoid(gate)
    void*                      out_f16          = nullptr; // Optional [T, n_head_q, head_dim] FP16 (at least one of out_f16/out_f32 required)
    float*                     out_f32          = nullptr; // Optional [T, n_head_q, head_dim] FP32
    const runtime::StepParams* step_params_dev  = nullptr; // Optional: reads n_kv, pos, kv_block_table_dev, tree_mask_dev dynamically
    const int32_t*             block_table_dev  = nullptr; // Fallback (or override) logical->physical block table
    const uint32_t*            tree_mask_dev    = nullptr; // Optional [T] bitmask per query token (overrides step_params_dev->tree_mask_dev if non-null)
    void*                      scratch          = nullptr; // Deterministic split-KV partial buffer (allocated once in ActivationScratch)
    size_t                     scratch_bytes    = 0;
    uint32_t                   T                = 0;       // Query tokens (T <= 16 decode/verify, T > 16 prefill)
    uint32_t                   n_head_q         = 0;
    uint32_t                   n_head_kv        = 0;       // Must divide n_head_q (GQA ratio = n_head_q / n_head_kv)
    uint32_t                   head_dim         = 0;       // Multiple of 32, <= 256 (e.g. 64, 128, 256)
    uint32_t                   n_kv             = 0;       // Valid KV tokens when step_params_dev == nullptr
    uint32_t                   q_pos_base       = 0;       // Query token 0 position when step_params_dev == nullptr
    uint32_t                   swa_window       = 0;       // 0 = full attention; > 0 = sliding window length
    uint32_t                   swa_ring_blocks  = 0;       // 0 = direct block_table[blk]; > 0 = block_table[blk % swa_ring_blocks]
    uint32_t                   max_n_kv_hint    = 0;       // Upper bound on n_kv for static HIP Graph split-KV sizing
    uint32_t                   num_splits_override = 0;    // Optional explicit split count (0 = automatic)
    uint32_t                   gqa_ratio_override  = 0;    // Optional global GQA ratio for straddling TP ranks (0 = n_head_q / n_head_kv)
    uint32_t                   gqa_q_offset        = 0;    // Global Q-head start offset on this TP rank (used when gqa_ratio_override > 0)
    uint32_t                   gqa_kv_offset       = 0;    // Global KV-head start offset on this TP rank (used when gqa_ratio_override > 0)
    float                      scale            = 0.0f;    // <= 0 => defaults to 1.0f / sqrt(head_dim)
    bool                       causal           = true;    // True for causal LLM, false for non-causal DFlash2
    KvDtype                    k_dtype          = KvDtype::F16;
    KvDtype                    v_dtype          = KvDtype::F16;
};

// Pure-C++ deterministic split-KV selector & scratch size calculator (Zone 1 testable).
// For prefill (T > 16) always returns 1. For decode (T <= 16), chooses num_splits in [1..32]
// to saturate CUs deterministically without atomicAdd.
[[nodiscard]] uint32_t select_paged_attention_splits(
    uint32_t T,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t n_kv_hint,
    uint32_t num_splits_override = 0) noexcept;

[[nodiscard]] size_t paged_attention_required_scratch_bytes(
    uint32_t T,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t n_kv_hint,
    uint32_t num_splits_override = 0) noexcept;

[[nodiscard]] core::Status launch_paged_attention(
    const runtime::HipStream& stream,
    const PagedAttentionParams& params);

// ---------------------------------------------------------------------------
// k_kv_compact_tail — Single-Launch DFS Side-Branch KV Compaction (ADR-0006)
//
// Given base_slot and strictly ascending accepted_slots[0..accepted_count-1],
// copies raw KV bytes (K pool with k_dtype + V pool with v_dtype) from
// (base_slot + accepted_slots[i]) to (base_slot + i) in ascending i order
// across all n_head_kv heads, seamlessly handling BLOCK_SIZE=16 boundaries.
// ---------------------------------------------------------------------------
struct KvCompactTailParams {
    void*          k_pool             = nullptr;
    void*          v_pool             = nullptr;
    const int32_t* block_table_dev    = nullptr;
    const int32_t* accepted_slots_dev = nullptr; // [accepted_count] ascending offsets >= 0
    uint32_t       base_slot          = 0;
    uint32_t       accepted_count     = 0;
    uint32_t       n_head_kv          = 0;
    uint32_t       head_dim           = 0;
    uint32_t       swa_ring_blocks    = 0;       // 0 = direct; > 0 = modulo ring
    KvDtype        k_dtype            = KvDtype::F16;
    KvDtype        v_dtype            = KvDtype::F16;
};

// Pure-C++ check: returns true when accepted_slots == [0, 1, ..., count-1]
// (primary DFS spine accepted -> host skips k_kv_compact_tail launch completely).
[[nodiscard]] bool kv_compact_tail_is_noop(std::span<const int32_t> accepted_slots) noexcept;

[[nodiscard]] core::Status launch_kv_compact_tail(
    const runtime::HipStream& stream,
    const KvCompactTailParams& params);

struct KvCompactLayerDesc {
    void*          k_pool          = nullptr;
    void*          v_pool          = nullptr;
    const int32_t* block_table_dev = nullptr;
    uint32_t       swa_ring_blocks = 0;
    uint32_t       reserved        = 0;
};

struct KvCompactTailBatchedParams {
    const KvCompactLayerDesc* layers_dev         = nullptr; // [n_layers] device descriptor table
    const int32_t*            accepted_slots_dev = nullptr; // [accepted_count] ascending offsets >= 0
    uint32_t                  n_layers           = 0;
    uint32_t                  base_slot          = 0;
    uint32_t                  accepted_count     = 0;
    uint32_t                  n_head_kv          = 0;
    uint32_t                  head_dim           = 0;
    KvDtype                   k_dtype            = KvDtype::F16;
    KvDtype                   v_dtype            = KvDtype::F16;
};

// Single-launch multi-layer DFS side-branch KV compaction (grid.z = n_layers).
// Replaces N_layers serial micro-launches with one parallel GPU dispatch (~15 us total).
[[nodiscard]] core::Status launch_kv_compact_tail_batched(
    const runtime::HipStream& stream,
    const KvCompactTailBatchedParams& params);

} // namespace valinor::engine::kernels
