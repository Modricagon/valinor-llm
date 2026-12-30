#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace valinor::engine::kernels {

// ---------------------------------------------------------------------------
// Deterministic Philox4x32-10 RNG (Clean-Room, Bit-Identical on CPU & GPU)
// ---------------------------------------------------------------------------
inline constexpr std::array<uint32_t, 4> philox4x32_10_cpu(
    uint64_t seed,
    uint64_t counter,
    uint32_t sub_idx,
    uint32_t extra = 0u) noexcept {
    constexpr uint32_t kMul0 = 0xD2511F53u;
    constexpr uint32_t kMul1 = 0xCD9E8D57u;
    constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    constexpr uint32_t kWeyl1 = 0xBB67AE85u;

    uint32_t c0 = static_cast<uint32_t>(counter & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32u);
    uint32_t c2 = sub_idx;
    uint32_t c3 = extra;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    for (uint32_t r = 0; r < 10u; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kMul0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kMul1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kWeyl0;
        k1 += kWeyl1;
    }
    return {c0, c1, c2, c3};
}

// Strict open-interval (0, 1) float uniform so -log(-log(u)) Gumbel noise is always finite.
[[nodiscard]] inline float philox_uniform_f32_cpu(
    uint64_t seed,
    uint64_t counter,
    uint32_t sub_idx,
    uint32_t extra = 0u) noexcept {
    const auto bits = philox4x32_10_cpu(seed, counter, sub_idx, extra);
    return (static_cast<float>(bits[0] >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// 1. tp_add_peer — Fused FP16/FP32 Peer AllReduce + Optional Post-Norm + Residual Add
// ---------------------------------------------------------------------------
struct TpAddPeerParams {
    // Fast N==2 direct pointers (used when peer_ptrs_dev == nullptr && world_size == 2)
    const void*        local_partial_dev = nullptr; // [T, H] FP16 or FP32
    const void*        peer_partial_dev  = nullptr; // [T, H] FP16 or FP32
    // General N-rank pointer table in device/coherent-pinned memory (deterministic sum order 0..world_size-1)
    const void* const* peer_ptrs_dev     = nullptr;
    const float*       post_norm_w_f32   = nullptr; // Optional [H] FP32 post-norm before residual add
    float*             residual_f32      = nullptr; // Optional [T, H] FP32 residual (updated in-place: res += normed_sum)
    float*             out_f32           = nullptr; // Optional [T, H] FP32 output
    void*              out_f16           = nullptr; // Optional [T, H] FP16 output
    uint32_t           world_size        = 2;
    uint32_t           T                 = 0;
    uint32_t           H                 = 0;
    float              rms_eps           = 1e-6f;
    bool               inputs_are_fp16   = true;
};

[[nodiscard]] core::Status launch_tp_add_peer(
    const runtime::HipStream& stream,
    const TpAddPeerParams& params);

// ---------------------------------------------------------------------------
// 2. k_apply_grammar_bitmask — Packed uint32 Allowed-Token Bitmask (Split-Row TP Ready)
// ---------------------------------------------------------------------------
struct GrammarBitmaskParams {
    float*                     logits_f32           = nullptr; // [T, vocab_local] FP32
    const uint32_t*            bitmask_dev          = nullptr; // [T, stride] or [stride] packed uint32 bits
    const runtime::StepParams* step_params_dev      = nullptr; // Optional: skips when use_grammar_mask == 0; falls back to grammar_mask_dev
    uint32_t                   T                    = 0;
    uint32_t                   vocab_local          = 0;
    uint32_t                   vocab_offset         = 0;       // Global token ID of local col 0 (for split-row TP)
    uint32_t                   vocab_total          = 0;       // Total global vocab (0 => vocab_offset + vocab_local)
    uint32_t                   bitmask_stride_words = 0;       // uint32 words per token row (0 => single broadcast mask)
};

[[nodiscard]] core::Status launch_apply_grammar_bitmask(
    const runtime::HipStream& stream,
    const GrammarBitmaskParams& params);

struct GrammarBitmaskBatchedParams {
    float*                          logits_f32       = nullptr; // [B, vocab_local] FP32
    const runtime::BatchStepParams* batch_params_dev = nullptr; // Reads sample_meta_dev[b] & grammar_masks_dev
    uint32_t                        B                = 0;       // 1..32
    uint32_t                        vocab_local      = 0;
    uint32_t                        vocab_offset     = 0;
    uint32_t                        vocab_total      = 0;       // 0 => vocab_offset + vocab_local
};

[[nodiscard]] core::Status launch_apply_grammar_bitmask_batched(
    const runtime::HipStream& stream,
    const GrammarBitmaskBatchedParams& params);

// ---------------------------------------------------------------------------
// 3. tp_vtopk — Split-Row Exact Top-K (K <= 256) + Exact LSE + Max Logit
// ---------------------------------------------------------------------------
inline constexpr uint32_t kVTopKMaxK = 256;

struct alignas(64) VTopKRow {
    float    max_logit = -std::numeric_limits<float>::infinity();
    float    sum_exp   = 0.0f;
    float    lse       = -std::numeric_limits<float>::infinity();
    uint32_t k         = 0;
    int32_t  ids[kVTopKMaxK]    = {};
    float    logits[kVTopKMaxK] = {};
};

static_assert(std::is_trivially_copyable_v<VTopKRow>, "VTopKRow must be trivially copyable POD");
static_assert(std::is_standard_layout_v<VTopKRow>, "VTopKRow must have standard layout");
static_assert(alignof(VTopKRow) == 64, "VTopKRow must be 64B cacheline aligned");

// Pure-C++ deterministic block count & scratch size for k_vtopk_local (Zone 1 testable).
[[nodiscard]] uint32_t select_vtopk_num_blocks(uint32_t vocab_local) noexcept;
[[nodiscard]] size_t   vtopk_local_required_scratch_bytes(uint32_t T, uint32_t vocab_local) noexcept;

struct VTopKLocalParams {
    const float* logits_f32   = nullptr; // [T, vocab_local] FP32
    VTopKRow*    out_rows_dev = nullptr; // [T] local exact Top-K + (max_logit, sum_exp, lse)
    void*        scratch      = nullptr; // [T * num_blocks] VTopKRow partials (when num_blocks > 1)
    size_t       scratch_bytes = 0;
    uint32_t     T            = 0;
    uint32_t     vocab_local  = 0;
    uint32_t     vocab_offset = 0;       // Global token ID of local col 0
    uint32_t     k            = 128;     // Requested Top-K in [1, kVTopKMaxK]
    bool         skip_lse     = false;   // Skip exp2f/LSE when caller only needs exact Top-K (e.g. DFlash2)
    float        logit_scale  = 1.0f;    // Optional fused logit scale before Top-K/LSE (1.0f = identity)
    float        softcap      = 0.0f;    // Optional fused tanh softcap before Top-K/LSE (<= 0.0f = disabled)
};

[[nodiscard]] core::Status launch_tp_vtopk_local(
    const runtime::HipStream& stream,
    const VTopKLocalParams& params);

struct VTopKMergeRanksParams {
    const VTopKRow* const* rank_rows_dev = nullptr; // [world_size] array of pointers to each rank's [T] VTopKRow
    VTopKRow*              out_rows_dev  = nullptr; // [T] merged global exact Top-K + exact global LSE
    uint32_t               world_size    = 1;
    uint32_t               T             = 0;
    uint32_t               k             = 128;     // Requested Top-K in [1, kVTopKMaxK]
};

[[nodiscard]] core::Status launch_tp_vtopk_merge_ranks(
    const runtime::HipStream& stream,
    const VTopKMergeRanksParams& params);

// ---------------------------------------------------------------------------
// 4. k_gpu_dfs_reject_sample — Single-Workgroup On-GPU DFS Rejection + Gumbel-Max Sampler
//    Publishes compact ~128B result directly to CoherentMailbox (zero hipStreamSynchronize!)
// ---------------------------------------------------------------------------
struct DfsSampleParams {
    const VTopKRow*            vtopk_dev          = nullptr; // [T] global Top-K + LSE per verify node
    const int32_t*             draft_tokens_dev   = nullptr; // Optional [T] draft tokens (or step_params->active_tokens_dev)
    const int32_t*             tree_parent_dev    = nullptr; // Optional [T] parent index in 0..T-1 (root 0 = -1)
    const float*               draft_probs_dev    = nullptr; // Optional [T] draft proposal prob q(x) for each node i
    const int32_t*             history_tokens_dev = nullptr; // Optional [history_len] recent token IDs for penalties
    const runtime::StepParams* step_params_dev    = nullptr; // Optional dynamic StepParams (HIP Graph compatible)
    runtime::CoherentMailbox*  mailbox_dev        = nullptr; // Target coherent mailbox (or step_params->mailbox_dev)
    uint64_t                   step_seq           = 1;       // Published sequence number when step_params_dev == nullptr
    uint32_t                   T                  = 1;       // Verify window rows (1..16)
    uint32_t                   n_nodes            = 1;       // Active tree nodes <= T (used when step_params_dev == nullptr or draft_n_nodes == 0)
    uint32_t                   history_len        = 0;
    float                      temperature        = 0.0f;    // <= 0 => exact deterministic greedy
    int32_t                    top_k              = 0;       // <= 0 => disabled (uses all K from VTopKRow)
    float                      top_p              = 1.0f;    // >= 1.0 => disabled
    float                      min_p              = 0.0f;    // <= 0.0 => disabled
    float                      typical_p          = 1.0f;    // >= 1.0 => disabled
    float                      repeat_penalty     = 1.0f;    // 1.0 => disabled
    float                      presence_penalty   = 0.0f;    // 0.0 => disabled
    float                      frequency_penalty  = 0.0f;    // 0.0 => disabled
    uint64_t                   rng_seed           = 0;
    uint64_t                   rng_counter        = 0;
};

[[nodiscard]] core::Status launch_gpu_dfs_reject_sample(
    const runtime::HipStream& stream,
    const DfsSampleParams& params);

// ---------------------------------------------------------------------------
// 5. k_gpu_batch_sample — Single-Workgroup On-GPU Batched Multi-Slot Sampler (B = 1..32)
//    Applies per-slot penalties, temperature, top_k/min_p/top_p, Philox Gumbel-Max,
//    and publishes all B sampled tokens to BatchDecodeMailbox (zero hipStreamSynchronize!)
// ---------------------------------------------------------------------------
struct BatchSampleParams {
    const VTopKRow*                 vtopk_dev        = nullptr; // [B] merged global Top-K + LSE per slot
    const runtime::BatchStepParams* batch_params_dev = nullptr; // Device BatchStepParams (step_seq, sample_meta_dev, history_tokens_dev, mailbox_dev)
    runtime::BatchDecodeMailbox*    mailbox_dev      = nullptr; // Optional override (falls back to batch_params_dev->mailbox_dev)
    uint32_t                        B                = 1;       // Active batch size (1..32)
};

[[nodiscard]] core::Status launch_gpu_batch_sample(
    const runtime::HipStream& stream,
    const BatchSampleParams& params);

// Pre-loads the tp_sampler HIP code object onto stream.device_id() during model load.
[[nodiscard]] core::Status preload_tp_sampler_module(const runtime::HipStream& stream);

} // namespace valinor::engine::kernels
