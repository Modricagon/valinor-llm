#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace valinor::engine::spec {

inline constexpr uint32_t kMaxSelectorTopK = 32u;

// Unary top-K candidates emitted for one draft slot (slot 1..B-1).
struct CandidateSlot {
    uint32_t                            k = 0u;
    std::array<int32_t, kMaxSelectorTopK> token_ids{};
    std::array<float,   kMaxSelectorTopK> unary_logits{};
};

// Pure-C++ check matching ADR-0006 DFS primary spine invariant:
// returns true iff accepted_slots == [0, 1, ..., accepted_slots.size() - 1]
// (so KV cache entries are already contiguous and k_kv_compact_tail is skipped!).
[[nodiscard]] bool is_primary_spine(std::span<const int32_t> accepted_slots) noexcept;

// Computes the length of the contiguous primary spine [0, 1, ..., L-1] in a DFS DraftTree.
[[nodiscard]] uint32_t primary_spine_length(const DraftTree& tree) noexcept;

// Clean-room canonical DFS Draft Tree Builder (ADR-0006):
//   - Expands up to cfg.max_nodes (default 15) from anchor_token (root 0) using
//     single-source TreeConfig { alpha, min_p, max_nodes, pad_to } (zero double-scaled temperature!).
//   - Optional transition_scores has shape [slots.size(), top_k, top_k] flattened as
//     ((slot * top_k + pred_idx) * top_k + succ_idx), where slot 0 uses pred_idx = 0 (anchor).
//     When transition_scores is empty, uses slots[s].unary_logits[b] directly.
//   - Strictly reorders the selected tree in pre-order DFS with highest-probability child
//     visited first so the primary spine ALWAYS occupies contiguous slots 0, 1, ..., k.
//   - Pads unused slots n_nodes..cfg.pad_to-1 cleanly and validates via finalize_and_validate().
[[nodiscard]] core::Result<DraftTree> build_dfs_draft_tree(
    int32_t anchor_token,
    std::span<const CandidateSlot> slots,
    std::span<const float> transition_scores,
    uint32_t transition_stride_k,
    const TreeConfig& cfg = {});

} // namespace valinor::engine::spec
