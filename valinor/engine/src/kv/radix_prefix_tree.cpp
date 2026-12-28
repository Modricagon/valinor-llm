#include "valinor/engine/kv/radix_prefix_tree.hpp"

#include <algorithm>
#include <cstring>

namespace valinor::engine::kv {

namespace {

uint64_t splitmix64_step(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

} // namespace

uint64_t hash_token_block_16(std::span<const int32_t> tokens) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    const size_t n = std::min<size_t>(tokens.size(), static_cast<size_t>(kernels::kKvBlockSize));
    for (size_t i = 0; i < n; ++i) {
        const uint64_t v = static_cast<uint32_t>(tokens[i]);
        h ^= splitmix64_step(v ^ (static_cast<uint64_t>(i) * 0x517CC1B727220A95ULL));
        h *= 0x100000001B3ULL;
    }
    return splitmix64_step(h ^ static_cast<uint64_t>(n));
}

RadixPrefixTree::RadixPrefixTree(PagedKvManager* kv_manager, BlockHashFn hash_fn)
    : kv_manager_(kv_manager),
      hash_fn_(std::move(hash_fn)),
      root_(std::make_unique<Node>()) {
    if (!hash_fn_) {
        hash_fn_ = [](std::span<const int32_t> blk) { return hash_token_block_16(blk); };
    }
    if (kv_manager_ != nullptr) {
        kv_manager_->set_full_block_evict_callback([this](int32_t blk_id) {
            on_block_evicted(blk_id);
        });
    }
}

RadixPrefixTree::~RadixPrefixTree() {
    if (kv_manager_ != nullptr) {
        kv_manager_->set_full_block_evict_callback({});
    }
    clear();
}

void RadixPrefixTree::attach_kv_manager(PagedKvManager* kv_manager) {
    if (kv_manager_ != nullptr) {
        kv_manager_->set_full_block_evict_callback({});
    }
    clear();
    kv_manager_ = kv_manager;
    if (kv_manager_ != nullptr) {
        kv_manager_->set_full_block_evict_callback([this](int32_t blk_id) {
            on_block_evicted(blk_id);
        });
    }
}

RadixPrefixTree::Node* RadixPrefixTree::find_exact_child(
    Node* parent,
    std::span<const int32_t> blk_span,
    uint64_t* collisions) const noexcept {
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint64_t     h   = hash_fn_(blk_span);
    auto it = parent->children.find(h);
    if (it == parent->children.end()) {
        return nullptr;
    }
    for (const auto& cand_ptr : it->second) {
        if (std::memcmp(cand_ptr->tokens.data(), blk_span.data(), kBs * sizeof(int32_t)) == 0) {
            return cand_ptr.get();
        }
        if (collisions != nullptr) {
            ++(*collisions);
        }
    }
    return nullptr;
}

bool RadixPrefixTree::find_exact_path(
    std::span<const int32_t> tokens,
    std::vector<Node*>& out_path) const {
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint32_t n_blocks = static_cast<uint32_t>(tokens.size() / kBs);
    if (n_blocks == 0u) {
        return false;
    }
    out_path.clear();
    out_path.reserve(n_blocks);
    Node* cur = root_.get();
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto blk_span = tokens.subspan(static_cast<size_t>(b) * kBs, kBs);
        Node* found = find_exact_child(cur, blk_span);
        if (found == nullptr) {
            return false;
        }
        out_path.push_back(found);
        cur = found;
    }
    return true;
}

PrefixMatchResult RadixPrefixTree::match_prefix(std::span<const int32_t> tokens) {
    ++stats_.match_calls;

    PrefixMatchResult res{};
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint32_t n_blocks = static_cast<uint32_t>(tokens.size() / kBs);
    if (n_blocks == 0u) {
        return res;
    }

    std::vector<Node*> matched_nodes;
    matched_nodes.reserve(n_blocks);

    Node* cur = root_.get();
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto blk_span = tokens.subspan(static_cast<size_t>(b) * kBs, kBs);
        Node* found = find_exact_child(cur, blk_span, &stats_.hash_collisions_seen);
        if (found == nullptr) {
            break;
        }

        // Guard against stale generation if full block was externally recycled
        if (kv_manager_ != nullptr && found->full_block_id >= 0 &&
            kv_manager_->full_block_generation(found->full_block_id) != found->full_gen) {
            break;
        }

        found->lru_tick = ++tick_;
        matched_nodes.push_back(found);
        res.full_block_ids.push_back(found->full_block_id);
        cur = found;
    }

    res.matched_tokens = static_cast<uint32_t>(matched_nodes.size()) * kBs;
    stats_.matched_tokens_total += res.matched_tokens;

    // Verify SWA tail validity for hybrid SWA models (ADR-0005 / WP 1.5)
    if (kv_manager_ != nullptr && kv_manager_->config().has_swa_layers() && res.matched_tokens > 0u) {
        const uint32_t swa_win   = kv_manager_->config().swa_window;
        const uint32_t first_tok = (res.matched_tokens > swa_win) ? (res.matched_tokens - swa_win) : 0u;
        const uint32_t first_blk = first_tok / kBs;

        bool all_swa_valid = true;
        std::vector<int32_t> swa_ids;
        swa_ids.reserve(matched_nodes.size() - first_blk);
        for (size_t b = first_blk; b < matched_nodes.size(); ++b) {
            const Node* node = matched_nodes[b];
            if (node->swa_block_id < 0 ||
                kv_manager_->swa_block_generation(node->swa_block_id) != node->swa_gen) {
                all_swa_valid = false;
                break;
            }
            swa_ids.push_back(node->swa_block_id);
        }

        res.swa_tail_valid = all_swa_valid;
        if (all_swa_valid) {
            res.swa_start_logical_blk = first_blk;
            res.swa_block_ids         = std::move(swa_ids);
            res.swa_recompute_start   = res.matched_tokens;
        } else {
            res.swa_recompute_start = first_blk * kBs;
        }
    }

    return res;
}

uint32_t RadixPrefixTree::peek_prefix_match_tokens(std::span<const int32_t> tokens) const noexcept {
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint32_t n_blocks = static_cast<uint32_t>(tokens.size() / kBs);
    if (n_blocks == 0u) {
        return 0u;
    }

    std::vector<const Node*> matched_nodes;
    matched_nodes.reserve(n_blocks);

    Node* cur = root_.get();
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto blk_span = tokens.subspan(static_cast<size_t>(b) * kBs, kBs);
        Node* found = find_exact_child(cur, blk_span);
        if (found == nullptr) {
            break;
        }
        if (kv_manager_ != nullptr && found->full_block_id >= 0 &&
            kv_manager_->full_block_generation(found->full_block_id) != found->full_gen) {
            break;
        }
        matched_nodes.push_back(found);
        cur = found;
    }

    const uint32_t matched_tokens = static_cast<uint32_t>(matched_nodes.size()) * kBs;
    if (matched_tokens == 0u) {
        return 0u;
    }
    if (kv_manager_ != nullptr && kv_manager_->config().has_swa_layers()) {
        const uint32_t swa_win   = kv_manager_->config().swa_window;
        const uint32_t first_tok = (matched_tokens > swa_win) ? (matched_tokens - swa_win) : 0u;
        const uint32_t first_blk = first_tok / kBs;
        for (size_t b = first_blk; b < matched_nodes.size(); ++b) {
            const Node* node = matched_nodes[b];
            if (node->swa_block_id < 0 ||
                kv_manager_->swa_block_generation(node->swa_block_id) != node->swa_gen) {
                return 0u;
            }
        }
    }
    return matched_tokens;
}

core::Status RadixPrefixTree::pin_prefix(std::span<const int32_t> tokens) {
    std::vector<Node*> path;
    if (!find_exact_path(tokens, path)) {
        return core::Status::Error(core::ErrorCode::NotFound, "pin_prefix: prefix not present in tree");
    }
    if (path.back()->pinned_leaf) {
        return core::Status::Ok();
    }

    path.back()->pinned_leaf = true;
    ++pinned_prefix_count_;
    for (Node* n : path) {
        if (n->pin_refs == 0u && kv_manager_ != nullptr) {
            if (n->full_block_id >= 0) {
                (void)kv_manager_->pin_block(n->full_block_id);
            }
            if (n->swa_block_id >= 0 &&
                kv_manager_->swa_block_generation(n->swa_block_id) == n->swa_gen) {
                (void)kv_manager_->pin_swa_block(n->swa_block_id);
            }
        }
        ++n->pin_refs;
    }
    return core::Status::Ok();
}

core::Status RadixPrefixTree::unpin_prefix(std::span<const int32_t> tokens) {
    std::vector<Node*> path;
    if (!find_exact_path(tokens, path) || !path.back()->pinned_leaf) {
        return core::Status::Ok();
    }

    path.back()->pinned_leaf = false;
    --pinned_prefix_count_;
    for (Node* n : path) {
        --n->pin_refs;
        if (n->pin_refs == 0u && kv_manager_ != nullptr) {
            if (n->full_block_id >= 0) {
                (void)kv_manager_->unpin_block(n->full_block_id);
            }
            if (n->swa_block_id >= 0 &&
                kv_manager_->swa_block_generation(n->swa_block_id) == n->swa_gen) {
                (void)kv_manager_->unpin_swa_block(n->swa_block_id);
            }
        }
    }
    return core::Status::Ok();
}

bool RadixPrefixTree::is_prefix_pinned(std::span<const int32_t> tokens) const noexcept {
    std::vector<Node*> path;
    return find_exact_path(tokens, path) && path.back()->pinned_leaf;
}

core::Status RadixPrefixTree::insert_prefix(
    std::span<const int32_t> tokens,
    std::span<const int32_t> full_block_ids,
    std::span<const int32_t> swa_block_table) {
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint32_t n_blocks = static_cast<uint32_t>(tokens.size() / kBs);
    if (n_blocks == 0u) {
        return core::Status::Ok();
    }
    if (full_block_ids.size() < n_blocks) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RadixPrefixTree::insert_prefix: full_block_ids shorter than complete token blocks");
    }

    const bool     has_swa = (kv_manager_ != nullptr && kv_manager_->config().has_swa_layers() && !swa_block_table.empty());
    const uint32_t ring    = has_swa ? kv_manager_->config().swa_ring_blocks() : 0u;
    const uint32_t swa_live_start = (has_swa && n_blocks > ring) ? (n_blocks - ring) : 0u;

    Node* cur = root_.get();
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto     blk_span = tokens.subspan(static_cast<size_t>(b) * kBs, kBs);
        const uint64_t h        = hash_fn_(blk_span);
        auto&          bucket   = cur->children[h];

        Node* found = nullptr;
        for (const auto& cand_ptr : bucket) {
            if (std::memcmp(cand_ptr->tokens.data(), blk_span.data(), kBs * sizeof(int32_t)) == 0) {
                found = cand_ptr.get();
                break;
            }
        }

        if (found != nullptr) {
            found->lru_tick = ++tick_;
            // Refresh SWA tail binding if previously missing or stale
            if (has_swa && b >= swa_live_start) {
                const int32_t swa_blk = swa_block_table[b % ring];
                if (swa_blk >= 0) {
                    const uint64_t new_gen = kv_manager_->swa_block_generation(swa_blk);
                    if (found->swa_block_id < 0 ||
                        kv_manager_->swa_block_generation(found->swa_block_id) != found->swa_gen) {
                        found->swa_block_id = swa_blk;
                        found->swa_gen      = new_gen;
                        (void)kv_manager_->mark_swa_block_cached(swa_blk);
                        if (found->pin_refs > 0u) {
                            (void)kv_manager_->pin_swa_block(swa_blk);
                        }
                    }
                }
            }
            cur = found;
            continue;
        }

        const int32_t fblk = full_block_ids[b];
        if (kv_manager_ != nullptr && fblk >= 0) {
            if (auto st = kv_manager_->mark_block_cached(fblk); !st.ok()) {
                return st;
            }
        }

        auto node           = std::make_unique<Node>();
        node->block_hash    = h;
        std::memcpy(node->tokens.data(), blk_span.data(), kBs * sizeof(int32_t));
        node->full_block_id = fblk;
        node->full_gen      = (kv_manager_ != nullptr && fblk >= 0)
                                  ? kv_manager_->full_block_generation(fblk)
                                  : 0u;
        node->lru_tick      = ++tick_;
        node->parent        = cur;

        if (has_swa && b >= swa_live_start) {
            const int32_t swa_blk = swa_block_table[b % ring];
            if (swa_blk >= 0) {
                node->swa_block_id = swa_blk;
                node->swa_gen      = kv_manager_->swa_block_generation(swa_blk);
                (void)kv_manager_->mark_swa_block_cached(swa_blk);
            }
        }

        Node* raw_ptr = node.get();
        bucket.push_back(std::move(node));
        if (fblk >= 0) {
            block_to_node_[fblk] = raw_ptr;
        }
        ++node_count_;
        cur = raw_ptr;
    }

    return core::Status::Ok();
}

void RadixPrefixTree::detach_and_unmark_subtree(
    Node* node,
    bool skip_unmark_id,
    int32_t already_evicted_id) {
    for (auto& [h, bucket] : node->children) {
        (void)h;
        for (auto& child : bucket) {
            detach_and_unmark_subtree(child.get(), skip_unmark_id, already_evicted_id);
        }
    }
    node->children.clear();

    if (node != root_.get()) {
        if (node->pinned_leaf && pinned_prefix_count_ > 0u) {
            --pinned_prefix_count_;
        }
        if (node->full_block_id >= 0) {
            auto bit = block_to_node_.find(node->full_block_id);
            if (bit != block_to_node_.end() && bit->second == node) {
                block_to_node_.erase(bit);
            }
            if (kv_manager_ != nullptr &&
                !(skip_unmark_id && node->full_block_id == already_evicted_id)) {
                (void)kv_manager_->unmark_block_cached(node->full_block_id);
            }
        }
        if (node->swa_block_id >= 0 && kv_manager_ != nullptr &&
            kv_manager_->swa_block_generation(node->swa_block_id) == node->swa_gen) {
            (void)kv_manager_->unmark_swa_block_cached(node->swa_block_id);
        }
        --node_count_;
    }
}

void RadixPrefixTree::collect_evictable_leaves(Node* node, std::vector<Node*>& out) const {
    bool has_children = false;
    for (const auto& [h, bucket] : node->children) {
        (void)h;
        has_children = true;
        for (const auto& child : bucket) {
            collect_evictable_leaves(child.get(), out);
        }
    }
    if (!has_children && node != root_.get() && node->pin_refs == 0u) {
        const bool unreferenced = (kv_manager_ == nullptr) ||
                                  (node->full_block_id < 0) ||
                                  (kv_manager_->block_ref_count(node->full_block_id) == 0u);
        if (unreferenced) {
            out.push_back(node);
        }
    }
}

void RadixPrefixTree::remove_node_from_parent(Node* node) {
    Node* parent = node->parent;
    auto  it     = parent->children.find(node->block_hash);
    auto& bucket = it->second;
    for (size_t i = 0; i < bucket.size(); ++i) {
        if (bucket[i].get() == node) {
            bucket.erase(bucket.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
    if (bucket.empty()) {
        parent->children.erase(it);
    }
}

uint32_t RadixPrefixTree::evict_lru_blocks(uint32_t count) {
    uint32_t evicted = 0u;
    std::vector<Node*> leaves;
    while (evicted < count) {
        leaves.clear();
        collect_evictable_leaves(root_.get(), leaves);
        if (leaves.empty()) {
            break;
        }
        auto victim_it = std::min_element(leaves.begin(), leaves.end(), [](const Node* a, const Node* b) {
            return a->lru_tick < b->lru_tick;
        });
        Node* victim = *victim_it;
        detach_and_unmark_subtree(victim);
        remove_node_from_parent(victim);
        ++evicted;
        ++stats_.evictions;
    }
    return evicted;
}

void RadixPrefixTree::on_block_evicted(int32_t full_block_id) {
    auto it = block_to_node_.find(full_block_id);
    if (it == block_to_node_.end()) {
        return;
    }
    Node* node = it->second;
    const size_t before = node_count_;
    detach_and_unmark_subtree(node, true, full_block_id);
    remove_node_from_parent(node);
    stats_.evictions += static_cast<uint64_t>(before - node_count_);
}

void RadixPrefixTree::clear() {
    detach_and_unmark_subtree(root_.get());
    block_to_node_.clear();
    node_count_          = 0u;
    pinned_prefix_count_ = 0u;
}

RadixTreeStats RadixPrefixTree::stats() const noexcept {
    RadixTreeStats s = stats_;
    s.cached_nodes   = node_count_;
    return s;
}

} // namespace valinor::engine::kv
