#pragma once

#include "valinor/core/sha256.hpp"

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace valinor::engine::vision {

// ---------------------------------------------------------------------------
// SHA-256 Multi-Turn Vision Embedding Cache (Zone 1 Pure C++20, TSan-Clean)
//   key = SHA-256("valinor-vision-v1\0" || mmproj_fingerprint || grid_h || grid_w || raw_image_bytes)
//   Bounded LRU RAM budget (--vision-cache-ram <MiB>, default 512 MiB; 0 disables).
//   On Turn 2 referencing the same image, returns cached [n_vis_tokens, projection_dim]
//   FP16 embeddings in O(1) with 0 ms ViT compute and 0 GPU leases!
// ---------------------------------------------------------------------------

struct VisionCacheKey {
    core::Sha256Digest digest{};

    [[nodiscard]] bool operator==(const VisionCacheKey& o) const noexcept {
        return digest == o.digest;
    }
};

struct VisionCacheKeyHash {
    [[nodiscard]] size_t operator()(const VisionCacheKey& k) const noexcept;
};

[[nodiscard]] VisionCacheKey compute_vision_cache_key(
    std::span<const uint8_t> raw_image_bytes,
    std::string_view mmproj_fingerprint,
    uint32_t grid_h,
    uint32_t grid_w) noexcept;

struct CachedVisionEmbedding {
    uint32_t              n_vis_tokens   = 0u;
    uint32_t              projection_dim = 0u;
    uint32_t              grid_h         = 0u;
    uint32_t              grid_w         = 0u;
    std::vector<uint16_t> fp16_embeddings; // [n_vis_tokens * projection_dim]

    [[nodiscard]] uint64_t byte_size() const noexcept {
        return static_cast<uint64_t>(fp16_embeddings.size()) * sizeof(uint16_t);
    }
};

struct VisionCacheStats {
    uint64_t entries      = 0u;
    uint64_t used_bytes   = 0u;
    uint64_t budget_bytes = 0u;
    uint64_t hits_total   = 0u;
    uint64_t misses_total = 0u;
    uint64_t evictions    = 0u;
};

class VisionEmbeddingCache {
public:
    explicit VisionEmbeddingCache(uint64_t max_bytes = 512ull * 1024ull * 1024ull) noexcept
        : max_bytes_(max_bytes) {}

    [[nodiscard]] std::shared_ptr<const CachedVisionEmbedding> lookup(const VisionCacheKey& key);
    [[nodiscard]] bool contains(const VisionCacheKey& key) const noexcept;

    // Inserts or updates an entry, evicting LRU entries as needed to stay <= max_bytes_.
    // Returns true if stored in cache, false if disabled (budget == 0) or entry exceeds budget.
    bool insert(const VisionCacheKey& key, std::shared_ptr<const CachedVisionEmbedding> entry);

    void clear() noexcept;
    void set_budget_bytes(uint64_t max_bytes) noexcept;

    [[nodiscard]] VisionCacheStats stats() const noexcept;

private:
    struct LruNode {
        VisionCacheKey                               key{};
        std::shared_ptr<const CachedVisionEmbedding> value;
        uint64_t                                     bytes = 0u;
    };

    void evict_to_budget_locked() noexcept;

    mutable std::mutex mu_;
    uint64_t           max_bytes_    = 0u;
    uint64_t           used_bytes_   = 0u;
    uint64_t           hits_total_   = 0u;
    uint64_t           misses_total_ = 0u;
    uint64_t           evictions_    = 0u;
    std::list<LruNode> lru_;
    std::unordered_map<VisionCacheKey, std::list<LruNode>::iterator, VisionCacheKeyHash> index_;
};

} // namespace valinor::engine::vision
