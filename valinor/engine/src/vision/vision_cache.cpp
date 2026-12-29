#include "valinor/engine/vision/vision_cache.hpp"

#include <cstring>

namespace valinor::engine::vision {

size_t VisionCacheKeyHash::operator()(const VisionCacheKey& k) const noexcept {
    uint64_t h = 0u;
    std::memcpy(&h, k.digest.data(), sizeof(uint64_t));
    return static_cast<size_t>(h);
}

VisionCacheKey compute_vision_cache_key(
    std::span<const uint8_t> raw_image_bytes,
    std::string_view mmproj_fingerprint,
    uint32_t grid_h,
    uint32_t grid_w) noexcept {
    core::Sha256 sha;
    static constexpr char kDomain[] = "valinor-vision-v1";
    sha.update(kDomain, sizeof(kDomain)); // includes NUL byte
    sha.update(mmproj_fingerprint.data(), mmproj_fingerprint.size());
    const uint8_t dims_le[8] = {
        static_cast<uint8_t>(grid_h & 0xFFu),
        static_cast<uint8_t>((grid_h >> 8u) & 0xFFu),
        static_cast<uint8_t>((grid_h >> 16u) & 0xFFu),
        static_cast<uint8_t>((grid_h >> 24u) & 0xFFu),
        static_cast<uint8_t>(grid_w & 0xFFu),
        static_cast<uint8_t>((grid_w >> 8u) & 0xFFu),
        static_cast<uint8_t>((grid_w >> 16u) & 0xFFu),
        static_cast<uint8_t>((grid_w >> 24u) & 0xFFu),
    };
    sha.update(dims_le, sizeof(dims_le));
    if (!raw_image_bytes.empty()) {
        sha.update(raw_image_bytes.data(), raw_image_bytes.size());
    }
    return VisionCacheKey{sha.finalize()};
}

std::shared_ptr<const CachedVisionEmbedding> VisionEmbeddingCache::lookup(const VisionCacheKey& key) {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0u) {
        ++misses_total_;
        return nullptr;
    }
    auto it = index_.find(key);
    if (it == index_.end()) {
        ++misses_total_;
        return nullptr;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    ++hits_total_;
    return it->second->value;
}

bool VisionEmbeddingCache::contains(const VisionCacheKey& key) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return max_bytes_ > 0u && index_.find(key) != index_.end();
}

bool VisionEmbeddingCache::insert(
    const VisionCacheKey& key,
    std::shared_ptr<const CachedVisionEmbedding> entry) {
    if (!entry) {
        return false;
    }
    const uint64_t bytes = std::max<uint64_t>(1u, entry->byte_size());
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0u || bytes > max_bytes_) {
        return false;
    }
    auto it = index_.find(key);
    if (it != index_.end()) {
        used_bytes_ -= it->second->bytes;
        it->second->value = std::move(entry);
        it->second->bytes = bytes;
        used_bytes_ += bytes;
        lru_.splice(lru_.begin(), lru_, it->second);
        evict_to_budget_locked();
        return true;
    }
    lru_.push_front(LruNode{key, std::move(entry), bytes});
    index_.emplace(key, lru_.begin());
    used_bytes_ += bytes;
    evict_to_budget_locked();
    return true;
}

void VisionEmbeddingCache::evict_to_budget_locked() noexcept {
    while (used_bytes_ > max_bytes_ && !lru_.empty()) {
        const auto& tail = lru_.back();
        used_bytes_ -= tail.bytes;
        index_.erase(tail.key);
        lru_.pop_back();
        ++evictions_;
    }
}

void VisionEmbeddingCache::clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    index_.clear();
    used_bytes_ = 0u;
}

void VisionEmbeddingCache::set_budget_bytes(uint64_t max_bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    max_bytes_ = max_bytes;
    evict_to_budget_locked();
}

VisionCacheStats VisionEmbeddingCache::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return VisionCacheStats{
        static_cast<uint64_t>(lru_.size()),
        used_bytes_,
        max_bytes_,
        hits_total_,
        misses_total_,
        evictions_,
    };
}

} // namespace valinor::engine::vision
