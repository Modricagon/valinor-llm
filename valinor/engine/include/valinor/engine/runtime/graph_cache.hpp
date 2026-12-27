#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>

namespace valinor::engine::runtime {

struct GraphKey {
    uint32_t tag      = 0;
    uint32_t n_tokens = 0;
    uint32_t aux      = 0;

    [[nodiscard]] bool operator==(const GraphKey& other) const noexcept {
        return tag == other.tag && n_tokens == other.n_tokens && aux == other.aux;
    }
};

struct GraphKeyHash {
    [[nodiscard]] size_t operator()(const GraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint32_t v) {
            h ^= static_cast<uint64_t>(v);
            h *= 1099511628211ULL;
        };
        mix(k.tag);
        mix(k.n_tokens);
        mix(k.aux);
        return static_cast<size_t>(h);
    }
};

struct GraphCacheStats {
    uint64_t hits              = 0;
    uint64_t misses            = 0;
    uint64_t captures          = 0;
    uint64_t capture_fallbacks = 0;
    uint64_t direct_launches   = 0;
    uint64_t clears            = 0;
    size_t   cached_entries    = 0;
};

using GraphRecordFn = std::function<core::Status(HipStream&)>;

// Injectable graph capture backend (ADR-0010 Zone 1/Zone 2 separation).
class IGraphExecutable {
public:
    virtual ~IGraphExecutable() = default;
    [[nodiscard]] virtual core::Status launch(HipStream& stream) const = 0;
};

class IGraphBackend {
public:
    virtual ~IGraphBackend() = default;
    [[nodiscard]] virtual core::Result<std::unique_ptr<IGraphExecutable>> capture(
        HipStream& stream,
        const GraphRecordFn& record_fn) = 0;
};

// Default HIP backend when VALINOR_HAS_HIP == 1 (returns nullptr in CPU-only builds).
[[nodiscard]] std::unique_ptr<IGraphBackend> make_default_hip_graph_backend();

class GraphCache {
public:
    explicit GraphCache(
        bool graphs_enabled = true,
        std::unique_ptr<IGraphBackend> backend = make_default_hip_graph_backend());

    ~GraphCache() = default;

    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;
    GraphCache(GraphCache&&) noexcept = default;
    GraphCache& operator=(GraphCache&&) noexcept = default;

    [[nodiscard]] core::Status execute_or_capture(
        const GraphKey& key,
        HipStream& stream,
        const GraphRecordFn& record_fn);

    // Two-phase capture + launch for synchronized multi-GPU whole-model graphs:
    // captures & instantiates all ranks first without executing, then launches all ranks together.
    [[nodiscard]] core::Status capture_if_missing(
        const GraphKey& key,
        HipStream& stream,
        const GraphRecordFn& record_fn);

    [[nodiscard]] core::Status launch_cached(
        const GraphKey& key,
        HipStream& stream);

    void clear() noexcept;

    void set_enabled(bool enabled) noexcept { graphs_enabled_ = enabled; }
    [[nodiscard]] bool enabled() const noexcept { return graphs_enabled_; }
    [[nodiscard]] bool contains(const GraphKey& key) const noexcept {
        return entries_.find(key) != entries_.end();
    }
    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] GraphCacheStats stats() const noexcept;

private:
    bool                           graphs_enabled_ = true;
    std::unique_ptr<IGraphBackend> backend_;
    std::unordered_map<GraphKey, std::unique_ptr<IGraphExecutable>, GraphKeyHash> entries_;
    GraphCacheStats                stats_{};
};

} // namespace valinor::engine::runtime
