#include "valinor/engine/runtime/graph_cache.hpp"

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/log.hpp"

#include <utility>

namespace valinor::engine::runtime {

namespace {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
class HipGraphExecutableImpl final : public IGraphExecutable {
public:
    explicit HipGraphExecutableImpl(HipGraphExec exec) noexcept
        : exec_(std::move(exec)) {}

    core::Status launch(HipStream& stream) const override {
        return exec_.launch(stream);
    }

private:
    HipGraphExec exec_;
};

class HipGraphBackendImpl final : public IGraphBackend {
public:
    core::Result<std::unique_ptr<IGraphExecutable>> capture(
        HipStream& stream,
        const GraphRecordFn& record_fn) override {
        auto begin_st = HipGraph::begin_capture(stream);
        if (!begin_st.ok()) {
            return begin_st;
        }
        auto rec_st = record_fn(stream);
        if (!rec_st.ok()) {
            HipGraph::abort_capture(stream);
            return rec_st;
        }
        auto graph = HipGraph::end_capture(stream);
        if (!graph.ok()) {
            return graph.status();
        }
        auto exec = graph.value().instantiate();
        if (!exec.ok()) {
            return exec.status();
        }
        return std::unique_ptr<IGraphExecutable>(
            std::make_unique<HipGraphExecutableImpl>(std::move(exec.value())));
    }
};
#endif

} // namespace

std::unique_ptr<IGraphBackend> make_default_hip_graph_backend() {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return std::make_unique<HipGraphBackendImpl>();
#else
    return nullptr;
#endif
}

GraphCache::GraphCache(bool graphs_enabled, std::unique_ptr<IGraphBackend> backend)
    : graphs_enabled_(graphs_enabled),
      backend_(std::move(backend)) {}

core::Status GraphCache::execute_or_capture(
    const GraphKey& key,
    HipStream& stream,
    const GraphRecordFn& record_fn) {
    if (!record_fn) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GraphCache record_fn is empty");
    }

    if (!graphs_enabled_ || !backend_) {
        ++stats_.direct_launches;
        return record_fn(stream);
    }

    auto it = entries_.find(key);
    if (it != entries_.end()) {
        ++stats_.hits;
        return it->second->launch(stream);
    }

    ++stats_.misses;

    if (auto fault = core::FaultInjector::instance().check(kFaultGraphCaptureFail); !fault.ok()) {
        ++stats_.capture_fallbacks;
        core::log_printf(
            core::LogLevel::Warn,
            "graph_cache",
            "graph capture bypassed due to fault (%s); falling back to direct stream launch",
            fault.to_string().c_str());
        return record_fn(stream);
    }

    auto captured = backend_->capture(stream, record_fn);
    if (!captured.ok()) {
        ++stats_.capture_fallbacks;
        core::log_printf(
            core::LogLevel::Warn,
            "graph_cache",
            "graph capture failed (%s); falling back to direct stream launch",
            captured.status().to_string().c_str());
        return record_fn(stream);
    }

    auto [inserted_it, ok] = entries_.emplace(key, std::move(captured.value()));
    (void)ok;
    ++stats_.captures;
    stats_.cached_entries = entries_.size();
    return inserted_it->second->launch(stream);
}

core::Status GraphCache::capture_if_missing(
    const GraphKey& key,
    HipStream& stream,
    const GraphRecordFn& record_fn) {
    if (!record_fn) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GraphCache record_fn is empty");
    }
    if (!graphs_enabled_ || !backend_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GraphCache: graphs disabled or no backend");
    }
    if (entries_.find(key) != entries_.end()) {
        return core::Status::Ok();
    }
    ++stats_.misses;
    if (auto fault = core::FaultInjector::instance().check(kFaultGraphCaptureFail); !fault.ok()) {
        ++stats_.capture_fallbacks;
        return fault;
    }
    auto captured = backend_->capture(stream, record_fn);
    if (!captured.ok()) {
        ++stats_.capture_fallbacks;
        return captured.status();
    }
    entries_.emplace(key, std::move(captured.value()));
    ++stats_.captures;
    stats_.cached_entries = entries_.size();
    return core::Status::Ok();
}

core::Status GraphCache::launch_cached(
    const GraphKey& key,
    HipStream& stream) {
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GraphCache::launch_cached: key not found");
    }
    ++stats_.hits;
    return it->second->launch(stream);
}

void GraphCache::clear() noexcept {
    entries_.clear();
    stats_.cached_entries = 0;
    ++stats_.clears;
}

GraphCacheStats GraphCache::stats() const noexcept {
    GraphCacheStats s = stats_;
    s.cached_entries  = entries_.size();
    return s;
}

} // namespace valinor::engine::runtime
