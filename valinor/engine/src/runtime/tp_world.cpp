#include "valinor/engine/runtime/tp_world.hpp"

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/log.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>

namespace valinor::engine::runtime {

namespace {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
bool probe_and_enable_p2p(const WorldConfig& config, bool enable_p2p, bool allow_cross_gen_p2p) {
    if (config.world_size <= 1 || !enable_p2p) {
        return false;
    }
    if (auto fault = core::FaultInjector::instance().check(kFaultP2pUnavailable); !fault.ok()) {
        core::log_printf(
            core::LogLevel::Warn,
            "tp_world",
            "P2P disabled by fault injection (%s); using CoherentHost fallback",
            fault.to_string().c_str());
        return false;
    }
    if (config.is_cross_gen() && !allow_cross_gen_p2p) {
        core::log_printf(
            core::LogLevel::Info,
            "tp_world",
            "cross-generation TP detected; selecting CoherentHost AllReduce transport");
        return false;
    }
    if (config.same_gpu_virtual) {
        // Virtual same-GPU ranks share a single device address space.
        return true;
    }

    for (uint32_t i = 0; i < config.world_size; ++i) {
        for (uint32_t j = 0; j < config.world_size; ++j) {
            if (i == j) {
                continue;
            }
            const int dev_i = config.ranks[i].device_id;
            const int dev_j = config.ranks[j].device_id;
            if (dev_i == dev_j) {
                continue;
            }
            int can_access = 0;
            if (hipDeviceCanAccessPeer(&can_access, dev_i, dev_j) != hipSuccess || can_access == 0) {
                return false;
            }
            auto guard = HipDeviceGuard::make(dev_i);
            if (!guard.ok()) {
                return false;
            }
            hipError_t err = hipDeviceEnablePeerAccess(dev_j, 0);
            if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) {
                return false;
            }
            if (err == hipErrorPeerAccessAlreadyEnabled) {
                (void)hipGetLastError();
            }
        }
    }
    return true;
}
#endif

} // namespace

core::Result<TpWorld> TpWorld::create(const WorldConfig& config, const TpWorldOptions& options) {
    if (auto st = config.validate(); !st.ok()) {
        return st;
    }
    if (options.max_allreduce_bytes < 256) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "TpWorldOptions::max_allreduce_bytes must be >= 256");
    }

    TpWorld world;
    world.config_  = config;
    world.options_ = options;
    world.pool_    = std::make_unique<TpWorkerPool>(config.world_size);

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (HotLoopGuard::is_active()) {
        HotLoopGuard::record_violation("TpWorld::create");
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "HotLoopGuard active: cannot construct TpWorld inside inference hot loop");
    }

    // Create 1 primary compute stream + ready/done sync events per rank (ADR-0004)
    world.streams_.reserve(config.world_size);
    world.ready_events_.reserve(config.world_size);
    world.done_events_.reserve(config.world_size);
    for (uint32_t r = 0; r < config.world_size; ++r) {
        const int dev = config.ranks[r].device_id;

        // Refresh rank arch from HIP device properties if caller left arch Unknown
        if (world.config_.ranks[r].arch == core::GpuArch::Unknown) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
                const auto parsed = parse_gcn_arch_name(prop.gcnArchName);
                world.config_.ranks[r].arch               = parsed.arch;
                world.config_.ranks[r].gfx_target_version = parsed.gfx_target_version;
                world.config_.ranks[r].is_unified         = (prop.integrated != 0) || parsed.is_unified;
                if (world.config_.ranks[r].name.empty()) {
                    world.config_.ranks[r].name = prop.name;
                }
            }
        }

        auto s = HipStream::create(dev, StreamKind::PrimaryCompute, true);
        if (!s.ok()) {
            return s.status();
        }
        auto ev_ready = HipEvent::create(dev, false);
        if (!ev_ready.ok()) {
            return ev_ready.status();
        }
        auto ev_done = HipEvent::create(dev, false);
        if (!ev_done.ok()) {
            return ev_done.status();
        }
        world.streams_.push_back(std::move(s.value()));
        world.ready_events_.push_back(std::move(ev_ready.value()));
        world.done_events_.push_back(std::move(ev_done.value()));
    }

    world.p2p_available_ = probe_and_enable_p2p(
        world.config_,
        options.enable_p2p,
        options.allow_cross_gen_p2p);

    if (config.world_size >= 2) {
        const auto aligned_slot = align_up_u64(options.max_allreduce_bytes, kDefaultVramAlignment);
        if (!aligned_slot.has_value()) {
            return core::Status::Error(core::ErrorCode::Overflow, "TpWorld staging slot alignment overflow");
        }
        world.staging_slot_bytes_ = static_cast<size_t>(*aligned_slot);

        // Pre-allocate per-rank device scratch for race-free in-place P2P AllReduce
        world.p2p_scratch_.reserve(config.world_size);
        for (uint32_t r = 0; r < config.world_size; ++r) {
            auto scratch = HipDeviceBuffer::allocate(
                world.staging_slot_bytes_,
                config.ranks[r].device_id);
            if (!scratch.ok()) {
                return scratch.status();
            }
            world.p2p_scratch_.push_back(std::move(scratch.value()));
        }

        // Pre-allocate coherent pinned host staging: N rank slots + 1 reduced output slot
        const size_t total_staging_bytes =
            world.staging_slot_bytes_ * static_cast<size_t>(config.world_size + 1u);
        auto staging = HipPinnedBuffer::allocate(total_staging_bytes);
        if (!staging.ok()) {
            return staging.status();
        }
        world.host_staging_ = std::move(staging.value());

        // Pre-allocate mapped pointer table for arbitrary N peer device pointers (q + scale tables)
        const size_t ptr_table_bytes = std::max<size_t>(
            64u,
            static_cast<size_t>(config.world_size) * 2u * sizeof(const void*));
        auto ptr_table = HipPinnedBuffer::allocate(ptr_table_bytes);
        if (!ptr_table.ok()) {
            return ptr_table.status();
        }
        world.peer_ptr_table_ = std::move(ptr_table.value());
    }
#else
    world.p2p_available_ = false;
    world.streams_.resize(config.world_size);
#endif

    return world;
}

core::Status TpWorld::parallel_for_ranks(const TpWorkerPool::RankTask& fn) {
    if (!pool_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "TpWorld is not initialized");
    }
    return pool_->parallel_for_ranks(fn);
}

core::GpuArch TpWorld::rank_arch(uint32_t rank) const noexcept {
    if (rank >= config_.ranks.size()) {
        return core::GpuArch::Unknown;
    }
    return config_.ranks[rank].arch;
}

HipStream& TpWorld::stream(uint32_t rank) {
    return streams_.at(rank);
}

const HipStream& TpWorld::stream(uint32_t rank) const {
    return streams_.at(rank);
}

AllReduceStrategy TpWorld::select_strategy(uint32_t n_tokens) const noexcept {
    return select_allreduce_strategy(
        config_,
        p2p_available_,
        n_tokens,
        options_.allow_cross_gen_p2p);
}

core::Status TpWorld::synchronize_all() {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return parallel_for_ranks([this](uint32_t r) { return streams_[r].synchronize(); });
#else
    return core::Status::Ok();
#endif
}

core::Status TpWorld::allreduce_sum_fp32(
    std::span<float* const> rank_dev_ptrs,
    size_t count,
    uint32_t n_tokens) {
    if (rank_dev_ptrs.size() != config_.world_size) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "allreduce_sum_fp32 pointer count must match world_size");
    }
    if (count == 0 || config_.world_size <= 1) {
        return core::Status::Ok();
    }
    for (float* p : rank_dev_ptrs) {
        if (p == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "allreduce_sum_fp32 received null pointer");
        }
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    bool effective_p2p = p2p_available_;
    if (effective_p2p) {
        if (auto fault = core::FaultInjector::instance().check(kFaultP2pUnavailable); !fault.ok()) {
            effective_p2p = false;
        }
    }
    const AllReduceStrategy strategy = select_allreduce_strategy(
        config_,
        effective_p2p,
        n_tokens,
        options_.allow_cross_gen_p2p);

    const bool use_p2p =
        (strategy == AllReduceStrategy::Bar1P2pDirect ||
         strategy == AllReduceStrategy::P2pMeshOrRing);

    const size_t max_chunk_elems = staging_slot_bytes_ / sizeof(float);
    if (max_chunk_elems == 0) {
        return core::Status::Error(core::ErrorCode::InternalError, "TpWorld staging buffer uninitialized");
    }

    size_t offset = 0;
    while (offset < count) {
        const size_t chunk = std::min(count - offset, max_chunk_elems);
        const size_t bytes = chunk * sizeof(float);

        if (use_p2p) {
            // Write peer pointers into coherent mapped table (no mid-loop allocations)
            auto** ptr_host = peer_ptr_table_.host_as<const float*>();
            for (uint32_t r = 0; r < config_.world_size; ++r) {
                ptr_host[r] = rank_dev_ptrs[r] + offset;
            }
            std::atomic_thread_fence(std::memory_order_release);

            // Phase 1: Every rank records partial-ready event
            if (auto st = parallel_for_ranks([this](uint32_t r) {
                    return ready_events_[r].record(streams_[r]);
                }); !st.ok()) {
                return st;
            }

            // Phase 2: Every rank waits on all peers, reduces in deterministic rank order 0..N-1 into local scratch
            auto* const* ptr_dev = peer_ptr_table_.device_as<const float* const>();
            if (auto st = parallel_for_ranks([this, ptr_dev, chunk](uint32_t r) -> core::Status {
                    for (uint32_t peer = 0; peer < config_.world_size; ++peer) {
                        if (peer != r) {
                            if (auto ws = streams_[r].wait(ready_events_[peer]); !ws.ok()) {
                                return ws;
                            }
                        }
                    }
                    if (auto ls = detail::launch_tp_allreduce_sum_f32(
                            ptr_dev,
                            config_.world_size,
                            p2p_scratch_[r].as<float>(),
                            static_cast<uint32_t>(chunk),
                            streams_[r]); !ls.ok()) {
                        return ls;
                    }
                    return done_events_[r].record(streams_[r]);
                }); !st.ok()) {
                return st;
            }

            // Phase 3: Every rank waits until ALL peers finished reading inputs, then copies local scratch back in-place
            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, offset, bytes](uint32_t r) -> core::Status {
                    for (uint32_t peer = 0; peer < config_.world_size; ++peer) {
                        if (peer != r) {
                            if (auto ws = streams_[r].wait(done_events_[peer]); !ws.ok()) {
                                return ws;
                            }
                        }
                    }
                    auto guard = HipDeviceGuard::make(config_.ranks[r].device_id);
                    if (!guard.ok()) {
                        return guard.status();
                    }
                    hipError_t err = hipMemcpyAsync(
                        rank_dev_ptrs[r] + offset,
                        p2p_scratch_[r].data(),
                        bytes,
                        hipMemcpyDeviceToDevice,
                        streams_[r].native_handle());
                    if (err != hipSuccess) {
                        return hip_error_status(err, "TpWorld::allreduce_sum_f32: hipMemcpyAsync D2D", streams_[r].device_id());
                    }
                    return core::Status::Ok();
                }); !st.ok()) {
                return st;
            }

            // Wait for reduction reads to complete before peer_ptr_table_ can be reused
            for (uint32_t r = 0; r < config_.world_size; ++r) {
                if (auto st = done_events_[r].synchronize(); !st.ok()) {
                    return st;
                }
            }
        } else {
            // CoherentHostGatherReduce / CoherentHostTwoStage chunked fallback
            auto* staging_base = host_staging_.host_as<uint8_t>();
            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, staging_base, offset, bytes](uint32_t r) -> core::Status {
                    auto guard = HipDeviceGuard::make(config_.ranks[r].device_id);
                    if (!guard.ok()) {
                        return guard.status();
                    }
                    void* dst = staging_base + static_cast<size_t>(r) * staging_slot_bytes_;
                    hipError_t err = hipMemcpyAsync(
                        dst,
                        rank_dev_ptrs[r] + offset,
                        bytes,
                        hipMemcpyDeviceToHost,
                        streams_[r].native_handle());
                    if (err != hipSuccess) {
                        return hip_error_status(err, "TpWorld::allreduce_sum_f32: hipMemcpyAsync D2H", streams_[r].device_id());
                    }
                    return streams_[r].synchronize();
                }); !st.ok()) {
                return st;
            }

            std::vector<const float*> host_ptrs(config_.world_size, nullptr);
            for (uint32_t r = 0; r < config_.world_size; ++r) {
                host_ptrs[r] = reinterpret_cast<const float*>(
                    staging_base + static_cast<size_t>(r) * staging_slot_bytes_);
            }
            auto* reduced_host = reinterpret_cast<float*>(
                staging_base + static_cast<size_t>(config_.world_size) * staging_slot_bytes_);
            cpu_allreduce_sum_fp32(host_ptrs, reduced_host, chunk);

            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, reduced_host, offset, bytes](uint32_t r) -> core::Status {
                    auto guard = HipDeviceGuard::make(config_.ranks[r].device_id);
                    if (!guard.ok()) {
                        return guard.status();
                    }
                    hipError_t err = hipMemcpyAsync(
                        rank_dev_ptrs[r] + offset,
                        reduced_host,
                        bytes,
                        hipMemcpyHostToDevice,
                        streams_[r].native_handle());
                    if (err != hipSuccess) {
                        return hip_error_status(err, "TpWorld::allreduce_sum_f32: hipMemcpyAsync H2D", streams_[r].device_id());
                    }
                    return streams_[r].synchronize();
                }); !st.ok()) {
                return st;
            }
        }

        offset += chunk;
    }

    ++stats_.calls_total;
    if (use_p2p) {
        ++stats_.calls_p2p;
    } else {
        ++stats_.calls_coherent_host;
    }
    stats_.total_elements += static_cast<uint64_t>(count);
    return core::Status::Ok();
#else
    (void)n_tokens;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status TpWorld::allreduce_sum_fp16(
    std::span<uint16_t* const> rank_dev_ptrs,
    size_t count,
    uint32_t n_tokens) {
    if (rank_dev_ptrs.size() != config_.world_size) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "allreduce_sum_fp16 pointer count must match world_size");
    }
    if (count == 0 || config_.world_size <= 1) {
        return core::Status::Ok();
    }
    for (uint16_t* p : rank_dev_ptrs) {
        if (p == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "allreduce_sum_fp16 received null pointer");
        }
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    bool effective_p2p = p2p_available_;
    if (effective_p2p) {
        if (auto fault = core::FaultInjector::instance().check(kFaultP2pUnavailable); !fault.ok()) {
            effective_p2p = false;
        }
    }
    const AllReduceStrategy strategy = select_allreduce_strategy(
        config_,
        effective_p2p,
        n_tokens,
        options_.allow_cross_gen_p2p);

    const bool use_p2p =
        (strategy == AllReduceStrategy::Bar1P2pDirect ||
         strategy == AllReduceStrategy::P2pMeshOrRing);

    const size_t max_chunk_elems = staging_slot_bytes_ / sizeof(uint16_t);
    if (max_chunk_elems == 0) {
        return core::Status::Error(core::ErrorCode::InternalError, "TpWorld staging buffer uninitialized");
    }

    size_t offset = 0;
    while (offset < count) {
        const size_t chunk = std::min(count - offset, max_chunk_elems);
        const size_t bytes = chunk * sizeof(uint16_t);

        if (use_p2p) {
            auto** ptr_host = peer_ptr_table_.host_as<const uint16_t*>();
            for (uint32_t r = 0; r < config_.world_size; ++r) {
                ptr_host[r] = rank_dev_ptrs[r] + offset;
            }
            std::atomic_thread_fence(std::memory_order_release);

            if (auto st = parallel_for_ranks([this](uint32_t r) {
                    return ready_events_[r].record(streams_[r]);
                }); !st.ok()) {
                return st;
            }

            auto* const* ptr_dev = peer_ptr_table_.device_as<const uint16_t* const>();
            if (auto st = parallel_for_ranks([this, ptr_dev, chunk](uint32_t r) -> core::Status {
                    for (uint32_t peer = 0; peer < config_.world_size; ++peer) {
                        if (peer != r) {
                            if (auto ws = streams_[r].wait(ready_events_[peer]); !ws.ok()) {
                                return ws;
                            }
                        }
                    }
                    if (auto ls = detail::launch_tp_allreduce_sum_f16(
                            ptr_dev,
                            config_.world_size,
                            p2p_scratch_[r].as<uint16_t>(),
                            static_cast<uint32_t>(chunk),
                            streams_[r]); !ls.ok()) {
                        return ls;
                    }
                    return done_events_[r].record(streams_[r]);
                }); !st.ok()) {
                return st;
            }

            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, offset, bytes](uint32_t r) -> core::Status {
                    for (uint32_t peer = 0; peer < config_.world_size; ++peer) {
                        if (peer != r) {
                            if (auto ws = streams_[r].wait(done_events_[peer]); !ws.ok()) {
                                return ws;
                            }
                        }
                    }
                    auto guard = HipDeviceGuard::make(config_.ranks[r].device_id);
                    if (!guard.ok()) {
                        return guard.status();
                    }
                    hipError_t err = hipMemcpyAsync(
                        rank_dev_ptrs[r] + offset,
                        p2p_scratch_[r].data(),
                        bytes,
                        hipMemcpyDeviceToDevice,
                        streams_[r].native_handle());
                    if (err != hipSuccess) {
                        return hip_error_status(err, "TpWorld::allreduce_sum_f32: hipMemcpyAsync D2D", streams_[r].device_id());
                    }
                    return core::Status::Ok();
                }); !st.ok()) {
                return st;
            }

            for (uint32_t r = 0; r < config_.world_size; ++r) {
                if (auto st = done_events_[r].synchronize(); !st.ok()) {
                    return st;
                }
            }
        } else {
            auto* staging_base = host_staging_.host_as<uint8_t>();
            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, staging_base, offset, bytes](uint32_t r) -> core::Status {
                    auto guard = HipDeviceGuard::make(config_.ranks[r].device_id);
                    if (!guard.ok()) {
                        return guard.status();
                    }
                    void* dst = staging_base + static_cast<size_t>(r) * staging_slot_bytes_;
                    hipError_t err = hipMemcpyAsync(
                        dst,
                        rank_dev_ptrs[r] + offset,
                        bytes,
                        hipMemcpyDeviceToHost,
                        streams_[r].native_handle());
                    if (err != hipSuccess) {
                        return hip_error_status(err, "TpWorld::allreduce_sum_f32: hipMemcpyAsync D2H", streams_[r].device_id());
                    }
                    return streams_[r].synchronize();
                }); !st.ok()) {
                return st;
            }

            std::vector<const uint16_t*> host_ptrs(config_.world_size, nullptr);
            for (uint32_t r = 0; r < config_.world_size; ++r) {
                host_ptrs[r] = reinterpret_cast<const uint16_t*>(
                    staging_base + static_cast<size_t>(r) * staging_slot_bytes_);
            }
            auto* reduced_host = reinterpret_cast<uint16_t*>(
                staging_base + static_cast<size_t>(config_.world_size) * staging_slot_bytes_);
            cpu_allreduce_sum_fp16(host_ptrs, reduced_host, chunk);

            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, reduced_host, offset, bytes](uint32_t r) -> core::Status {
                    auto guard = HipDeviceGuard::make(config_.ranks[r].device_id);
                    if (!guard.ok()) {
                        return guard.status();
                    }
                    hipError_t err = hipMemcpyAsync(
                        rank_dev_ptrs[r] + offset,
                        reduced_host,
                        bytes,
                        hipMemcpyHostToDevice,
                        streams_[r].native_handle());
                    if (err != hipSuccess) {
                        return hip_error_status(err, "TpWorld::allreduce_sum_f32: hipMemcpyAsync H2D", streams_[r].device_id());
                    }
                    return streams_[r].synchronize();
                }); !st.ok()) {
                return st;
            }
        }

        offset += chunk;
    }

    ++stats_.calls_total;
    if (use_p2p) {
        ++stats_.calls_p2p;
    } else {
        ++stats_.calls_coherent_host;
    }
    stats_.total_elements += static_cast<uint64_t>(count);
    return core::Status::Ok();
#else
    (void)n_tokens;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status TpWorld::allreduce_sum_q8(
    std::span<float* const> rank_dev_ptrs,
    size_t count,
    uint32_t n_tokens) {
    if (rank_dev_ptrs.size() != config_.world_size) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "allreduce_sum_q8 pointer count must match world_size");
    }
    if (count == 0u || config_.world_size <= 1u) {
        return core::Status::Ok();
    }
    for (float* p : rank_dev_ptrs) {
        if (p == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "allreduce_sum_q8 received null pointer");
        }
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    bool effective_p2p = p2p_available_;
    if (effective_p2p) {
        if (auto fault = core::FaultInjector::instance().check(kFaultP2pUnavailable); !fault.ok()) {
            effective_p2p = false;
        }
    }
    const AllReduceStrategy strategy = select_allreduce_strategy(
        config_,
        effective_p2p,
        n_tokens,
        options_.allow_cross_gen_p2p);

    const bool use_p2p =
        (strategy == AllReduceStrategy::Bar1P2pDirect ||
         strategy == AllReduceStrategy::P2pMeshOrRing);

    const size_t max_chunk_elems = (staging_slot_bytes_ / sizeof(float)) & ~static_cast<size_t>(kTpQ8BlockSize - 1u);
    if (max_chunk_elems == 0u) {
        return core::Status::Error(core::ErrorCode::InternalError, "TpWorld staging buffer uninitialized");
    }

    size_t offset = 0u;
    while (offset < count) {
        const size_t         chunk  = std::min(count - offset, max_chunk_elems);
        const TpQ8SlabLayout layout = compute_tp_q8_slab_layout(chunk);
        const size_t         f32_bytes = chunk * sizeof(float);

        if (use_p2p) {
            // Phase 1: Every rank quantizes its local chunk into p2p_scratch_[r] and signals ready
            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, offset, chunk, &layout](uint32_t r) -> core::Status {
                    auto* base_u8   = p2p_scratch_[r].as<uint8_t>();
                    auto* dst_q     = reinterpret_cast<int8_t*>(base_u8 + layout.quants_offset);
                    auto* dst_scale = reinterpret_cast<uint16_t*>(base_u8 + layout.scales_offset);
                    if (auto qs = detail::launch_tp_q8_quantize(
                            rank_dev_ptrs[r] + offset,
                            dst_q,
                            dst_scale,
                            static_cast<uint32_t>(chunk),
                            streams_[r]); !qs.ok()) {
                        return qs;
                    }
                    return ready_events_[r].record(streams_[r]);
                }); !st.ok()) {
                return st;
            }

            // Populate coherent mapped peer pointer tables: [0..N-1] q_ptrs, [N..2N-1] scale_ptrs
            auto** ptr_host = peer_ptr_table_.host_as<const void*>();
            for (uint32_t r = 0u; r < config_.world_size; ++r) {
                const auto* base_u8 = p2p_scratch_[r].as<uint8_t>();
                ptr_host[r]                      = base_u8 + layout.quants_offset;
                ptr_host[config_.world_size + r] = base_u8 + layout.scales_offset;
            }
            std::atomic_thread_fence(std::memory_order_release);

            const auto* const* base_dev_ptrs = peer_ptr_table_.device_as<const void* const>();
            const auto* const* q_ptrs_dev =
                reinterpret_cast<const int8_t* const*>(base_dev_ptrs);
            const auto* const* s_ptrs_dev =
                reinterpret_cast<const uint16_t* const*>(base_dev_ptrs + config_.world_size);

            // Phase 2: Every rank waits on all peers and sums dequant(r=0..N-1) deterministically directly into rank_dev_ptrs[r]
            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, q_ptrs_dev, s_ptrs_dev, offset, chunk](uint32_t r) -> core::Status {
                    for (uint32_t peer = 0u; peer < config_.world_size; ++peer) {
                        if (peer != r) {
                            if (auto ws = streams_[r].wait(ready_events_[peer]); !ws.ok()) {
                                return ws;
                            }
                        }
                    }
                    if (auto ls = detail::launch_tp_allreduce_sum_q8_to_f32(
                            q_ptrs_dev,
                            s_ptrs_dev,
                            config_.world_size,
                            rank_dev_ptrs[r] + offset,
                            static_cast<uint32_t>(chunk),
                            streams_[r]); !ls.ok()) {
                        return ls;
                    }
                    return done_events_[r].record(streams_[r]);
                }); !st.ok()) {
                return st;
            }

            // Ensure all peers finished reading p2p_scratch_ & peer_ptr_table_ before next chunk/call
            for (uint32_t r = 0u; r < config_.world_size; ++r) {
                if (auto st = done_events_[r].synchronize(); !st.ok()) {
                    return st;
                }
            }
        } else {
            // CoherentHost Q8 fallback: 3.76x less D2H PCIe traffic + exact deterministic CPU dequant-sum
            auto* staging_base = host_staging_.host_as<uint8_t>();
            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, staging_base, offset, chunk, &layout](uint32_t r) -> core::Status {
                    auto guard = HipDeviceGuard::make(config_.ranks[r].device_id);
                    if (!guard.ok()) {
                        return guard.status();
                    }
                    auto* base_u8   = p2p_scratch_[r].as<uint8_t>();
                    auto* dst_q     = reinterpret_cast<int8_t*>(base_u8 + layout.quants_offset);
                    auto* dst_scale = reinterpret_cast<uint16_t*>(base_u8 + layout.scales_offset);
                    if (auto qs = detail::launch_tp_q8_quantize(
                            rank_dev_ptrs[r] + offset,
                            dst_q,
                            dst_scale,
                            static_cast<uint32_t>(chunk),
                            streams_[r]); !qs.ok()) {
                        return qs;
                    }
                    void* dst_host = staging_base + static_cast<size_t>(r) * staging_slot_bytes_;
                    hipError_t err = hipMemcpyAsync(
                        dst_host,
                        base_u8,
                        static_cast<size_t>(layout.total_bytes),
                        hipMemcpyDeviceToHost,
                        streams_[r].native_handle());
                    if (err != hipSuccess) {
                        return hip_error_status(err, "TpWorld::allreduce_sum_f32: hipMemcpyAsync D2H", streams_[r].device_id());
                    }
                    return streams_[r].synchronize();
                }); !st.ok()) {
                return st;
            }

            std::vector<const int8_t*>   host_q_ptrs(config_.world_size, nullptr);
            std::vector<const uint16_t*> host_s_ptrs(config_.world_size, nullptr);
            for (uint32_t r = 0u; r < config_.world_size; ++r) {
                const uint8_t* slot = staging_base + static_cast<size_t>(r) * staging_slot_bytes_;
                host_q_ptrs[r] = reinterpret_cast<const int8_t*>(slot + layout.quants_offset);
                host_s_ptrs[r] = reinterpret_cast<const uint16_t*>(slot + layout.scales_offset);
            }
            auto* reduced_host = reinterpret_cast<float*>(
                staging_base + static_cast<size_t>(config_.world_size) * staging_slot_bytes_);
            cpu_allreduce_sum_q8_slabs(host_q_ptrs, host_s_ptrs, reduced_host, chunk);

            if (auto st = parallel_for_ranks([this, &rank_dev_ptrs, reduced_host, offset, f32_bytes](uint32_t r) -> core::Status {
                    auto guard = HipDeviceGuard::make(config_.ranks[r].device_id);
                    if (!guard.ok()) {
                        return guard.status();
                    }
                    hipError_t err = hipMemcpyAsync(
                        rank_dev_ptrs[r] + offset,
                        reduced_host,
                        f32_bytes,
                        hipMemcpyHostToDevice,
                        streams_[r].native_handle());
                    if (err != hipSuccess) {
                        return hip_error_status(err, "TpWorld::allreduce_sum_f32: hipMemcpyAsync H2D", streams_[r].device_id());
                    }
                    return streams_[r].synchronize();
                }); !st.ok()) {
                return st;
            }
        }

        offset += chunk;
    }

    ++stats_.calls_total;
    ++stats_.calls_q8;
    if (use_p2p) {
        ++stats_.calls_p2p;
    } else {
        ++stats_.calls_coherent_host;
    }
    stats_.total_elements += static_cast<uint64_t>(count);
    return core::Status::Ok();
#else
    (void)n_tokens;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

} // namespace valinor::engine::runtime
