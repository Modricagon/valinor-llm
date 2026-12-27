#include "valinor/engine/runtime/vram_allocator.hpp"

#include <cstdint>
#include <utility>

namespace valinor::engine::runtime {

namespace {

void* offset_ptr(void* base, uint64_t offset) noexcept {
    if (base == nullptr) {
        return nullptr;
    }
    return static_cast<uint8_t*>(base) + offset;
}

} // namespace

core::Result<VramArena> VramArena::create(int device_id, const VramZoneBudget& budget) {
    if (HotLoopGuard::is_active()) {
        HotLoopGuard::record_violation("VramArena::create");
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "HotLoopGuard active: cannot construct VramArena inside inference hot loop");
    }
    if (!is_power_of_two(budget.alignment)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "VramZoneBudget alignment must be power of two");
    }

    VramArena arena;
    arena.device_id_ = device_id;
    arena.budget_    = budget;

    if (budget.static_weights_bytes > 0) {
        auto buf = HipDeviceBuffer::allocate(static_cast<size_t>(budget.static_weights_bytes), device_id);
        if (!buf.ok()) {
            return buf.status();
        }
        arena.device_id_          = buf.value().device_id();
        arena.static_weights_buf_ = std::move(buf.value());
    }
    if (budget.state_and_kv_bytes > 0) {
        auto buf = HipDeviceBuffer::allocate(static_cast<size_t>(budget.state_and_kv_bytes), device_id);
        if (!buf.ok()) {
            return buf.status();
        }
        arena.device_id_        = buf.value().device_id();
        arena.state_and_kv_buf_ = std::move(buf.value());
    }
    if (budget.activation_scratch_bytes > 0) {
        auto buf = HipDeviceBuffer::allocate(static_cast<size_t>(budget.activation_scratch_bytes), device_id);
        if (!buf.ok()) {
            return buf.status();
        }
        arena.device_id_              = buf.value().device_id();
        arena.activation_scratch_buf_ = std::move(buf.value());
    }
    if (budget.dynamic_pool_bytes > 0) {
        auto buf = HipDeviceBuffer::allocate(static_cast<size_t>(budget.dynamic_pool_bytes), device_id);
        if (!buf.ok()) {
            return buf.status();
        }
        arena.device_id_        = buf.value().device_id();
        arena.dynamic_pool_buf_ = std::move(buf.value());
    }
    if (budget.kv_backing_mode == KvBackingMode::HostMappedSparse && budget.host_sparse_kv_bytes > 0) {
        auto pbuf = HipPinnedBuffer::allocate(static_cast<size_t>(budget.host_sparse_kv_bytes));
        if (!pbuf.ok()) {
            return pbuf.status();
        }
        arena.host_sparse_kv_buf_ = std::move(pbuf.value());
    }

    arena.static_weights_ledger_     = BumpLedger(budget.static_weights_bytes);
    arena.state_and_kv_ledger_       = BumpLedger(budget.state_and_kv_bytes);
    arena.activation_scratch_ledger_ = BumpLedger(budget.activation_scratch_bytes);
    arena.host_sparse_kv_ledger_     = BumpLedger(
        arena.host_sparse_kv_buf_.valid() ? budget.host_sparse_kv_bytes : 0);
    arena.dynamic_pool_ledger_       = std::make_unique<DynamicPoolLedger>(budget.dynamic_pool_bytes);
    return arena;
}

core::Result<VramSlice> VramArena::alloc_static_weight(uint64_t bytes, uint64_t align) {
    auto off = static_weights_ledger_.allocate(bytes, align);
    if (!off.ok()) {
        return off.status();
    }
    return VramSlice{
        offset_ptr(static_weights_buf_.data(), off.value()),
        off.value(),
        bytes,
        VramZoneId::StaticWeights,
    };
}

core::Result<VramSlice> VramArena::alloc_state_kv(uint64_t bytes, uint64_t align) {
    auto off = state_and_kv_ledger_.allocate(bytes, align);
    if (!off.ok()) {
        return off.status();
    }
    return VramSlice{
        offset_ptr(state_and_kv_buf_.data(), off.value()),
        off.value(),
        bytes,
        VramZoneId::StateAndKv,
    };
}

core::Result<HostMappedSlice> VramArena::alloc_host_sparse_kv(uint64_t bytes, uint64_t align) {
    if (!host_sparse_kv_buf_.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "HostMappedSparse KV backing is not enabled on this VramArena");
    }
    auto off = host_sparse_kv_ledger_.allocate(bytes, align);
    if (!off.ok()) {
        return off.status();
    }
    return HostMappedSlice{
        offset_ptr(host_sparse_kv_buf_.host_ptr(), off.value()),
        offset_ptr(host_sparse_kv_buf_.device_ptr(), off.value()),
        off.value(),
        bytes,
    };
}

core::Result<VramSlice> VramArena::reserve_decode_scratch(uint64_t bytes, uint64_t align) {
    if (decode_scratch_locked_) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "decode scratch region is locked; cannot reserve additional permanent decode buffers");
    }
    auto off = activation_scratch_ledger_.allocate(bytes, align);
    if (!off.ok()) {
        return off.status();
    }
    decode_scratch_watermark_ = activation_scratch_ledger_.used();
    return VramSlice{
        offset_ptr(activation_scratch_buf_.data(), off.value()),
        off.value(),
        bytes,
        VramZoneId::ActivationScratch,
    };
}

void VramArena::lock_decode_scratch() noexcept {
    decode_scratch_locked_    = true;
    decode_scratch_watermark_ = activation_scratch_ledger_.used();
}

core::Result<VramSlice> VramArena::alloc_prefill_scratch(uint64_t bytes, uint64_t align) {
    if (!decode_scratch_locked_) {
        lock_decode_scratch();
    }
    auto off = activation_scratch_ledger_.allocate(bytes, align);
    if (!off.ok()) {
        return off.status();
    }
    return VramSlice{
        offset_ptr(activation_scratch_buf_.data(), off.value()),
        off.value(),
        bytes,
        VramZoneId::ActivationScratch,
    };
}

core::Status VramArena::reset_prefill_scratch() {
    return activation_scratch_ledger_.reset(decode_scratch_watermark_);
}

core::Result<DynamicLease> VramArena::try_lease_dynamic(const LeaseRequest& request) {
    if (!dynamic_pool_ledger_) {
        return core::Status::Error(core::ErrorCode::OutOfMemory, "DynamicPool is not initialized");
    }
    auto alloc = dynamic_pool_ledger_->try_lease(request);
    if (!alloc.ok()) {
        return alloc.status();
    }
    const auto& a = alloc.value();
    return DynamicLease(
        dynamic_pool_ledger_.get(),
        a.id,
        a.kind,
        offset_ptr(dynamic_pool_buf_.data(), a.offset),
        a.offset,
        a.size);
}

size_t VramArena::evict_dynamic_kind(LeaseOwnerKind kind) {
    if (!dynamic_pool_ledger_) {
        return 0;
    }
    return dynamic_pool_ledger_->evict_kind(kind);
}

VramTelemetry VramArena::telemetry() const noexcept {
    VramTelemetry t{};
    t.static_weights           = static_weights_ledger_.usage();
    t.state_and_kv             = state_and_kv_ledger_.usage();
    t.activation_scratch       = activation_scratch_ledger_.usage();
    t.host_sparse_kv           = host_sparse_kv_ledger_.usage();
    t.dynamic_pool             = dynamic_pool_ledger_ ? dynamic_pool_ledger_->stats() : DynamicPoolStats{};
    t.decode_scratch_watermark = decode_scratch_watermark_;
    t.total_vram_capacity_bytes =
        t.static_weights.capacity_bytes +
        t.state_and_kv.capacity_bytes +
        t.activation_scratch.capacity_bytes +
        t.dynamic_pool.capacity_bytes;
    t.total_vram_used_bytes =
        t.static_weights.used_bytes +
        t.state_and_kv.used_bytes +
        t.activation_scratch.used_bytes +
        t.dynamic_pool.used_bytes;
    return t;
}

} // namespace valinor::engine::runtime
