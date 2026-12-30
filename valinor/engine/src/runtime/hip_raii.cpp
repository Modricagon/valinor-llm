#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/log.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <utility>

namespace valinor::engine::runtime {

namespace {

thread_local uint32_t g_hot_loop_depth = 0;
std::atomic<uint64_t> g_hot_loop_violations{0};

int hex_digit_value(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
core::Status hip_error_to_status(hipError_t err, std::string_view context, int device_id = -1) {
    return hip_error_status(err, context, device_id);
}

core::Result<int> resolve_device_id(int device_id) {
    if (device_id >= 0) {
        return device_id;
    }
    int cur = 0;
    hipError_t err = hipGetDevice(&cur);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipGetDevice");
    }
    return cur;
}
#endif

} // namespace

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
core::Status hip_error_status(hipError_t err, std::string_view context, int device_id) {
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    int resolved_dev = device_id;
    if (resolved_dev < 0 && context != "hipGetDevice" && context != "hipGetDeviceCount") {
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess) {
            resolved_dev = cur;
        }
    }
    core::ErrorCode code = core::ErrorCode::InternalError;
    switch (err) {
        case hipErrorMemoryAllocation:
            code = core::ErrorCode::OutOfMemory;
            break;
        case hipErrorInvalidValue:
        case hipErrorInvalidResourceHandle:
            code = core::ErrorCode::InvalidArgument;
            break;
        case hipErrorNoDevice:
        case hipErrorInvalidDevice:
        case hipErrorNoBinaryForGpu:
        case hipErrorNotSupported:
            code = core::ErrorCode::UnsupportedHardware;
            break;
        default:
            code = core::ErrorCode::InternalError;
            break;
    }
    const char* name = hipGetErrorName(err);
    const char* desc = hipGetErrorString(err);
    (void)core::emit_diagnostic(
        core::format_hip_diagnostic("engine", context, resolved_dev, name, desc));
    return core::Status::Error(
        code,
        core::format_hip_error_message(context, resolved_dev, name, desc));
}
#endif

// ---------------------------------------------------------------------------
// HotLoopGuard
// ---------------------------------------------------------------------------
HotLoopGuard::HotLoopGuard() noexcept : active_(true) {
    ++g_hot_loop_depth;
}

HotLoopGuard::~HotLoopGuard() noexcept {
    if (active_ && g_hot_loop_depth > 0) {
        --g_hot_loop_depth;
    }
}

HotLoopGuard::HotLoopGuard(HotLoopGuard&& other) noexcept
    : active_(std::exchange(other.active_, false)) {}

HotLoopGuard& HotLoopGuard::operator=(HotLoopGuard&& other) noexcept {
    if (this != &other) {
        if (active_ && g_hot_loop_depth > 0) {
            --g_hot_loop_depth;
        }
        active_ = std::exchange(other.active_, false);
    }
    return *this;
}

bool HotLoopGuard::is_active() noexcept {
    return g_hot_loop_depth > 0;
}

uint32_t HotLoopGuard::depth() noexcept {
    return g_hot_loop_depth;
}

uint64_t HotLoopGuard::violation_count() noexcept {
    return g_hot_loop_violations.load(std::memory_order_acquire);
}

void HotLoopGuard::reset_violation_count() noexcept {
    g_hot_loop_violations.store(0, std::memory_order_release);
}

void HotLoopGuard::record_violation(std::string_view operation) noexcept {
    g_hot_loop_violations.fetch_add(1, std::memory_order_acq_rel);
    core::log_printf(
        core::LogLevel::Error,
        "runtime",
        "HotLoopGuard violation: '%.*s' called inside active inference hot loop",
        static_cast<int>(operation.size()),
        operation.data());
    (void)core::log_diag_error(
        "engine",
        "runtime",
        "HotLoopGuard violation: allocation/free attempted inside active inference hot loop",
        "operation=" + std::string(operation),
        "Pre-allocate all GPU/pinned buffers inside VramArena before entering the decode/prefill hot loop.");
}

// ---------------------------------------------------------------------------
// Pure GCN arch parsing & preferred device selection (Zone 1)
// ---------------------------------------------------------------------------
ParsedGcnArch parse_gcn_arch_name(std::string_view gcn_arch_name) noexcept {
    ParsedGcnArch out{};
    const size_t colon = gcn_arch_name.find(':');
    if (colon != std::string_view::npos) {
        gcn_arch_name = gcn_arch_name.substr(0, colon);
    }
    if (gcn_arch_name.size() < 6) {
        return out;
    }
    if ((gcn_arch_name[0] != 'g' && gcn_arch_name[0] != 'G') ||
        (gcn_arch_name[1] != 'f' && gcn_arch_name[1] != 'F') ||
        (gcn_arch_name[2] != 'x' && gcn_arch_name[2] != 'X')) {
        return out;
    }

    const std::string_view tail = gcn_arch_name.substr(3);
    if (tail == "11-generic") {
        out.gfx_target_version = 110000;
        out.arch               = core::GpuArch::Gfx11;
        return out;
    }
    if (tail == "12-generic") {
        out.gfx_target_version = 120000;
        out.arch               = core::GpuArch::Gfx12;
        return out;
    }
    if (tail == "10-3-generic") {
        out.gfx_target_version = 100300;
        out.arch               = core::GpuArch::Gfx103;
        return out;
    }

    // Concrete target format: <decimal major><hex minor><hex stepping> (len >= 3)
    const size_t n = tail.size();
    const int stepping = hex_digit_value(tail[n - 1]);
    const int minor    = hex_digit_value(tail[n - 2]);
    if (minor < 0 || stepping < 0) {
        return out;
    }

    uint32_t major = 0;
    for (size_t i = 0; i < n - 2; ++i) {
        if (tail[i] < '0' || tail[i] > '9') {
            return out;
        }
        major = major * 10u + static_cast<uint32_t>(tail[i] - '0');
    }
    if (major == 0) {
        return out;
    }

    out.gfx_target_version = major * 10000u + static_cast<uint32_t>(minor) * 100u +
                             static_cast<uint32_t>(stepping);
    out.arch       = core::classify_gfx_version(out.gfx_target_version);
    out.is_unified = core::is_unified_gfx_version(out.gfx_target_version);
    return out;
}

core::Result<int> select_preferred_hip_device(std::span<const HipDeviceInfo> devices) {
    if (devices.empty()) {
        return core::Status::Error(core::ErrorCode::NotFound, "no HIP devices available");
    }

    auto score_device = [](const HipDeviceInfo& d) -> int {
        if (!d.wave32_valid || !core::is_m1_supported_gpu_arch(d.arch)) {
            return -1;
        }
        if (!d.is_integrated && !d.is_unified) {
            return (d.arch == core::GpuArch::Gfx12) ? 3 : 2;
        }
        return 1; // Unified M1-supported APU (e.g. Strix Halo gfx1151)
    };

    const HipDeviceInfo* best = nullptr;
    int best_tier = -1;
    for (const auto& d : devices) {
        const int tier = score_device(d);
        if (tier < 0) {
            continue;
        }
        if (best == nullptr ||
            tier > best_tier ||
            (tier == best_tier && d.vram_total_bytes > best->vram_total_bytes)) {
            best      = &d;
            best_tier = tier;
        }
    }

    if (best == nullptr) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedHardware,
            "no Wave32 M1-supported (gfx11/gfx12) HIP device found");
    }
    return best->device_id;
}

core::Result<std::vector<HipDeviceInfo>> query_hip_device_info() {
    if (auto fault = core::FaultInjector::instance().check(kFaultHipDeviceInitFail); !fault.ok()) {
        return fault;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipGetDeviceCount");
    }
    if (count < 0) {
        return core::Status::Error(core::ErrorCode::InternalError, "negative HIP device count");
    }

    std::vector<HipDeviceInfo> out;
    out.reserve(static_cast<size_t>(count));

    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        err = hipGetDeviceProperties(&prop, i);
        if (err != hipSuccess) {
            return hip_error_to_status(err, "hipGetDeviceProperties", i);
        }

        HipDeviceInfo info{};
        info.device_id             = i;
        info.name                  = prop.name;
        info.gcn_arch_name         = prop.gcnArchName;
        const auto parsed          = parse_gcn_arch_name(info.gcn_arch_name);
        info.gfx_target_version    = parsed.gfx_target_version;
        info.arch                  = parsed.arch;
        info.vram_total_bytes      = static_cast<uint64_t>(prop.totalGlobalMem);
        info.is_integrated         = (prop.integrated != 0);
        info.is_unified            = info.is_integrated || parsed.is_unified;
        info.warp_size             = prop.warpSize;
        info.wave32_valid          = (prop.warpSize == 32);
        info.multi_processor_count = prop.multiProcessorCount;
        info.max_threads_per_block = prop.maxThreadsPerBlock;

        char bus_buf[32] = {};
        std::snprintf(
            bus_buf,
            sizeof(bus_buf),
            "%04x:%02x:%02x.0",
            static_cast<unsigned int>(prop.pciDomainID),
            static_cast<unsigned int>(prop.pciBusID),
            static_cast<unsigned int>(prop.pciDeviceID));
        info.pci_bus_id = bus_buf;

        if (auto guard = HipDeviceGuard::make(i); guard.ok()) {
            size_t free_b  = 0;
            size_t total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
                info.vram_free_bytes = static_cast<uint64_t>(free_b);
                if (total_b > 0) {
                    info.vram_total_bytes = static_cast<uint64_t>(total_b);
                }
            }
        }
        out.push_back(std::move(info));
    }
    return out;
#else
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "HIP runtime disabled (built with VALINOR_ENABLE_HIP=OFF)");
#endif
}

// ---------------------------------------------------------------------------
// HipDeviceGuard
// ---------------------------------------------------------------------------
HipDeviceGuard::~HipDeviceGuard() noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (active_ && prev_device_ >= 0 && prev_device_ != target_device_) {
        (void)hipSetDevice(prev_device_);
    }
#endif
}

HipDeviceGuard::HipDeviceGuard(HipDeviceGuard&& other) noexcept
    : prev_device_(std::exchange(other.prev_device_, -1)),
      target_device_(std::exchange(other.target_device_, -1)),
      active_(std::exchange(other.active_, false)) {}

HipDeviceGuard& HipDeviceGuard::operator=(HipDeviceGuard&& other) noexcept {
    if (this != &other) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        if (active_ && prev_device_ >= 0 && prev_device_ != target_device_) {
            (void)hipSetDevice(prev_device_);
        }
#endif
        prev_device_   = std::exchange(other.prev_device_, -1);
        target_device_ = std::exchange(other.target_device_, -1);
        active_        = std::exchange(other.active_, false);
    }
    return *this;
}

core::Result<HipDeviceGuard> HipDeviceGuard::make(int device_id) {
    if (device_id < 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "device_id must be >= 0");
    }
    if (auto fault = core::FaultInjector::instance().check(kFaultHipDeviceInitFail); !fault.ok()) {
        return fault;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    int prev = -1;
    if (hipGetDevice(&prev) != hipSuccess) {
        prev = -1;
    }
    if (prev != device_id) {
        hipError_t err = hipSetDevice(device_id);
        if (err != hipSuccess) {
            return hip_error_to_status(err, "hipSetDevice", device_id);
        }
    }
    HipDeviceGuard g;
    g.prev_device_   = prev;
    g.target_device_ = device_id;
    g.active_        = true;
    return g;
#else
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "HIP runtime disabled");
#endif
}

// ---------------------------------------------------------------------------
// HipStream
// ---------------------------------------------------------------------------
HipStream::~HipStream() noexcept {
    reset();
}

HipStream::HipStream(HipStream&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      device_id_(std::exchange(other.device_id_, -1)),
      kind_(other.kind_) {}

HipStream& HipStream::operator=(HipStream&& other) noexcept {
    if (this != &other) {
        reset();
        handle_    = std::exchange(other.handle_, nullptr);
        device_id_ = std::exchange(other.device_id_, -1);
        kind_      = other.kind_;
    }
    return *this;
}

void HipStream::reset() noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (handle_ != nullptr) {
        if (device_id_ >= 0) {
            auto guard = HipDeviceGuard::make(device_id_);
            (void)guard;
            (void)hipStreamDestroy(handle_);
        } else {
            (void)hipStreamDestroy(handle_);
        }
        handle_    = nullptr;
        device_id_ = -1;
    }
#else
    handle_    = nullptr;
    device_id_ = -1;
#endif
}

core::Result<HipStream> HipStream::create(int device_id, StreamKind kind, bool non_blocking) {
    if (auto fault = core::FaultInjector::instance().check(kFaultHipDeviceInitFail); !fault.ok()) {
        return fault;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto dev = resolve_device_id(device_id);
    if (!dev.ok()) {
        return dev.status();
    }
    auto guard = HipDeviceGuard::make(dev.value());
    if (!guard.ok()) {
        return guard.status();
    }

    HipStream s;
    const unsigned int flags = non_blocking ? hipStreamNonBlocking : hipStreamDefault;
    hipError_t err = hipStreamCreateWithFlags(&s.handle_, flags);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipStreamCreateWithFlags", dev.value());
    }
    s.device_id_ = dev.value();
    s.kind_      = kind;
    return s;
#else
    (void)device_id;
    (void)kind;
    (void)non_blocking;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipStream::synchronize() const {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cannot synchronize null HipStream");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    return hip_error_to_status(hipStreamSynchronize(handle_), "hipStreamSynchronize", device_id_);
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Result<bool> HipStream::query_complete() const {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cannot query null HipStream");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    hipError_t err = hipStreamQuery(handle_);
    if (err == hipSuccess) {
        return true;
    }
    if (err == hipErrorNotReady) {
        return false;
    }
    return hip_error_to_status(err, "hipStreamQuery", device_id_);
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

void HipStream::flush() const noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (handle_ != nullptr) {
        (void)hipStreamQuery(handle_);
    }
#endif
}

core::Status HipStream::record(HipEvent& event) const {
    return event.record(*this);
}

core::Status HipStream::wait(const HipEvent& event) const {
    if (!valid() || !event.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid HipStream or HipEvent in wait()");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    return hip_error_to_status(
        hipStreamWaitEvent(handle_, event.native_handle(), 0),
        "hipStreamWaitEvent",
        device_id_);
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

// ---------------------------------------------------------------------------
// HipEvent
// ---------------------------------------------------------------------------
HipEvent::~HipEvent() noexcept {
    reset();
}

HipEvent::HipEvent(HipEvent&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      device_id_(std::exchange(other.device_id_, -1)),
      timing_enabled_(std::exchange(other.timing_enabled_, false)) {}

HipEvent& HipEvent::operator=(HipEvent&& other) noexcept {
    if (this != &other) {
        reset();
        handle_         = std::exchange(other.handle_, nullptr);
        device_id_      = std::exchange(other.device_id_, -1);
        timing_enabled_ = std::exchange(other.timing_enabled_, false);
    }
    return *this;
}

void HipEvent::reset() noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (handle_ != nullptr) {
        if (device_id_ >= 0) {
            auto guard = HipDeviceGuard::make(device_id_);
            (void)guard;
            (void)hipEventDestroy(handle_);
        } else {
            (void)hipEventDestroy(handle_);
        }
        handle_         = nullptr;
        device_id_      = -1;
        timing_enabled_ = false;
    }
#else
    handle_         = nullptr;
    device_id_      = -1;
    timing_enabled_ = false;
#endif
}

core::Result<HipEvent> HipEvent::create(int device_id, bool enable_timing) {
    if (auto fault = core::FaultInjector::instance().check(kFaultHipDeviceInitFail); !fault.ok()) {
        return fault;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto dev = resolve_device_id(device_id);
    if (!dev.ok()) {
        return dev.status();
    }
    auto guard = HipDeviceGuard::make(dev.value());
    if (!guard.ok()) {
        return guard.status();
    }

    HipEvent ev;
    const unsigned int flags = enable_timing ? hipEventDefault : hipEventDisableTiming;
    hipError_t err = hipEventCreateWithFlags(&ev.handle_, flags);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipEventCreateWithFlags");
    }
    ev.device_id_      = dev.value();
    ev.timing_enabled_ = enable_timing;
    return ev;
#else
    (void)device_id;
    (void)enable_timing;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipEvent::record(const HipStream& stream) {
    if (!valid() || !stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid HipEvent or HipStream in record()");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    return hip_error_to_status(hipEventRecord(handle_, stream.native_handle()), "hipEventRecord");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipEvent::synchronize() const {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cannot synchronize null HipEvent");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return hip_error_to_status(hipEventSynchronize(handle_), "hipEventSynchronize");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Result<bool> HipEvent::query_complete() const {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cannot query null HipEvent");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    hipError_t err = hipEventQuery(handle_);
    if (err == hipSuccess) {
        return true;
    }
    if (err == hipErrorNotReady) {
        return false;
    }
    return hip_error_to_status(err, "hipEventQuery");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Result<float> HipEvent::elapsed_ms(const HipEvent& start, const HipEvent& end) {
    if (!start.valid() || !end.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "elapsed_ms requires valid events");
    }
    if (!start.timing_enabled() || !end.timing_enabled()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "elapsed_ms requires timing-enabled events");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    float ms = 0.0f;
    hipError_t err = hipEventElapsedTime(&ms, start.handle_, end.handle_);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipEventElapsedTime");
    }
    return ms;
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

// ---------------------------------------------------------------------------
// HipDeviceBuffer
// ---------------------------------------------------------------------------
HipDeviceBuffer::~HipDeviceBuffer() noexcept {
    if (ptr_ != nullptr) {
        if (HotLoopGuard::is_active()) {
            HotLoopGuard::record_violation("HipDeviceBuffer::~HipDeviceBuffer");
        }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        if (device_id_ >= 0) {
            auto guard = HipDeviceGuard::make(device_id_);
            (void)guard;
            (void)hipFree(ptr_);
        } else {
            (void)hipFree(ptr_);
        }
#endif
        ptr_        = nullptr;
        size_bytes_ = 0;
        device_id_  = -1;
    }
}

HipDeviceBuffer::HipDeviceBuffer(HipDeviceBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)),
      size_bytes_(std::exchange(other.size_bytes_, 0)),
      device_id_(std::exchange(other.device_id_, -1)) {}

HipDeviceBuffer& HipDeviceBuffer::operator=(HipDeviceBuffer&& other) noexcept {
    if (this != &other) {
        if (ptr_ != nullptr) {
            if (HotLoopGuard::is_active()) {
                HotLoopGuard::record_violation("HipDeviceBuffer::operator=");
            }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
            if (device_id_ >= 0) {
                auto guard = HipDeviceGuard::make(device_id_);
                (void)guard;
                (void)hipFree(ptr_);
            } else {
                (void)hipFree(ptr_);
            }
#endif
        }
        ptr_        = std::exchange(other.ptr_, nullptr);
        size_bytes_ = std::exchange(other.size_bytes_, 0);
        device_id_  = std::exchange(other.device_id_, -1);
    }
    return *this;
}

core::Result<HipDeviceBuffer> HipDeviceBuffer::allocate(size_t size_bytes, int device_id, bool uncached) {
    if (HotLoopGuard::is_active()) {
        HotLoopGuard::record_violation("HipDeviceBuffer::allocate");
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "HotLoopGuard active: mid-loop hipMalloc is forbidden");
    }
    if (size_bytes == 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cannot allocate 0-byte HipDeviceBuffer");
    }
    if (auto fault = core::FaultInjector::instance().check(kFaultHipOom); !fault.ok()) {
        return fault;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto dev = resolve_device_id(device_id);
    if (!dev.ok()) {
        return dev.status();
    }
    auto guard = HipDeviceGuard::make(dev.value());
    if (!guard.ok()) {
        return guard.status();
    }

    HipDeviceBuffer buf;
    hipError_t err = hipSuccess;
#if defined(hipDeviceMallocUncached)
    if (uncached) {
        err = hipExtMallocWithFlags(&buf.ptr_, size_bytes, hipDeviceMallocUncached);
    } else {
        err = hipMalloc(&buf.ptr_, size_bytes);
    }
#else
    (void)uncached;
    err = hipMalloc(&buf.ptr_, size_bytes);
#endif
    if (err != hipSuccess) {
        return hip_error_to_status(err, uncached ? "hipExtMallocWithFlags" : "hipMalloc", dev.value());
    }
    buf.size_bytes_ = size_bytes;
    buf.device_id_  = dev.value();
    return buf;
#else
    (void)device_id;
    (void)uncached;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipDeviceBuffer::free() {
    if (ptr_ == nullptr) {
        return core::Status::Ok();
    }
    if (HotLoopGuard::is_active()) {
        HotLoopGuard::record_violation("HipDeviceBuffer::free");
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "HotLoopGuard active: mid-loop hipFree is forbidden");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    hipError_t err = hipFree(ptr_);
    ptr_           = nullptr;
    size_bytes_    = 0;
    device_id_     = -1;
    return hip_error_to_status(err, "hipFree");
#else
    ptr_        = nullptr;
    size_bytes_ = 0;
    device_id_  = -1;
    return core::Status::Ok();
#endif
}

core::Status HipDeviceBuffer::copy_from_host(const void* src, size_t bytes, size_t dst_offset) {
    if (bytes == 0) {
        return core::Status::Ok();
    }
    if (!valid() || src == nullptr || dst_offset > size_bytes_ || bytes > size_bytes_ - dst_offset) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "copy_from_host out of bounds or invalid");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    auto* dst = static_cast<uint8_t*>(ptr_) + dst_offset;
    return hip_error_to_status(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipDeviceBuffer::copy_to_host(void* dst, size_t bytes, size_t src_offset) const {
    if (bytes == 0) {
        return core::Status::Ok();
    }
    if (!valid() || dst == nullptr || src_offset > size_bytes_ || bytes > size_bytes_ - src_offset) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "copy_to_host out of bounds or invalid");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* src = static_cast<const uint8_t*>(ptr_) + src_offset;
    return hip_error_to_status(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "hipMemcpy D2H");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipDeviceBuffer::copy_from_host_async(
    const void* src,
    size_t bytes,
    const HipStream& stream,
    size_t dst_offset) {
    if (bytes == 0) {
        return core::Status::Ok();
    }
    if (!valid() || !stream.valid() || src == nullptr ||
        dst_offset > size_bytes_ || bytes > size_bytes_ - dst_offset) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "copy_from_host_async invalid");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    auto* dst = static_cast<uint8_t*>(ptr_) + dst_offset;
    return hip_error_to_status(
        hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream.native_handle()),
        "hipMemcpyAsync H2D");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipDeviceBuffer::copy_to_host_async(
    void* dst,
    size_t bytes,
    const HipStream& stream,
    size_t src_offset) const {
    if (bytes == 0) {
        return core::Status::Ok();
    }
    if (!valid() || !stream.valid() || dst == nullptr ||
        src_offset > size_bytes_ || bytes > size_bytes_ - src_offset) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "copy_to_host_async invalid");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* src = static_cast<const uint8_t*>(ptr_) + src_offset;
    return hip_error_to_status(
        hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream.native_handle()),
        "hipMemcpyAsync D2H");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipDeviceBuffer::copy_from_device_async(
    const void* src_dev,
    size_t bytes,
    const HipStream& stream,
    size_t dst_offset) {
    if (bytes == 0) {
        return core::Status::Ok();
    }
    if (!valid() || !stream.valid() || src_dev == nullptr ||
        dst_offset > size_bytes_ || bytes > size_bytes_ - dst_offset) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "copy_from_device_async invalid");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    auto* dst = static_cast<uint8_t*>(ptr_) + dst_offset;
    return hip_error_to_status(
        hipMemcpyAsync(dst, src_dev, bytes, hipMemcpyDeviceToDevice, stream.native_handle()),
        "hipMemcpyAsync D2D");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipDeviceBuffer::memset_async(
    int value,
    size_t bytes,
    const HipStream& stream,
    size_t dst_offset) {
    if (bytes == 0) {
        return core::Status::Ok();
    }
    if (!valid() || !stream.valid() ||
        dst_offset > size_bytes_ || bytes > size_bytes_ - dst_offset) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "memset_async invalid");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    auto* dst = static_cast<uint8_t*>(ptr_) + dst_offset;
    return hip_error_to_status(
        hipMemsetAsync(dst, value, bytes, stream.native_handle()),
        "hipMemsetAsync");
#else
    (void)value;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

// ---------------------------------------------------------------------------
// HipPinnedBuffer
// ---------------------------------------------------------------------------
HipPinnedBuffer::~HipPinnedBuffer() noexcept {
    if (host_ptr_ != nullptr) {
        if (HotLoopGuard::is_active()) {
            HotLoopGuard::record_violation("HipPinnedBuffer::~HipPinnedBuffer");
        }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        (void)hipHostFree(host_ptr_);
#endif
        host_ptr_   = nullptr;
        device_ptr_ = nullptr;
        size_bytes_ = 0;
    }
}

HipPinnedBuffer::HipPinnedBuffer(HipPinnedBuffer&& other) noexcept
    : host_ptr_(std::exchange(other.host_ptr_, nullptr)),
      device_ptr_(std::exchange(other.device_ptr_, nullptr)),
      size_bytes_(std::exchange(other.size_bytes_, 0)) {}

HipPinnedBuffer& HipPinnedBuffer::operator=(HipPinnedBuffer&& other) noexcept {
    if (this != &other) {
        if (host_ptr_ != nullptr) {
            if (HotLoopGuard::is_active()) {
                HotLoopGuard::record_violation("HipPinnedBuffer::operator=");
            }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
            (void)hipHostFree(host_ptr_);
#endif
        }
        host_ptr_   = std::exchange(other.host_ptr_, nullptr);
        device_ptr_ = std::exchange(other.device_ptr_, nullptr);
        size_bytes_ = std::exchange(other.size_bytes_, 0);
    }
    return *this;
}

core::Result<HipPinnedBuffer> HipPinnedBuffer::allocate(size_t size_bytes, unsigned int flags) {
    if (HotLoopGuard::is_active()) {
        HotLoopGuard::record_violation("HipPinnedBuffer::allocate");
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "HotLoopGuard active: mid-loop hipHostMalloc is forbidden");
    }
    if (size_bytes == 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cannot allocate 0-byte HipPinnedBuffer");
    }
    if (auto fault = core::FaultInjector::instance().check(kFaultHipPinnedOom); !fault.ok()) {
        return fault;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    HipPinnedBuffer buf;
    hipError_t err = hipHostMalloc(&buf.host_ptr_, size_bytes, flags);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipHostMalloc");
    }
    err = hipHostGetDevicePointer(&buf.device_ptr_, buf.host_ptr_, 0);
    if (err != hipSuccess) {
        (void)hipHostFree(buf.host_ptr_);
        buf.host_ptr_ = nullptr;
        return hip_error_to_status(err, "hipHostGetDevicePointer");
    }
    buf.size_bytes_ = size_bytes;
    return buf;
#else
    (void)flags;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Status HipPinnedBuffer::free() {
    if (host_ptr_ == nullptr) {
        return core::Status::Ok();
    }
    if (HotLoopGuard::is_active()) {
        HotLoopGuard::record_violation("HipPinnedBuffer::free");
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "HotLoopGuard active: mid-loop hipHostFree is forbidden");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    hipError_t err = hipHostFree(host_ptr_);
    host_ptr_      = nullptr;
    device_ptr_    = nullptr;
    size_bytes_    = 0;
    return hip_error_to_status(err, "hipHostFree");
#else
    host_ptr_   = nullptr;
    device_ptr_ = nullptr;
    size_bytes_ = 0;
    return core::Status::Ok();
#endif
}

// ---------------------------------------------------------------------------
// HipGraphExec & HipGraph
// ---------------------------------------------------------------------------
HipGraphExec::~HipGraphExec() noexcept {
    reset();
}

HipGraphExec::HipGraphExec(HipGraphExec&& other) noexcept
    : exec_(std::exchange(other.exec_, nullptr)),
      device_id_(std::exchange(other.device_id_, -1)) {}

HipGraphExec& HipGraphExec::operator=(HipGraphExec&& other) noexcept {
    if (this != &other) {
        reset();
        exec_      = std::exchange(other.exec_, nullptr);
        device_id_ = std::exchange(other.device_id_, -1);
    }
    return *this;
}

void HipGraphExec::reset() noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (exec_ != nullptr) {
        if (device_id_ >= 0) {
            auto guard = HipDeviceGuard::make(device_id_);
            (void)guard;
            (void)hipGraphExecDestroy(exec_);
        } else {
            (void)hipGraphExecDestroy(exec_);
        }
        exec_      = nullptr;
        device_id_ = -1;
    }
#else
    exec_      = nullptr;
    device_id_ = -1;
#endif
}

core::Status HipGraphExec::launch(const HipStream& stream) const {
    if (!valid() || !stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid HipGraphExec or HipStream");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    return hip_error_to_status(hipGraphLaunch(exec_, stream.native_handle()), "hipGraphLaunch", stream.device_id());
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

HipGraph::~HipGraph() noexcept {
    reset();
}

HipGraph::HipGraph(HipGraph&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)),
      device_id_(std::exchange(other.device_id_, -1)) {}

HipGraph& HipGraph::operator=(HipGraph&& other) noexcept {
    if (this != &other) {
        reset();
        graph_     = std::exchange(other.graph_, nullptr);
        device_id_ = std::exchange(other.device_id_, -1);
    }
    return *this;
}

void HipGraph::reset() noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (graph_ != nullptr) {
        if (device_id_ >= 0) {
            auto guard = HipDeviceGuard::make(device_id_);
            (void)guard;
            (void)hipGraphDestroy(graph_);
        } else {
            (void)hipGraphDestroy(graph_);
        }
        graph_     = nullptr;
        device_id_ = -1;
    }
#else
    graph_     = nullptr;
    device_id_ = -1;
#endif
}

core::Status HipGraph::begin_capture(const HipStream& stream) {
    if (auto fault = core::FaultInjector::instance().check(kFaultGraphCaptureFail); !fault.ok()) {
        return fault;
    }
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "begin_capture requires valid HipStream");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    return hip_error_to_status(
        hipStreamBeginCapture(stream.native_handle(), hipStreamCaptureModeThreadLocal),
        "hipStreamBeginCapture");
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Result<HipGraph> HipGraph::end_capture(const HipStream& stream) {
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "end_capture requires valid HipStream");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    HipGraph g;
    hipError_t err = hipStreamEndCapture(stream.native_handle(), &g.graph_);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipStreamEndCapture");
    }
    if (g.graph_ == nullptr) {
        return core::Status::Error(core::ErrorCode::InternalError, "hipStreamEndCapture produced null graph");
    }
    g.device_id_ = stream.device_id();
    return g;
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

void HipGraph::abort_capture(const HipStream& stream) noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return;
    }
    auto guard = HipDeviceGuard::make(stream.device_id());
    (void)guard;
    hipGraph_t partial = nullptr;
    if (hipStreamEndCapture(stream.native_handle(), &partial) == hipSuccess && partial != nullptr) {
        (void)hipGraphDestroy(partial);
    }
#else
    (void)stream;
#endif
}

core::Result<HipGraphExec> HipGraph::instantiate() const {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cannot instantiate null HipGraph");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    HipGraphExec exec;
    hipError_t err = hipGraphInstantiate(&exec.exec_, graph_, nullptr, nullptr, 0);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipGraphInstantiate");
    }
    exec.device_id_ = device_id_;
    return exec;
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Result<size_t> HipGraph::node_count() const {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cannot inspect null HipGraph");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    size_t count = 0;
    hipError_t err = hipGraphGetNodes(graph_, nullptr, &count);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipGraphGetNodes");
    }
    return count;
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

// ---------------------------------------------------------------------------
// HipFunction & HipModule
// ---------------------------------------------------------------------------
core::Status HipFunction::launch(
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t block_y, uint32_t block_z,
    uint32_t shared_mem_bytes,
    const HipStream& stream,
    void** kernel_params,
    void** extra) const {
    if (!valid() || !stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid HipFunction or HipStream");
    }
    if (grid_x == 0 || grid_y == 0 || grid_z == 0 ||
        block_x == 0 || block_y == 0 || block_z == 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch grid/block dimensions must be > 0");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    return hip_error_to_status(
        hipModuleLaunchKernel(
            fn_,
            grid_x, grid_y, grid_z,
            block_x, block_y, block_z,
            shared_mem_bytes,
            stream.native_handle(),
            kernel_params,
            extra),
        "hipModuleLaunchKernel",
        stream.device_id());
#else
    (void)shared_mem_bytes;
    (void)kernel_params;
    (void)extra;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

HipModule::~HipModule() noexcept {
    reset();
}

HipModule::HipModule(HipModule&& other) noexcept
    : module_(std::exchange(other.module_, nullptr)),
      device_id_(std::exchange(other.device_id_, -1)) {}

HipModule& HipModule::operator=(HipModule&& other) noexcept {
    if (this != &other) {
        reset();
        module_    = std::exchange(other.module_, nullptr);
        device_id_ = std::exchange(other.device_id_, -1);
    }
    return *this;
}

void HipModule::reset() noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (module_ != nullptr) {
        if (device_id_ >= 0) {
            auto guard = HipDeviceGuard::make(device_id_);
            (void)guard;
            (void)hipModuleUnload(module_);
        } else {
            (void)hipModuleUnload(module_);
        }
        module_    = nullptr;
        device_id_ = -1;
    }
#else
    module_    = nullptr;
    device_id_ = -1;
#endif
}

core::Result<HipModule> HipModule::load_data(const void* image, size_t image_bytes, int device_id) {
    if (auto fault = core::FaultInjector::instance().check(kFaultModuleLoadFail); !fault.ok()) {
        return fault;
    }
    if (image == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "HipModule::load_data image is null");
    }
    (void)image_bytes;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto dev = resolve_device_id(device_id);
    if (!dev.ok()) {
        return dev.status();
    }
    auto guard = HipDeviceGuard::make(dev.value());
    if (!guard.ok()) {
        return guard.status();
    }

    HipModule mod;
    hipError_t err = hipModuleLoadData(&mod.module_, image);
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipModuleLoadData");
    }
    mod.device_id_ = dev.value();
    return mod;
#else
    (void)device_id;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Result<HipModule> HipModule::load_file(const std::filesystem::path& path, int device_id) {
    if (auto fault = core::FaultInjector::instance().check(kFaultModuleLoadFail); !fault.ok()) {
        return fault;
    }
    if (path.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "HipModule::load_file path is empty");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto dev = resolve_device_id(device_id);
    if (!dev.ok()) {
        return dev.status();
    }
    auto guard = HipDeviceGuard::make(dev.value());
    if (!guard.ok()) {
        return guard.status();
    }

    HipModule mod;
    const std::string path_str = path.string();
    hipError_t err = hipModuleLoad(&mod.module_, path_str.c_str());
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipModuleLoad");
    }
    mod.device_id_ = dev.value();
    return mod;
#else
    (void)device_id;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

core::Result<HipFunction> HipModule::get_function(const std::string& kernel_name) const {
    if (!valid() || kernel_name.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid HipModule or empty kernel_name");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    HipFunction fn;
    hipError_t err = hipModuleGetFunction(&fn.fn_, module_, kernel_name.c_str());
    if (err != hipSuccess) {
        return hip_error_to_status(err, "hipModuleGetFunction");
    }
    fn.device_id_ = device_id_;
    fn.name_      = kernel_name;
    return fn;
#else
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP runtime disabled");
#endif
}

// ---------------------------------------------------------------------------
// CoherentMailboxBuffer & StepParamsBuffer
// ---------------------------------------------------------------------------
core::Result<CoherentMailboxBuffer> CoherentMailboxBuffer::create() {
    auto pinned = HipPinnedBuffer::allocate(sizeof(CoherentMailbox), kCoherentPinnedMallocFlags);
    if (!pinned.ok()) {
        return pinned.status();
    }
    CoherentMailboxBuffer out;
    out.buf_ = std::move(pinned.value());
    std::memset(out.buf_.host_ptr(), 0, sizeof(CoherentMailbox));
    out.host_ptr()->next_anchor_id = -1;
    return out;
}

core::Status CoherentMailboxBuffer::wait_for_seq(
    uint64_t target_seq,
    std::chrono::milliseconds timeout,
    const HipStream* flush_stream) const noexcept {
    if (flush_stream != nullptr) {
        flush_stream->flush();
    }
    return mailbox_wait_for_seq(host_ptr(), target_seq, timeout);
}

core::Result<StepParamsBuffer> StepParamsBuffer::create(
    int device_id,
    bool allocate_static_device_copy) {
    auto pinned = HipPinnedBuffer::allocate(sizeof(StepParams));
    if (!pinned.ok()) {
        return pinned.status();
    }
    StepParamsBuffer out;
    out.pinned_ = std::move(pinned.value());
    *out.pinned_.host_as<StepParams>() = StepParams{};

    if (allocate_static_device_copy) {
        auto dev = HipDeviceBuffer::allocate(sizeof(StepParams), device_id);
        if (!dev.ok()) {
            return dev.status();
        }
        out.device_ = std::move(dev.value());
    }
    return out;
}

core::Status StepParamsBuffer::upload_async(const HipStream& stream) {
    if (!pinned_.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "StepParamsBuffer not initialized");
    }
    if (!device_.valid()) {
        return core::Status::Ok();
    }
    return device_.copy_from_host_async(pinned_.host_ptr(), sizeof(StepParams), stream, 0);
}

core::Result<BatchDecodeMailboxBuffer> BatchDecodeMailboxBuffer::create() {
    auto pinned = HipPinnedBuffer::allocate(sizeof(BatchDecodeMailbox), kCoherentPinnedMallocFlags);
    if (!pinned.ok()) {
        return pinned.status();
    }
    BatchDecodeMailboxBuffer out;
    out.buf_ = std::move(pinned.value());
    std::memset(out.buf_.host_ptr(), 0, sizeof(BatchDecodeMailbox));
    return out;
}

core::Status BatchDecodeMailboxBuffer::wait_for_seq(
    uint64_t target_seq,
    std::chrono::milliseconds timeout,
    const HipStream* flush_stream) const noexcept {
    if (flush_stream != nullptr) {
        flush_stream->flush();
    }
    return batch_mailbox_wait_for_seq(host_ptr(), target_seq, timeout);
}

core::Result<BatchStepParamsBuffer> BatchStepParamsBuffer::create(
    int device_id,
    bool allocate_static_device_copy) {
    auto pinned = HipPinnedBuffer::allocate(sizeof(BatchStepParams));
    if (!pinned.ok()) {
        return pinned.status();
    }
    BatchStepParamsBuffer out;
    out.pinned_ = std::move(pinned.value());
    *out.pinned_.host_as<BatchStepParams>() = BatchStepParams{};

    if (allocate_static_device_copy) {
        auto dev = HipDeviceBuffer::allocate(sizeof(BatchStepParams), device_id);
        if (!dev.ok()) {
            return dev.status();
        }
        out.device_ = std::move(dev.value());
    }
    return out;
}

core::Status BatchStepParamsBuffer::upload_async(const HipStream& stream) {
    if (!pinned_.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "BatchStepParamsBuffer not initialized");
    }
    if (!device_.valid()) {
        return core::Status::Ok();
    }
    return device_.copy_from_host_async(pinned_.host_ptr(), sizeof(BatchStepParams), stream, 0);
}

// ---------------------------------------------------------------------------
// Live GPU Bandwidth Calibration (512 MiB Read-Only vs 512 MiB D2D Copy + H2D)
// ---------------------------------------------------------------------------
core::Result<GpuBandwidthCalibration> measure_gpu_bandwidth_512_mib(
    int device_id,
    uint32_t warmup_iters,
    uint32_t measure_iters) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto dev = resolve_device_id(device_id);
    if (!dev.ok()) {
        return dev.status();
    }
    const int dev_id = dev.value();
    auto guard = HipDeviceGuard::make(dev_id);
    if (!guard.ok()) {
        return guard.status();
    }

    hipDeviceProp_t prop{};
    if (hipError_t err = hipGetDeviceProperties(&prop, dev_id); err != hipSuccess) {
        return hip_error_to_status(err, "hipGetDeviceProperties(hw_cal)");
    }

    constexpr uint64_t kReadCopyBytes   = 512ull * 1024ull * 1024ull; // 512 MiB (> 6x MALL)
    constexpr uint64_t kH2dLayerBytes   = 224'280'576ull;             // Muse-Glimmer 30B Q4_K FFN layer
    constexpr uint32_t kGridBlocks      = 2048u;
    constexpr uint32_t kSinkElems       = kGridBlocks * 8u;           // 8 Wave32 waves/block
    constexpr uint32_t kBatchPerSample  = 4u;
    const uint32_t     n_warm           = std::max<uint32_t>(1u, warmup_iters);
    const uint32_t     n_meas           = std::max<uint32_t>(3u, measure_iters);

    auto stream_res = HipStream::create(dev_id, StreamKind::PrimaryCompute, true);
    if (!stream_res.ok()) {
        return stream_res.status();
    }
    HipStream stream = std::move(stream_res.value());

    auto dma_stream_res = HipStream::create(dev_id, StreamKind::Transfer, true);
    if (!dma_stream_res.ok()) {
        return dma_stream_res.status();
    }
    HipStream dma_stream = std::move(dma_stream_res.value());

    auto src_res = HipDeviceBuffer::allocate(kReadCopyBytes, dev_id);
    if (!src_res.ok()) {
        return src_res.status();
    }
    HipDeviceBuffer src = std::move(src_res.value());

    auto sink_res = HipDeviceBuffer::allocate(static_cast<size_t>(kSinkElems) * sizeof(uint32_t), dev_id);
    if (!sink_res.ok()) {
        return sink_res.status();
    }
    HipDeviceBuffer sink = std::move(sink_res.value());

    if (auto st = src.memset_async(0xA5, kReadCopyBytes, stream); !st.ok()) {
        return st;
    }
    if (auto st = sink.memset_async(0, sink.size_bytes(), stream); !st.ok()) {
        return st;
    }
    if (auto st = stream.synchronize(); !st.ok()) {
        return st;
    }

    auto median_of = [](std::vector<double>& vals) -> double {
        std::sort(vals.begin(), vals.end());
        const size_t n = vals.size();
        if (n == 0u) return 0.0;
        return (n & 1u) ? vals[n / 2u] : 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
    };

    // 1. Sustained 512 MiB Read-Only VRAM bandwidth (never substituted with D2D copy!)
    for (uint32_t w = 0u; w < n_warm; ++w) {
        for (uint32_t b = 0u; b < kBatchPerSample; ++b) {
            if (auto st = detail::launch_hw_cal_read_only_u4(
                    src.data(), kReadCopyBytes, sink.as<uint32_t>(), kGridBlocks, stream); !st.ok()) {
                return st;
            }
        }
        if (auto st = stream.synchronize(); !st.ok()) {
            return st;
        }
    }
    std::vector<double> read_ms_samples;
    read_ms_samples.reserve(n_meas);
    for (uint32_t it = 0u; it < n_meas; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t b = 0u; b < kBatchPerSample; ++b) {
            if (auto st = detail::launch_hw_cal_read_only_u4(
                    src.data(), kReadCopyBytes, sink.as<uint32_t>(), kGridBlocks, stream); !st.ok()) {
                return st;
            }
        }
        if (auto st = stream.synchronize(); !st.ok()) {
            return st;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() /
                          static_cast<double>(kBatchPerSample);
        read_ms_samples.push_back(ms);
    }

    // 2. Sustained 512 MiB D2D Copy VRAM bandwidth (read + write = 2 * 512 MiB moved)
    std::vector<double> copy_ms_samples;
    copy_ms_samples.reserve(n_meas);
    {
        auto dst_res = HipDeviceBuffer::allocate(kReadCopyBytes, dev_id);
        if (!dst_res.ok()) {
            return dst_res.status();
        }
        HipDeviceBuffer dst = std::move(dst_res.value());
        if (auto st = dst.memset_async(0x5A, kReadCopyBytes, stream); !st.ok()) {
            return st;
        }
        if (auto st = stream.synchronize(); !st.ok()) {
            return st;
        }
        for (uint32_t w = 0u; w < n_warm; ++w) {
            for (uint32_t b = 0u; b < kBatchPerSample; ++b) {
                if (auto st = dst.copy_from_device_async(src.data(), kReadCopyBytes, stream); !st.ok()) {
                    return st;
                }
            }
            if (auto st = stream.synchronize(); !st.ok()) {
                return st;
            }
        }
        for (uint32_t it = 0u; it < n_meas; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t b = 0u; b < kBatchPerSample; ++b) {
                if (auto st = dst.copy_from_device_async(src.data(), kReadCopyBytes, stream); !st.ok()) {
                    return st;
                }
            }
            if (auto st = stream.synchronize(); !st.ok()) {
                return st;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() /
                              static_cast<double>(kBatchPerSample);
            copy_ms_samples.push_back(ms);
        }
        // dst is destroyed here, freeing 512 MiB VRAM before pinned H2D test.
    }

    // 3. Layer-sized 224.28 MB Pinned Host-to-Device PCIe DMA bandwidth
    std::vector<double> h2d_ms_samples;
    h2d_ms_samples.reserve(n_meas);
    {
        auto pinned_res = HipPinnedBuffer::allocate(kH2dLayerBytes, kDefaultPinnedMallocFlags);
        if (!pinned_res.ok()) {
            return pinned_res.status();
        }
        HipPinnedBuffer pinned = std::move(pinned_res.value());
        std::memset(pinned.host_ptr(), 0x3C, kH2dLayerBytes);

        for (uint32_t w = 0u; w < n_warm; ++w) {
            if (auto st = src.copy_from_host_async(pinned.host_ptr(), kH2dLayerBytes, dma_stream); !st.ok()) {
                return st;
            }
            if (auto st = dma_stream.synchronize(); !st.ok()) {
                return st;
            }
        }
        for (uint32_t it = 0u; it < n_meas; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            if (auto st = src.copy_from_host_async(pinned.host_ptr(), kH2dLayerBytes, dma_stream); !st.ok()) {
                return st;
            }
            if (auto st = dma_stream.synchronize(); !st.ok()) {
                return st;
            }
            const auto t1 = std::chrono::steady_clock::now();
            h2d_ms_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }

    GpuBandwidthCalibration out{};
    out.device_id         = dev_id;
    out.name              = prop.name;
    out.gcn_arch_name     = prop.gcnArchName;
    out.read_buffer_bytes = kReadCopyBytes;
    out.copy_buffer_bytes = kReadCopyBytes;
    out.h2d_buffer_bytes  = kH2dLayerBytes;
    out.read_median_ms    = median_of(read_ms_samples);
    out.copy_median_ms    = median_of(copy_ms_samples);
    out.h2d_median_ms     = median_of(h2d_ms_samples);
    if (out.read_median_ms > 0.0) {
        out.read_only_512_mib_gbps = static_cast<double>(kReadCopyBytes) / (out.read_median_ms * 1e6);
    }
    if (out.copy_median_ms > 0.0) {
        out.d2d_copy_512_mib_gbps = (2.0 * static_cast<double>(kReadCopyBytes)) / (out.copy_median_ms * 1e6);
    }
    if (out.h2d_median_ms > 0.0) {
        out.pcie_h2d_224_mib_gbps = static_cast<double>(kH2dLayerBytes) / (out.h2d_median_ms * 1e6);
    }
    return out;
#else
    (void)device_id;
    (void)warmup_iters;
    (void)measure_iters;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "GPU bandwidth calibration requires HIP (VALINOR_ENABLE_HIP=ON)");
#endif
}

core::GpuCalibratorHook make_hip_gpu_calibrator_hook() {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return [](const core::HardwareSnapshot&, std::vector<core::GpuCalibration>& gpus) {
        for (auto& g : gpus) {
            auto cal = measure_gpu_bandwidth_512_mib(g.rocm_ordinal, 2u, 5u);
            if (cal.ok()) {
                g.read_only_512_mib_gbps = cal.value().read_only_512_mib_gbps;
                g.d2d_copy_512_mib_gbps  = cal.value().d2d_copy_512_mib_gbps;
                g.pcie_h2d_224_mib_gbps  = cal.value().pcie_h2d_224_mib_gbps;
                if (g.read_only_512_mib_gbps > 0.0) {
                    g.gddr_bandwidth_gbps = g.read_only_512_mib_gbps;
                }
                g.measured_on_gpu = true;
            }
        }
    };
#else
    return {};
#endif
}

} // namespace valinor::engine::runtime
