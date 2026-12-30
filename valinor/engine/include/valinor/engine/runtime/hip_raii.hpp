#pragma once

#include "valinor/core/calibration.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/result.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
#include <hip/hip_runtime.h>
#endif

namespace valinor::engine::runtime {

// Named runtime fault points (ADR-0010 Zone 2)
using core::kFaultHipOom;
using core::kFaultP2pUnavailable;
inline constexpr std::string_view kFaultHipPinnedOom      = "hip_pinned_oom";
inline constexpr std::string_view kFaultGraphCaptureFail  = "graph_capture_fail";
inline constexpr std::string_view kFaultModuleLoadFail    = "module_load_fail";
inline constexpr std::string_view kFaultHipDeviceInitFail = "hip_device_init_fail";

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
using HipStreamHandle    = hipStream_t;
using HipEventHandle     = hipEvent_t;
using HipGraphHandle     = hipGraph_t;
using HipGraphExecHandle = hipGraphExec_t;
using HipModuleHandle    = hipModule_t;
using HipFunctionHandle  = hipFunction_t;
inline constexpr unsigned int kDefaultPinnedMallocFlags =
    hipHostMallocMapped | hipHostMallocPortable;
inline constexpr unsigned int kCoherentPinnedMallocFlags =
    hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent;
#else
using HipStreamHandle    = void*;
using HipEventHandle     = void*;
using HipGraphHandle     = void*;
using HipGraphExecHandle = void*;
using HipModuleHandle    = void*;
using HipFunctionHandle  = void*;
inline constexpr unsigned int kDefaultPinnedMallocFlags  = 0x03u;
inline constexpr unsigned int kCoherentPinnedMallocFlags = 0x40000003u;
#endif

[[nodiscard]] constexpr bool hip_runtime_compiled() noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return true;
#else
    return false;
#endif
}

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
// Structured HIP failure conversion (WP-H5): captures hipGetErrorName + hipGetErrorString + GPU ID,
// emits an actionable diagnostic line, and returns a Status whose message preserves symbolic 'hipError*'.
[[nodiscard]] core::Status hip_error_status(
    hipError_t err,
    std::string_view context,
    int device_id = -1);
#endif

// ---------------------------------------------------------------------------
// HotLoopGuard — Enforces ADR-0005 zero mid-run hipMalloc / hipFree invariant
// ---------------------------------------------------------------------------
class HotLoopGuard {
public:
    HotLoopGuard() noexcept;
    ~HotLoopGuard() noexcept;

    HotLoopGuard(const HotLoopGuard&) = delete;
    HotLoopGuard& operator=(const HotLoopGuard&) = delete;
    HotLoopGuard(HotLoopGuard&& other) noexcept;
    HotLoopGuard& operator=(HotLoopGuard&& other) noexcept;

    [[nodiscard]] static bool     is_active() noexcept;
    [[nodiscard]] static uint32_t depth() noexcept;
    [[nodiscard]] static uint64_t violation_count() noexcept;
    static void                   reset_violation_count() noexcept;
    static void                   record_violation(std::string_view operation) noexcept;

private:
    bool active_ = false;
};

// ---------------------------------------------------------------------------
// Device Info & Pure Classification Helpers
// ---------------------------------------------------------------------------
struct ParsedGcnArch {
    uint32_t      gfx_target_version = 0;
    core::GpuArch arch               = core::GpuArch::Unknown;
    bool          is_unified         = false;
};

[[nodiscard]] ParsedGcnArch parse_gcn_arch_name(std::string_view gcn_arch_name) noexcept;

struct HipDeviceInfo {
    int           device_id             = 0;
    std::string   name;
    std::string   gcn_arch_name;
    uint32_t      gfx_target_version    = 0;
    core::GpuArch arch                  = core::GpuArch::Unknown;
    uint64_t      vram_total_bytes      = 0;
    uint64_t      vram_free_bytes       = 0;
    std::string   pci_bus_id;
    bool          is_integrated         = false;
    bool          is_unified            = false;
    int           warp_size             = 0;
    bool          wave32_valid          = false;
    int           multi_processor_count = 0;
    int           max_threads_per_block = 0;
};

[[nodiscard]] core::Result<int> select_preferred_hip_device(
    std::span<const HipDeviceInfo> devices);

[[nodiscard]] core::Result<std::vector<HipDeviceInfo>> query_hip_device_info();

// ---------------------------------------------------------------------------
// HipDeviceGuard — Move-only RAII hipSetDevice save/restore
// ---------------------------------------------------------------------------
class HipDeviceGuard {
public:
    HipDeviceGuard() noexcept = default;
    ~HipDeviceGuard() noexcept;

    HipDeviceGuard(const HipDeviceGuard&) = delete;
    HipDeviceGuard& operator=(const HipDeviceGuard&) = delete;
    HipDeviceGuard(HipDeviceGuard&& other) noexcept;
    HipDeviceGuard& operator=(HipDeviceGuard&& other) noexcept;

    [[nodiscard]] static core::Result<HipDeviceGuard> make(int device_id);

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] int  target_device() const noexcept { return target_device_; }
    [[nodiscard]] int  previous_device() const noexcept { return prev_device_; }

private:
    int  prev_device_   = -1;
    int  target_device_ = -1;
    bool active_        = false;
};

class HipEvent;

// ---------------------------------------------------------------------------
// HipStream — Move-only RAII HIP stream (1 primary compute stream per rank)
// ---------------------------------------------------------------------------
enum class StreamKind : uint8_t {
    PrimaryCompute = 0,
    Transfer       = 1,
};

class HipStream {
public:
    HipStream() noexcept = default;
    ~HipStream() noexcept;

    HipStream(const HipStream&) = delete;
    HipStream& operator=(const HipStream&) = delete;
    HipStream(HipStream&& other) noexcept;
    HipStream& operator=(HipStream&& other) noexcept;

    [[nodiscard]] static core::Result<HipStream> create(
        int device_id = -1,
        StreamKind kind = StreamKind::PrimaryCompute,
        bool non_blocking = true);

    [[nodiscard]] core::Status       synchronize() const;
    [[nodiscard]] core::Result<bool> query_complete() const;
    // Non-blocking submission flush (kicks Windows WDDM user-mode command batching without waiting).
    void                             flush() const noexcept;
    [[nodiscard]] core::Status       record(HipEvent& event) const;
    [[nodiscard]] core::Status       wait(const HipEvent& event) const;

    void reset() noexcept;

    [[nodiscard]] bool            valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] HipStreamHandle native_handle() const noexcept { return handle_; }
    [[nodiscard]] int             device_id() const noexcept { return device_id_; }
    [[nodiscard]] StreamKind      kind() const noexcept { return kind_; }

private:
    HipStreamHandle handle_    = nullptr;
    int             device_id_ = -1;
    StreamKind      kind_      = StreamKind::PrimaryCompute;
};

// ---------------------------------------------------------------------------
// HipEvent — Move-only RAII HIP event (disable-timing default, timing opt-in)
// ---------------------------------------------------------------------------
class HipEvent {
public:
    HipEvent() noexcept = default;
    ~HipEvent() noexcept;

    HipEvent(const HipEvent&) = delete;
    HipEvent& operator=(const HipEvent&) = delete;
    HipEvent(HipEvent&& other) noexcept;
    HipEvent& operator=(HipEvent&& other) noexcept;

    [[nodiscard]] static core::Result<HipEvent> create(
        int device_id = -1,
        bool enable_timing = false);

    [[nodiscard]] core::Status       record(const HipStream& stream);
    [[nodiscard]] core::Status       synchronize() const;
    [[nodiscard]] core::Result<bool> query_complete() const;

    [[nodiscard]] static core::Result<float> elapsed_ms(
        const HipEvent& start,
        const HipEvent& end);

    void reset() noexcept;

    [[nodiscard]] bool           valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] HipEventHandle native_handle() const noexcept { return handle_; }
    [[nodiscard]] int            device_id() const noexcept { return device_id_; }
    [[nodiscard]] bool           timing_enabled() const noexcept { return timing_enabled_; }

private:
    HipEventHandle handle_         = nullptr;
    int            device_id_      = -1;
    bool           timing_enabled_ = false;
};

// ---------------------------------------------------------------------------
// HipDeviceBuffer — Move-only RAII device VRAM allocation (HotLoopGuard-checked)
// ---------------------------------------------------------------------------
class HipDeviceBuffer {
public:
    HipDeviceBuffer() noexcept = default;
    ~HipDeviceBuffer() noexcept;

    HipDeviceBuffer(const HipDeviceBuffer&) = delete;
    HipDeviceBuffer& operator=(const HipDeviceBuffer&) = delete;
    HipDeviceBuffer(HipDeviceBuffer&& other) noexcept;
    HipDeviceBuffer& operator=(HipDeviceBuffer&& other) noexcept;

    [[nodiscard]] static core::Result<HipDeviceBuffer> allocate(
        size_t size_bytes,
        int device_id = -1,
        bool uncached = false);

    [[nodiscard]] core::Status free();

    [[nodiscard]] core::Status copy_from_host(
        const void* src,
        size_t bytes,
        size_t dst_offset = 0);

    [[nodiscard]] core::Status copy_to_host(
        void* dst,
        size_t bytes,
        size_t src_offset = 0) const;

    [[nodiscard]] core::Status copy_from_host_async(
        const void* src,
        size_t bytes,
        const HipStream& stream,
        size_t dst_offset = 0);

    [[nodiscard]] core::Status copy_to_host_async(
        void* dst,
        size_t bytes,
        const HipStream& stream,
        size_t src_offset = 0) const;

    [[nodiscard]] core::Status copy_from_device_async(
        const void* src_dev,
        size_t bytes,
        const HipStream& stream,
        size_t dst_offset = 0);

    [[nodiscard]] core::Status memset_async(
        int value,
        size_t bytes,
        const HipStream& stream,
        size_t dst_offset = 0);

    [[nodiscard]] bool   valid() const noexcept { return ptr_ != nullptr; }
    [[nodiscard]] void*  data() const noexcept { return ptr_; }
    [[nodiscard]] size_t size_bytes() const noexcept { return size_bytes_; }
    [[nodiscard]] int    device_id() const noexcept { return device_id_; }

    template <typename T>
    [[nodiscard]] T* as() const noexcept {
        return static_cast<T*>(ptr_);
    }

private:
    void*  ptr_        = nullptr;
    size_t size_bytes_ = 0;
    int    device_id_  = -1;
};

// ---------------------------------------------------------------------------
// HipPinnedBuffer — Move-only RAII mapped coherent pinned host memory
// ---------------------------------------------------------------------------
class HipPinnedBuffer {
public:
    HipPinnedBuffer() noexcept = default;
    ~HipPinnedBuffer() noexcept;

    HipPinnedBuffer(const HipPinnedBuffer&) = delete;
    HipPinnedBuffer& operator=(const HipPinnedBuffer&) = delete;
    HipPinnedBuffer(HipPinnedBuffer&& other) noexcept;
    HipPinnedBuffer& operator=(HipPinnedBuffer&& other) noexcept;

    [[nodiscard]] static core::Result<HipPinnedBuffer> allocate(
        size_t size_bytes,
        unsigned int flags = kDefaultPinnedMallocFlags);

    [[nodiscard]] core::Status free();

    [[nodiscard]] bool   valid() const noexcept { return host_ptr_ != nullptr; }
    [[nodiscard]] void*  host_ptr() const noexcept { return host_ptr_; }
    [[nodiscard]] void*  device_ptr() const noexcept { return device_ptr_; }
    [[nodiscard]] size_t size_bytes() const noexcept { return size_bytes_; }

    template <typename T>
    [[nodiscard]] T* host_as() const noexcept {
        return static_cast<T*>(host_ptr_);
    }

    template <typename T>
    [[nodiscard]] T* device_as() const noexcept {
        return static_cast<T*>(device_ptr_);
    }

private:
    void*  host_ptr_   = nullptr;
    void*  device_ptr_ = nullptr;
    size_t size_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// HipGraph & HipGraphExec — Move-only RAII static HIP graph capture & replay
// ---------------------------------------------------------------------------
class HipGraphExec {
public:
    HipGraphExec() noexcept = default;
    ~HipGraphExec() noexcept;

    HipGraphExec(const HipGraphExec&) = delete;
    HipGraphExec& operator=(const HipGraphExec&) = delete;
    HipGraphExec(HipGraphExec&& other) noexcept;
    HipGraphExec& operator=(HipGraphExec&& other) noexcept;

    [[nodiscard]] core::Status launch(const HipStream& stream) const;
    void reset() noexcept;

    [[nodiscard]] bool               valid() const noexcept { return exec_ != nullptr; }
    [[nodiscard]] HipGraphExecHandle native_handle() const noexcept { return exec_; }
    [[nodiscard]] int                device_id() const noexcept { return device_id_; }

private:
    friend class HipGraph;

    HipGraphExecHandle exec_      = nullptr;
    int                device_id_ = -1;
};

class HipGraph {
public:
    HipGraph() noexcept = default;
    ~HipGraph() noexcept;

    HipGraph(const HipGraph&) = delete;
    HipGraph& operator=(const HipGraph&) = delete;
    HipGraph(HipGraph&& other) noexcept;
    HipGraph& operator=(HipGraph&& other) noexcept;

    [[nodiscard]] static core::Status           begin_capture(const HipStream& stream);
    [[nodiscard]] static core::Result<HipGraph> end_capture(const HipStream& stream);
    static void                                 abort_capture(const HipStream& stream) noexcept;

    [[nodiscard]] core::Result<HipGraphExec> instantiate() const;
    [[nodiscard]] core::Result<size_t>       node_count() const;

    void reset() noexcept;

    [[nodiscard]] bool           valid() const noexcept { return graph_ != nullptr; }
    [[nodiscard]] HipGraphHandle native_handle() const noexcept { return graph_; }
    [[nodiscard]] int            device_id() const noexcept { return device_id_; }

private:
    HipGraphHandle graph_     = nullptr;
    int            device_id_ = -1;
};

// ---------------------------------------------------------------------------
// HipModule & HipFunction — Tier-3 .hsaco code object loader (ADR-0003)
// ---------------------------------------------------------------------------
class HipFunction {
public:
    HipFunction() noexcept = default;

    [[nodiscard]] core::Status launch(
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t block_x, uint32_t block_y, uint32_t block_z,
        uint32_t shared_mem_bytes,
        const HipStream& stream,
        void** kernel_params,
        void** extra = nullptr) const;

    [[nodiscard]] bool               valid() const noexcept { return fn_ != nullptr; }
    [[nodiscard]] HipFunctionHandle  native_handle() const noexcept { return fn_; }
    [[nodiscard]] int                device_id() const noexcept { return device_id_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }

private:
    friend class HipModule;

    HipFunctionHandle fn_        = nullptr;
    int               device_id_ = -1;
    std::string       name_;
};

class HipModule {
public:
    HipModule() noexcept = default;
    ~HipModule() noexcept;

    HipModule(const HipModule&) = delete;
    HipModule& operator=(const HipModule&) = delete;
    HipModule(HipModule&& other) noexcept;
    HipModule& operator=(HipModule&& other) noexcept;

    [[nodiscard]] static core::Result<HipModule> load_data(
        const void* image,
        size_t image_bytes = 0,
        int device_id = -1);

    [[nodiscard]] static core::Result<HipModule> load_file(
        const std::filesystem::path& path,
        int device_id = -1);

    [[nodiscard]] core::Result<HipFunction> get_function(const std::string& kernel_name) const;
    void reset() noexcept;

    [[nodiscard]] bool            valid() const noexcept { return module_ != nullptr; }
    [[nodiscard]] HipModuleHandle native_handle() const noexcept { return module_; }
    [[nodiscard]] int             device_id() const noexcept { return device_id_; }

private:
    HipModuleHandle module_    = nullptr;
    int             device_id_ = -1;
};

// ---------------------------------------------------------------------------
// Live GPU Bandwidth Calibration (512 MiB Read-Only vs 512 MiB D2D Copy + H2D)
// Separately measures sustained read-only VRAM BW (never substituted with D2D copy)
// and layer-sized pinned PCIe H2D DMA BW; frees all calibration buffers before return.
// ---------------------------------------------------------------------------
struct GpuBandwidthCalibration {
    int         device_id              = 0;
    std::string name;
    std::string gcn_arch_name;
    uint64_t    read_buffer_bytes      = 0;
    uint64_t    copy_buffer_bytes      = 0;
    uint64_t    h2d_buffer_bytes       = 0;
    double      read_only_512_mib_gbps = 0.0;
    double      d2d_copy_512_mib_gbps  = 0.0;
    double      pcie_h2d_224_mib_gbps  = 0.0;
    double      read_median_ms         = 0.0;
    double      copy_median_ms         = 0.0;
    double      h2d_median_ms          = 0.0;
};

[[nodiscard]] core::Result<GpuBandwidthCalibration> measure_gpu_bandwidth_512_mib(
    int device_id = -1,
    uint32_t warmup_iters = 2u,
    uint32_t measure_iters = 7u);

[[nodiscard]] core::GpuCalibratorHook make_hip_gpu_calibrator_hook();

namespace detail {
core::Status launch_hw_cal_read_only_u4(
    const void* src_dev,
    uint64_t size_bytes,
    uint32_t* sink_dev,
    uint32_t grid_blocks,
    const HipStream& stream);
} // namespace detail

} // namespace valinor::engine::runtime
