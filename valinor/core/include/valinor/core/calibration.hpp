#pragma once

#include "valinor/core/hw_probe.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace valinor::core {

struct GpuCalibration {
    int      rocm_ordinal           = 0;
    GpuArch  arch                   = GpuArch::Unknown;
    uint32_t gfx_target_version     = 0;
    double   gddr_bandwidth_gbps    = 0.0;
    double   p2p_bandwidth_gbps     = 0.0;
    bool     p2p_supported          = false;
    bool     measured_on_gpu        = false;
    double   read_only_512_mib_gbps = 0.0;
    double   d2d_copy_512_mib_gbps  = 0.0;
    double   pcie_h2d_224_mib_gbps  = 0.0;
};

struct HardwareCalibration {
    static constexpr uint32_t kCurrentSchemaVersion = 1;

    uint32_t                    schema_version          = kCurrentSchemaVersion;
    std::string                 hardware_signature;
    int64_t                     measured_epoch_ns       = 0;
    double                      elapsed_ms              = 0.0;
    double                      host_ram_bandwidth_gbps = 0.0;
    double                      nvme_seq_read_gbps      = 0.0;
    std::vector<GpuCalibration> gpus;
    bool                        from_cache              = false;
};

using GpuCalibratorHook = std::function<void(const HardwareSnapshot&, std::vector<GpuCalibration>&)>;

struct CalibrationOptions {
    std::filesystem::path config_dir;               // Stores <config_dir>/hw-calibration/<sig>.json
    std::filesystem::path nvme_probe_file;          // Optional existing file to sample sequential NVMe read
    int64_t               max_age_seconds   = 30LL * 24 * 3600;
    uint32_t              time_budget_ms    = 180;  // Strict <= 200 ms startup target
    size_t                ram_buffer_bytes  = 16ULL * 1024 * 1024; // 16 MiB streaming probe
    bool                  force_recalibrate = false;
    GpuCalibratorHook     gpu_calibrator;           // Optional runtime HIP hook
};

[[nodiscard]] std::filesystem::path calibration_cache_path(
    const std::filesystem::path& config_dir,
    const std::string& hardware_signature);

[[nodiscard]] std::string serialize_calibration_json(const HardwareCalibration& cal);
[[nodiscard]] Result<HardwareCalibration> deserialize_calibration_json(std::string_view json_text);

[[nodiscard]] Result<HardwareCalibration> run_or_load_calibration(
    const HardwareSnapshot& hw,
    const CalibrationOptions& options = {},
    const IClock* clock = nullptr,
    const IFileSystem* fs = nullptr);

} // namespace valinor::core
