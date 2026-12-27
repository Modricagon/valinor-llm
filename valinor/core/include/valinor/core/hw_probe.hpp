#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::core {

enum class GpuArch : uint8_t {
    Unknown = 0,
    Gfx11   = 1, // RDNA 3 (gfx1100/1101/1102) & RDNA 3.5 Strix Halo (gfx1151)
    Gfx12   = 2, // RDNA 4 (gfx1200/1201)
    Gfx103  = 3, // RDNA 2 (gfx1030/1031/1032/1036) — deferred to Milestone 5
};

[[nodiscard]] std::string_view gpu_arch_name(GpuArch arch) noexcept;
[[nodiscard]] bool is_m1_supported_gpu_arch(GpuArch arch) noexcept;

struct GpuDeviceInfo {
    int         device_index       = 0;  // Raw OS/KFD index prior to visibility filtering
    int         rocm_ordinal       = 0;  // Post-HIP_VISIBLE_DEVICES ordinal
    int         drm_render_minor   = -1; // Linux /dev/dri/renderD<minor>
    uint32_t    pci_vendor_id      = 0;  // 0x1002 for AMD
    uint32_t    pci_device_id      = 0;
    std::string pci_bus_id;              // e.g. "0000:03:00.0"
    std::string name;                    // Marketing / adapter name
    uint32_t    gfx_target_version = 0;  // KFD encoding: major*10000 + minor*100 + stepping
    GpuArch     arch               = GpuArch::Unknown;
    uint64_t    vram_total_mib     = 0;
    uint64_t    vram_used_mib      = 0;
    uint64_t    vram_free_mib      = 0;
    uint64_t    vram_budget_mib    = 0;  // Windows DXGI Local.Budget (0 on Linux)
    bool        render_accessible  = true;
    bool        is_unified         = false; // Strix Halo gfx1151 UMA
    bool        is_discrete        = false;
    bool        is_free            = false;
};

struct HardwareSnapshot {
    bool                       probed                  = false;
    bool                       is_windows              = false;
    uint32_t                   cpu_cores               = 1;
    uint64_t                   ram_total_mib           = 0;
    uint64_t                   ram_avail_mib           = 0;
    uint64_t                   memd_resident_credit_mib = 0; // Resident RAM already held by valinor-memd
    bool                       hip_visible_explicit    = false;
    std::vector<GpuDeviceInfo> gpus;

    [[nodiscard]] uint64_t effective_ram_avail_mib() const noexcept {
        uint64_t eff = ram_avail_mib + memd_resident_credit_mib;
        if (ram_total_mib > 0 && eff > ram_total_mib) {
            eff = ram_total_mib;
        }
        return eff;
    }
};

// Pure classification helpers (Zone 1 unit-testable on all OSes).
[[nodiscard]] GpuArch classify_gfx_version(uint32_t gfx_target_version) noexcept;
[[nodiscard]] uint32_t classify_amd_pci_device(uint32_t pci_device_id, std::string_view description) noexcept;
[[nodiscard]] bool is_unified_gfx_version(uint32_t gfx_target_version) noexcept;
[[nodiscard]] bool is_gpu_free_for_plan(const GpuDeviceInfo& gpu) noexcept;
[[nodiscard]] double estimate_gpu_bandwidth_gbps(uint32_t gfx_target_version, uint64_t vram_total_mib, bool is_unified) noexcept;
[[nodiscard]] std::vector<int> parse_visible_ordinal_list(std::string_view raw);
[[nodiscard]] std::vector<GpuDeviceInfo> apply_visible_devices_filter(
    const std::vector<GpuDeviceInfo>& all_gpus,
    const IEnvProvider& env,
    bool& explicit_out);
[[nodiscard]] std::string compute_hardware_signature(const HardwareSnapshot& hw);

// Injectable hardware probe interface (ADR-0010 Zone 1/Zone 2 boundary).
class IHwProbe {
public:
    virtual ~IHwProbe() = default;
    [[nodiscard]] virtual Result<HardwareSnapshot> probe(const IEnvProvider& env) const = 0;
};

class RealHwProbe final : public IHwProbe {
public:
    explicit RealHwProbe(uint64_t memd_credit_mib = 0) noexcept
        : memd_credit_mib_(memd_credit_mib) {}

    [[nodiscard]] Result<HardwareSnapshot> probe(const IEnvProvider& env) const override;

private:
    uint64_t memd_credit_mib_ = 0;
};

// OS-specific pre-HIP probe entry point implemented in hw_probe_linux.cpp / hw_probe_win.cpp.
[[nodiscard]] Result<HardwareSnapshot> probe_os_hardware(const IEnvProvider& env);

} // namespace valinor::core
