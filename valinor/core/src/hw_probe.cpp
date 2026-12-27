#include "valinor/core/hw_probe.hpp"
#include "valinor/core/fault_injector.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace valinor::core {

namespace {

constexpr uint64_t kMinDiscreteVramMib  = 7168;
constexpr uint64_t kMinFreeVram20gMib   = 14336;
constexpr uint64_t kMinFreeVram16gMib   = 11264;
constexpr uint64_t kMinFreeVram12gMib   = 8192;
constexpr uint64_t kMinFreeVram8gMib    = 6144;
constexpr uint64_t kMaxDesktopUsed20g   = 3072;
constexpr uint64_t kMaxDesktopUsed16g   = 3584;

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

} // namespace

std::string_view gpu_arch_name(GpuArch arch) noexcept {
    switch (arch) {
        case GpuArch::Gfx11:   return "gfx11";
        case GpuArch::Gfx12:   return "gfx12";
        case GpuArch::Gfx103:  return "gfx103";
        case GpuArch::Unknown: return "unknown";
    }
    return "unknown";
}

bool is_m1_supported_gpu_arch(GpuArch arch) noexcept {
    return arch == GpuArch::Gfx11 || arch == GpuArch::Gfx12;
}

GpuArch classify_gfx_version(uint32_t gfx_target_version) noexcept {
    if (gfx_target_version >= 110000 && gfx_target_version < 110600) {
        return GpuArch::Gfx11;
    }
    if (gfx_target_version >= 120000 && gfx_target_version < 120200) {
        return GpuArch::Gfx12;
    }
    if (gfx_target_version >= 100300 && gfx_target_version < 100400) {
        return GpuArch::Gfx103;
    }
    return GpuArch::Unknown;
}

bool is_unified_gfx_version(uint32_t gfx_target_version) noexcept {
    return gfx_target_version >= 110500 && gfx_target_version < 110600;
}

uint32_t classify_amd_pci_device(uint32_t pci_device_id, std::string_view description) noexcept {
    struct PciEntry {
        uint32_t device_id;
        uint32_t gfx_version;
    };
    static constexpr PciEntry kPciTable[] = {
        // RDNA 4: Navi 48 (RX 9070 XT / RX 9070 / Radeon AI PRO R9700) -> gfx1201
        {0x7550, 120001}, {0x7551, 120001},
        // RDNA 4: Navi 44 (RX 9060 XT / RX 9060) -> gfx1200
        {0x7590, 120000},
        // RDNA 3: Navi 31 (RX 7900 XTX / XT / GRE, PRO W7900 / W7800) -> gfx1100
        {0x744C, 110000}, {0x7448, 110000}, {0x744A, 110000},
        // RDNA 3: Navi 32 (RX 7800 XT / 7700 XT, PRO W7700) -> gfx1101
        {0x747E, 110001}, {0x7470, 110001}, {0x7479, 110001},
        // RDNA 3: Navi 33 (RX 7600 / XT, PRO W7600 / W7500) -> gfx1102
        {0x7480, 110002}, {0x7483, 110002}, {0x7489, 110002},
        // RDNA 3.5: Strix Halo (Radeon 8060S / 8050S) -> gfx1151
        {0x1586, 110501},
        // RDNA 2: Navi 21 -> gfx1030
        {0x73BF, 100300}, {0x73A5, 100300}, {0x73AB, 100300}, {0x73AE, 100300},
        {0x73AF, 100300}, {0x73A3, 100300}, {0x73A1, 100300},
        // RDNA 2: Navi 22 -> gfx1031
        {0x73DF, 100301}, {0x73E3, 100301},
        // RDNA 2: Navi 23 -> gfx1032
        {0x73EF, 100302}, {0x73FF, 100302},
        // RDNA 2 iGPU: Raphael (Radeon 610M) -> gfx1036
        {0x164E, 100306},
    };
    for (const auto& entry : kPciTable) {
        if (entry.device_id == pci_device_id) {
            return entry.gfx_version;
        }
    }

    struct NameEntry {
        std::string_view token;
        uint32_t         gfx_version;
    };
    static constexpr NameEntry kNameTable[] = {
        {"9070", 120001}, {"r9700", 120001},
        {"9060", 120000},
        {"7900", 110000}, {"w7900", 110000}, {"w7800", 110000},
        {"7800", 110001}, {"7700", 110001},  {"w7700", 110001},
        {"7600", 110002}, {"w7600", 110002}, {"w7500", 110002},
        {"8060s", 110501}, {"8050s", 110501},
        {"6950", 100300}, {"6900", 100300}, {"6800", 100300}, {"w6800", 100300}, {"v620", 100300},
        {"6750", 100301}, {"6700", 100301}, {"w6600", 100301},
        {"6650", 100302}, {"6600", 100302},
        {"610m", 100306},
    };
    const std::string low = to_lower_ascii(description);
    for (const auto& entry : kNameTable) {
        if (low.find(entry.token) != std::string::npos) {
            return entry.gfx_version;
        }
    }
    return 0;
}

bool is_gpu_free_for_plan(const GpuDeviceInfo& g) noexcept {
    if (!g.render_accessible) {
        return false;
    }
    if (g.is_unified) {
        // Strix Halo unified LPDDR5X APUs: require >= 16 GiB configured pool and >= 12 GiB free.
        return g.vram_total_mib >= 16384 && g.vram_free_mib >= 12288;
    }
    if (!g.is_discrete || g.vram_total_mib < kMinDiscreteVramMib) {
        return false;
    }
    if (g.vram_total_mib >= 18432) {
        return g.vram_free_mib >= kMinFreeVram20gMib &&
               (g.vram_used_mib <= kMaxDesktopUsed20g ||
                g.vram_free_mib * 5 >= g.vram_total_mib * 4);
    }
    if (g.vram_total_mib >= 14336) {
        return g.vram_free_mib >= kMinFreeVram16gMib &&
               (g.vram_used_mib <= kMaxDesktopUsed16g ||
                g.vram_free_mib * 4 >= g.vram_total_mib * 3);
    }
    if (g.vram_total_mib >= 10240) {
        return g.vram_free_mib >= kMinFreeVram12gMib &&
               (g.vram_used_mib <= 2560 ||
                g.vram_free_mib * 4 >= g.vram_total_mib * 3);
    }
    return g.vram_free_mib >= kMinFreeVram8gMib &&
           (g.vram_used_mib <= 1536 ||
            g.vram_free_mib * 4 >= g.vram_total_mib * 3);
}

double estimate_gpu_bandwidth_gbps(uint32_t gfx_target_version, uint64_t vram_total_mib, bool is_unified) noexcept {
    if (is_unified || is_unified_gfx_version(gfx_target_version)) {
        return 256.0; // Strix Halo LPDDR5X 256-bit
    }
    switch (gfx_target_version) {
        case 120001: return 640.0; // RX 9070 XT / R9700 256-bit GDDR6 20 Gbps
        case 120000: return 320.0; // RX 9060 XT 128-bit GDDR6
        case 110000:
            if (vram_total_mib >= 23000) return 960.0; // RX 7900 XTX / W7900 384-bit
            if (vram_total_mib >= 19000) return 800.0; // RX 7900 XT 320-bit
            return 576.0;                              // RX 7900 GRE 256-bit
        case 110001: return vram_total_mib >= 15000 ? 624.0 : 432.0; // 7800 XT / 7700 XT
        case 110002: return 288.0;                                    // 7600 / XT
        case 100300: return 512.0;                                    // Navi 21
        case 100301: return 384.0;                                    // Navi 22
        case 100302: return 256.0;                                    // Navi 23
        default:     return 300.0;
    }
}

std::vector<int> parse_visible_ordinal_list(std::string_view raw) {
    std::vector<int> out;
    if (raw.empty()) {
        return out;
    }
    std::string s(raw);
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t b = 0;
        while (b < tok.size() && std::isspace(static_cast<unsigned char>(tok[b]))) {
            ++b;
        }
        size_t e = tok.size();
        while (e > b && std::isspace(static_cast<unsigned char>(tok[e - 1]))) {
            --e;
        }
        if (b >= e) {
            continue;
        }
        char* end = nullptr;
        const long idx = std::strtol(tok.c_str() + b, &end, 10);
        if (end != tok.c_str() + b && idx >= 0 && idx < 64) {
            out.push_back(static_cast<int>(idx));
        }
    }
    return out;
}

std::vector<GpuDeviceInfo> apply_visible_devices_filter(
    const std::vector<GpuDeviceInfo>& all_gpus,
    const IEnvProvider& env,
    bool& explicit_out) {
    std::optional<std::string> vis = env.get("HIP_VISIBLE_DEVICES");
    if (!vis.has_value() || vis->empty()) {
        vis = env.get("ROCR_VISIBLE_DEVICES");
    }

    std::vector<GpuDeviceInfo> filtered;
    if (vis.has_value() && !vis->empty()) {
        explicit_out = true;
        const auto ordinals = parse_visible_ordinal_list(*vis);
        int ord = 0;
        for (int idx : ordinals) {
            if (idx >= 0 && static_cast<size_t>(idx) < all_gpus.size()) {
                GpuDeviceInfo g = all_gpus[static_cast<size_t>(idx)];
                g.rocm_ordinal  = ord++;
                filtered.push_back(std::move(g));
            }
        }
        return filtered;
    }

    explicit_out = false;
    filtered.reserve(all_gpus.size());
    for (size_t i = 0; i < all_gpus.size(); ++i) {
        GpuDeviceInfo g = all_gpus[i];
        g.rocm_ordinal  = static_cast<int>(i);
        filtered.push_back(std::move(g));
    }
    return filtered;
}

std::string compute_hardware_signature(const HardwareSnapshot& hw) {
    // Canonical deterministic signature incorporating OS, CPU core count, RAM GiB tier,
    // and sorted GPU descriptors (gfx_target_version, vram_total_mib, is_unified).
    std::ostringstream oss;
    oss << (hw.is_windows ? "win" : "linux")
        << "|cpu=" << hw.cpu_cores
        << "|ram=" << (hw.ram_total_mib / 1024);

    struct GpuSigKey {
        uint32_t gfx;
        uint64_t vram_gib;
        bool     unified;
        bool operator<(const GpuSigKey& o) const noexcept {
            if (gfx != o.gfx) return gfx < o.gfx;
            if (vram_gib != o.vram_gib) return vram_gib < o.vram_gib;
            return unified < o.unified;
        }
    };
    std::vector<GpuSigKey> keys;
    for (const auto& g : hw.gpus) {
        if (g.is_discrete || g.is_unified) {
            keys.push_back({g.gfx_target_version, g.vram_total_mib / 1024, g.is_unified});
        }
    }
    std::sort(keys.begin(), keys.end());
    for (const auto& k : keys) {
        oss << "|gpu=" << k.gfx << ":" << k.vram_gib << ":" << (k.unified ? 'u' : 'd');
    }

    const std::string canonical = oss.str();
    const uint64_t h1 = fnv1a_64(canonical, 14695981039346656037ULL);
    const uint64_t h2 = fnv1a_64(canonical, 0x9E3779B97F4A7C15ULL ^ h1);

    char hex[33];
    std::snprintf(hex, sizeof(hex), "%016llx%016llx",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(hex);
}

Result<HardwareSnapshot> RealHwProbe::probe(const IEnvProvider& env) const {
    if (Status f = FaultInjector::instance().check(kFaultHwProbeFail); !f.ok()) {
        return f;
    }
    auto res = probe_os_hardware(env);
    if (!res.ok()) {
        return res.status();
    }
    res.value().memd_resident_credit_mib = memd_credit_mib_;
    return res;
}

} // namespace valinor::core
