#include "valinor/core/calibration.hpp"
#include "valinor/core/fault_injector.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace valinor::core {

namespace {

double measure_host_ram_bandwidth_gbps(
    const IClock& clock,
    size_t buffer_bytes,
    uint32_t max_budget_ms) {
    const size_t clamped_bytes = std::clamp<size_t>(
        buffer_bytes, 2ULL * 1024 * 1024, 32ULL * 1024 * 1024);
    const size_t count_u64 = clamped_bytes / sizeof(uint64_t);

    std::vector<uint64_t> buf(count_u64);
    for (size_t i = 0; i < count_u64; i += 8) {
        buf[i] = static_cast<uint64_t>(i * 2654435761ULL);
    }

    const unsigned hw_threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    const int64_t budget_ns   = static_cast<int64_t>(std::max<uint32_t>(10u, std::min<uint32_t>(max_budget_ms, 80u))) * 1'000'000LL;

    std::atomic<uint64_t> sink{0};
    uint64_t total_bytes = 0;

    const int64_t t0 = clock.steady_ns();
    int64_t elapsed_ns = 0;
    int passes = 0;
    do {
        std::vector<std::thread> workers;
        workers.reserve(hw_threads);
        const size_t chunk = (count_u64 + hw_threads - 1) / hw_threads;

        for (unsigned tid = 0; tid < hw_threads; ++tid) {
            const size_t begin = static_cast<size_t>(tid) * chunk;
            const size_t end   = std::min(count_u64, begin + chunk);
            if (begin >= end) {
                continue;
            }
            workers.emplace_back([&buf, begin, end, &sink]() {
                uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                size_t i = begin;
                for (; i + 3 < end; i += 4) {
                    a0 ^= buf[i];
                    a1 ^= buf[i + 1];
                    a2 ^= buf[i + 2];
                    a3 ^= buf[i + 3];
                }
                for (; i < end; ++i) {
                    a0 ^= buf[i];
                }
                sink.fetch_xor(a0 ^ a1 ^ a2 ^ a3, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        total_bytes += count_u64 * sizeof(uint64_t);
        ++passes;
        elapsed_ns = clock.steady_ns() - t0;
    } while (passes < 4 && elapsed_ns < budget_ns);

    if (elapsed_ns <= 0) {
        return 50.0; // Synthetic clock fallback
    }
    const double seconds = static_cast<double>(elapsed_ns) * 1e-9;
    return static_cast<double>(total_bytes) / (seconds * 1e9);
}

double measure_nvme_seq_read_gbps(
    const std::filesystem::path& file_path,
    const IClock& clock,
    const IFileSystem& fs,
    uint32_t max_budget_ms) {
    if (file_path.empty() || !fs.is_regular_file(file_path)) {
        return 0.0;
    }
    auto sz_res = fs.file_size(file_path);
    if (!sz_res.ok() || sz_res.value() == 0) {
        return 0.0;
    }

    const uint64_t file_bytes  = sz_res.value();
    const uint64_t probe_bytes = std::min<uint64_t>(file_bytes, 16ULL * 1024 * 1024);
    const size_t   chunk_bytes = 2ULL * 1024 * 1024;
    const int64_t  budget_ns   = static_cast<int64_t>(std::max<uint32_t>(5u, max_budget_ms)) * 1'000'000LL;

    uint64_t read_total = 0;
    uint64_t offset     = 0;
    const int64_t t0    = clock.steady_ns();

    while (offset < probe_bytes) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, probe_bytes - offset));
        auto res = fs.read_range(file_path, offset, take);
        if (!res.ok() || res.value().empty()) {
            break;
        }
        read_total += res.value().size();
        offset     += res.value().size();
        if (clock.steady_ns() - t0 >= budget_ns) {
            break;
        }
    }

    const int64_t elapsed_ns = clock.steady_ns() - t0;
    if (read_total == 0) {
        return 0.0;
    }
    if (elapsed_ns <= 0) {
        return 3.5; // Synthetic clock fallback
    }
    const double seconds = static_cast<double>(elapsed_ns) * 1e-9;
    return static_cast<double>(read_total) / (seconds * 1e9);
}

GpuArch parse_gpu_arch_name(std::string_view s) noexcept {
    if (s == "gfx11")  return GpuArch::Gfx11;
    if (s == "gfx12")  return GpuArch::Gfx12;
    if (s == "gfx103") return GpuArch::Gfx103;
    return GpuArch::Unknown;
}

} // namespace

std::filesystem::path calibration_cache_path(
    const std::filesystem::path& config_dir,
    const std::string& hardware_signature) {
    return config_dir / "hw-calibration" / (hardware_signature + ".json");
}

std::string serialize_calibration_json(const HardwareCalibration& cal) {
    nlohmann::json j;
    j["schema_version"]          = cal.schema_version;
    j["hardware_signature"]      = cal.hardware_signature;
    j["measured_epoch_ns"]       = cal.measured_epoch_ns;
    j["elapsed_ms"]              = cal.elapsed_ms;
    j["host_ram_bandwidth_gbps"] = cal.host_ram_bandwidth_gbps;
    j["nvme_seq_read_gbps"]      = cal.nvme_seq_read_gbps;

    nlohmann::json gpus = nlohmann::json::array();
    for (const auto& g : cal.gpus) {
        gpus.push_back({
            {"rocm_ordinal", g.rocm_ordinal},
            {"arch", std::string(gpu_arch_name(g.arch))},
            {"gfx_target_version", g.gfx_target_version},
            {"gddr_bandwidth_gbps", g.gddr_bandwidth_gbps},
            {"read_only_512_mib_gbps", g.read_only_512_mib_gbps},
            {"d2d_copy_512_mib_gbps", g.d2d_copy_512_mib_gbps},
            {"pcie_h2d_224_mib_gbps", g.pcie_h2d_224_mib_gbps},
            {"p2p_bandwidth_gbps", g.p2p_bandwidth_gbps},
            {"p2p_supported", g.p2p_supported},
            {"measured_on_gpu", g.measured_on_gpu},
        });
    }
    j["gpus"] = std::move(gpus);
    return j.dump(2);
}

Result<HardwareCalibration> deserialize_calibration_json(std::string_view json_text) {
    nlohmann::json j = nlohmann::json::parse(json_text.begin(), json_text.end(), nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return Status::Error(ErrorCode::CorruptFormat, "invalid calibration JSON");
    }

    if (!j.contains("schema_version") || !j["schema_version"].is_number_unsigned() ||
        !j.contains("hardware_signature") || !j["hardware_signature"].is_string() ||
        !j.contains("host_ram_bandwidth_gbps") || !j["host_ram_bandwidth_gbps"].is_number()) {
        return Status::Error(ErrorCode::CorruptFormat, "calibration JSON missing required fields");
    }

    HardwareCalibration cal;
    cal.schema_version          = j["schema_version"].get<uint32_t>();
    cal.hardware_signature      = j["hardware_signature"].get<std::string>();
    cal.measured_epoch_ns       = j.value("measured_epoch_ns", int64_t{0});
    cal.elapsed_ms              = j.value("elapsed_ms", 0.0);
    cal.host_ram_bandwidth_gbps = j["host_ram_bandwidth_gbps"].get<double>();
    cal.nvme_seq_read_gbps      = j.value("nvme_seq_read_gbps", 0.0);

    if (cal.schema_version != HardwareCalibration::kCurrentSchemaVersion) {
        return Status::Error(ErrorCode::StaleCache, "calibration schema_version mismatch");
    }
    if (cal.hardware_signature.empty() ||
        !std::isfinite(cal.host_ram_bandwidth_gbps) || cal.host_ram_bandwidth_gbps <= 0.0) {
        return Status::Error(ErrorCode::CorruptFormat, "calibration JSON has invalid bandwidth or signature");
    }

    if (j.contains("gpus") && j["gpus"].is_array()) {
        for (const auto& item : j["gpus"]) {
            if (!item.is_object()) {
                return Status::Error(ErrorCode::CorruptFormat, "invalid GPU entry in calibration JSON");
            }
            GpuCalibration g;
            g.rocm_ordinal           = item.value("rocm_ordinal", 0);
            g.arch                   = parse_gpu_arch_name(item.value("arch", std::string("unknown")));
            g.gfx_target_version     = item.value("gfx_target_version", uint32_t{0});
            g.gddr_bandwidth_gbps    = item.value("gddr_bandwidth_gbps", 0.0);
            g.read_only_512_mib_gbps = item.value("read_only_512_mib_gbps", 0.0);
            g.d2d_copy_512_mib_gbps  = item.value("d2d_copy_512_mib_gbps", 0.0);
            g.pcie_h2d_224_mib_gbps  = item.value("pcie_h2d_224_mib_gbps", 0.0);
            g.p2p_bandwidth_gbps     = item.value("p2p_bandwidth_gbps", 0.0);
            g.p2p_supported          = item.value("p2p_supported", false);
            g.measured_on_gpu        = item.value("measured_on_gpu", false);
            cal.gpus.push_back(g);
        }
    }

    return cal;
}

Result<HardwareCalibration> run_or_load_calibration(
    const HardwareSnapshot& hw,
    const CalibrationOptions& options,
    const IClock* clock_ptr,
    const IFileSystem* fs_ptr) {
    RealClock real_clock;
    RealFileSystem real_fs;
    const IClock& clock   = clock_ptr ? *clock_ptr : real_clock;
    const IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;

    const std::string sig = compute_hardware_signature(hw);
    const int64_t now_epoch_ns = clock.system_epoch_ns();
    const std::filesystem::path cache_file =
        options.config_dir.empty() ? std::filesystem::path{} : calibration_cache_path(options.config_dir, sig);

    // 1. Try loading cached calibration if present, matching signature, and not stale.
    if (!options.force_recalibrate && !cache_file.empty() && fs.is_regular_file(cache_file)) {
        auto raw = fs.read_all(cache_file);
        if (raw.ok()) {
            const std::string_view sv(reinterpret_cast<const char*>(raw.value().data()), raw.value().size());
            auto parsed = deserialize_calibration_json(sv);
            if (parsed.ok()) {
                const auto& cached = parsed.value();
                const int64_t age_ns = now_epoch_ns - cached.measured_epoch_ns;
                const int64_t max_age_ns = options.max_age_seconds > 0
                                               ? (options.max_age_seconds * 1'000'000'000LL)
                                               : std::numeric_limits<int64_t>::max();
                const bool sig_ok = (cached.hardware_signature == sig);
                const bool age_ok = (age_ns >= 0 && age_ns <= max_age_ns);
                if (sig_ok && age_ok) {
                    HardwareCalibration out = cached;
                    out.from_cache = true;
                    return out;
                }
            }
        }
    }

    // 2. Run fast <= 200 ms micro-calibration.
    const int64_t t_start = clock.steady_ns();

    HardwareCalibration cal;
    cal.schema_version     = HardwareCalibration::kCurrentSchemaVersion;
    cal.hardware_signature = sig;
    cal.measured_epoch_ns  = now_epoch_ns;
    cal.from_cache         = false;

    const uint32_t ram_budget = std::max<uint32_t>(20u, options.time_budget_ms / 3);
    cal.host_ram_bandwidth_gbps = measure_host_ram_bandwidth_gbps(clock, options.ram_buffer_bytes, ram_budget);

    const uint32_t nvme_budget = std::max<uint32_t>(10u, options.time_budget_ms / 4);
    cal.nvme_seq_read_gbps = measure_nvme_seq_read_gbps(options.nvme_probe_file, clock, fs, nvme_budget);

    // Analytic GPU baselines (overridden if runtime GPU calibrator hook is supplied).
    const bool p2p_fault = !FaultInjector::instance().check(kFaultP2pUnavailable).ok();
    const size_t discrete_count = static_cast<size_t>(std::count_if(
        hw.gpus.begin(), hw.gpus.end(), [](const GpuDeviceInfo& g) { return g.is_discrete && g.is_free; }));

    for (const auto& g : hw.gpus) {
        GpuCalibration gc;
        gc.rocm_ordinal        = g.rocm_ordinal;
        gc.arch                = g.arch;
        gc.gfx_target_version  = g.gfx_target_version;
        gc.gddr_bandwidth_gbps = estimate_gpu_bandwidth_gbps(g.gfx_target_version, g.vram_total_mib, g.is_unified);
        gc.p2p_supported       = (!hw.is_windows && !g.is_unified && g.is_discrete && discrete_count >= 2 && !p2p_fault);
        gc.p2p_bandwidth_gbps  = gc.p2p_supported ? 24.0 : 0.0;
        gc.measured_on_gpu     = false;
        cal.gpus.push_back(gc);
    }

    if (options.gpu_calibrator) {
        options.gpu_calibrator(hw, cal.gpus);
    }

    const int64_t t_end = clock.steady_ns();
    cal.elapsed_ms = std::max(0.0, static_cast<double>(t_end - t_start) * 1e-6);

    // 3. Persist cache to disk (best-effort; disk failures never break startup).
    if (!cache_file.empty()) {
        if (fs.create_directories(cache_file.parent_path()).ok()) {
            const std::string json = serialize_calibration_json(cal);
            (void) fs.write_all(
                cache_file,
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(json.data()), json.size()));
        }
    }

    return cal;
}

} // namespace valinor::core
