#include <doctest.h>

#include "valinor/core/calibration.hpp"
#include "valinor/core/fault_injector.hpp"

#include <filesystem>
#include <vector>

using namespace valinor::core;

namespace {

class FakeClock final : public IClock {
public:
    mutable int64_t steady = 1'000'000'000LL;
    int64_t         step   = 5'000'000LL;
    int64_t         epoch  = 1'700'000'000'000'000'000LL;

    int64_t steady_ns() const override {
        steady += step;
        return steady;
    }
    int64_t system_epoch_ns() const override {
        return epoch;
    }
};

HardwareSnapshot make_sample_hw(uint64_t ram_mib = 65536) {
    HardwareSnapshot hw;
    hw.probed        = true;
    hw.is_windows    = false;
    hw.cpu_cores     = 16;
    hw.ram_total_mib = ram_mib;
    hw.ram_avail_mib = ram_mib - 4096;

    GpuDeviceInfo g0;
    g0.rocm_ordinal       = 0;
    g0.gfx_target_version = 110000;
    g0.arch               = GpuArch::Gfx11;
    g0.vram_total_mib     = 20480;
    g0.vram_free_mib      = 19800;
    g0.is_discrete        = true;
    g0.is_free            = true;

    GpuDeviceInfo g1 = g0;
    g1.rocm_ordinal       = 1;
    g1.gfx_target_version = 120001;
    g1.arch               = GpuArch::Gfx12;

    hw.gpus = {g0, g1};
    return hw;
}

} // namespace

TEST_CASE("Startup hardware micro-calibration completes within budget and round-trips disk cache") {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "valinor_test_calibration";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    RealFileSystem fs;
    REQUIRE(fs.create_directories(tmp_dir).ok());

    const auto probe_file = tmp_dir / "probe.bin";
    std::vector<uint8_t> dummy(4ULL * 1024 * 1024, 0x5A);
    REQUIRE(fs.write_all(probe_file, dummy).ok());

    const auto empty_file = tmp_dir / "empty.bin";
    REQUIRE(fs.write_all(empty_file, {}).ok());

    const HardwareSnapshot hw = make_sample_hw();

    CalibrationOptions opts;
    opts.config_dir       = tmp_dir / "cfg";
    opts.nvme_probe_file  = probe_file;
    opts.ram_buffer_bytes = 4ULL * 1024 * 1024;
    opts.time_budget_ms   = 150;
    opts.gpu_calibrator   = [](const HardwareSnapshot&, std::vector<GpuCalibration>& gpus) {
        for (auto& g : gpus) {
            g.gddr_bandwidth_gbps    = 795.0;
            g.read_only_512_mib_gbps = 795.0;
            g.d2d_copy_512_mib_gbps  = 712.5;
            g.pcie_h2d_224_mib_gbps  = 51.4;
            g.p2p_supported          = true;
            g.p2p_bandwidth_gbps     = 26.5;
            g.measured_on_gpu        = true;
        }
    };

    // First run: live measurement (<= 200 ms)
    auto r1 = run_or_load_calibration(hw, opts);
    REQUIRE(r1.ok());
    CHECK_FALSE(r1.value().from_cache);
    CHECK(r1.value().elapsed_ms <= 200.0);
    CHECK(r1.value().host_ram_bandwidth_gbps > 0.0);
    CHECK(r1.value().nvme_seq_read_gbps > 0.0);
    REQUIRE(r1.value().gpus.size() == 2);
    CHECK(r1.value().gpus[0].gddr_bandwidth_gbps == doctest::Approx(795.0));
    CHECK(r1.value().gpus[0].read_only_512_mib_gbps == doctest::Approx(795.0));
    CHECK(r1.value().gpus[0].d2d_copy_512_mib_gbps == doctest::Approx(712.5));
    CHECK(r1.value().gpus[0].pcie_h2d_224_mib_gbps == doctest::Approx(51.4));
    CHECK(r1.value().gpus[1].arch == GpuArch::Gfx12);
    CHECK(r1.value().gpus[0].measured_on_gpu);

    // Second run: hits disk cache instantly and preserves separate read-only vs D2D copy vs H2D metrics
    opts.gpu_calibrator = nullptr;
    auto r2 = run_or_load_calibration(hw, opts);
    REQUIRE(r2.ok());
    CHECK(r2.value().from_cache);
    CHECK(r2.value().hardware_signature == r1.value().hardware_signature);
    CHECK(r2.value().gpus[0].read_only_512_mib_gbps == doctest::Approx(795.0));
    CHECK(r2.value().gpus[0].d2d_copy_512_mib_gbps == doctest::Approx(712.5));
    CHECK(r2.value().gpus[0].pcie_h2d_224_mib_gbps == doctest::Approx(51.4));
    CHECK(r2.value().gpus[1].arch == GpuArch::Gfx12);

    // Hardware signature change triggers fresh calibration
    const HardwareSnapshot hw_changed = make_sample_hw(131072);
    auto r3 = run_or_load_calibration(hw_changed, opts);
    REQUIRE(r3.ok());
    CHECK_FALSE(r3.value().from_cache);
    CHECK(r3.value().hardware_signature != r1.value().hardware_signature);

    // Staleness invalidation via injectable IClock
    FakeClock clock;
    opts.max_age_seconds = 60;
    auto r4 = run_or_load_calibration(hw, opts, &clock, &fs);
    REQUIRE(r4.ok());
    CHECK_FALSE(r4.value().from_cache);

    auto r5 = run_or_load_calibration(hw, opts, &clock, &fs);
    REQUIRE(r5.ok());
    CHECK(r5.value().from_cache);

    clock.epoch += 120LL * 1'000'000'000LL;
    auto r6 = run_or_load_calibration(hw, opts, &clock, &fs);
    REQUIRE(r6.ok());
    CHECK_FALSE(r6.value().from_cache);

    // Zero-step synthetic clock fallback for RAM & NVMe + empty/missing NVMe probe files
    {
        FakeClock zero_clk;
        zero_clk.step = 0;
        CalibrationOptions no_cache_opts;
        no_cache_opts.nvme_probe_file  = probe_file;
        no_cache_opts.ram_buffer_bytes = 2ULL * 1024 * 1024;
        auto rz = run_or_load_calibration(hw, no_cache_opts, &zero_clk, &fs);
        REQUIRE(rz.ok());
        CHECK(rz.value().host_ram_bandwidth_gbps == doctest::Approx(50.0));
        CHECK(rz.value().nvme_seq_read_gbps == doctest::Approx(3.5));

        no_cache_opts.nvme_probe_file = empty_file;
        auto re = run_or_load_calibration(hw, no_cache_opts, &zero_clk, &fs);
        REQUIRE(re.ok());
        CHECK(re.value().nvme_seq_read_gbps == doctest::Approx(0.0));

        no_cache_opts.nvme_probe_file = tmp_dir / "missing.bin";
        auto rm = run_or_load_calibration(hw, no_cache_opts, &zero_clk, &fs);
        REQUIRE(rm.ok());
        CHECK(rm.value().nvme_seq_read_gbps == doctest::Approx(0.0));

        // NVMe read fault stops cleanly with 0.0 GB/s
        no_cache_opts.nvme_probe_file = probe_file;
        ScopedFault io_fail(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "read fail"), false, 1, 1);
        auto rf = run_or_load_calibration(hw, no_cache_opts, &clock, &fs);
        REQUIRE(rf.ok());
        CHECK(rf.value().nvme_seq_read_gbps == doctest::Approx(0.0));
    }

    // Corrupt JSON on disk gracefully falls back to fresh calibration
    const auto cache_p = calibration_cache_path(opts.config_dir, compute_hardware_signature(hw));
    const std::string garbage = "{broken json";
    REQUIRE(fs.write_all(cache_p, std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(garbage.data()), garbage.size())).ok());
    auto r7 = run_or_load_calibration(hw, opts, &clock, &fs);
    REQUIRE(r7.ok());
    CHECK_FALSE(r7.value().from_cache);

    // Deserialize edge & error branches (gfx103, unknown arch, missing fields, non-object gpu entry)
    CHECK_FALSE(deserialize_calibration_json("not json").ok());
    CHECK_FALSE(deserialize_calibration_json("[]").ok());
    CHECK_FALSE(deserialize_calibration_json(R"({"schema_version":1})").ok());
    CHECK_FALSE(deserialize_calibration_json(R"({"schema_version":"bad","hardware_signature":"a","host_ram_bandwidth_gbps":50})").ok());
    CHECK_FALSE(deserialize_calibration_json(R"({"schema_version":1,"hardware_signature":123,"host_ram_bandwidth_gbps":50})").ok());
    CHECK_FALSE(deserialize_calibration_json(R"({"schema_version":1,"hardware_signature":"a","host_ram_bandwidth_gbps":"bad"})").ok());
    CHECK_FALSE(deserialize_calibration_json(R"({"schema_version":99,"hardware_signature":"abc","host_ram_bandwidth_gbps":50})").ok());
    CHECK_FALSE(deserialize_calibration_json(R"({"schema_version":1,"hardware_signature":"","host_ram_bandwidth_gbps":50})").ok());
    CHECK_FALSE(deserialize_calibration_json(R"({"schema_version":1,"hardware_signature":"a","host_ram_bandwidth_gbps":-1})").ok());
    CHECK_FALSE(deserialize_calibration_json(R"({"schema_version":1,"hardware_signature":"abc","host_ram_bandwidth_gbps":50,"gpus":[123]})").ok());

    auto no_gpus = deserialize_calibration_json(
        R"({"schema_version":1,"hardware_signature":"sig","host_ram_bandwidth_gbps":50})");
    REQUIRE(no_gpus.ok());
    CHECK(no_gpus.value().gpus.empty());

    // Slow clock hitting NVMe time budget + Windows / unified / single-GPU P2P flags + max_age_seconds == 0
    {
        FakeClock slow_clk;
        slow_clk.step = 200'000'000LL; // 200 ms per step -> hits budget immediately after 1 chunk
        HardwareSnapshot win_hw = make_sample_hw();
        win_hw.is_windows = true;
        win_hw.gpus[1].is_unified  = true;
        win_hw.gpus[1].is_discrete = false;
        CalibrationOptions win_opts;
        win_opts.nvme_probe_file  = probe_file;
        win_opts.ram_buffer_bytes = 2ULL * 1024 * 1024;
        win_opts.max_age_seconds  = 0;
        win_opts.config_dir       = tmp_dir / "cfg_win";
        auto rw1 = run_or_load_calibration(win_hw, win_opts, &slow_clk, &fs);
        REQUIRE(rw1.ok());
        CHECK_FALSE(rw1.value().gpus[0].p2p_supported);
        auto rw2 = run_or_load_calibration(win_hw, win_opts, &slow_clk, &fs);
        REQUIRE(rw2.ok());
        CHECK(rw2.value().from_cache);
    }

    auto valid_arches = deserialize_calibration_json(
        R"({"schema_version":1,"hardware_signature":"sig","host_ram_bandwidth_gbps":50,"gpus":[{"arch":"gfx11"},{"arch":"gfx12"},{"arch":"gfx103"},{"arch":"bogus"}]})");
    REQUIRE(valid_arches.ok());
    REQUIRE(valid_arches.value().gpus.size() == 4);
    CHECK(valid_arches.value().gpus[0].arch == GpuArch::Gfx11);
    CHECK(valid_arches.value().gpus[1].arch == GpuArch::Gfx12);
    CHECK(valid_arches.value().gpus[2].arch == GpuArch::Gfx103);
    CHECK(valid_arches.value().gpus[3].arch == GpuArch::Unknown);
    // Legacy JSON without read_only_512_mib_gbps / d2d_copy_512_mib_gbps / pcie_h2d_224_mib_gbps defaults cleanly to 0.0
    CHECK(valid_arches.value().gpus[0].read_only_512_mib_gbps == doctest::Approx(0.0));
    CHECK(valid_arches.value().gpus[0].d2d_copy_512_mib_gbps == doctest::Approx(0.0));
    CHECK(valid_arches.value().gpus[0].pcie_h2d_224_mib_gbps == doctest::Approx(0.0));

    // FaultInjector: P2P unavailable + disk full still returns valid in-memory calibration
    {
        ScopedFault f_p2p(kFaultP2pUnavailable, Status::Error(ErrorCode::UnsupportedHardware, "no p2p"), true);
        ScopedFault f_disk(kFaultDiskFull, Status::Error(ErrorCode::IoError, "disk full"), true);
        opts.force_recalibrate = true;
        auto r8 = run_or_load_calibration(hw, opts, &clock, &fs);
        REQUIRE(r8.ok());
        CHECK_FALSE(r8.value().gpus[0].p2p_supported);
    }

    std::filesystem::remove_all(tmp_dir, ec);
}
