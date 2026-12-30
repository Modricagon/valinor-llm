#include <doctest.h>

#include "valinor/core/autopilot.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/runtime/tp_world.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine::runtime;

namespace {

class MockGraphExecutable final : public IGraphExecutable {
public:
    explicit MockGraphExecutable(std::function<Status()> on_launch)
        : on_launch_(std::move(on_launch)) {}

    Status launch(HipStream&) const override {
        return on_launch_();
    }

private:
    std::function<Status()> on_launch_;
};

class MockGraphBackend final : public IGraphBackend {
public:
    bool   fail_next_capture = false;
    size_t capture_calls     = 0;

    Result<std::unique_ptr<IGraphExecutable>> capture(
        HipStream& stream,
        const GraphRecordFn& record_fn) override {
        ++capture_calls;
        if (fail_next_capture) {
            fail_next_capture = false;
            return Status::Error(ErrorCode::InternalError, "simulated backend capture failure");
        }
        // Record once to validate record_fn and return an executable that replays it.
        auto st = record_fn(stream);
        if (!st.ok()) {
            return st;
        }
        return std::unique_ptr<IGraphExecutable>(
            std::make_unique<MockGraphExecutable>([record_fn, &stream]() {
                return record_fn(stream);
            }));
    }
};

} // namespace

// ---------------------------------------------------------------------------
// 1. HotLoopGuard, GCN arch parsing, preferred device selection & RAII guards
// ---------------------------------------------------------------------------
TEST_CASE("HotLoopGuard nesting, move semantics, and allocation rejection") {
    HotLoopGuard::reset_violation_count();
    CHECK_FALSE(HotLoopGuard::is_active());
    CHECK(HotLoopGuard::depth() == 0);
    CHECK(HotLoopGuard::violation_count() == 0);

    {
        HotLoopGuard g1;
        CHECK(HotLoopGuard::is_active());
        CHECK(HotLoopGuard::depth() == 1);

        {
            HotLoopGuard g2;
            CHECK(HotLoopGuard::depth() == 2);

            HotLoopGuard g3 = std::move(g2);
            CHECK(HotLoopGuard::depth() == 2);

            HotLoopGuard g4;
            CHECK(HotLoopGuard::depth() == 3);
            g4 = std::move(g3);
            CHECK(HotLoopGuard::depth() == 2);
        }
        CHECK(HotLoopGuard::depth() == 1);

        // Both HipDeviceBuffer and HipPinnedBuffer MUST fail inside HotLoopGuard
        auto dev_res = HipDeviceBuffer::allocate(256, 0);
        CHECK_FALSE(dev_res.ok());
        CHECK(dev_res.error_code() == ErrorCode::InternalError);

        auto pin_res = HipPinnedBuffer::allocate(256);
        CHECK_FALSE(pin_res.ok());
        CHECK(pin_res.error_code() == ErrorCode::InternalError);

        VramZoneBudget b{};
        b.static_weights_bytes = 256;
        auto arena_res = VramArena::create(0, b);
        CHECK_FALSE(arena_res.ok());
        CHECK(arena_res.error_code() == ErrorCode::InternalError);

        CHECK(HotLoopGuard::violation_count() >= 3);
    }

    CHECK_FALSE(HotLoopGuard::is_active());
    CHECK(HotLoopGuard::depth() == 0);
    HotLoopGuard::reset_violation_count();
    CHECK(HotLoopGuard::violation_count() == 0);
}

TEST_CASE("parse_gcn_arch_name and select_preferred_hip_device") {
    auto p12 = parse_gcn_arch_name("gfx1201");
    CHECK(p12.gfx_target_version == 120001);
    CHECK(p12.arch == GpuArch::Gfx12);
    CHECK_FALSE(p12.is_unified);

    auto p11 = parse_gcn_arch_name("gfx1100:sramecc-:xnack-");
    CHECK(p11.gfx_target_version == 110000);
    CHECK(p11.arch == GpuArch::Gfx11);
    CHECK_FALSE(p11.is_unified);

    auto p1151 = parse_gcn_arch_name("GFX1151");
    CHECK(p1151.gfx_target_version == 110501);
    CHECK(p1151.arch == GpuArch::Gfx11);
    CHECK(p1151.is_unified);

    auto p1036 = parse_gcn_arch_name("gfx1036");
    CHECK(p1036.gfx_target_version == 100306);
    CHECK(p1036.arch == GpuArch::Gfx103);

    CHECK(parse_gcn_arch_name("gfx11-generic").arch == GpuArch::Gfx11);
    CHECK(parse_gcn_arch_name("gfx12-generic").arch == GpuArch::Gfx12);
    CHECK(parse_gcn_arch_name("gfx10-3-generic").arch == GpuArch::Gfx103);

    auto p90a = parse_gcn_arch_name("gfx90a");
    CHECK(p90a.gfx_target_version == 90010);
    CHECK(p90a.arch == GpuArch::Unknown);

    // Malformed / short strings
    CHECK(parse_gcn_arch_name("").arch == GpuArch::Unknown);
    CHECK(parse_gcn_arch_name("gfx12").arch == GpuArch::Unknown);
    CHECK(parse_gcn_arch_name("abc1201").arch == GpuArch::Unknown);
    CHECK(parse_gcn_arch_name("gfx12zz").arch == GpuArch::Unknown);
    CHECK(parse_gcn_arch_name("gfx1a01").arch == GpuArch::Unknown);
    CHECK(parse_gcn_arch_name("gfx000").arch == GpuArch::Unknown);

    // Device selection
    CHECK(select_preferred_hip_device({}).error_code() == ErrorCode::NotFound);

    HipDeviceInfo igpu{};
    igpu.device_id        = 0;
    igpu.gcn_arch_name    = "gfx1036";
    igpu.arch             = GpuArch::Gfx103;
    igpu.vram_total_bytes = 44ULL << 30;
    igpu.is_integrated    = true;
    igpu.is_unified       = true;
    igpu.warp_size        = 32;
    igpu.wave32_valid     = true;

    std::vector<HipDeviceInfo> only_igpu = {igpu};
    CHECK(select_preferred_hip_device(only_igpu).error_code() == ErrorCode::UnsupportedHardware);

    HipDeviceInfo rx9070{};
    rx9070.device_id        = 1;
    rx9070.gcn_arch_name    = "gfx1201";
    rx9070.arch             = GpuArch::Gfx12;
    rx9070.vram_total_bytes = 16ULL << 30;
    rx9070.is_integrated    = false;
    rx9070.is_unified       = false;
    rx9070.warp_size        = 32;
    rx9070.wave32_valid     = true;

    HipDeviceInfo rx7900xt{};
    rx7900xt.device_id        = 2;
    rx7900xt.gcn_arch_name    = "gfx1100";
    rx7900xt.arch             = GpuArch::Gfx11;
    rx7900xt.vram_total_bytes = 20ULL << 30;
    rx7900xt.warp_size        = 32;
    rx7900xt.wave32_valid     = true;

    HipDeviceInfo rx7900xtx = rx7900xt;
    rx7900xtx.device_id        = 3;
    rx7900xtx.vram_total_bytes = 24ULL << 30;

    HipDeviceInfo strix{};
    strix.device_id        = 4;
    strix.gcn_arch_name    = "gfx1151";
    strix.arch             = GpuArch::Gfx11;
    strix.vram_total_bytes = 96ULL << 30;
    strix.is_unified       = true;
    strix.warp_size        = 32;
    strix.wave32_valid     = true;

    // Skips gfx1036 iGPU and selects discrete gfx1201
    {
        std::vector<HipDeviceInfo> devs = {igpu, rx9070};
        auto sel = select_preferred_hip_device(devs);
        REQUIRE(sel.ok());
        CHECK(sel.value() == 1);
    }
    // Prefers larger VRAM within same tier (7900 XTX over 7900 XT)
    {
        std::vector<HipDeviceInfo> devs = {rx7900xt, rx7900xtx};
        auto sel = select_preferred_hip_device(devs);
        REQUIRE(sel.ok());
        CHECK(sel.value() == 3);
    }
    // Unified Strix Halo selected when alone, discrete preferred when both present
    {
        std::vector<HipDeviceInfo> devs = {igpu, strix};
        auto sel = select_preferred_hip_device(devs);
        REQUIRE(sel.ok());
        CHECK(sel.value() == 4);
    }
    {
        std::vector<HipDeviceInfo> devs = {strix, rx7900xt};
        auto sel = select_preferred_hip_device(devs);
        REQUIRE(sel.ok());
        CHECK(sel.value() == 2);
    }
}

TEST_CASE("HIP RAII argument validation and fault injection paths") {
    FaultInjector::instance().clear_all();

    CHECK(HipDeviceBuffer::allocate(0, 0).error_code() == ErrorCode::InvalidArgument);
    CHECK(HipPinnedBuffer::allocate(0).error_code() == ErrorCode::InvalidArgument);
    CHECK(HipDeviceGuard::make(-1).error_code() == ErrorCode::InvalidArgument);
    CHECK(HipModule::load_data(nullptr, 0, 0).error_code() == ErrorCode::InvalidArgument);
    CHECK(HipModule::load_file({}, 0).error_code() == ErrorCode::InvalidArgument);

    {
        ScopedFault f(kFaultHipOom, Status::Error(ErrorCode::OutOfMemory, "sim hip oom"), true);
        CHECK(HipDeviceBuffer::allocate(1024, 0).error_code() == ErrorCode::OutOfMemory);
    }
    {
        ScopedFault f(kFaultHipPinnedOom, Status::Error(ErrorCode::OutOfMemory, "sim pinned oom"), true);
        CHECK(HipPinnedBuffer::allocate(1024).error_code() == ErrorCode::OutOfMemory);
    }
    {
        ScopedFault f(kFaultHipDeviceInitFail, Status::Error(ErrorCode::InternalError, "sim init fail"), true);
        CHECK_FALSE(query_hip_device_info().ok());
        CHECK_FALSE(HipDeviceGuard::make(0).ok());
        CHECK_FALSE(HipStream::create(0).ok());
        CHECK_FALSE(HipEvent::create(0).ok());
    }
    {
        ScopedFault f(kFaultGraphCaptureFail, Status::Error(ErrorCode::InternalError, "sim graph fail"), true);
        HipStream empty_stream;
        CHECK_FALSE(HipGraph::begin_capture(empty_stream).ok());
    }
    {
        ScopedFault f(kFaultModuleLoadFail, Status::Error(ErrorCode::IoError, "sim mod fail"), true);
        int dummy = 0;
        CHECK_FALSE(HipModule::load_data(&dummy, sizeof(dummy), 0).ok());
        CHECK_FALSE(HipModule::load_file("fake.hsaco", 0).ok());
    }

    // Default-constructed null handles return clean InvalidArgument
    HipStream null_stream;
    HipEvent  null_event;
    HipGraph  null_graph;
    HipGraphExec null_exec;
    HipModule null_mod;
    HipFunction null_fn;
    HipDeviceBuffer null_dev;
    HipPinnedBuffer null_pin;

    CHECK_FALSE(null_stream.valid());
    CHECK(null_stream.synchronize().code == ErrorCode::InvalidArgument);
    CHECK(null_stream.query_complete().error_code() == ErrorCode::InvalidArgument);
    CHECK(null_stream.wait(null_event).code == ErrorCode::InvalidArgument);
    CHECK(null_stream.record(null_event).code == ErrorCode::InvalidArgument);

    CHECK_FALSE(null_event.valid());
    CHECK(null_event.synchronize().code == ErrorCode::InvalidArgument);
    CHECK(null_event.query_complete().error_code() == ErrorCode::InvalidArgument);
    CHECK(HipEvent::elapsed_ms(null_event, null_event).error_code() == ErrorCode::InvalidArgument);

    CHECK(HipGraph::begin_capture(null_stream).code == ErrorCode::InvalidArgument);
    CHECK(HipGraph::end_capture(null_stream).error_code() == ErrorCode::InvalidArgument);
    HipGraph::abort_capture(null_stream);
    CHECK(null_graph.instantiate().error_code() == ErrorCode::InvalidArgument);
    CHECK(null_graph.node_count().error_code() == ErrorCode::InvalidArgument);
    CHECK(null_exec.launch(null_stream).code == ErrorCode::InvalidArgument);

    CHECK(null_mod.get_function("k").error_code() == ErrorCode::InvalidArgument);
    CHECK(null_fn.launch(1, 1, 1, 32, 1, 1, 0, null_stream, nullptr).code == ErrorCode::InvalidArgument);

    CHECK(null_dev.free().ok());
    CHECK(null_pin.free().ok());
    int val = 0;
    CHECK(null_dev.copy_from_host(&val, 0).ok());
    CHECK(null_dev.copy_to_host(&val, 0).ok());
    CHECK(null_dev.copy_from_host(&val, 4).code == ErrorCode::InvalidArgument);
    CHECK(null_dev.copy_to_host(&val, 4).code == ErrorCode::InvalidArgument);
    CHECK(null_dev.copy_from_host_async(&val, 0, null_stream).ok());
    CHECK(null_dev.copy_from_host_async(&val, 4, null_stream).code == ErrorCode::InvalidArgument);
    CHECK(null_dev.copy_to_host_async(&val, 0, null_stream).ok());
    CHECK(null_dev.copy_to_host_async(&val, 4, null_stream).code == ErrorCode::InvalidArgument);
    CHECK(null_dev.copy_from_device_async(&val, 0, null_stream).ok());
    CHECK(null_dev.copy_from_device_async(&val, 4, null_stream).code == ErrorCode::InvalidArgument);
    CHECK(null_dev.memset_async(0, 0, null_stream).ok());
    CHECK(null_dev.memset_async(0, 4, null_stream).code == ErrorCode::InvalidArgument);

    // Move construction / assignment on empty handles
    HipDeviceGuard dg1;
    HipDeviceGuard dg2 = std::move(dg1);
    dg1 = std::move(dg2);
    CHECK_FALSE(dg1.active());

    HipStream s2 = std::move(null_stream);
    null_stream  = std::move(s2);
    HipEvent e2  = std::move(null_event);
    null_event   = std::move(e2);
    HipGraph g2  = std::move(null_graph);
    null_graph   = std::move(g2);
    HipGraphExec x2 = std::move(null_exec);
    null_exec       = std::move(x2);
    HipModule m2    = std::move(null_mod);
    null_mod        = std::move(m2);
    HipDeviceBuffer b2 = std::move(null_dev);
    null_dev           = std::move(b2);
    HipPinnedBuffer p2 = std::move(null_pin);
    null_pin           = std::move(p2);

    if (!hip_runtime_compiled()) {
        CHECK(query_hip_device_info().error_code() == ErrorCode::UnsupportedHardware);
        CHECK(HipDeviceGuard::make(0).error_code() == ErrorCode::UnsupportedHardware);
        CHECK(HipStream::create(0).error_code() == ErrorCode::UnsupportedHardware);
        CHECK(HipEvent::create(0).error_code() == ErrorCode::UnsupportedHardware);
        CHECK(HipDeviceBuffer::allocate(256, 0).error_code() == ErrorCode::UnsupportedHardware);
        CHECK(HipPinnedBuffer::allocate(256).error_code() == ErrorCode::UnsupportedHardware);
        int img = 0;
        CHECK(HipModule::load_data(&img, sizeof(img), 0).error_code() == ErrorCode::UnsupportedHardware);
        CHECK(HipModule::load_file("x.hsaco", 0).error_code() == ErrorCode::UnsupportedHardware);
        CHECK(measure_gpu_bandwidth_512_mib(0, 1u, 1u).error_code() == ErrorCode::UnsupportedHardware);
        CHECK_FALSE(static_cast<bool>(make_hip_gpu_calibrator_hook()));
    }
}

// ---------------------------------------------------------------------------
// 2. 4-Zone VRAM Allocator Planners & Ledgers (Bump, Prefill, DynamicPool)
// ---------------------------------------------------------------------------
TEST_CASE("VRAM enums, alignment helpers, BumpLedger, and PrefillScratchConfig") {
    CHECK(vram_zone_name(VramZoneId::StaticWeights) == "StaticWeights");
    CHECK(vram_zone_name(VramZoneId::StateAndKv) == "StateAndKv");
    CHECK(vram_zone_name(VramZoneId::ActivationScratch) == "ActivationScratch");
    CHECK(vram_zone_name(VramZoneId::DynamicPool) == "DynamicPool");
    CHECK(vram_zone_name(static_cast<VramZoneId>(99)) == "Unknown");

    CHECK(kv_backing_mode_name(KvBackingMode::Vram) == "Vram");
    CHECK(kv_backing_mode_name(KvBackingMode::HostMappedSparse) == "HostMappedSparse");
    CHECK(kv_backing_mode_name(static_cast<KvBackingMode>(99)) == "Unknown");

    CHECK(lease_owner_kind_name(LeaseOwnerKind::MoeCache) == "MoeCache");
    CHECK(lease_owner_kind_name(LeaseOwnerKind::DrafterWeights) == "DrafterWeights");
    CHECK(lease_owner_kind_name(LeaseOwnerKind::VisionEncoder) == "VisionEncoder");
    CHECK(lease_owner_kind_name(LeaseOwnerKind::PrefillStaging) == "PrefillStaging");
    CHECK(lease_owner_kind_name(static_cast<LeaseOwnerKind>(99)) == "Unknown");

    CHECK_FALSE(is_power_of_two(0));
    CHECK(is_power_of_two(1));
    CHECK(is_power_of_two(256));
    CHECK_FALSE(is_power_of_two(300));

    CHECK_FALSE(align_up_u64(10, 3).has_value());
    CHECK_FALSE(align_up_u64(std::numeric_limits<uint64_t>::max(), 256).has_value());
    CHECK(align_up_u64(0, 256).value() == 0);
    CHECK(align_up_u64(1, 256).value() == 256);
    CHECK(align_up_u64(256, 256).value() == 256);

    // BumpLedger
    BumpLedger bump(4096);
    CHECK(bump.capacity() == 4096);
    CHECK(bump.remaining() == 4096);
    CHECK(bump.allocate(0).error_code() == ErrorCode::InvalidArgument);
    CHECK(bump.allocate(64, 3).error_code() == ErrorCode::InvalidArgument);

    auto o1 = bump.allocate(100, 256);
    REQUIRE(o1.ok());
    CHECK(o1.value() == 0);

    auto o2 = bump.allocate(500, 256);
    REQUIRE(o2.ok());
    CHECK(o2.value() == 256);
    CHECK(bump.used() == 756);
    CHECK(bump.peak() == 756);
    CHECK(bump.allocation_count() == 2);

    // OOM check
    CHECK(bump.allocate(4000, 256).error_code() == ErrorCode::OutOfMemory);

    // Watermark reset preserves peak
    CHECK(bump.reset(5000).code == ErrorCode::InvalidArgument);
    REQUIRE(bump.reset(256).ok());
    CHECK(bump.used() == 256);
    CHECK(bump.peak() == 756);
    auto o3 = bump.allocate(1024, 512);
    REQUIRE(o3.ok());
    CHECK(o3.value() == 512);
    CHECK(bump.peak() == 1536);

    // n_kv bucket selection & --ubatch-fit-nkv
    CHECK(select_nkv_bucket(0) == 512);
    CHECK(select_nkv_bucket(512) == 512);
    CHECK(select_nkv_bucket(513) == 1024);
    CHECK(select_nkv_bucket(16000) == 16384);
    CHECK(select_nkv_bucket(1048576) == 1048576);
    CHECK(select_nkv_bucket(2000000) == 2000000);

    // Invalid PrefillScratchConfig variants
    PrefillScratchConfig bad_cfg{};
    bad_cfg.min_ubatch = 0;
    CHECK(fit_prefill_ubatch_for_nkv(bad_cfg, 1024).error_code() == ErrorCode::InvalidArgument);
    bad_cfg.min_ubatch = 128;
    bad_cfg.max_ubatch = 64;
    CHECK(fit_prefill_ubatch_for_nkv(bad_cfg, 1024).error_code() == ErrorCode::InvalidArgument);
    bad_cfg.max_ubatch  = 256;
    bad_cfg.ubatch_step = 0;
    CHECK(fit_prefill_ubatch_for_nkv(bad_cfg, 1024).error_code() == ErrorCode::InvalidArgument);

    // Exact min_ubatch fit (clamped == min_ubatch branch)
    PrefillScratchConfig exact_min{};
    exact_min.available_prefill_bytes = 64 * 1024;
    exact_min.bytes_per_token_base    = 1024;
    exact_min.bytes_per_token_nkv     = 0;
    exact_min.min_ubatch              = 64;
    exact_min.max_ubatch              = 2048;
    exact_min.ubatch_step             = 32;
    auto fit_min = fit_prefill_ubatch_for_nkv(exact_min, 512);
    REQUIRE(fit_min.ok());
    CHECK(fit_min.value().fitted_ubatch == 64);

    PrefillScratchConfig ovf_cfg{};
    ovf_cfg.available_prefill_bytes = 1ULL << 30;
    ovf_cfg.bytes_per_token_nkv     = std::numeric_limits<uint64_t>::max() / 2;
    CHECK(fit_prefill_ubatch_for_nkv(ovf_cfg, 1024).error_code() == ErrorCode::Overflow);

    PrefillScratchConfig ovf_sum{};
    ovf_sum.available_prefill_bytes = 1ULL << 30;
    ovf_sum.bytes_per_token_base    = std::numeric_limits<uint64_t>::max() - 10;
    ovf_sum.bytes_per_token_nkv     = 1;
    CHECK(fit_prefill_ubatch_for_nkv(ovf_sum, 512).error_code() == ErrorCode::Overflow);

    PrefillScratchConfig zero_cfg{};
    zero_cfg.available_prefill_bytes = 1024;
    auto z_fit = fit_prefill_ubatch_for_nkv(zero_cfg, 512);
    REQUIRE(z_fit.ok());
    CHECK(z_fit.value().fitted_ubatch == zero_cfg.max_ubatch);

    PrefillScratchConfig pcfg{};
    pcfg.available_prefill_bytes = 128ULL << 20; // 128 MiB
    pcfg.bytes_per_token_base    = 65536;        // 64 KiB/tok
    pcfg.bytes_per_token_nkv     = 16;           // 16 B/(tok*n_kv)
    pcfg.min_ubatch              = 64;
    pcfg.max_ubatch              = 2048;
    pcfg.ubatch_step             = 64;

    auto fit_short = fit_prefill_ubatch_for_nkv(pcfg, 2000);
    REQUIRE(fit_short.ok());
    CHECK(fit_short.value().bucket_n_kv == 2048);
    CHECK(fit_short.value().fitted_ubatch == 1344); // 128MiB / (64KiB + 32KiB) = 1365 -> step 64 -> 1344
    CHECK(fit_short.value().required_bytes <= pcfg.available_prefill_bytes);

    auto fit_long = fit_prefill_ubatch_for_nkv(pcfg, 65536);
    REQUIRE(fit_long.ok());
    CHECK(fit_long.value().bucket_n_kv == 65536);
    CHECK(fit_long.value().fitted_ubatch < fit_short.value().fitted_ubatch);
    CHECK(fit_long.value().fitted_ubatch >= pcfg.min_ubatch);

    pcfg.available_prefill_bytes = 1024;
    CHECK(fit_prefill_ubatch_for_nkv(pcfg, 65536).error_code() == ErrorCode::OutOfMemory);

    // WP 1B.2: 480K bucket + build_dense_prefill_scratch_config monotonic transitions (16K..1M)
    CHECK(select_nkv_bucket(491520) == 491520);
    CHECK(select_nkv_bucket(491521) == 524288);
    CHECK(select_nkv_bucket(1048576) == 1048576);
    CHECK(select_nkv_bucket(1200000) == 1200000);

    const auto muse_pcfg = build_dense_prefill_scratch_config(
        /*hidden_size=*/6656u, /*q_dim_local=*/4096u, /*kv_dim_local=*/256u,
        /*ffn_local=*/19968u, /*n_head_q_local=*/32u, /*max_ubatch=*/2048u);
    auto f16k  = fit_prefill_ubatch_for_nkv(muse_pcfg, 16384u);
    auto f32k  = fit_prefill_ubatch_for_nkv(muse_pcfg, 32768u);
    auto f64k  = fit_prefill_ubatch_for_nkv(muse_pcfg, 65536u);
    auto f128k = fit_prefill_ubatch_for_nkv(muse_pcfg, 131072u);
    auto f256k = fit_prefill_ubatch_for_nkv(muse_pcfg, 262144u);
    auto f480k = fit_prefill_ubatch_for_nkv(muse_pcfg, 491520u);
    auto f512k = fit_prefill_ubatch_for_nkv(muse_pcfg, 524288u);
    auto f1m   = fit_prefill_ubatch_for_nkv(muse_pcfg, 1048576u);
    REQUIRE((f16k.ok() && f32k.ok() && f64k.ok() && f128k.ok() && f256k.ok() && f480k.ok() && f512k.ok() && f1m.ok()));
    CHECK(f16k.value().bucket_n_kv == 16384u);
    CHECK(f32k.value().bucket_n_kv == 32768u);
    CHECK(f64k.value().bucket_n_kv == 65536u);
    CHECK(f128k.value().bucket_n_kv == 131072u);
    CHECK(f256k.value().bucket_n_kv == 262144u);
    CHECK(f480k.value().bucket_n_kv == 491520u);
    CHECK(f512k.value().bucket_n_kv == 524288u);
    CHECK(f1m.value().bucket_n_kv == 1048576u);
    CHECK(f16k.value().fitted_ubatch == 2048u);
    CHECK(f32k.value().fitted_ubatch == 2048u);
    CHECK(f64k.value().fitted_ubatch <= f32k.value().fitted_ubatch);
    CHECK(f128k.value().fitted_ubatch <= f64k.value().fitted_ubatch);
    CHECK(f256k.value().fitted_ubatch <= f128k.value().fitted_ubatch);
    CHECK(f480k.value().fitted_ubatch <= f256k.value().fitted_ubatch);
    CHECK(f512k.value().fitted_ubatch <= f480k.value().fitted_ubatch);
    CHECK(f1m.value().fitted_ubatch < f32k.value().fitted_ubatch);
    CHECK(f1m.value().fitted_ubatch >= muse_pcfg.min_ubatch);

    // Explicit tighter available_scratch_bytes override honored
    const auto tight_pcfg = build_dense_prefill_scratch_config(
        6656u, 4096u, 256u, 19968u, 32u, 2048u, 64ULL << 20);
    CHECK(tight_pcfg.available_prefill_bytes == (64ULL << 20));
    auto ftight = fit_prefill_ubatch_for_nkv(tight_pcfg, 16384u);
    REQUIRE(ftight.ok());
    CHECK(ftight.value().fitted_ubatch < 2048u);

    // WP 1B.2: select_overflow_ffn_layers interleaving invariants
    CHECK(select_overflow_ffn_layers(0u, 3u).empty());
    {
        auto m0 = select_overflow_ffn_layers(4u, 0u);
        REQUIRE(m0.size() == 4u);
        CHECK(std::count(m0.begin(), m0.end(), true) == 0);
    }
    {
        auto mall = select_overflow_ffn_layers(4u, 10u);
        REQUIRE(mall.size() == 4u);
        CHECK(std::count(mall.begin(), mall.end(), true) == 4);
    }
    {
        auto m4_1 = select_overflow_ffn_layers(4u, 1u);
        REQUIRE(m4_1.size() == 4u);
        CHECK_FALSE(m4_1[0]);
        CHECK(m4_1[1]);
        CHECK(std::count(m4_1.begin(), m4_1.end(), true) == 1);
    }
    {
        auto m4_2 = select_overflow_ffn_layers(4u, 2u);
        REQUIRE(m4_2.size() == 4u);
        CHECK_FALSE(m4_2[0]); // Layer 0 stays in VRAM for DMA overlap prologue!
        CHECK(std::count(m4_2.begin(), m4_2.end(), true) == 2);
    }
    {
        // Regression test (M1C): 52-layer Muse with K=6 places overflow layers at {1,11,20,30,39,49}
        // so every inter-overflow gap has >= 8 VRAM layers (hiding 1-slot PCIe H2D) and layers 50-51
        // stay in VRAM to overlap host-pinned drafter fc.weight H2D!
        auto m52_6 = select_overflow_ffn_layers(52u, 6u);
        REQUIRE(m52_6.size() == 52u);
        CHECK_FALSE(m52_6[0]);
        CHECK_FALSE(m52_6[50]);
        CHECK_FALSE(m52_6[51]);
        std::vector<uint32_t> idxs;
        for (uint32_t i = 0u; i < 52u; ++i) {
            if (m52_6[i]) {
                idxs.push_back(i);
            }
        }
        REQUIRE(idxs == std::vector<uint32_t>{1u, 11u, 20u, 30u, 39u, 49u});
        for (size_t j = 1u; j < idxs.size(); ++j) {
            CHECK(idxs[j] - idxs[j - 1u] - 1u >= 8u);
        }
    }
    {
        auto m52_9 = select_overflow_ffn_layers(52u, 9u);
        REQUIRE(m52_9.size() == 52u);
        CHECK_FALSE(m52_9[0]);
        CHECK(std::count(m52_9.begin(), m52_9.end(), true) == 9);
    }

    // WP 1C.4: DensePrefillSlabLayout dead-liveness aliasing invariants
    {
        // Muse-Glimmer 30B dims at ub=2048: Region 0 (52 MiB) + Region 1 (39.01 MiB) +
        // Region 2 (78 MiB) + Region 3 (52 MiB) == 221.01 MiB (>= 213.89 MiB single FFN layer!)
        const auto lo = compute_dense_prefill_slab_layout(2048u, 6656u, 4096u, 512u, 19968u, false);
        CHECK(lo.residual_off == 0u);
        CHECK(lo.loop_entry_off == 0u);
        CHECK((lo.h_norm_off % 256u) == 0u);
        CHECK((lo.ffn_hidden_off % 256u) == 0u);
        CHECK((lo.attn_fp8_scratch_off % 256u) == 0u);
        CHECK((lo.sublayer_off % 256u) == 0u);
        CHECK((lo.total_bytes % 256u) == 0u);
        CHECK(lo.h_norm_off == lo.wdown_fp8_scratch_off);
        CHECK(lo.sublayer_off == lo.swiglu_fp8_scratch_off);
        CHECK(lo.ffn_hidden_off == lo.q_off);
        // Region disjointness
        CHECK(lo.h_norm_off >= 2048ULL * 6656ULL * sizeof(float));
        CHECK(lo.ffn_hidden_off >= lo.h_norm_off + lo.wdown_fp8_scratch_b);
        CHECK(lo.attn_fp8_scratch_off >= lo.attn_out_off + 2048ULL * 4096ULL * sizeof(uint16_t));
        CHECK(lo.sublayer_off >= lo.ffn_hidden_off + 2048ULL * 19968ULL * sizeof(uint16_t));
        CHECK(lo.sublayer_off >= lo.attn_fp8_scratch_off + lo.attn_fp8_scratch_b);
        CHECK(lo.total_bytes >= lo.sublayer_off + lo.swiglu_fp8_scratch_b);
        // Scratch capacities satisfy FP8 activation quant requirements
        CHECK(lo.wdown_fp8_scratch_b >= 2048ULL * 19968ULL + 2048ULL * sizeof(float));
        CHECK(lo.attn_fp8_scratch_b >= 2048ULL * 6656ULL + 2048ULL * sizeof(float));
        CHECK(lo.swiglu_fp8_scratch_b >= 2048ULL * 6656ULL + 2048ULL * sizeof(float));
        // Compact total fits in ~221.01 MiB (reclaiming ~131 MiB vs unaliased prefill scratch!)
        CHECK(lo.total_bytes >= 214ULL * 1024ULL * 1024ULL);
        CHECK(lo.total_bytes <= 223ULL * 1024ULL * 1024ULL);

        // With needs_loop_entry_save == true: adds dedicated loop_entry_f32 inside Region 0
        const auto lo_loop = compute_dense_prefill_slab_layout(2048u, 6656u, 4096u, 512u, 19968u, true);
        CHECK(lo_loop.loop_entry_off == lo.h_norm_off);
        CHECK(lo_loop.h_norm_off > lo_loop.loop_entry_off);
        CHECK(lo_loop.total_bytes == lo.total_bytes + lo.h_norm_off);

        // Edge case: zero dims clamped safely & Q > H branch
        const auto lo_zero = compute_dense_prefill_slab_layout(0u, 0u, 0u, 0u, 0u, false);
        CHECK(lo_zero.total_bytes > 0u);
        const auto lo_qgt = compute_dense_prefill_slab_layout(64u, 256u, 512u, 128u, 512u, false);
        CHECK(lo_qgt.attn_fp8_scratch_b >= 64ULL * 512ULL + 64ULL * sizeof(float));

        // M1C regression: PrefillSlabTailStagePlan non-overlap & mode transitions on Muse 30B dims
        CHECK(prefill_tail_stage_mode_name(PrefillTailStageMode::None) == "None");
        CHECK(prefill_tail_stage_mode_name(PrefillTailStageMode::DownOnly) == "DownOnly");
        CHECK(prefill_tail_stage_mode_name(PrefillTailStageMode::GateUpThenDown) == "GateUpThenDown");
        CHECK(prefill_tail_stage_mode_name(PrefillTailStageMode::FullLayer) == "FullLayer");
        CHECK(prefill_tail_stage_mode_name(static_cast<PrefillTailStageMode>(99)) == "Unknown");

        const uint64_t slab_b    = lo.total_bytes; // ~221.01 MiB at ub=2048
        const uint64_t one_mat_b = 74760192ULL;    // 71.30 MiB (Muse Q4_K gate/up/down)
        const uint64_t gu_b      = one_mat_b * 2ULL;
        const uint64_t full_b    = one_mat_b * 3ULL;

        // T=64: active ~6.9 MiB, free tail ~214.1 MiB -> FullLayer fits with 0 overlap!
        const auto p_full = plan_prefill_slab_tail_staging(
            slab_b, 64u, 6656u, 4096u, 512u, 19968u, false, gu_b, one_mat_b, full_b);
        CHECK(p_full.mode == PrefillTailStageMode::FullLayer);
        CHECK(p_full.stage_offset == p_full.active_layout.total_bytes);
        CHECK((p_full.stage_offset % 256u) == 0u);
        CHECK(p_full.stage_offset + full_b <= slab_b);
        CHECK(p_full.stage_capacity == slab_b - p_full.stage_offset);

        // T=210, T=256, T=704 (short prompts; WP 1D.2 128-row FP8 padding moves exact GateUpThenDown crossover from 726 to 716):
        for (uint32_t t_short : {210u, 256u, 704u}) {
            const auto p_gu = plan_prefill_slab_tail_staging(
                slab_b, t_short, 6656u, 4096u, 512u, 19968u, false, gu_b, one_mat_b, full_b);
            CHECK(p_gu.mode == PrefillTailStageMode::GateUpThenDown);
            CHECK(p_gu.stage_offset == p_gu.active_layout.total_bytes);
            CHECK((p_gu.stage_offset % 256u) == 0u);
            CHECK(p_gu.stage_offset + gu_b <= slab_b);
            CHECK(p_gu.stage_offset + one_mat_b <= slab_b);
            // Verify strict disjointness from every active prefill region
            CHECK(p_gu.stage_offset >= p_gu.active_layout.sublayer_off + p_gu.active_layout.swiglu_fp8_scratch_b);
        }

        // WP 1D.2: Verify unaligned T=1656 pads FP8 scratch to T_pad=1664 safely, while T=2048/512 add 0 extra bytes!
        {
            const auto lo_1656 = compute_dense_prefill_slab_layout(1656u, 6656u, 4096u, 512u, 19968u, false);
            CHECK(lo_1656.wdown_fp8_scratch_b >= 1664ULL * 19968ULL + 1656ULL * sizeof(float));
            CHECK(lo_1656.swiglu_fp8_scratch_b >= 1664ULL * 6656ULL + 1656ULL * sizeof(float));
            CHECK(lo_1656.attn_fp8_scratch_b >= 1664ULL * 6656ULL + 1656ULL * sizeof(float));

            // T=2048 & T=512 are exact multiples of 128 -> zero extra VRAM in ActivationScratch!
            CHECK(lo.total_bytes == 231743488ULL);
            const auto lo_512 = compute_dense_prefill_slab_layout(512u, 6656u, 4096u, 512u, 19968u, false);
            CHECK(lo_512.wdown_fp8_scratch_b == 512ULL * 19968ULL + 2048ULL);
        }

        // T=800 & T=1023: gate+up no longer fits, DownOnly still fits cleanly!
        for (uint32_t t_mid : {800u, 1023u}) {
            const auto p_dn = plan_prefill_slab_tail_staging(
                slab_b, t_mid, 6656u, 4096u, 512u, 19968u, false, gu_b, one_mat_b, full_b);
            CHECK(p_dn.mode == PrefillTailStageMode::DownOnly);
            CHECK(p_dn.stage_offset == p_dn.active_layout.total_bytes);
            CHECK(p_dn.stage_offset + one_mat_b <= slab_b);
        }

        // T=1656 & T=2048: free tail < one_mat_b -> None
        const auto p_1656 = plan_prefill_slab_tail_staging(
            slab_b, 1656u, 6656u, 4096u, 512u, 19968u, false, gu_b, one_mat_b, full_b);
        CHECK(p_1656.mode == PrefillTailStageMode::None);
        CHECK(p_1656.stage_capacity < one_mat_b);

        const auto p_2048 = plan_prefill_slab_tail_staging(
            slab_b, 2048u, 6656u, 4096u, 512u, 19968u, false, gu_b, one_mat_b, full_b);
        CHECK(p_2048.mode == PrefillTailStageMode::None);
        CHECK(p_2048.stage_capacity == 0u);

        // Edge cases: zero full_layer_bytes, zero gate_up/down, slab smaller than active_layout
        const auto p_zfull = plan_prefill_slab_tail_staging(
            slab_b, 256u, 6656u, 4096u, 512u, 19968u, false, gu_b, one_mat_b, 0u);
        CHECK(p_zfull.mode == PrefillTailStageMode::None);
        CHECK(p_zfull.stage_capacity == 0u);

        const auto p_small_slab = plan_prefill_slab_tail_staging(
            1024u, 256u, 6656u, 4096u, 512u, 19968u, false, gu_b, one_mat_b, full_b);
        CHECK(p_small_slab.mode == PrefillTailStageMode::None);
        CHECK(p_small_slab.stage_capacity == 0u);

        const auto p_zgu = plan_prefill_slab_tail_staging(
            slab_b, 256u, 6656u, 4096u, 512u, 19968u, false, 0u, one_mat_b, full_b);
        CHECK(p_zgu.mode == PrefillTailStageMode::DownOnly);

        const auto p_zdn = plan_prefill_slab_tail_staging(
            slab_b, 256u, 6656u, 4096u, 512u, 19968u, false, gu_b, 0u, full_b);
        CHECK(p_zdn.mode == PrefillTailStageMode::None);
    }
}

TEST_CASE("DynamicPoolLedger fragmentation, coalescing, priority/LRU eviction, and DynamicLease RAII") {
    DynamicPoolLedger pool(4096);
    CHECK(pool.check_invariants());

    // Invalid lease requests
    CHECK(pool.try_lease(LeaseRequest{LeaseOwnerKind::MoeCache, 0, 256, 0, true, false, {}}).error_code() ==
          ErrorCode::InvalidArgument);
    CHECK(pool.try_lease(LeaseRequest{LeaseOwnerKind::MoeCache, 256, 3, 0, true, false, {}}).error_code() ==
          ErrorCode::InvalidArgument);
    CHECK(pool.try_lease(LeaseRequest{LeaseOwnerKind::MoeCache, 8192, 256, 0, true, false, {}}).error_code() ==
          ErrorCode::OutOfMemory);

    // Allocate 4 blocks of 1024B filling 100% of pool
    std::vector<LeaseId> evicted_ids;
    auto cb = [&](LeaseId id) { evicted_ids.push_back(id); };

    auto a = pool.try_lease({LeaseOwnerKind::MoeCache, 1024, 256, /*priority=*/1, true, false, cb});
    auto b = pool.try_lease({LeaseOwnerKind::DrafterWeights, 1024, 256, /*priority=*/2, true, false, cb});
    auto c = pool.try_lease({LeaseOwnerKind::VisionEncoder, 1024, 256, /*priority=*/1, true, false, cb});
    auto d = pool.try_lease({LeaseOwnerKind::PrefillStaging, 1024, 256, /*priority=*/5, /*evictable=*/false, false, cb});
    REQUIRE(a.ok());
    REQUIRE(b.ok());
    REQUIRE(c.ok());
    REQUIRE(d.ok());
    CHECK(pool.check_invariants());
    CHECK(pool.stats().free_bytes == 0);
    CHECK(pool.stats().free_block_count == 0);

    // Fragmentation + double-sided coalescing: release a (0..1024), c (2048..3072), then b (1024..2048)
    CHECK(pool.release(a.value().id));
    CHECK_FALSE(pool.release(a.value().id)); // double release safe
    CHECK(pool.release(c.value().id));
    CHECK(pool.stats().free_block_count == 2);
    CHECK(pool.stats().largest_free_block == 1024);
    CHECK(pool.check_invariants());

    CHECK(pool.release(b.value().id)); // coalesces [0,1024) + [1024,2048) + [2048,3072) -> [0,3072)
    CHECK(pool.stats().free_block_count == 1);
    CHECK(pool.stats().largest_free_block == 3072);
    CHECK(pool.check_invariants());

    // Alignment split producing BOTH prefix and suffix free spans:
    // Alloc 128B at offset 0 -> free span becomes [128, 3072).
    // Then request 512B aligned to 1024B -> places at offset 1024, leaving prefix [128, 1024) and suffix [1536, 3072)!
    auto pfx_hold = pool.try_lease({LeaseOwnerKind::MoeCache, 128, 64, 1, true, false, cb});
    REQUIRE(pfx_hold.ok());
    auto mid_align = pool.try_lease({LeaseOwnerKind::MoeCache, 512, 1024, 1, true, false, cb});
    REQUIRE(mid_align.ok());
    CHECK(mid_align.value().offset == 1024);
    CHECK(pool.stats().free_block_count == 2);
    CHECK(pool.check_invariants());

    CHECK(pool.release(pfx_hold.value().id));
    CHECK(pool.release(mid_align.value().id));
    CHECK(pool.stats().free_block_count == 1);
    CHECK(pool.stats().largest_free_block == 3072);
    CHECK(pool.check_invariants());

    // Priority + LRU eviction test:
    // d occupies [3072, 4096) non-evictable. Fill [0, 3072) with three 1024B leases:
    //   e1 (prio 1, oldest), e2 (prio 1, newer), e3 (prio 3)
    auto e1 = pool.try_lease({LeaseOwnerKind::MoeCache, 1024, 256, 1, true, false, cb});
    auto e2 = pool.try_lease({LeaseOwnerKind::MoeCache, 1024, 256, 1, true, false, cb});
    auto e3 = pool.try_lease({LeaseOwnerKind::DrafterWeights, 1024, 256, 3, true, false, cb});
    REQUIRE(e1.ok());
    REQUIRE(e2.ok());
    REQUIRE(e3.ok());

    // Touch e1 so e2 becomes LRU among priority-1 leases
    CHECK(pool.touch(e1.value().id));
    CHECK_FALSE(pool.touch(999999));

    // Request 1024B at priority 1 with allow_same_priority_evict=false -> MUST fail OOM (cannot evict prio >= 1)
    CHECK(pool.try_lease({LeaseOwnerKind::VisionEncoder, 1024, 256, 1, true, false, {}}).error_code() ==
          ErrorCode::OutOfMemory);

    // Request 1024B at priority 2 -> MUST evict e2 (prio 1, oldest LRU), NOT e1 (touched) and NOT e3 (prio 3)!
    evicted_ids.clear();
    auto v1 = pool.try_lease({LeaseOwnerKind::VisionEncoder, 1024, 256, 2, true, false, cb});
    REQUIRE(v1.ok());
    REQUIRE(evicted_ids.size() == 1);
    CHECK(evicted_ids[0] == e2.value().id);
    CHECK_FALSE(pool.is_active(e2.value().id));
    CHECK(pool.is_active(e1.value().id));
    CHECK(pool.is_active(e3.value().id));
    CHECK(pool.check_invariants());

    // Same-priority eviction enabled: prio 1 requesting 1024B evicts e1 (prio 1)
    evicted_ids.clear();
    auto s1 = pool.try_lease({LeaseOwnerKind::MoeCache, 1024, 256, 1, true, /*allow_same_priority_evict=*/true, cb});
    REQUIRE(s1.ok());
    REQUIRE(evicted_ids.size() == 1);
    CHECK(evicted_ids[0] == e1.value().id);

    // Zero-capacity DynamicPoolLedger
    DynamicPoolLedger empty_pool(0);
    CHECK(empty_pool.check_invariants());
    CHECK(empty_pool.stats().free_block_count == 0);
    CHECK(empty_pool.try_lease({LeaseOwnerKind::MoeCache, 64, 64, 0, true, false, {}}).error_code() ==
          ErrorCode::OutOfMemory);

    // Prefix-only alignment split (suffix_size == 0) + multi-span best-fit skip/worse-waste paths
    {
        DynamicPoolLedger frag_pool(2048);
        auto x1 = frag_pool.try_lease({LeaseOwnerKind::MoeCache, 256, 64, 1, true, false, {}});
        auto x2 = frag_pool.try_lease({LeaseOwnerKind::MoeCache, 512, 64, 1, true, false, {}});
        auto x3 = frag_pool.try_lease({LeaseOwnerKind::MoeCache, 256, 64, 1, true, false, {}});
        REQUIRE(x1.ok());
        REQUIRE(x2.ok());
        REQUIRE(x3.ok());
        // Free x1 ([0,256)) and x3 ([768,1024)), leaving 3 free spans: [0,256), [768,1024), [1024.. coalesced -> [768,2048))
        CHECK(frag_pool.release(x1.value().id));
        CHECK(frag_pool.release(x3.value().id));
        // Request 1024B aligned to 1024B -> skips [0,256) (too small), aligns inside [768,2048) to [1024,2048) -> prefix-only split!
        auto end_fit = frag_pool.try_lease({LeaseOwnerKind::DrafterWeights, 1024, 1024, 2, true, false, {}});
        REQUIRE(end_fit.ok());
        CHECK(end_fit.value().offset == 1024);
        CHECK(frag_pool.check_invariants());

        // Multi-victim eviction coalescing with successor in transactional dry-run:
        // Evict x2 ([256,768)) + x1-replacement to coalesce across right neighbor [768,1024)
        auto x4 = frag_pool.try_lease({LeaseOwnerKind::MoeCache, 256, 64, 1, true, false, {}});
        REQUIRE(x4.ok()); // takes [0,256)
        // Now free span is [768,1024). Requesting 768B at prio 5 must evict x2 (prio 1) and coalesce with [768,1024)!
        auto big = frag_pool.try_lease({LeaseOwnerKind::PrefillStaging, 768, 256, 5, false, false, {}});
        REQUIRE(big.ok());
        CHECK(frag_pool.check_invariants());
    }

    // Cannot evict non-evictable lease d even at priority 100 — and transactional dry-run preserves v1, s1, e3!
    CHECK(pool.try_lease({LeaseOwnerKind::PrefillStaging, 4096, 256, 100, false, true, {}}).error_code() ==
          ErrorCode::OutOfMemory);
    CHECK(pool.is_active(v1.value().id));
    CHECK(pool.is_active(s1.value().id));
    CHECK(pool.is_active(e3.value().id));

    // Explicit evict_kind removes ONLY VisionEncoder
    CHECK(pool.evict_kind(LeaseOwnerKind::VisionEncoder) == 1);
    CHECK_FALSE(pool.is_active(v1.value().id));
    CHECK(pool.is_active(e3.value().id));
    CHECK(pool.is_active(d.value().id));

    // evict_all_evictable leaves pinned d alive
    CHECK(pool.evict_all_evictable() == 2); // s1 + e3
    CHECK(pool.is_active(d.value().id));
    CHECK(pool.stats().active_lease_count == 1);
    CHECK(pool.check_invariants());

    // DynamicLease move-only RAII + external eviction safety
    {
        auto alloc = pool.try_lease({LeaseOwnerKind::VisionEncoder, 1024, 256, 1, true, false, {}});
        REQUIRE(alloc.ok());
        DynamicLease l1(&pool, alloc.value().id, alloc.value().kind, nullptr, alloc.value().offset, alloc.value().size);
        CHECK(l1.active());
        CHECK(l1.touch());
        CHECK(l1.size_bytes() == 1024);

        DynamicLease l2 = std::move(l1);
        CHECK_FALSE(l1.active());
        CHECK_FALSE(l1.touch());
        CHECK(l2.active());

        // Move-assign over another active lease releases previous lease
        auto alloc2 = pool.try_lease({LeaseOwnerKind::DrafterWeights, 512, 256, 2, true, false, {}});
        REQUIRE(alloc2.ok());
        DynamicLease l3(&pool, alloc2.value().id, alloc2.value().kind, nullptr, alloc2.value().offset, alloc2.value().size);
        const LeaseId old_l2_id = l2.id();
        l2 = std::move(l3);
        CHECK_FALSE(pool.is_active(old_l2_id));
        CHECK(l2.active());

        // Externally evict l2, verify active() becomes false and destructor is safe
        CHECK(pool.evict_kind(LeaseOwnerKind::DrafterWeights) == 1);
        CHECK_FALSE(l2.active());
    }
    CHECK(pool.release(d.value().id));
    CHECK(pool.stats().used_bytes == 0);
    CHECK(pool.stats().largest_free_block == 4096);
    CHECK(pool.check_invariants());
}

TEST_CASE("VramZonePlanner strict budget cap and HostMappedSparse planning") {
    VramBudgetRequest bad_align{};
    bad_align.total_vram_bytes = 16ULL << 30;
    bad_align.alignment        = 100;
    CHECK(VramZonePlanner::plan(bad_align).error_code() == ErrorCode::InvalidArgument);

    VramBudgetRequest bad_res{};
    bad_res.total_vram_bytes   = 4ULL << 30;
    bad_res.vram_reserve_bytes = 4ULL << 30;
    CHECK(VramZonePlanner::plan(bad_res).error_code() == ErrorCode::OutOfMemory);

    VramBudgetRequest ovf{};
    ovf.total_vram_bytes     = 16ULL << 30;
    ovf.static_weights_bytes = std::numeric_limits<uint64_t>::max();
    CHECK(VramZonePlanner::plan(ovf).error_code() == ErrorCode::Overflow);

    VramBudgetRequest ovf_sum{};
    ovf_sum.total_vram_bytes         = 16ULL << 30;
    ovf_sum.static_weights_bytes     = (1ULL << 63);
    ovf_sum.state_and_kv_bytes       = (1ULL << 63);
    CHECK(VramZonePlanner::plan(ovf_sum).error_code() == ErrorCode::Overflow);

    VramBudgetRequest ovf_scr{};
    ovf_scr.total_vram_bytes         = 16ULL << 30;
    ovf_scr.static_weights_bytes     = (1ULL << 62);
    ovf_scr.state_and_kv_bytes       = (1ULL << 62);
    ovf_scr.activation_scratch_bytes = (1ULL << 63);
    CHECK(VramZonePlanner::plan(ovf_scr).error_code() == ErrorCode::Overflow);

    VramBudgetRequest oom_fixed{};
    oom_fixed.total_vram_bytes         = 16ULL << 30;
    oom_fixed.vram_reserve_bytes       = 1ULL << 30;
    oom_fixed.static_weights_bytes     = 14ULL << 30;
    oom_fixed.state_and_kv_bytes       = 2ULL << 30;
    CHECK(VramZonePlanner::plan(oom_fixed).error_code() == ErrorCode::OutOfMemory);

    VramBudgetRequest oom_dyn{};
    oom_dyn.total_vram_bytes         = 16ULL << 30;
    oom_dyn.vram_reserve_bytes       = 1ULL << 30;
    oom_dyn.static_weights_bytes     = 12ULL << 30;
    oom_dyn.state_and_kv_bytes       = 2ULL << 30;
    oom_dyn.activation_scratch_bytes = 512ULL << 20;
    oom_dyn.min_dynamic_pool_bytes   = 1ULL << 30;
    CHECK(VramZonePlanner::plan(oom_dyn).error_code() == ErrorCode::OutOfMemory);

    // Valid RX 9070 XT 16 GiB budget with HostMappedSparse KV
    VramBudgetRequest ok_req{};
    ok_req.total_vram_bytes         = 16ULL << 30;
    ok_req.vram_reserve_bytes       = 768ULL << 20;
    ok_req.static_weights_bytes     = 10ULL << 30;
    ok_req.state_and_kv_bytes       = 512ULL << 20;
    ok_req.activation_scratch_bytes = 384ULL << 20;
    ok_req.min_dynamic_pool_bytes   = 1ULL << 30;
    ok_req.kv_backing_mode          = KvBackingMode::HostMappedSparse;
    ok_req.host_sparse_kv_bytes     = (4ULL << 30) + 13;

    auto planned = VramZonePlanner::plan(ok_req);
    REQUIRE(planned.ok());
    const auto& b = planned.value();
    CHECK(b.total_vram_bytes() <= ok_req.total_vram_bytes - ok_req.vram_reserve_bytes);
    CHECK(b.dynamic_pool_bytes >= ok_req.min_dynamic_pool_bytes);
    CHECK((b.host_sparse_kv_bytes % b.alignment) == 0);
    CHECK(b.host_sparse_kv_bytes >= ok_req.host_sparse_kv_bytes);

    // Vram mode sets host_sparse_kv_bytes to 0
    ok_req.kv_backing_mode = KvBackingMode::Vram;
    auto planned_vram = VramZonePlanner::plan(ok_req);
    REQUIRE(planned_vram.ok());
    CHECK(planned_vram.value().host_sparse_kv_bytes == 0);
}

// ---------------------------------------------------------------------------
// 3. StepParams & CoherentMailbox host polling
// ---------------------------------------------------------------------------
TEST_CASE("StepParams POD layout and CoherentMailbox atomic polling / timeout") {
    StepParams sp{};
    sp.pos              = 128;
    sp.n_kv             = 129;
    sp.n_tokens         = 1;
    sp.loop_count       = 2;
    sp.temperature      = 0.7f;
    sp.use_grammar_mask = 1;
    sp.step_seq         = 42;
    CHECK(sp.step_seq == 42);

    CHECK(mailbox_load_seq_acquire(nullptr) == 0);
    mailbox_store_seq_release(nullptr, 99);
    CHECK(mailbox_wait_for_seq(nullptr, 1).code == ErrorCode::InvalidArgument);

    CoherentMailbox mb{};
    CHECK(mailbox_load_seq_acquire(&mb) == 0);

    // Concurrent background release store observed via acquire wait
    std::thread writer([&mb]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        mb.accepted_count     = 3;
        mb.accepted_tokens[0] = 101;
        mb.accepted_tokens[1] = 202;
        mb.accepted_tokens[2] = 303;
        mb.next_anchor_id     = 303;
        mb.flags              = 0x5u;
        mailbox_store_seq_release(&mb, 7);
    });

    auto st = mailbox_wait_for_seq(&mb, 7, std::chrono::milliseconds(1000));
    writer.join();
    REQUIRE(st.ok());
    CHECK(mb.accepted_count == 3);
    CHECK(mb.accepted_tokens[2] == 303);
    CHECK(mb.next_anchor_id == 303);

    // Timeout safety against GPU hang
    auto timeout_st = mailbox_wait_for_seq(&mb, 999999, std::chrono::milliseconds(15));
    CHECK_FALSE(timeout_st.ok());
    CHECK(timeout_st.code == ErrorCode::InternalError);
}

// ---------------------------------------------------------------------------
// 4. GraphCache keying, --no-graphs toggle, clear(), and FaultInjector fallback
// ---------------------------------------------------------------------------
TEST_CASE("GraphCache capture, hits, --no-graphs, clear(), and fault fallback") {
    FaultInjector::instance().clear_all();

    auto backend_owned = std::make_unique<MockGraphBackend>();
    MockGraphBackend* backend = backend_owned.get();
    GraphCache cache(/*graphs_enabled=*/true, std::move(backend_owned));
    HipStream dummy_stream;

    uint32_t exec_count = 0;
    auto record = [&](HipStream&) -> Status {
        ++exec_count;
        return Status::Ok();
    };

    // Empty record_fn rejected
    CHECK(cache.execute_or_capture({1, 1, 0}, dummy_stream, {}).code == ErrorCode::InvalidArgument);

    // First call misses, captures (runs record once during mock capture + once on launch)
    const GraphKey k_decode1{1, 1, 0};
    const GraphKey k_decode16{1, 16, 0};
    REQUIRE(cache.execute_or_capture(k_decode1, dummy_stream, record).ok());
    CHECK(cache.contains(k_decode1));
    CHECK(cache.size() == 1);
    CHECK(backend->capture_calls == 1);

    // 25 replays hit cache with zero additional captures
    for (int i = 0; i < 25; ++i) {
        REQUIRE(cache.execute_or_capture(k_decode1, dummy_stream, record).ok());
    }
    auto st = cache.stats();
    CHECK(st.hits == 25);
    CHECK(st.misses == 1);
    CHECK(st.captures == 1);
    CHECK(st.capture_fallbacks == 0);

    // --no-graphs runtime toggle bypasses cache cleanly
    cache.set_enabled(false);
    CHECK_FALSE(cache.enabled());
    REQUIRE(cache.execute_or_capture(k_decode1, dummy_stream, record).ok());
    CHECK(cache.stats().direct_launches == 1);
    CHECK(cache.size() == 1); // Entries preserved when toggled off
    cache.set_enabled(true);

    // FaultInjector("graph_capture_fail") falls back to direct stream launch without crashing
    {
        ScopedFault f(kFaultGraphCaptureFail, Status::Error(ErrorCode::InternalError, "sim capture fail"), false);
        REQUIRE(cache.execute_or_capture(k_decode16, dummy_stream, record).ok());
        CHECK_FALSE(cache.contains(k_decode16));
        CHECK(cache.stats().capture_fallbacks == 1);
    }

    // Backend-level capture error also falls back gracefully to direct launch
    backend->fail_next_capture = true;
    REQUIRE(cache.execute_or_capture(k_decode16, dummy_stream, record).ok());
    CHECK_FALSE(cache.contains(k_decode16));
    CHECK(cache.stats().capture_fallbacks == 2);

    // Succeeds on next attempt
    REQUIRE(cache.execute_or_capture(k_decode16, dummy_stream, record).ok());
    CHECK(cache.contains(k_decode16));
    CHECK(cache.size() == 2);

    // clear() for /dev/reconfigure live reset
    cache.clear();
    CHECK(cache.size() == 0);
    CHECK(cache.stats().clears == 1);
    CHECK_FALSE(cache.contains(k_decode1));

    // Default-constructed GraphCache exercises make_default_hip_graph_backend()
    GraphCache default_cache;
    CHECK(default_cache.enabled());
    if (!hip_runtime_compiled()) {
        REQUIRE(default_cache.execute_or_capture(k_decode1, dummy_stream, record).ok());
    }

    // GraphKey equality across all 3 fields
    CHECK(GraphKey{1, 2, 3} == GraphKey{1, 2, 3});
    CHECK_FALSE(GraphKey{1, 2, 3} == GraphKey{9, 2, 3});
    CHECK_FALSE(GraphKey{1, 2, 3} == GraphKey{1, 9, 3});
    CHECK_FALSE(GraphKey{1, 2, 3} == GraphKey{1, 2, 9});

    // Null backend executes directly
    GraphCache direct_cache(/*graphs_enabled=*/true, nullptr);
    REQUIRE(direct_cache.execute_or_capture(k_decode1, dummy_stream, record).ok());
    CHECK(direct_cache.stats().direct_launches == 1);

    // Explicit capture_if_missing + launch_cached API (including all error & fault paths)
    {
        auto b2_owned       = std::make_unique<MockGraphBackend>();
        MockGraphBackend* b2 = b2_owned.get();
        GraphCache c2(/*graphs_enabled=*/true, std::move(b2_owned));

        CHECK(c2.capture_if_missing(k_decode1, dummy_stream, {}).code == ErrorCode::InvalidArgument);
        CHECK(c2.launch_cached(k_decode1, dummy_stream).code == ErrorCode::InvalidArgument);

        c2.set_enabled(false);
        CHECK(c2.capture_if_missing(k_decode1, dummy_stream, record).code == ErrorCode::InvalidArgument);
        c2.set_enabled(true);

        // Null backend rejected by capture_if_missing
        CHECK(direct_cache.capture_if_missing(k_decode1, dummy_stream, record).code == ErrorCode::InvalidArgument);

        // FaultInjector failure returns error and increments capture_fallbacks
        {
            ScopedFault f(kFaultGraphCaptureFail, Status::Error(ErrorCode::InternalError, "sim fail"), false);
            CHECK(c2.capture_if_missing(k_decode1, dummy_stream, record).code == ErrorCode::InternalError);
            CHECK(c2.stats().capture_fallbacks == 1);
        }

        // Backend failure returns error and increments capture_fallbacks
        b2->fail_next_capture = true;
        CHECK(c2.capture_if_missing(k_decode1, dummy_stream, record).code == ErrorCode::InternalError);
        CHECK(c2.stats().capture_fallbacks == 2);

        // Clean capture, duplicate capture (fast Ok no-op), and launch_cached hit
        REQUIRE(c2.capture_if_missing(k_decode1, dummy_stream, record).ok());
        CHECK(c2.stats().captures == 1);
        REQUIRE(c2.capture_if_missing(k_decode1, dummy_stream, record).ok());
        CHECK(c2.stats().captures == 1);
        REQUIRE(c2.launch_cached(k_decode1, dummy_stream).ok());
        CHECK(c2.stats().hits == 1);
    }
}

// ---------------------------------------------------------------------------
// 5. Arbitrary N-GPU TP: Sharding, KV-Head Map, Strategy, Barrier, WorkerPool
// ---------------------------------------------------------------------------
TEST_CASE("WorldConfig validation, cross-gen detection, and AutopilotPlan conversion") {
    auto s1 = WorldConfig::single_gpu(0, GpuArch::Gfx12);
    CHECK(s1.validate().ok());
    CHECK_FALSE(s1.is_cross_gen());
    CHECK(s1.shard_weights() == std::vector<double>{1.0});

    const std::vector<double> w3 = {0.5, 0.3, 0.2};
    auto v3 = WorldConfig::same_gpu_virtual_world(1, 3, GpuArch::Gfx12, w3);
    CHECK(v3.validate().ok());
    CHECK(v3.world_size == 3);
    CHECK(v3.same_gpu_virtual);
    CHECK(v3.shard_weights() == w3);

    // same_gpu_virtual_world with n_ranks == 0 clamps to 1
    auto v0 = WorldConfig::same_gpu_virtual_world(0, 0, GpuArch::Unknown);
    CHECK(v0.world_size == 1);
    CHECK_FALSE(v0.is_cross_gen());

    // Invalid configs
    WorldConfig bad = s1;
    bad.world_size = 0;
    CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    bad = s1;
    bad.rank = 1;
    CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    bad = s1;
    bad.ranks.clear();
    CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    bad = s1;
    bad.ranks[0].rank = 7;
    CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    bad = s1;
    bad.ranks[0].device_id = -1;
    CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    bad = s1;
    bad.ranks[0].shard_weight = -0.1;
    CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    bad = s1;
    bad.ranks[0].shard_weight = std::numeric_limits<double>::quiet_NaN();
    CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    bad = s1;
    bad.ranks[0].shard_weight = 0.0;
    CHECK(bad.validate().code == ErrorCode::InvalidArgument);

    // Cross-gen check skips Unknown ranks safely
    WorldConfig mixed_unk = WorldConfig::same_gpu_virtual_world(0, 2, GpuArch::Gfx12);
    mixed_unk.ranks[0].arch = GpuArch::Unknown;
    CHECK_FALSE(mixed_unk.is_cross_gen());

    // AutopilotPlan with negative device ordinal fails WorldConfig::validate()
    AutopilotPlan bad_dev_plan{};
    bad_dev_plan.world_size = 1;
    RankPlan bad_rp{};
    bad_rp.rocm_ordinal = -1;
    bad_rp.shard_weight = 1.0;
    bad_dev_plan.ranks  = {bad_rp};
    CHECK(WorldConfig::from_autopilot_plan(bad_dev_plan).error_code() == ErrorCode::InvalidArgument);

    // ShardRange equality helper
    CHECK(ShardRange{0, 256} == ShardRange{0, 256});
    CHECK_FALSE(ShardRange{0, 256} == ShardRange{0, 512});

    // Cross-generation RDNA4 + RDNA3 conversion from AutopilotPlan
    AutopilotPlan plan{};
    plan.world_size = 2;
    RankPlan rp0{};
    rp0.rank = 0; rp0.rocm_ordinal = 0; rp0.arch = GpuArch::Gfx12;
    rp0.vram_total_mib = 16384; rp0.bandwidth_gbps = 640.0; rp0.shard_weight = 0.45;
    RankPlan rp1{};
    rp1.rank = 1; rp1.rocm_ordinal = 1; rp1.arch = GpuArch::Gfx11;
    rp1.vram_total_mib = 20480; rp1.bandwidth_gbps = 800.0; rp1.shard_weight = 0.55;
    plan.ranks = {rp0, rp1};

    auto cfg = WorldConfig::from_autopilot_plan(plan);
    REQUIRE(cfg.ok());
    CHECK(cfg.value().is_cross_gen());
    CHECK(cfg.value().world_size == 2);
    CHECK(cfg.value().ranks[0].arch == GpuArch::Gfx12);
    CHECK(cfg.value().ranks[1].arch == GpuArch::Gfx11);

    AutopilotPlan bad_plan{};
    bad_plan.world_size = 2;
    CHECK(WorldConfig::from_autopilot_plan(bad_plan).error_code() == ErrorCode::InvalidArgument);

    // H2 Regression: Heterogeneous GPU ordering (plan.ranks[r].rocm_ordinal + PCI BDF) & iGPU filtering!
    {
        // Hardware has: iGPU 780M (HIP dev 0, integrated) + RX 7900 XT 20G (HIP dev 1) + RX 7900 XTX 24G (HIP dev 2)
        HipDeviceInfo igpu{};
        igpu.device_id          = 0;
        igpu.name               = "AMD Radeon 780M";
        igpu.gfx_target_version = 110003;
        igpu.arch               = GpuArch::Gfx11;
        igpu.vram_total_bytes   = 2048ULL * 1024 * 1024;
        igpu.vram_free_bytes    = 1792ULL * 1024 * 1024;
        igpu.pci_bus_id         = "0000:c4:00.0";
        igpu.is_integrated      = true;
        igpu.is_unified         = false;
        igpu.wave32_valid       = true;

        HipDeviceInfo xt{};
        xt.device_id          = 1;
        xt.name               = "AMD Radeon RX 7900 XT";
        xt.gfx_target_version = 110000;
        xt.arch               = GpuArch::Gfx11;
        xt.vram_total_bytes   = 20480ULL * 1024 * 1024;
        xt.vram_free_bytes    = 20000ULL * 1024 * 1024;
        xt.pci_bus_id         = "0000:0a:00.0";
        xt.is_integrated      = false;
        xt.wave32_valid       = true;

        HipDeviceInfo xtx{};
        xtx.device_id          = 2;
        xtx.name               = "AMD Radeon RX 7900 XTX";
        xtx.gfx_target_version = 110000;
        xtx.arch               = GpuArch::Gfx11;
        xtx.vram_total_bytes   = 24576ULL * 1024 * 1024;
        xtx.vram_free_bytes    = 24000ULL * 1024 * 1024;
        xtx.pci_bus_id         = "0000:0b:00.0";
        xtx.is_integrated      = false;
        xtx.wave32_valid       = true;

        std::vector<HipDeviceInfo> all_hip = {igpu, xt, xtx};

        // 1. filter_tp_hip_devices excludes integrated 780M iGPU and sorts 7900 XTX (larger VRAM) to index 0!
        auto filtered_sorted = filter_tp_hip_devices(all_hip, /*preserve_order=*/false);
        REQUIRE(filtered_sorted.size() == 2u);
        CHECK(filtered_sorted[0].device_id == 2); // 7900 XTX first!
        CHECK(filtered_sorted[1].device_id == 1); // 7900 XT second!

        auto filtered_preserved = filter_tp_hip_devices(all_hip, /*preserve_order=*/true);
        REQUIRE(filtered_preserved.size() == 2u);
        CHECK(filtered_preserved[0].device_id == 1); // Raw discrete order preserved
        CHECK(filtered_preserved[1].device_id == 2);

        // 2. AutopilotPlan sorts XTX (probed rocm_ordinal=5, PCI 0000:0B:00.0) to Rank 0 with weight 0.56
        //    and XT (probed rocm_ordinal=3, PCI 0000:0A:00.0) to Rank 1 with weight 0.44.
        //    PCI BDF mapping MUST bind Rank 0 -> HIP dev 2 (XTX, 0.56) and Rank 1 -> HIP dev 1 (XT, 0.44)!
        GpuDeviceInfo pg_xt{};
        pg_xt.rocm_ordinal   = 3;
        pg_xt.pci_bus_id     = "0000:0A:00.0";
        pg_xt.arch           = GpuArch::Gfx11;
        pg_xt.vram_total_mib = 20480;
        pg_xt.is_discrete    = true;

        GpuDeviceInfo pg_xtx{};
        pg_xtx.rocm_ordinal   = 5;
        pg_xtx.pci_bus_id     = "0000:0B:00.0";
        pg_xtx.arch           = GpuArch::Gfx11;
        pg_xtx.vram_total_mib = 24576;
        pg_xtx.is_discrete    = true;

        AutopilotPlan het_plan{};
        het_plan.world_size = 2;
        RankPlan hr0{};
        hr0.rank = 0; hr0.rocm_ordinal = 5; hr0.arch = GpuArch::Gfx11;
        hr0.vram_total_mib = 24576; hr0.vram_free_mib = 24000; hr0.bandwidth_gbps = 960.0; hr0.shard_weight = 0.56;
        RankPlan hr1{};
        hr1.rank = 1; hr1.rocm_ordinal = 3; hr1.arch = GpuArch::Gfx11;
        hr1.vram_total_mib = 20480; hr1.vram_free_mib = 20000; hr1.bandwidth_gbps = 800.0; hr1.shard_weight = 0.44;
        het_plan.ranks = {hr0, hr1};

        std::vector<GpuDeviceInfo> probed = {pg_xt, pg_xtx};
        auto mapped = build_world_config_from_plan_and_hip_devices(het_plan, probed, all_hip);
        REQUIRE(mapped.ok());
        REQUIRE(mapped.value().ranks.size() == 2u);
        CHECK(mapped.value().ranks[0].device_id == 2); // XTX!
        CHECK(mapped.value().ranks[0].shard_weight == doctest::Approx(0.56));
        CHECK(mapped.value().ranks[1].device_id == 1); // XT!
        CHECK(mapped.value().ranks[1].shard_weight == doctest::Approx(0.44));

        // 3. Direct rocm_ordinal fallback when PCI BDF is empty
        AutopilotPlan ord_plan = het_plan;
        ord_plan.ranks[0].rocm_ordinal = 2;
        ord_plan.ranks[1].rocm_ordinal = 1;
        auto mapped_ord = build_world_config_from_plan_and_hip_devices(ord_plan, {}, all_hip);
        REQUIRE(mapped_ord.ok());
        CHECK(mapped_ord.value().ranks[0].device_id == 2);
        CHECK(mapped_ord.value().ranks[1].device_id == 1);

        // 4. Unified Strix Halo APU selected cleanly when no discrete GPU exists
        HipDeviceInfo strix{};
        strix.device_id          = 0;
        strix.gfx_target_version = 110501;
        strix.arch               = GpuArch::Gfx11;
        strix.vram_total_bytes   = 98304ULL * 1024 * 1024;
        strix.is_integrated      = true;
        strix.is_unified         = true;
        strix.wave32_valid       = true;
        auto strix_only = filter_tp_hip_devices(std::span<const HipDeviceInfo>(&strix, 1u), false);
        REQUIRE(strix_only.size() == 1u);
        CHECK(strix_only[0].is_unified);

        // 5. Error paths: empty candidates & unmappable rank
        CHECK(build_world_config_from_plan_and_hip_devices(bad_plan, {}, all_hip).error_code() == ErrorCode::InvalidArgument);
        CHECK(build_world_config_from_plan_and_hip_devices(het_plan, {}, {}).error_code() == ErrorCode::UnsupportedHardware);
        CHECK(build_world_config_from_plan_and_hip_devices(het_plan, {}, std::span<const HipDeviceInfo>(&xt, 1u)).error_code() == ErrorCode::NotFound);

        // 6. Tiebreakers in filter_tp_hip_devices (VRAM, bandwidth, gfx_target_version, negative device_id)
        //    + Priority-3 VRAM fallback, tiny <1 GiB exclusion, unified APU plan, and different-length BDF
        HipDeviceInfo neg_dev = xt;
        neg_dev.device_id     = -1;

        HipDeviceInfo tiny_dev   = xt;
        tiny_dev.device_id       = 9;
        tiny_dev.vram_total_bytes = 512ULL * 1024 * 1024; // < 1 GiB
        tiny_dev.pci_bus_id       = "00:09.0";            // shorter than "0000:0a:00.0"

        HipDeviceInfo r9070{};
        r9070.device_id          = 4;
        r9070.gfx_target_version = 120001;
        r9070.arch               = GpuArch::Gfx12;
        r9070.vram_total_bytes   = 16384ULL * 1024 * 1024;
        r9070.vram_free_bytes    = 15800ULL * 1024 * 1024;
        r9070.pci_bus_id         = "0000:0c:00.0";
        r9070.wave32_valid       = true;

        HipDeviceInfo r7800{};
        r7800.device_id          = 5;
        r7800.gfx_target_version = 110001;
        r7800.arch               = GpuArch::Gfx11;
        r7800.vram_total_bytes   = 16384ULL * 1024 * 1024;
        r7800.vram_free_bytes    = 15800ULL * 1024 * 1024;
        r7800.pci_bus_id         = "0000:0d:00.0";
        r7800.wave32_valid       = true;

        HipDeviceInfo r7800_old  = r7800;
        r7800_old.device_id      = 6;
        r7800_old.gfx_target_version = 110000;
        r7800_old.pci_bus_id     = "0000:0e:00.0";

        HipDeviceInfo r7800_bigger_total  = r7800;
        r7800_bigger_total.device_id      = 7;
        r7800_bigger_total.vram_total_bytes = 18432ULL * 1024 * 1024; // same free_bytes (15800), bigger total than 16G!
        r7800_bigger_total.pci_bus_id     = "0000:0f:00.0";

        HipDeviceInfo bad_wave   = r7800;
        bad_wave.device_id       = 8;
        bad_wave.wave32_valid    = false;

        std::vector<HipDeviceInfo> tie_devs = {
            neg_dev, bad_wave, tiny_dev, r7800_old, r7800, r7800_bigger_total, r9070, xt
        };
        auto tie_sorted = filter_tp_hip_devices(tie_devs, /*preserve_order=*/false);
        REQUIRE(tie_sorted.size() == 6u); // excludes neg_dev and bad_wave
        CHECK(tie_sorted[0].device_id == 1); // xt (20 GiB free) first

        // Priority-3 closest-VRAM fallback when rocm_ordinal & BDF don't match, plus tiny_dev exclusion
        AutopilotPlan p3_plan{};
        p3_plan.world_size = 2;
        RankPlan p3_r0{};
        p3_r0.rank = 0; p3_r0.rocm_ordinal = 77; p3_r0.arch = GpuArch::Gfx11;
        p3_r0.vram_total_mib = 20480; p3_r0.vram_free_mib = 20000; p3_r0.shard_weight = 0.56;
        RankPlan p3_r1{};
        p3_r1.rank = 1; p3_r1.rocm_ordinal = 88; p3_r1.arch = GpuArch::Gfx12;
        p3_r1.vram_total_mib = 16384; p3_r1.vram_free_mib = 15800; p3_r1.shard_weight = 0.44;
        p3_plan.ranks = {p3_r0, p3_r1};

        GpuDeviceInfo pg_mismatch{};
        pg_mismatch.rocm_ordinal = 77;
        pg_mismatch.pci_bus_id   = "short-bdf";
        auto p3_mapped = build_world_config_from_plan_and_hip_devices(
            p3_plan, std::span<const GpuDeviceInfo>(&pg_mismatch, 1u), tie_devs);
        REQUIRE(p3_mapped.ok());
        CHECK(p3_mapped.value().ranks[0].device_id == 1); // matched 20 GiB XT
        CHECK(p3_mapped.value().ranks[1].device_id == 4); // matched 16 GiB Gfx12

        // Unified APU plan selects Strix Halo cleanly
        AutopilotPlan apu_plan{};
        apu_plan.world_size     = 1;
        apu_plan.is_unified_apu = true;
        RankPlan apu_r0{};
        apu_r0.rank = 0; apu_r0.rocm_ordinal = 0; apu_r0.arch = GpuArch::Gfx11;
        apu_r0.vram_total_mib = 98304; apu_r0.vram_free_mib = 90000; apu_r0.shard_weight = 1.0;
        apu_plan.ranks = {apu_r0};
        auto apu_mapped = build_world_config_from_plan_and_hip_devices(
            apu_plan, {}, std::span<const HipDeviceInfo>(&strix, 1u));
        REQUIRE(apu_mapped.ok());
        CHECK(apu_mapped.value().ranks[0].device_id == 0);
    }
}

TEST_CASE("compute_calibrated_shards exhaustive matrix across N=1..8, asymmetric weights, and adversarial dims") {
    // Validation errors
    CHECK(compute_calibrated_shards(1024, 256, {}).error_code() == ErrorCode::InvalidArgument);
    const std::vector<double> w_ok = {0.5, 0.5};
    CHECK(compute_calibrated_shards(1024, 0, w_ok).error_code() == ErrorCode::InvalidArgument);
    const std::vector<double> w_neg = {-0.5, 1.5};
    CHECK(compute_calibrated_shards(1024, 256, w_neg).error_code() == ErrorCode::InvalidArgument);
    const std::vector<double> w_nan = {std::numeric_limits<double>::quiet_NaN(), 1.0};
    CHECK(compute_calibrated_shards(1024, 256, w_nan).error_code() == ErrorCode::InvalidArgument);
    const std::vector<double> w_zero = {0.0, 0.0};
    CHECK(compute_calibrated_shards(1024, 256, w_zero).error_code() == ErrorCode::InvalidArgument);

    // Zero rows
    auto r0 = compute_calibrated_shards(0, 256, w_ok);
    REQUIRE(r0.ok());
    REQUIRE(r0.value().size() == 2);
    CHECK(r0.value()[0].empty());
    CHECK(r0.value()[1].empty());

    const std::vector<uint64_t> dims = {
        1, 7, 15, 31, 32, 255, 256, 257, 511, 512, 2688, 6656, 19968, 202048
    };
    const std::vector<uint64_t> aligns = {1, 32, 256, 512};
    const std::vector<std::vector<double>> weight_sets = {
        {1.0},
        {0.5, 0.5},
        {0.6, 0.4},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0, 1.0},
        {0.5, 0.3, 0.2},
        {0.4, 0.25, 0.2, 0.15},
        {0.35, 0.25, 0.2, 0.12, 0.08},
        {1, 1, 1, 1, 1, 1, 1, 1},
        {0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05},
    };

    for (uint64_t total : dims) {
        for (uint64_t align : aligns) {
            for (const auto& weights : weight_sets) {
                auto res = compute_calibrated_shards(total, align, weights);
                REQUIRE(res.ok());
                const auto& shards = res.value();
                REQUIRE(shards.size() == weights.size());

                // Exact disjoint contiguous coverage [0, total)
                CHECK(shards.front().start == 0);
                CHECK(shards.back().end == total);
                uint64_t sum = 0;
                for (size_t i = 0; i < shards.size(); ++i) {
                    CHECK(shards[i].start <= shards[i].end);
                    sum += shards[i].count();
                    if (i + 1 < shards.size()) {
                        CHECK(shards[i].end == shards[i + 1].start);
                    }
                    if (weights[i] == 0.0) {
                        CHECK(shards[i].empty());
                    }
                    // Every internal split point is tile_align-aligned whenever total >= tile_align
                    if (total >= align && i > 0 && shards[i].start < total) {
                        CHECK((shards[i].start % align) == 0);
                    }
                }
                CHECK(sum == total);
            }
        }
    }

    // Specific proportionality check on vocab 202048 with [0.6, 0.4]
    const std::vector<double> w6040 = {0.6, 0.4};
    auto v_shards = compute_calibrated_shards(202048, 256, w6040);
    REQUIRE(v_shards.ok());
    const double ratio0 = static_cast<double>(v_shards.value()[0].count()) / 202048.0;
    CHECK(ratio0 == doctest::Approx(0.6).epsilon(0.01));
}

TEST_CASE("compute_kv_head_mapping handles n_head_kv > N, == N, and < N replication") {
    // Error validation
    CHECK(compute_kv_head_mapping(32, 8, 0).error_code() == ErrorCode::InvalidArgument);
    CHECK(compute_kv_head_mapping(0, 8, 2).error_code() == ErrorCode::InvalidArgument);
    CHECK(compute_kv_head_mapping(32, 0, 2).error_code() == ErrorCode::InvalidArgument);
    CHECK(compute_kv_head_mapping(4, 8, 2).error_code() == ErrorCode::InvalidArgument);
    CHECK(compute_kv_head_mapping(30, 8, 2).error_code() == ErrorCode::InvalidArgument);

    // n_head_kv > N (exact disjoint)
    {
        auto m = compute_kv_head_mapping(32, 8, 4);
        REQUIRE(m.ok());
        CHECK_FALSE(m.value().any_replicated);
        CHECK(m.value().gqa_ratio == 4);
        for (uint32_t r = 0; r < 4; ++r) {
            CHECK(m.value().ranks[r].kv_head_start == r * 2);
            CHECK(m.value().ranks[r].kv_head_count == 2);
            CHECK(m.value().ranks[r].q_head_start == r * 8);
            CHECK(m.value().ranks[r].q_head_count == 8);
            CHECK_FALSE(m.value().ranks[r].replicated);
        }
    }

    // n_head_kv == N (Muse 32Q / 2KV on N=2)
    {
        auto m = compute_kv_head_mapping(32, 2, 2);
        REQUIRE(m.ok());
        CHECK_FALSE(m.value().any_replicated);
        CHECK(m.value().ranks[0].kv_head_count == 1);
        CHECK(m.value().ranks[1].kv_head_count == 1);
    }

    // n_head_kv < N: Muse 32Q / 2KV on N=4 (exact 2x replication)
    {
        auto m = compute_kv_head_mapping(32, 2, 4);
        REQUIRE(m.ok());
        CHECK(m.value().any_replicated);
        CHECK(m.value().ranks[0].q_head_start == 0);
        CHECK(m.value().ranks[0].q_head_count == 8);
        CHECK(m.value().ranks[0].kv_head_start == 0);
        CHECK(m.value().ranks[0].kv_head_count == 1);
        CHECK(m.value().ranks[0].replication_factor == 2);
        CHECK(m.value().ranks[1].kv_head_start == 0);
        CHECK(m.value().ranks[1].kv_head_count == 1);
        CHECK(m.value().ranks[2].kv_head_start == 1);
        CHECK(m.value().ranks[2].kv_head_count == 1);
        CHECK(m.value().ranks[3].kv_head_start == 1);
        CHECK(m.value().ranks[3].kv_head_count == 1);
    }

    // n_head_kv < N: Muse 32Q / 2KV on N=3 (rank 1 straddles both KV heads!)
    {
        auto m = compute_kv_head_mapping(32, 2, 3);
        REQUIRE(m.ok());
        CHECK(m.value().any_replicated);
        uint32_t q_total = 0;
        for (const auto& r : m.value().ranks) {
            CHECK(r.q_head_start == q_total);
            q_total += r.q_head_count;
            // Every Q head on this rank must map inside [kv_head_start, kv_head_start + kv_head_count)
            for (uint32_t q = r.q_head_start; q < r.q_head_start + r.q_head_count; ++q) {
                const uint32_t needed_kv = q / m.value().gqa_ratio;
                CHECK(needed_kv >= r.kv_head_start);
                CHECK(needed_kv < r.kv_head_start + r.kv_head_count);
            }
        }
        CHECK(q_total == 32);
        CHECK(m.value().ranks[1].kv_head_count == 2);
    }

    // Tiny model with fewer Q heads than GPUs (2Q / 2KV on N=4)
    {
        auto m = compute_kv_head_mapping(2, 2, 4);
        REQUIRE(m.ok());
        CHECK(m.value().ranks[0].q_head_count == 1);
        CHECK(m.value().ranks[1].q_head_count == 1);
        CHECK(m.value().ranks[2].q_head_count == 0);
        CHECK(m.value().ranks[3].q_head_count == 0);
    }
}

TEST_CASE("AllReduceStrategy selection across symmetric, cross-gen, P2P, and prefill sizes") {
    CHECK(allreduce_strategy_name(AllReduceStrategy::None) == "None");
    CHECK(allreduce_strategy_name(AllReduceStrategy::Bar1P2pDirect) == "Bar1P2pDirect");
    CHECK(allreduce_strategy_name(AllReduceStrategy::P2pMeshOrRing) == "P2pMeshOrRing");
    CHECK(allreduce_strategy_name(AllReduceStrategy::CoherentHostGatherReduce) == "CoherentHostGatherReduce");
    CHECK(allreduce_strategy_name(AllReduceStrategy::CoherentHostTwoStage) == "CoherentHostTwoStage");
    CHECK(allreduce_strategy_name(static_cast<AllReduceStrategy>(99)) == "Unknown");

    auto cfg1 = WorldConfig::single_gpu(0, GpuArch::Gfx12);
    CHECK(select_allreduce_strategy(cfg1, true, 1) == AllReduceStrategy::None);

    auto cfg2 = WorldConfig::same_gpu_virtual_world(0, 2, GpuArch::Gfx11);
    CHECK(select_allreduce_strategy(cfg2, true, 1) == AllReduceStrategy::Bar1P2pDirect);
    CHECK(select_allreduce_strategy(cfg2, false, 16) == AllReduceStrategy::CoherentHostGatherReduce);
    CHECK(select_allreduce_strategy(cfg2, false, 128) == AllReduceStrategy::CoherentHostTwoStage);

    auto cfg4 = WorldConfig::same_gpu_virtual_world(0, 4, GpuArch::Gfx12);
    CHECK(select_allreduce_strategy(cfg4, true, 1) == AllReduceStrategy::P2pMeshOrRing);
    CHECK(select_allreduce_strategy(cfg4, false, 8) == AllReduceStrategy::CoherentHostGatherReduce);
    CHECK(select_allreduce_strategy(cfg4, false, 64) == AllReduceStrategy::CoherentHostTwoStage);

    // Cross-gen RDNA4 + RDNA3 falls back to CoherentHost by default even if p2p flag is true
    WorldConfig xgen = cfg2;
    xgen.same_gpu_virtual = false;
    xgen.ranks[0].arch    = GpuArch::Gfx12;
    xgen.ranks[1].arch    = GpuArch::Gfx11;
    CHECK(xgen.is_cross_gen());
    CHECK(select_allreduce_strategy(xgen, true, 8, false) == AllReduceStrategy::CoherentHostGatherReduce);
    CHECK(select_allreduce_strategy(xgen, true, 64, false) == AllReduceStrategy::CoherentHostTwoStage);
    CHECK(select_allreduce_strategy(xgen, true, 8, true) == AllReduceStrategy::Bar1P2pDirect);
}

TEST_CASE("TpBarrier and TpWorkerPool multi-thread stress and inline N=1 zero-thread invariant") {
    // Zero-participant barrier and worker pool clamp cleanly to 1
    TpBarrier b0(0);
    CHECK(b0.participant_count() == 1);
    TpWorkerPool pool0(0);
    CHECK(pool0.world_size() == 1);

    // Single-participant barrier
    TpBarrier b1(1);
    b1.arrive_and_wait();
    CHECK(b1.participant_count() == 1);
    CHECK(b1.generation() == 1);

    // 4-thread barrier across 400 generations verifying strict happens-before
    constexpr uint32_t kThreads = 4;
    constexpr uint32_t kIters   = 400;
    TpBarrier barrier(kThreads);
    std::vector<uint32_t> slots(kThreads, 0);
    std::atomic<uint64_t> checksum{0};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (uint32_t iter = 1; iter <= kIters; ++iter) {
                slots[t] = iter * 10u + t;
                barrier.arrive_and_wait();
                if (t == 0) {
                    uint64_t sum = 0;
                    for (uint32_t k = 0; k < kThreads; ++k) {
                        sum += slots[k];
                    }
                    checksum.fetch_add(sum, std::memory_order_relaxed);
                }
                barrier.arrive_and_wait();
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(barrier.generation() == 2u * kIters);
    uint64_t expected_sum = 0;
    for (uint32_t iter = 1; iter <= kIters; ++iter) {
        for (uint32_t k = 0; k < kThreads; ++k) {
            expected_sum += iter * 10u + k;
        }
    }
    CHECK(checksum.load() == expected_sum);

    // TpWorkerPool N=1 runs strictly inline on caller thread with 0 worker threads
    TpWorkerPool pool1(1);
    CHECK(pool1.world_size() == 1);
    CHECK(pool1.worker_thread_count() == 0);
    CHECK(pool1.parallel_for_ranks({}).code == ErrorCode::InvalidArgument);
    const auto caller_tid = std::this_thread::get_id();
    std::thread::id ran_tid;
    REQUIRE(pool1.parallel_for_ranks([&](uint32_t r) {
        CHECK(r == 0);
        ran_tid = std::this_thread::get_id();
        return Status::Ok();
    }).ok());
    CHECK(ran_tid == caller_tid);

    // TpWorkerPool N=4 executes 200 epochs and propagates errors cleanly
    TpWorkerPool pool4(4);
    CHECK(pool4.world_size() == 4);
    CHECK(pool4.worker_thread_count() == 3);
    std::vector<uint32_t> rank_hits(4, 0);
    for (int i = 0; i < 200; ++i) {
        REQUIRE(pool4.parallel_for_ranks([&](uint32_t r) {
            rank_hits[r] += 1;
            return Status::Ok();
        }).ok());
    }
    for (uint32_t r = 0; r < 4; ++r) {
        CHECK(rank_hits[r] == 200);
    }

    auto err_st = pool4.parallel_for_ranks([](uint32_t r) {
        if (r == 2) {
            return Status::Error(ErrorCode::InternalError, "rank 2 boom");
        }
        return Status::Ok();
    });
    CHECK_FALSE(err_st.ok());
    CHECK(err_st.code == ErrorCode::InternalError);
}

TEST_CASE("Deterministic IEEE-754 FP16 conversion and CPU AllReduce reference") {
    // Special values: +0, -0, +Inf, -Inf, NaN, subnormal, normal, overflow, RNE tie-to-even
    CHECK(fp32_to_fp16_bits(0.0f) == 0x0000u);
    CHECK(fp32_to_fp16_bits(-0.0f) == 0x8000u);
    CHECK(fp16_bits_to_fp32(0x0000u) == 0.0f);
    CHECK(std::signbit(fp16_bits_to_fp32(0x8000u)));

    CHECK(fp32_to_fp16_bits(1.0f) == 0x3C00u);
    CHECK(fp16_bits_to_fp32(0x3C00u) == 1.0f);
    CHECK(fp32_to_fp16_bits(-2.5f) == 0xC100u);
    CHECK(fp16_bits_to_fp32(0xC100u) == -2.5f);

    // Inf & NaN & overflow
    CHECK(fp32_to_fp16_bits(std::numeric_limits<float>::infinity()) == 0x7C00u);
    CHECK(fp32_to_fp16_bits(-std::numeric_limits<float>::infinity()) == 0xFC00u);
    CHECK(std::isinf(fp16_bits_to_fp32(0x7C00u)));
    CHECK(std::isnan(fp16_bits_to_fp32(fp32_to_fp16_bits(std::numeric_limits<float>::quiet_NaN()))));
    CHECK(fp32_to_fp16_bits(100000.0f) == 0x7C00u); // overflow -> +Inf
    CHECK(fp32_to_fp16_bits(65520.0f) == 0x7C00u);  // rounds to Inf

    // Subnormal round-trip, RNE subnormal round-up, RNE normal round-up & exponent carry, and tiny underflow
    const uint16_t smallest_sub = 0x0001u;
    const float sub_f = fp16_bits_to_fp32(smallest_sub);
    CHECK(sub_f > 0.0f);
    CHECK(fp32_to_fp16_bits(sub_f) == smallest_sub);
    CHECK(fp32_to_fp16_bits(sub_f * 1.6f) == 0x0002u); // subnormal round-up (rem > half_bit)
    CHECK(fp32_to_fp16_bits(sub_f * 1.5f) == 0x0002u); // subnormal RNE tie-to-even
    CHECK(fp32_to_fp16_bits(1.00048828125f + 0.0004f) == 0x3C01u); // normal round-up
    CHECK(fp32_to_fp16_bits(1.9999f) == 0x4000u);      // normal mantissa carry into exponent
    CHECK(fp32_to_fp16_bits(1e-12f) == 0x0000u);

    // Deterministic fixed-order CPU reductions
    std::vector<float> f0 = {1.0f, -2.5f, 0.25f};
    std::vector<float> f1 = {0.5f,  3.5f, 0.75f};
    std::vector<float> f2 = {-0.25f, 1.0f, 2.0f};
    std::vector<float> fout(3, 0.0f);
    const float* fptrs[3] = {f0.data(), f1.data(), f2.data()};
    cpu_allreduce_sum_fp32(fptrs, fout.data(), 3);
    CHECK(fout[0] == 1.25f);
    CHECK(fout[1] == 2.0f);
    CHECK(fout[2] == 3.0f);

    std::vector<uint16_t> h0(3), h1(3), h2(3), hout(3);
    for (size_t i = 0; i < 3; ++i) {
        h0[i] = fp32_to_fp16_bits(f0[i]);
        h1[i] = fp32_to_fp16_bits(f1[i]);
        h2[i] = fp32_to_fp16_bits(f2[i]);
    }
    const uint16_t* hptrs[3] = {h0.data(), h1.data(), h2.data()};
    cpu_allreduce_sum_fp16(hptrs, hout.data(), 3);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(fp16_bits_to_fp32(hout[i]) == fout[i]);
    }
}

TEST_CASE("WP1C.1 CPU: TP Q8 slab layout, threshold gate, and symmetric block-32 quantize/dequantize/allreduce") {
    // 1. Slab layout alignment & exact Muse 2048x6656 geometry
    const auto empty_layout = compute_tp_q8_slab_layout(0u);
    CHECK(empty_layout.count == 0u);
    CHECK(empty_layout.n_blocks == 0u);
    CHECK(empty_layout.quants_offset == 0u);
    CHECK(empty_layout.scales_offset == 0u);
    CHECK(empty_layout.total_bytes == 0u);

    for (const uint64_t n : {1ull, 15ull, 16ull, 31ull, 32ull, 33ull, 64ull, 2048ull * 6656ull}) {
        const auto lay = compute_tp_q8_slab_layout(n);
        CHECK(lay.count == n);
        CHECK(lay.n_blocks == (n + kTpQ8BlockSize - 1ull) / kTpQ8BlockSize);
        CHECK(lay.quants_offset == 0u);
        CHECK((lay.scales_offset % 16u) == 0u);
        CHECK(lay.scales_offset >= n);
        CHECK((lay.total_bytes % 16u) == 0u);
        CHECK(lay.total_bytes >= lay.scales_offset + lay.n_blocks * sizeof(uint16_t));
    }
    // 2048 * 6656 * 1.0625 = 14,483,456 B (3.76x smaller than FP32 54.5 MB!)
    const auto muse_lay = compute_tp_q8_slab_layout(2048ull * 6656ull);
    CHECK(muse_lay.total_bytes == 14483456ull);

    // 2. Threshold gate
    CHECK_FALSE(should_use_tp_q8_allreduce(1u, 2048u, 64u));
    CHECK_FALSE(should_use_tp_q8_allreduce(2u, 2048u, 0u));
    CHECK_FALSE(should_use_tp_q8_allreduce(2u, 63u, 64u));
    CHECK(should_use_tp_q8_allreduce(2u, 64u, 64u));
    CHECK(should_use_tp_q8_allreduce(4u, 65u, 64u));

    // 3. Null / zero-count guards are safe no-ops
    float dummy_f = 1.0f;
    int8_t dummy_q = 0;
    uint16_t dummy_s = 0u;
    cpu_quantize_q8_slab(nullptr, &dummy_q, &dummy_s, 32u);
    cpu_quantize_q8_slab(&dummy_f, nullptr, &dummy_s, 32u);
    cpu_quantize_q8_slab(&dummy_f, &dummy_q, nullptr, 32u);
    cpu_quantize_q8_slab(&dummy_f, &dummy_q, &dummy_s, 0u);
    cpu_dequantize_q8_slab(nullptr, &dummy_s, &dummy_f, 32u);
    cpu_dequantize_q8_slab(&dummy_q, nullptr, &dummy_f, 32u);
    cpu_dequantize_q8_slab(&dummy_q, &dummy_s, nullptr, 32u);
    cpu_dequantize_q8_slab(&dummy_q, &dummy_s, &dummy_f, 0u);
    cpu_allreduce_sum_q8_slabs({}, {}, &dummy_f, 32u);
    const int8_t* qp1[1] = {&dummy_q};
    const uint16_t* sp1[1] = {&dummy_s};
    cpu_allreduce_sum_q8_slabs(qp1, sp1, nullptr, 32u);
    cpu_allreduce_sum_q8_slabs(qp1, sp1, &dummy_f, 0u);

    // 4. Adversarial blocks: zero block, subnormal block, normal block, outlier/NaN/Inf block, non-multiple of 32 tail
    const size_t N = 32u * 4u + 13u; // 141 elems (5 blocks)
    std::vector<float> src0(N, 0.0f);
    std::vector<float> src1(N, 0.0f);
    // Block 0: all zeros on src0, tiny subnormals on src1
    for (size_t i = 0u; i < 32u; ++i) {
        src0[i] = 0.0f;
        src1[i] = (i % 2u == 0u) ? 1e-12f : -1e-12f;
    }
    // Block 1: normal activations [-3.5, +3.5]
    for (size_t i = 32u; i < 64u; ++i) {
        const float t = static_cast<float>(i - 32u);
        src0[i] = std::sin(t * 0.37f) * 3.2f;
        src1[i] = std::cos(t * 0.29f) * 2.8f;
    }
    // Block 2: extreme outlier + NaN + Inf sanitization
    for (size_t i = 64u; i < 96u; ++i) {
        src0[i] = (i == 64u) ? 1e8f : ((i == 65u) ? std::numeric_limits<float>::quiet_NaN()
                                                  : ((i == 66u) ? std::numeric_limits<float>::infinity() : 100.0f));
        src1[i] = (i == 64u) ? -1e8f : -50.0f;
    }
    // Block 3 + Tail Block 4: standard mixed signal
    for (size_t i = 96u; i < N; ++i) {
        const float t = static_cast<float>(i);
        src0[i] = std::sin(t * 0.13f) * 1.75f;
        src1[i] = std::cos(t * 0.17f) * 1.50f;
    }

    const auto lay = compute_tp_q8_slab_layout(N);
    std::vector<int8_t> q0(N), q1(N);
    std::vector<uint16_t> s0(lay.n_blocks), s1(lay.n_blocks);
    cpu_quantize_q8_slab(src0.data(), q0.data(), s0.data(), N);
    cpu_quantize_q8_slab(src1.data(), q1.data(), s1.data(), N);

    // Block 0: exact zero & tiny underflow produce scale 0 and finite zeros
    CHECK(s0[0] == 0u);
    CHECK(s1[0] == 0u);
    std::vector<float> dq0(N), dq1(N);
    cpu_dequantize_q8_slab(q0.data(), s0.data(), dq0.data(), N);
    cpu_dequantize_q8_slab(q1.data(), s1.data(), dq1.data(), N);
    for (size_t i = 0u; i < N; ++i) {
        CHECK(std::isfinite(dq0[i]));
        CHECK(std::isfinite(dq1[i]));
    }
    // Sanitized NaN/Inf in block 2 produced 0
    CHECK(q0[65] == 0);
    CHECK(q0[66] == 0);

    // Sum Q8 slabs in fixed rank order and verify tight RMSE & relative error on normal + tail blocks
    std::vector<float> ar_q8(N, 0.0f);
    const int8_t* qptrs[2]    = {q0.data(), q1.data()};
    const uint16_t* sptrs[2]  = {s0.data(), s1.data()};
    cpu_allreduce_sum_q8_slabs(qptrs, sptrs, ar_q8.data(), N);

    double sq_err = 0.0;
    double sq_ref = 0.0;
    size_t checked = 0u;
    for (size_t i = 32u; i < N; ++i) {
        if (i >= 64u && i < 96u) continue; // skip intentional 1e8/NaN/Inf block
        const float exact = src0[i] + src1[i];
        const float diff  = ar_q8[i] - exact;
        sq_err += static_cast<double>(diff) * diff;
        sq_ref += static_cast<double>(exact) * exact;
        ++checked;
        CHECK(ar_q8[i] == doctest::Approx(dq0[i] + dq1[i]).epsilon(1e-6));
    }
    const double rmse     = std::sqrt(sq_err / static_cast<double>(checked));
    const double rel_l2   = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    CHECK(rmse < 2e-2);
    CHECK(rel_l2 < 1e-2);
}

TEST_CASE("M1C MED-2 Zone 1: TpWorkerPool Dekker hybrid spin-wake hot-burst & condvar sleep-wake") {
    TpWorkerPool pool(4u);

    // 1. Hot-burst fast-spin path (200 back-to-back dispatches without sleeping)
    std::array<std::atomic<uint32_t>, 4> rank_hits{};
    for (auto& c : rank_hits) {
        c.store(0u, std::memory_order_relaxed);
    }
    for (uint32_t iter = 0u; iter < 200u; ++iter) {
        auto st = pool.parallel_for_ranks([&](uint32_t rank) -> Status {
            rank_hits[rank].fetch_add(1u, std::memory_order_relaxed);
            return Status::Ok();
        });
        REQUIRE(st.ok());
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        CHECK(rank_hits[r].load(std::memory_order_relaxed) == 200u);
    }

    // 2. Sleep-then-wake condvar path (workers exhaust fast-spin and block in dispatch_cv_.wait)
    for (uint32_t round = 0u; round < 5u; ++round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        auto st = pool.parallel_for_ranks([&](uint32_t rank) -> Status {
            rank_hits[rank].fetch_add(1u, std::memory_order_relaxed);
            return Status::Ok();
        });
        REQUIRE(st.ok());
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        CHECK(rank_hits[r].load(std::memory_order_relaxed) == 205u);
    }

    // 3. Sleep again right before destructor so shutdown wakes sleeping workers cleanly under TSan
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
}
