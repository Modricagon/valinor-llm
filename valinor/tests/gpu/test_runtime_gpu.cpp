#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "test_runtime_gpu_kernels.hpp"

#include "valinor/core/fault_injector.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/runtime/tp_world.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine::runtime;
using namespace valinor::test::gpu;

namespace {

int pick_gpu_device() {
    auto devs = query_hip_device_info();
    REQUIRE_MESSAGE(devs.ok(), devs.status().to_string());
    REQUIRE_FALSE(devs.value().empty());
    auto chosen = select_preferred_hip_device(devs.value());
    REQUIRE_MESSAGE(chosen.ok(), chosen.status().to_string());
    return chosen.value();
}

float host_synthetic_weight(uint32_t k, uint32_t j) noexcept {
    const uint32_t mix = (k * 2654435761u) ^ (j * 2246822519u);
    const int32_t  s   = static_cast<int32_t>(mix & 0xFFu) - 128;
    return static_cast<float>(s) * (1.0f / 2048.0f);
}

std::vector<uint8_t> read_binary_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    REQUIRE_MESSAGE(ifs.good(), "failed to open " << path.string());
    const auto sz = ifs.tellg();
    REQUIRE(sz > 0);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    REQUIRE(ifs.good());
    return buf;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. HIP Device Query, RAII Alloc/Move/Free, Events & HotLoopGuard Enforcement
// ---------------------------------------------------------------------------
TEST_CASE("GPU: query_hip_device_info, RAII alloc/move/copy/timing, and HotLoopGuard violation") {
    FaultInjector::instance().clear_all();
    HotLoopGuard::reset_violation_count();

    auto devs = query_hip_device_info();
    REQUIRE(devs.ok());
    REQUIRE_FALSE(devs.value().empty());

    const int dev_id = pick_gpu_device();
    const HipDeviceInfo* active_dev = nullptr;
    for (const auto& d : devs.value()) {
        if (d.device_id == dev_id) {
            active_dev = &d;
            break;
        }
    }
    REQUIRE(active_dev != nullptr);
    CHECK(active_dev->warp_size == 32);
    CHECK(active_dev->wave32_valid);
    CHECK(is_m1_supported_gpu_arch(active_dev->arch));
    CHECK(active_dev->vram_total_bytes > 0);
    CHECK_FALSE(active_dev->name.empty());
    CHECK_FALSE(active_dev->pci_bus_id.empty());

    // Stream + timing events + buffer alloc/move/copy round-trip
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());
    auto ev_start = HipEvent::create(dev_id, /*enable_timing=*/true);
    auto ev_end   = HipEvent::create(dev_id, /*enable_timing=*/true);
    auto ev_notime = HipEvent::create(dev_id, /*enable_timing=*/false);
    REQUIRE(ev_start.ok());
    REQUIRE(ev_end.ok());
    REQUIRE(ev_notime.ok());
    CHECK(HipEvent::elapsed_ms(ev_notime.value(), ev_end.value()).error_code() == ErrorCode::InvalidArgument);

    constexpr size_t kElems = 4096;
    std::vector<float> h_in(kElems);
    for (size_t i = 0; i < kElems; ++i) {
        h_in[i] = static_cast<float>(i) * 0.125f - 10.0f;
    }

    auto dev_buf_res = HipDeviceBuffer::allocate(kElems * sizeof(float), dev_id);
    REQUIRE(dev_buf_res.ok());
    HipDeviceBuffer dev_buf = std::move(dev_buf_res.value());
    CHECK(dev_buf.valid());
    CHECK(dev_buf.device_id() == dev_id);

    REQUIRE(stream.value().record(ev_start.value()).ok());
    REQUIRE(dev_buf.copy_from_host_async(h_in.data(), h_in.size() * sizeof(float), stream.value()).ok());
    std::vector<float> h_out(kElems, 0.0f);
    REQUIRE(dev_buf.copy_to_host_async(h_out.data(), h_out.size() * sizeof(float), stream.value()).ok());
    REQUIRE(stream.value().record(ev_end.value()).ok());
    REQUIRE(ev_end.value().synchronize().ok());
    CHECK(ev_end.value().query_complete().value() == true);
    CHECK(stream.value().query_complete().value() == true);

    auto ms = HipEvent::elapsed_ms(ev_start.value(), ev_end.value());
    REQUIRE(ms.ok());
    CHECK(ms.value() >= 0.0f);
    CHECK(std::memcmp(h_in.data(), h_out.data(), h_in.size() * sizeof(float)) == 0);

    // HotLoopGuard strictly blocks mid-loop hipMalloc / hipHostMalloc / hipFree
    HotLoopGuard::reset_violation_count();
    {
        HotLoopGuard guard;
        CHECK(HipDeviceBuffer::allocate(4096, dev_id).error_code() == ErrorCode::InternalError);
        CHECK(HipPinnedBuffer::allocate(4096).error_code() == ErrorCode::InternalError);
        CHECK(dev_buf.free().code == ErrorCode::InternalError);
        CHECK(dev_buf.valid()); // Did NOT free inside guard!
        CHECK(HotLoopGuard::violation_count() == 3);
    }
    // Outside guard, free succeeds cleanly with zero additional violations
    REQUIRE(dev_buf.free().ok());
    CHECK_FALSE(dev_buf.valid());
    CHECK(HotLoopGuard::violation_count() == 3);
    HotLoopGuard::reset_violation_count();
}

// ---------------------------------------------------------------------------
// 2. Tier-3 .hsaco Module Loader (load_file, load_data, HipFunction::launch)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Tier-3 .hsaco HipModule load_file, load_data, and HipFunction::launch") {
    FaultInjector::instance().clear_all();
    const int dev_id = pick_gpu_device();

#if defined(VALINOR_TEST_HSACO_PATH)
    const std::filesystem::path hsaco_path(VALINOR_TEST_HSACO_PATH);
    REQUIRE_MESSAGE(std::filesystem::exists(hsaco_path), "missing test .hsaco: " << hsaco_path.string());

    // FaultInjector("module_load_fail") check
    {
        ScopedFault f(kFaultModuleLoadFail, Status::Error(ErrorCode::IoError, "sim module load fail"), true);
        CHECK_FALSE(HipModule::load_file(hsaco_path, dev_id).ok());
    }

    auto stream = HipStream::create(dev_id);
    REQUIRE(stream.ok());

    constexpr uint32_t kN = 1024;
    std::vector<float> h_init(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        h_init[i] = static_cast<float>(i) * 0.5f - 100.0f;
    }

    auto run_module_check = [&](const HipModule& mod) {
        auto fn = mod.get_function("k_hsaco_scale_add");
        REQUIRE_MESSAGE(fn.ok(), fn.status().to_string());

        auto dev_buf = HipDeviceBuffer::allocate(kN * sizeof(float), dev_id);
        REQUIRE(dev_buf.ok());
        REQUIRE(dev_buf.value().copy_from_host(h_init.data(), kN * sizeof(float)).ok());

        float*   d_ptr = dev_buf.value().as<float>();
        float    scale = 2.5f;
        float    bias  = -3.25f;
        uint32_t count = kN;
        void*    args[] = {&d_ptr, &scale, &bias, &count};

        REQUIRE(fn.value().launch((kN + 63u) / 64u, 1, 1, 64, 1, 1, 0, stream.value(), args).ok());
        REQUIRE(stream.value().synchronize().ok());

        std::vector<float> h_out(kN, 0.0f);
        REQUIRE(dev_buf.value().copy_to_host(h_out.data(), kN * sizeof(float)).ok());
        for (uint32_t i = 0; i < kN; ++i) {
            const float expected = h_init[i] * scale + bias;
            CHECK(h_out[i] == doctest::Approx(expected).epsilon(1e-6));
        }
    };

    // Load from file
    auto mod_file = HipModule::load_file(hsaco_path, dev_id);
    REQUIRE_MESSAGE(mod_file.ok(), mod_file.status().to_string());
    run_module_check(mod_file.value());

    // Load from memory image (hipModuleLoadData)
    auto bytes = read_binary_file(hsaco_path);
    auto mod_mem = HipModule::load_data(bytes.data(), bytes.size(), dev_id);
    REQUIRE_MESSAGE(mod_mem.ok(), mod_mem.status().to_string());
    run_module_check(mod_mem.value());
#endif
}

// ---------------------------------------------------------------------------
// 3. 4-Zone VramArena Real VRAM + HostMappedSparse + DynamicPool HotLoop Cycle
// ---------------------------------------------------------------------------
TEST_CASE("GPU: 4-zone VramArena allocation, FaultInjector OOM, and HotLoop DynamicPool lease/evict") {
    FaultInjector::instance().clear_all();
    HotLoopGuard::reset_violation_count();
    const int dev_id = pick_gpu_device();

    VramBudgetRequest req{};
    req.total_vram_bytes         = 64ULL << 20;  // 64 MiB test budget
    req.vram_reserve_bytes       = 4ULL << 20;   // 4 MiB reserve
    req.static_weights_bytes     = 8ULL << 20;
    req.state_and_kv_bytes       = 8ULL << 20;
    req.activation_scratch_bytes = 8ULL << 20;
    req.min_dynamic_pool_bytes   = 16ULL << 20;
    req.kv_backing_mode          = KvBackingMode::HostMappedSparse;
    req.host_sparse_kv_bytes     = 4ULL << 20;

    auto budget = VramZonePlanner::plan(req);
    REQUIRE(budget.ok());

    // FaultInjector("hip_oom") cleanly aborts VramArena::create with zero leak
    {
        ScopedFault f(kFaultHipOom, Status::Error(ErrorCode::OutOfMemory, "sim hip oom"), false);
        auto fail_arena = VramArena::create(dev_id, budget.value());
        CHECK_FALSE(fail_arena.ok());
        CHECK(fail_arena.error_code() == ErrorCode::OutOfMemory);
    }

    // Real 4-zone allocation (exactly 1 contiguous HipDeviceBuffer per zone + 1 pinned HostMappedSparse)
    auto arena_res = VramArena::create(dev_id, budget.value());
    REQUIRE_MESSAGE(arena_res.ok(), arena_res.status().to_string());
    VramArena arena = std::move(arena_res.value());
    CHECK(arena.has_host_sparse_kv());

    // Verify all sub-allocations, scratch resets, and 20 lease/evict cycles run inside HotLoopGuard
    // with ZERO hipMalloc / hipFree violations!
    {
        HotLoopGuard hot;

        auto w0 = arena.alloc_static_weight(1ULL << 20);
        auto w1 = arena.alloc_static_weight(2ULL << 20);
        REQUIRE(w0.ok());
        REQUIRE(w1.ok());
        CHECK(w0.value().ptr != nullptr);
        CHECK((reinterpret_cast<uintptr_t>(w1.value().ptr) % 256u) == 0);

        auto kv0 = arena.alloc_state_kv(2ULL << 20);
        REQUIRE(kv0.ok());
        auto hkv0 = arena.alloc_host_sparse_kv(1ULL << 20);
        REQUIRE(hkv0.ok());
        CHECK(hkv0.value().host_ptr != nullptr);
        CHECK(hkv0.value().device_ptr != nullptr);

        auto dec0 = arena.reserve_decode_scratch(1ULL << 20);
        REQUIRE(dec0.ok());
        arena.lock_decode_scratch();
        CHECK(arena.reserve_decode_scratch(1024).error_code() == ErrorCode::InvalidArgument);

        for (int iter = 0; iter < 5; ++iter) {
            auto pf = arena.alloc_prefill_scratch(4ULL << 20);
            REQUIRE(pf.ok());
            CHECK(pf.value().offset >= (1ULL << 20));
            REQUIRE(arena.reset_prefill_scratch().ok());
        }

        // DynamicPool repeated lease / priority eviction / evict_kind / RAII release cycle
        const uint64_t dyn_cap = arena.telemetry().dynamic_pool.capacity_bytes;
        const uint64_t chunk   = dyn_cap / 4;
        uint32_t evict_callbacks = 0;

        for (int round = 0; round < 10; ++round) {
            auto l_moe1 = arena.try_lease_dynamic({
                LeaseOwnerKind::MoeCache, chunk, 256, /*priority=*/1, true, false,
                [&](LeaseId) { ++evict_callbacks; }
            });
            auto l_moe2 = arena.try_lease_dynamic({
                LeaseOwnerKind::MoeCache, chunk, 256, /*priority=*/1, true, false,
                [&](LeaseId) { ++evict_callbacks; }
            });
            auto l_draft = arena.try_lease_dynamic({
                LeaseOwnerKind::DrafterWeights, chunk, 256, /*priority=*/2, true, false,
                [&](LeaseId) { ++evict_callbacks; }
            });
            auto l_vis = arena.try_lease_dynamic({
                LeaseOwnerKind::VisionEncoder, chunk, 256, /*priority=*/2, true, false,
                [&](LeaseId) { ++evict_callbacks; }
            });
            REQUIRE(l_moe1.ok());
            REQUIRE(l_moe2.ok());
            REQUIRE(l_draft.ok());
            REQUIRE(l_vis.ok());

            // High-priority PrefillStaging evicts lower-priority MoeCache leases seamlessly
            auto l_prefill = arena.try_lease_dynamic({
                LeaseOwnerKind::PrefillStaging, chunk * 2, 256, /*priority=*/5, false, false, {}
            });
            REQUIRE(l_prefill.ok());
            CHECK_FALSE(l_moe1.value().active());
            CHECK_FALSE(l_moe2.value().active());
            CHECK(l_draft.value().active());
            CHECK(l_vis.value().active());

            CHECK(arena.evict_dynamic_kind(LeaseOwnerKind::VisionEncoder) == 1);
            CHECK_FALSE(l_vis.value().active());
        }

        CHECK(evict_callbacks == 30); // 2 MoeCache + 1 VisionEncoder evicted per round * 10
        const auto tel = arena.telemetry();
        CHECK(tel.dynamic_pool.used_bytes == 0);
        CHECK(tel.dynamic_pool.active_lease_count == 0);
        CHECK(tel.dynamic_pool.free_block_count == 1);
        CHECK(tel.dynamic_pool.largest_free_block == tel.dynamic_pool.capacity_bytes);
        CHECK(HotLoopGuard::violation_count() == 0);
    }
}

// ---------------------------------------------------------------------------
// 4. StepParams Static HIP Graph Capture + 50x Replay vs --no-graphs Parity
//    + CoherentMailbox Real GPU Polling (ZERO hipStreamSynchronize!)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: StepParams static HIP Graph 50x replay bit-identical to --no-graphs + CoherentMailbox") {
    FaultInjector::instance().clear_all();
    HotLoopGuard::reset_violation_count();
    const int dev_id = pick_gpu_device();

    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    constexpr uint32_t kCount = 4096;
    constexpr uint32_t kSteps = 50;

    VramZoneBudget zb{};
    zb.activation_scratch_bytes = 2ULL << 20;
    auto arena_res = VramArena::create(dev_id, zb);
    REQUIRE(arena_res.ok());
    auto in_slice  = arena_res.value().reserve_decode_scratch(kCount * sizeof(float));
    auto out_slice = arena_res.value().reserve_decode_scratch(kCount * sizeof(float));
    REQUIRE(in_slice.ok());
    REQUIRE(out_slice.ok());
    arena_res.value().lock_decode_scratch();

    std::vector<float> h_in(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
        h_in[i] = std::sin(static_cast<float>(i) * 0.017f) * 3.0f;
    }

    // Upload static input once before hot loop
    {
        auto guard = HipDeviceGuard::make(dev_id);
        REQUIRE(guard.ok());
        REQUIRE(hipMemcpy(in_slice.value().ptr, h_in.data(), kCount * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    }

    auto sp_buf_res = StepParamsBuffer::create(dev_id, /*allocate_static_device_copy=*/true);
    auto mb_buf_res = CoherentMailboxBuffer::create();
    auto readback_pinned = HipPinnedBuffer::allocate(kCount * sizeof(float));
    REQUIRE(sp_buf_res.ok());
    REQUIRE(mb_buf_res.ok());
    REQUIRE(readback_pinned.ok());

    auto run_50_steps = [&](bool graphs_enabled, std::vector<std::vector<float>>& outputs, GraphCacheStats& out_stats) {
        mb_buf_res.value().reset_seq(0);
        outputs.clear();
        outputs.resize(kSteps, std::vector<float>(kCount, 0.0f));

        GraphCache cache(graphs_enabled);
        const GraphKey key{1u, 1u, kCount};

        // Pre-bind immutable static device addresses inside captured graph
        auto* sp_dev  = sp_buf_res.value().device_ptr();
        auto* in_dev  = in_slice.value().as<float>();
        auto* out_dev = out_slice.value().as<float>();
        auto* rb_dev  = readback_pinned.value().device_as<float>();

        auto record_fn = [&](HipStream& s) -> Status {
            // Copy StepParams from mapped pinned -> static device inside graph or prior;
            // here StepParamsBuffer::upload_async runs before graph replay, while the graph
            // runs compute + copies output to pinned readback + publishes CoherentMailbox!
            if (auto st = launch_step_params_transform(sp_dev, in_dev, out_dev, kCount, s); !st.ok()) {
                return st;
            }
            hipError_t cp_err = hipMemcpyAsync(
                rb_dev, out_dev, kCount * sizeof(float), hipMemcpyDeviceToHost, s.native_handle());
            if (cp_err != hipSuccess) {
                return Status::Error(ErrorCode::InternalError, hipGetErrorString(cp_err));
            }
            return launch_step_params_publish_mailbox(sp_dev, s);
        };

        // Execute all 50 decode steps inside HotLoopGuard with ZERO hipStreamSynchronize!
        HotLoopGuard hot;
        for (uint32_t step = 1; step <= kSteps; ++step) {
            StepParams* sp       = sp_buf_res.value().host_ptr();
            sp->step_seq         = step;
            sp->pos              = 100u + step * 3u;
            sp->n_kv             = 101u + step * 3u;
            sp->n_tokens         = 1u;
            sp->loop_iter        = step % 4u;
            sp->temperature      = 0.05f * static_cast<float>(step % 7u);
            sp->use_grammar_mask = step & 1u;
            sp->mailbox_dev      = mb_buf_res.value().device_ptr();

            REQUIRE(sp_buf_res.value().upload_async(stream.value()).ok());
            REQUIRE(cache.execute_or_capture(key, stream.value(), record_fn).ok());

            // Lock-free coherent mailbox poll — non-blocking WDDM kick + ZERO hipStreamSynchronize!
            REQUIRE_MESSAGE(
                mb_buf_res.value().wait_for_seq(step, std::chrono::milliseconds(5000), &stream.value()).ok(),
                "CoherentMailbox timed out at step " << step);

            const CoherentMailbox* mb = mb_buf_res.value().host_ptr();
            CHECK(mb->accepted_count == 1u);
            CHECK(mb->accepted_tokens[0] == static_cast<int32_t>(sp->pos));
            CHECK(mb->accepted_slots[0] == static_cast<int32_t>(sp->n_kv));
            CHECK(mb->next_anchor_id == static_cast<int32_t>(sp->pos));
            CHECK(mb->flags == sp->use_grammar_mask);

            std::memcpy(outputs[step - 1].data(), readback_pinned.value().host_ptr(), kCount * sizeof(float));
        }
        CHECK(HotLoopGuard::violation_count() == 0);
        out_stats = cache.stats();
    };

    std::vector<std::vector<float>> out_graph;
    std::vector<std::vector<float>> out_direct;
    GraphCacheStats stats_graph{};
    GraphCacheStats stats_direct{};

    run_50_steps(/*graphs_enabled=*/true, out_graph, stats_graph);
    run_50_steps(/*graphs_enabled=*/false, out_direct, stats_direct);

    CHECK(stats_graph.captures == 1);
    CHECK(stats_graph.misses == 1);
    CHECK(stats_graph.hits == kSteps - 1);
    CHECK(stats_graph.capture_fallbacks == 0);
    CHECK(stats_direct.direct_launches == kSteps);

    // Verify 100% bit-identical parity across ALL 50 steps between HIP Graph replay and --no-graphs!
    for (uint32_t step = 0; step < kSteps; ++step) {
        REQUIRE(std::memcmp(
            out_graph[step].data(),
            out_direct[step].data(),
            kCount * sizeof(float)) == 0);

        // Also spot-check against host analytical formula
        const uint32_t s     = step + 1u;
        const float    scale = 1.0f + 0.05f * static_cast<float>(s % 7u);
        const float    bias0 = static_cast<float>((100u + s * 3u) + (101u + s * 3u) + (s % 4u)) * 0.001f;
        CHECK(out_graph[step][0] == doctest::Approx(h_in[0] * scale + bias0).epsilon(1e-5));
    }

    // Verify FaultInjector("graph_capture_fail") on real GPU falls back cleanly with bit-identical output
    {
        ScopedFault f(kFaultGraphCaptureFail, Status::Error(ErrorCode::InternalError, "sim gpu graph fail"), true);
        std::vector<std::vector<float>> out_fallback;
        GraphCacheStats stats_fallback{};
        run_50_steps(/*graphs_enabled=*/true, out_fallback, stats_fallback);
        CHECK(stats_fallback.captures == 0);
        CHECK(stats_fallback.capture_fallbacks == kSteps);
        for (uint32_t step = 0; step < kSteps; ++step) {
            REQUIRE(std::memcmp(
                out_fallback[step].data(),
                out_direct[step].data(),
                kCount * sizeof(float)) == 0);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. CoherentMailbox Direct GPU Publish Stress (Zero hipStreamSynchronize)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: CoherentMailbox direct GPU release-store polling (20 sequential epochs)") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id);
    auto mb     = CoherentMailboxBuffer::create();
    auto tok_b  = HipDeviceBuffer::allocate(16 * sizeof(int32_t), dev_id);
    auto slot_b = HipDeviceBuffer::allocate(16 * sizeof(int32_t), dev_id);
    REQUIRE(stream.ok());
    REQUIRE(mb.ok());
    REQUIRE(tok_b.ok());
    REQUIRE(slot_b.ok());

    for (uint64_t seq = 1; seq <= 20; ++seq) {
        int32_t h_tok[4]  = {static_cast<int32_t>(seq * 10 + 1), static_cast<int32_t>(seq * 10 + 2),
                             static_cast<int32_t>(seq * 10 + 3), static_cast<int32_t>(seq * 10 + 4)};
        int32_t h_slot[4] = {0, 1, 2, 3};
        REQUIRE(tok_b.value().copy_from_host_async(h_tok, sizeof(h_tok), stream.value()).ok());
        REQUIRE(slot_b.value().copy_from_host_async(h_slot, sizeof(h_slot), stream.value()).ok());

        REQUIRE(detail::launch_mailbox_publish(
            mb.value().device_ptr(),
            seq,
            4u,
            h_tok[3],
            static_cast<uint32_t>(seq),
            tok_b.value().as<int32_t>(),
            slot_b.value().as<int32_t>(),
            stream.value()).ok());

        // ZERO hipStreamSynchronize — non-blocking flush kick + poll coherent memory directly!
        REQUIRE(mb.value().wait_for_seq(seq, std::chrono::milliseconds(5000), &stream.value()).ok());
        const auto* p = mb.value().host_ptr();
        CHECK(p->accepted_count == 4u);
        CHECK(p->next_anchor_id == h_tok[3]);
        CHECK(p->flags == static_cast<uint32_t>(seq));
        for (int i = 0; i < 4; ++i) {
            CHECK(p->accepted_tokens[i] == h_tok[i]);
            CHECK(p->accepted_slots[i] == h_slot[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. --tp-same-gpu Real Multi-Rank N in {2, 3, 4} AllReduce (FP32 & FP16),
//    Asymmetric Shards, P2P vs p2p_unavailable CoherentHost, 10x Bit-Determinism
// ---------------------------------------------------------------------------
TEST_CASE("GPU: --tp-same-gpu N={2,3,4} symmetric & asymmetric shards, P2P vs CoherentHost, 10x determinism") {
    FaultInjector::instance().clear_all();
    HotLoopGuard::reset_violation_count();
    const int dev_id = pick_gpu_device();

    struct TpScenario {
        uint32_t            world_size;
        std::vector<double> weights;
        uint32_t            in_dim;
        uint32_t            out_dim;
        uint32_t            n_tokens;
    };

    const std::vector<TpScenario> scenarios = {
        {2, {0.5, 0.5},              2688, 2048,  1},
        {2, {0.6, 0.4},              2688, 2048,  8},
        {3, {0.5, 0.3, 0.2},         2688, 2048, 16},
        {4, {0.4, 0.25, 0.2, 0.15},  2688, 2048, 64}, // exercises CoherentHostTwoStage on fallback!
    };

    for (const auto& sc : scenarios) {
        CAPTURE(sc.world_size);
        CAPTURE(sc.in_dim);
        CAPTURE(sc.out_dim);

        // Compute calibrated asymmetric shards over non-512 dim (2688)
        auto shards_res = compute_calibrated_shards(sc.in_dim, 256, sc.weights);
        REQUIRE(shards_res.ok());
        const auto& shards = shards_res.value();

        // Prepare deterministic input vector x
        std::vector<float> h_x(sc.in_dim);
        for (uint32_t k = 0; k < sc.in_dim; ++k) {
            h_x[k] = std::cos(static_cast<float>(k) * 0.031f) * 0.5f;
        }

        // Compute exact CPU reference (both per-shard partial reduction matching GPU FP32/FP16 order AND unsharded)
        std::vector<std::vector<float>>    cpu_partials_f32(sc.world_size, std::vector<float>(sc.out_dim, 0.0f));
        std::vector<std::vector<uint16_t>> cpu_partials_f16(sc.world_size, std::vector<uint16_t>(sc.out_dim, 0));
        for (uint32_t r = 0; r < sc.world_size; ++r) {
            for (uint32_t j = 0; j < sc.out_dim; ++j) {
                float acc = 0.0f;
                for (uint64_t k = shards[r].start; k < shards[r].end; ++k) {
                    acc += h_x[k] * host_synthetic_weight(static_cast<uint32_t>(k), j);
                }
                cpu_partials_f32[r][j] = acc;
                cpu_partials_f16[r][j] = fp32_to_fp16_bits(acc);
            }
        }
        std::vector<const float*> f32_ptrs(sc.world_size);
        std::vector<const uint16_t*> f16_ptrs(sc.world_size);
        for (uint32_t r = 0; r < sc.world_size; ++r) {
            f32_ptrs[r] = cpu_partials_f32[r].data();
            f16_ptrs[r] = cpu_partials_f16[r].data();
        }
        std::vector<float>    ref_f32(sc.out_dim, 0.0f);
        std::vector<uint16_t> ref_f16(sc.out_dim, 0);
        cpu_allreduce_sum_fp32(f32_ptrs, ref_f32.data(), sc.out_dim);
        cpu_allreduce_sum_fp16(f16_ptrs, ref_f16.data(), sc.out_dim);

        // Run BOTH P2P mode AND FaultInjector("p2p_unavailable") CoherentHost fallback mode!
        std::vector<float>    p2p_f32_baseline;
        std::vector<uint16_t> p2p_f16_baseline;

        for (int mode = 0; mode < 2; ++mode) {
            const bool force_no_p2p = (mode == 1);
            std::unique_ptr<ScopedFault> p2p_fault;
            if (force_no_p2p) {
                p2p_fault = std::make_unique<ScopedFault>(
                    kFaultP2pUnavailable,
                    Status::Error(ErrorCode::UnsupportedHardware, "sim p2p unavailable"),
                    /*always=*/true);
            }

            WorldConfig wcfg = WorldConfig::same_gpu_virtual_world(
                dev_id, sc.world_size, GpuArch::Unknown, sc.weights);

            // Use intentionally small staging slab (4096 B) for N=4 to ALSO stress multi-chunk staging!
            TpWorldOptions opts{};
            opts.max_allreduce_bytes = (sc.world_size == 4) ? 4096u : (1ULL << 20);
            opts.enable_p2p          = true;

            auto world_res = TpWorld::create(wcfg, opts);
            REQUIRE_MESSAGE(world_res.ok(), world_res.status().to_string());
            TpWorld world = std::move(world_res.value());

            if (force_no_p2p) {
                CHECK_FALSE(world.p2p_available());
            } else {
                CHECK(world.p2p_available());
            }

            // Separate independent 4-zone VramArena per rank!
            std::vector<VramArena> rank_arenas;
            std::vector<VramSlice> x_slices;
            std::vector<float*>    f32_dev_ptrs(sc.world_size, nullptr);
            std::vector<uint16_t*> f16_dev_ptrs(sc.world_size, nullptr);

            VramZoneBudget rb{};
            rb.static_weights_bytes     = 1ULL << 20;
            rb.activation_scratch_bytes = 1ULL << 20;
            for (uint32_t r = 0; r < sc.world_size; ++r) {
                auto a = VramArena::create(dev_id, rb);
                REQUIRE(a.ok());
                auto xs = a.value().alloc_static_weight(sc.in_dim * sizeof(float));
                auto ys = a.value().reserve_decode_scratch(sc.out_dim * sizeof(float));
                auto hs = a.value().reserve_decode_scratch(sc.out_dim * sizeof(uint16_t));
                REQUIRE(xs.ok());
                REQUIRE(ys.ok());
                REQUIRE(hs.ok());
                a.value().lock_decode_scratch();

                auto dg = HipDeviceGuard::make(dev_id);
                REQUIRE(dg.ok());
                REQUIRE(hipMemcpy(xs.value().ptr, h_x.data(), sc.in_dim * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

                f32_dev_ptrs[r] = ys.value().as<float>();
                f16_dev_ptrs[r] = hs.value().as<uint16_t>();
                x_slices.push_back(xs.value());
                rank_arenas.push_back(std::move(a.value()));
            }

            // 10 repeated runs inside HotLoopGuard -> verify 0 mid-run hipMalloc + 100% bit-determinism!
            std::vector<float>    first_run_f32;
            std::vector<uint16_t> first_run_f16;
            const int kRepeats = 10;

            {
                HotLoopGuard hot;
                for (int rep = 0; rep < kRepeats; ++rep) {
                    REQUIRE(world.parallel_for_ranks([&](uint32_t r) -> Status {
                        if (auto st = launch_compute_shard_partial_f32(
                                x_slices[r].as<float>(),
                                static_cast<uint32_t>(shards[r].start),
                                static_cast<uint32_t>(shards[r].end),
                                sc.out_dim,
                                f32_dev_ptrs[r],
                                world.stream(r)); !st.ok()) {
                            return st;
                        }
                        return launch_compute_shard_partial_f16(
                            x_slices[r].as<float>(),
                            static_cast<uint32_t>(shards[r].start),
                            static_cast<uint32_t>(shards[r].end),
                            sc.out_dim,
                            f16_dev_ptrs[r],
                            world.stream(r));
                    }).ok());

                    REQUIRE(world.allreduce_sum_fp32(f32_dev_ptrs, sc.out_dim, sc.n_tokens).ok());
                    REQUIRE(world.allreduce_sum_fp16(f16_dev_ptrs, sc.out_dim, sc.n_tokens).ok());
                    REQUIRE(world.synchronize_all().ok());

                    // Verify EVERY rank received identical output matching CPU reference
                    std::vector<float>    got_f32(sc.out_dim);
                    std::vector<uint16_t> got_f16(sc.out_dim);
                    for (uint32_t r = 0; r < sc.world_size; ++r) {
                        auto dg = HipDeviceGuard::make(dev_id);
                        REQUIRE(dg.ok());
                        REQUIRE(hipMemcpy(got_f32.data(), f32_dev_ptrs[r], sc.out_dim * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
                        REQUIRE(hipMemcpy(got_f16.data(), f16_dev_ptrs[r], sc.out_dim * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);

                        if (rep == 0 && r == 0) {
                            first_run_f32 = got_f32;
                            first_run_f16 = got_f16;
                            for (uint32_t j = 0; j < sc.out_dim; ++j) {
                                CHECK(got_f32[j] == doctest::Approx(ref_f32[j]).epsilon(1e-5));
                                CHECK(fp16_bits_to_fp32(got_f16[j]) ==
                                      doctest::Approx(fp16_bits_to_fp32(ref_f16[j])).epsilon(1e-3));
                            }
                        } else {
                            // Strict bit-identical across ALL ranks AND across all 10 repeats!
                            REQUIRE(std::memcmp(got_f32.data(), first_run_f32.data(), sc.out_dim * sizeof(float)) == 0);
                            REQUIRE(std::memcmp(got_f16.data(), first_run_f16.data(), sc.out_dim * sizeof(uint16_t)) == 0);
                        }
                    }
                }
                CHECK(HotLoopGuard::violation_count() == 0);
            }

            const auto st = world.allreduce_stats();
            if (force_no_p2p) {
                CHECK(st.calls_coherent_host == static_cast<uint64_t>(kRepeats * 2));
                CHECK(st.calls_p2p == 0);
                // P2P and CoherentHost fallback MUST be 100% bit-identical!
                REQUIRE(std::memcmp(first_run_f32.data(), p2p_f32_baseline.data(), sc.out_dim * sizeof(float)) == 0);
                REQUIRE(std::memcmp(first_run_f16.data(), p2p_f16_baseline.data(), sc.out_dim * sizeof(uint16_t)) == 0);
            } else {
                CHECK(st.calls_p2p == static_cast<uint64_t>(kRepeats * 2));
                CHECK(st.calls_coherent_host == 0);
                p2p_f32_baseline = first_run_f32;
                p2p_f16_baseline = first_run_f16;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. WP1C.1 — TpWorld::allreduce_sum_q8 across N={2,3,4}, P2P vs CoherentHost,
//    Multi-Chunk Staging, Zero-Row/Outlier Safety & HotLoopGuard == 0
// ---------------------------------------------------------------------------
TEST_CASE("GPU: WP1C.1 TpWorld::allreduce_sum_q8 N={2,3,4} P2P vs CoherentHost bit-identical & tight RMSE") {
    FaultInjector::instance().clear_all();
    HotLoopGuard::reset_violation_count();
    const int dev_id = pick_gpu_device();

    struct Q8Scenario {
        uint32_t world_size;
        uint32_t n_tokens;
        uint32_t hidden;
        uint64_t max_ar_bytes;
    };
    const std::vector<Q8Scenario> scenarios = {
        {2u, 64u,  256u,  1ULL << 20},
        {2u, 128u, 6656u, 2ULL << 20},
        {3u, 64u,  256u,  1ULL << 20},
        {4u, 64u,  256u,  4096u}, // Multi-chunk Q8 staging stress on N=4!
    };

    for (const auto& sc : scenarios) {
        CAPTURE(sc.world_size);
        CAPTURE(sc.n_tokens);
        CAPTURE(sc.hidden);
        const size_t count = static_cast<size_t>(sc.n_tokens) * sc.hidden;

        // Deterministic per-rank FP32 partials + exact FP32 reference
        std::vector<std::vector<float>> h_partials(sc.world_size, std::vector<float>(count, 0.0f));
        std::vector<float> ref_f32(count, 0.0f);
        for (uint32_t r = 0u; r < sc.world_size; ++r) {
            for (size_t i = 0u; i < count; ++i) {
                const float v = std::sin(static_cast<float>(i * 7u + r * 31u) * 0.013f) * 1.5f +
                                std::cos(static_cast<float>(i * 3u + r * 17u) * 0.029f) * 1.0f;
                h_partials[r][i] = (i < sc.hidden) ? 0.0f : v; // Row 0 exact zeros!
                ref_f32[i] += h_partials[r][i];
            }
        }

        std::vector<float> p2p_baseline;
        for (int mode = 0; mode < 2; ++mode) {
            const bool force_no_p2p = (mode == 1);
            std::unique_ptr<ScopedFault> p2p_fault;
            if (force_no_p2p) {
                p2p_fault = std::make_unique<ScopedFault>(
                    kFaultP2pUnavailable,
                    Status::Error(ErrorCode::UnsupportedHardware, "sim p2p unavailable"),
                    true);
            }

            WorldConfig wcfg = WorldConfig::same_gpu_virtual_world(dev_id, sc.world_size, GpuArch::Unknown);
            TpWorldOptions opts{};
            opts.max_allreduce_bytes = sc.max_ar_bytes;
            opts.enable_p2p          = true;

            auto world_res = TpWorld::create(wcfg, opts);
            REQUIRE_MESSAGE(world_res.ok(), world_res.status().to_string());
            TpWorld world = std::move(world_res.value());

            std::vector<HipDeviceBuffer> dev_bufs;
            std::vector<float*>          dev_ptrs(sc.world_size, nullptr);
            dev_bufs.reserve(sc.world_size);
            for (uint32_t r = 0u; r < sc.world_size; ++r) {
                auto b = HipDeviceBuffer::allocate(count * sizeof(float), dev_id);
                REQUIRE(b.ok());
                dev_ptrs[r] = b.value().as<float>();
                dev_bufs.push_back(std::move(b.value()));
            }

            // Validation error checks before hot loop
            CHECK_FALSE(world.allreduce_sum_q8({}, count, sc.n_tokens).ok());
            CHECK(world.allreduce_sum_q8(dev_ptrs, 0u, sc.n_tokens).ok());

            std::vector<float> first_run;
            constexpr int kRepeats = 3;
            {
                HotLoopGuard hot;
                for (int rep = 0; rep < kRepeats; ++rep) {
                    for (uint32_t r = 0u; r < sc.world_size; ++r) {
                        REQUIRE(dev_bufs[r].copy_from_host_async(
                            h_partials[r].data(), count * sizeof(float), world.stream(r)).ok());
                    }
                    REQUIRE(world.allreduce_sum_q8(dev_ptrs, count, sc.n_tokens).ok());
                    REQUIRE(world.synchronize_all().ok());

                    std::vector<float> got(count);
                    for (uint32_t r = 0u; r < sc.world_size; ++r) {
                        auto dg = HipDeviceGuard::make(dev_id);
                        REQUIRE(dg.ok());
                        REQUIRE(hipMemcpy(got.data(), dev_ptrs[r], count * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
                        if (rep == 0 && r == 0u) {
                            first_run = got;
                            double sq_err = 0.0, sq_ref = 0.0;
                            for (size_t i = 0u; i < count; ++i) {
                                REQUIRE(std::isfinite(got[i]));
                                if (i < sc.hidden) {
                                    CHECK(got[i] == 0.0f);
                                }
                                const double d = static_cast<double>(got[i]) - static_cast<double>(ref_f32[i]);
                                sq_err += d * d;
                                sq_ref += static_cast<double>(ref_f32[i]) * ref_f32[i];
                            }
                            const double rmse = std::sqrt(sq_err / static_cast<double>(count));
                            const double rel  = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
                            INFO("N=" << sc.world_size << " mode=" << mode << " rmse=" << rmse << " rel=" << rel);
                            CHECK(rmse < 1.5e-2);
                            CHECK(rel < 1.5e-2);
                        } else {
                            // Strictly bit-identical across ALL ranks and ALL repeats!
                            REQUIRE(std::memcmp(got.data(), first_run.data(), count * sizeof(float)) == 0);
                        }
                    }
                }
                CHECK(HotLoopGuard::violation_count() == 0);
            }

            const auto st = world.allreduce_stats();
            CHECK(st.calls_q8 == static_cast<uint64_t>(kRepeats));
            if (force_no_p2p) {
                CHECK(st.calls_coherent_host == static_cast<uint64_t>(kRepeats));
                REQUIRE(std::memcmp(first_run.data(), p2p_baseline.data(), count * sizeof(float)) == 0);
            } else {
                CHECK(st.calls_p2p == static_cast<uint64_t>(kRepeats));
                p2p_baseline = first_run;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. M1C HIGH-1 & MED-2 Regression Tests:
//    - Separate 512 MiB Read-Only vs D2D Copy + 224 MB PCIe H2D Calibration
//    - Eager .hsaco module preloads
//    - Coherent dense-stream DMA <-> compute handshake
// ---------------------------------------------------------------------------
TEST_CASE("GPU: M1C HIGH-1/MED-2 512 MiB BW Calibration, Module Preloads & Dense-Stream Coherent Sync") {
    FaultInjector::instance().clear_all();
    HotLoopGuard::reset_violation_count();
    const int dev_id = pick_gpu_device();

    // 1. Separate 512 MiB read-only vs 512 MiB D2D copy vs 224.28 MB H2D calibration (RAII zero-leak)
    {
        auto cal_res = measure_gpu_bandwidth_512_mib(dev_id, 1u, 3u);
        REQUIRE_MESSAGE(cal_res.ok(), cal_res.status().to_string());
        const auto& cal = cal_res.value();
        CHECK(cal.device_id == dev_id);
        CHECK(cal.read_buffer_bytes == (512ULL * 1024ULL * 1024ULL));
        CHECK(cal.copy_buffer_bytes == (512ULL * 1024ULL * 1024ULL));
        CHECK(cal.h2d_buffer_bytes == 224280576ULL);
        CHECK(cal.read_median_ms > 0.0);
        CHECK(cal.copy_median_ms > 0.0);
        CHECK(cal.h2d_median_ms > 0.0);
        CHECK(cal.read_only_512_mib_gbps > 50.0);
        CHECK(cal.d2d_copy_512_mib_gbps > 50.0);
        CHECK(cal.pcie_h2d_224_mib_gbps > 2.0);

        auto hook = make_hip_gpu_calibrator_hook();
        CHECK(static_cast<bool>(hook));
    }

    auto comp_stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    auto dma_stream  = HipStream::create(dev_id, StreamKind::Transfer);
    REQUIRE(comp_stream.ok());
    REQUIRE(dma_stream.ok());

    // 2. Eager .hsaco module preloads succeed cleanly on valid stream & reject invalid stream
    {
        using namespace valinor::engine::kernels;
        using KernelKvDtype = valinor::engine::kernels::KvDtype;
        HipStream invalid_stream{};
        CHECK_FALSE(preload_fused_ops_module(invalid_stream).ok());
        CHECK_FALSE(preload_paged_attention_module(invalid_stream, KernelKvDtype::Q6).ok());
        CHECK_FALSE(preload_tp_sampler_module(invalid_stream).ok());
        CHECK_FALSE(preload_splitk_reduce_module(invalid_stream).ok());
        CHECK_FALSE(preload_quant_module(invalid_stream, QuantId::Q4_K).ok());
        CHECK_FALSE(launch_dense_stream_wait_dma(invalid_stream, nullptr, nullptr).ok());
        CHECK_FALSE(launch_dense_stream_signal_compute(invalid_stream, nullptr, nullptr).ok());

        REQUIRE(preload_fused_ops_module(comp_stream.value()).ok());
        REQUIRE(preload_tp_sampler_module(comp_stream.value()).ok());
        REQUIRE(preload_splitk_reduce_module(comp_stream.value()).ok());
        for (KernelKvDtype kd : {KernelKvDtype::F16, KernelKvDtype::Fp8, KernelKvDtype::Q8,
                                 KernelKvDtype::Q6, KernelKvDtype::Q5, KernelKvDtype::Q4}) {
            REQUIRE(preload_paged_attention_module(comp_stream.value(), kd).ok());
        }
        for (QuantId q : {QuantId::Q4_K, QuantId::BF16, QuantId::Q8_0}) {
            REQUIRE(preload_quant_module(comp_stream.value(), q).ok());
        }
        REQUIRE(comp_stream.value().synchronize().ok());
    }

    // 3. Coherent dense-stream wait/signal handshake across compute & async DMA streams
    {
        using namespace valinor::engine::kernels;
        auto flags_res = HipPinnedBuffer::allocate(3u * sizeof(uint64_t), kCoherentPinnedMallocFlags);
        REQUIRE_MESSAGE(flags_res.ok(), flags_res.status().to_string());
        auto* h_flags = flags_res.value().host_as<volatile uint64_t>();
        auto* d_flags = flags_res.value().device_as<uint64_t>();

        h_flags[0] = 0u; // dma_done
        h_flags[1] = 0u; // comp_done
        h_flags[2] = 7u; // target_seq

        REQUIRE(launch_dense_stream_wait_dma(comp_stream.value(), &d_flags[0], &d_flags[2]).ok());
        REQUIRE(launch_dense_stream_signal_compute(comp_stream.value(), &d_flags[1], &d_flags[2]).ok());

        // Compute stream must remain blocked until dma_done reaches target_seq == 7
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        CHECK(h_flags[1] == 0u);

        // Release dma_done from dma_stream and verify compute stream unblocks & signals comp_done == 7
        REQUIRE(launch_dense_stream_signal_compute(dma_stream.value(), &d_flags[0], &d_flags[2]).ok());
        REQUIRE(dma_stream.value().synchronize().ok());
        REQUIRE(comp_stream.value().synchronize().ok());
        CHECK(h_flags[0] == 7u);
        CHECK(h_flags[1] == 7u);
    }
}
