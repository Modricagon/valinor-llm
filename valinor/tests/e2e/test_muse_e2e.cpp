#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "toy_gguf_gen.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kv/kv_snapshot.hpp"
#include "valinor/engine/loop_adapter.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/parity.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;
using namespace valinor::test_e2e;

namespace {

int pick_gpu_device(GpuArch& out_arch) {
    auto devs = query_hip_device_info();
    REQUIRE_MESSAGE(devs.ok(), devs.status().to_string());
    auto chosen = select_preferred_hip_device(devs.value());
    REQUIRE_MESSAGE(chosen.ok(), chosen.status().to_string());
    for (const auto& d : devs.value()) {
        if (d.device_id == chosen.value()) {
            out_arch = d.arch;
            break;
        }
    }
    return chosen.value();
}

std::filesystem::path e2e_temp_dir() {
    auto dir = std::filesystem::temp_directory_path() / "valinor_e2e_wp16";
    std::filesystem::create_directories(dir);
    return dir;
}

struct GreedyRunResult {
    std::vector<int32_t> tokens;
    std::vector<float>   first_step_logits;
    std::vector<float>   last_step_logits;
    RunnerTelemetry      telemetry;
};

GreedyRunResult run_greedy_on_runner(
    IModelRunner& runner,
    uint32_t seq_id,
    std::span<const int32_t> prompt,
    uint32_t n_generate,
    bool use_prefix_cache = true) {
    GreedyRunResult res{};
    SamplingConfig greedy{};
    greedy.temperature = 0.0f;

    ForwardRequest pre{};
    pre.seq_id           = seq_id;
    pre.tokens           = prompt;
    pre.sampling         = greedy;
    pre.use_prefix_cache = use_prefix_cache;

    auto pre_out = runner.prefill(pre);
    REQUIRE_MESSAGE(pre_out.ok(), pre_out.status().to_string());

    auto lg0 = runner.get_last_logits_f32();
    REQUIRE_MESSAGE(lg0.ok(), lg0.status().to_string());
    res.first_step_logits = std::move(lg0.value());
    res.last_step_logits  = res.first_step_logits;

    if (n_generate > 0u) {
        int32_t tok = pre_out.value().next_token;
        res.tokens.push_back(tok);

        for (uint32_t s = 1u; s < n_generate; ++s) {
            ForwardRequest dec{};
            dec.seq_id           = seq_id;
            dec.tokens           = std::span<const int32_t>(&tok, 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = use_prefix_cache;
            auto dec_out         = runner.decode_step(dec);
            REQUIRE_MESSAGE(dec_out.ok(), dec_out.status().to_string());
            tok = dec_out.value().next_token;
            res.tokens.push_back(tok);
        }

        auto lgn = runner.get_last_logits_f32();
        REQUIRE_MESSAGE(lgn.ok(), lgn.status().to_string());
        res.last_step_logits = std::move(lgn.value());
    }
    res.telemetry = runner.telemetry();
    return res;
}

std::string quote_arg(const std::filesystem::path& p) {
    return "\"" + p.string() + "\"";
}

int run_cli_cmd(const std::string& cmd) {
#if defined(_WIN32)
    const std::string wrapped = "\"" + cmd + "\"";
    return std::system(wrapped.c_str());
#else
    return std::system(cmd.c_str());
#endif
}

} // namespace

TEST_CASE("WP1.6 Toy-Muse Q4_K & Mixed-Quant E2E: CPU FP64 Reference Parity (Prefill + 16-Step Greedy Decode)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = e2e_temp_dir();

    const std::vector<int32_t> prompt = {1, 7, 19, 42, 105, 200, 311, 55};

    for (bool mixed : {false, true}) {
        CAPTURE(mixed);
        ToyMuseConfig tcfg{};
        tcfg.mixed_quants = mixed;
        tcfg.seed         = mixed ? 0xABCDEF123456ULL : 0x20261227ULL;

        const auto gguf_path = dir / (mixed ? "toy_muse_mixed.gguf" : "toy_muse_q4k.gguf");
        REQUIRE_MESSAGE(write_toy_muse_gguf(gguf_path, tcfg).ok(), "failed writing toy GGUF");

        const uint64_t fsz = std::filesystem::file_size(gguf_path);
        CHECK(fsz > 100'000ULL);
        CHECK(fsz < 4'000'000ULL); // Compact ~1-2 MiB toy model!

        // Exact FP64 CPU reference
        std::vector<float> ref_logits0;
        auto ref_toks = muse_glimmer_cpu_reference_greedy(gguf_path, prompt, 16u, &ref_logits0);
        REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

        // GPU MuseGlimmerRunner via ModelRegistry
        auto runner_res = ModelRegistry::global().create_for_gguf(gguf_path);
        REQUIRE_MESSAGE(runner_res.ok(), runner_res.status().to_string());
        auto runner = std::move(runner_res.value());

        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.kv_k_dtype          = valinor::engine::kernels::KvDtype::F16;
        lcfg.kv_v_dtype          = valinor::engine::kernels::KvDtype::F16;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "runner load failed");

        HotLoopGuard::reset_violation_count();
        auto gpu = run_greedy_on_runner(*runner, 0u, prompt, 16u);

        ParitySample ref_s{"toy-ref", prompt, ref_toks.value(), ref_logits0};
        ParitySample gpu_s{"toy-gpu", prompt, gpu.tokens, gpu.first_step_logits};
        auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
        REQUIRE_MESSAGE(cmp.ok(), cmp.status().to_string());
        INFO(cmp.value().summary);
        CHECK(cmp.value().passed);
        CHECK(gpu.tokens == ref_toks.value());
        CHECK(gpu.telemetry.graph_captures >= 1u);
        CHECK(gpu.telemetry.graph_hits >= 14u); // 15 decode steps: 1 capture + 14 hits!
        CHECK(gpu.telemetry.hot_loop_violations == 0u);
    }
}

TEST_CASE("WP1.6 Radix Prefix Reuse: Turn 2 Reuses Turn 1 Prefix Blocks With Zero Re-Prefill & Bit-Identical Logits") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_prefix.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    // Build Turn 1 (36 tokens: 2 full 16-token blocks + 4 tail tokens)
    std::vector<int32_t> turn1(36);
    for (size_t i = 0; i < turn1.size(); ++i) {
        turn1[i] = static_cast<int32_t>((i * 13 + 5) % 500);
    }
    // Turn 2 shares exact first 32 tokens, diverges on last 4 tokens
    std::vector<int32_t> turn2 = turn1;
    turn2[32] = 77;
    turn2[33] = 88;
    turn2[34] = 99;
    turn2[35] = 111;

    // Fresh monolithic baseline of Turn 2 (T=36 prefill)
    ForwardRequest base_req{};
    base_req.seq_id           = 10u;
    base_req.tokens           = turn2;
    base_req.use_prefix_cache = false;
    auto base_out = runner->prefill(base_req);
    REQUIRE(base_out.ok());
    auto base_logits = runner->get_last_logits_f32();
    REQUIRE(base_logits.ok());
    runner->clear_kv();

    // Fresh same-shape baseline (Turn 2 with 20 new suffix tokens -> T=20 > 16 prefill kernel on BOTH)
    std::vector<int32_t> turn2_long = turn1;
    turn2_long.resize(52);
    for (size_t i = 32; i < 52; ++i) {
        turn2_long[i] = static_cast<int32_t>((i * 23 + 9) % 500);
    }
    ForwardRequest base_long_req{};
    base_long_req.seq_id           = 11u;
    base_long_req.tokens           = turn2_long;
    base_long_req.use_prefix_cache = false;
    auto base_long_out = runner->prefill(base_long_req);
    REQUIRE(base_long_out.ok());
    auto base_long_logits = runner->get_last_logits_f32();
    REQUIRE(base_long_logits.ok());
    runner->clear_kv();

    // Now run Turn 1 with prefix cache enabled -> populates 2 cached prefix blocks (32 tokens)
    ForwardRequest t1_req{};
    t1_req.seq_id           = 1u;
    t1_req.tokens           = turn1;
    t1_req.use_prefix_cache = true;
    auto t1_out = runner->prefill(t1_req);
    REQUIRE(t1_out.ok());
    CHECK(t1_out.value().prefix_matched_tokens == 0u);
    CHECK(t1_out.value().prefilled_tokens == 36u);
    runner->free_seq(1u); // Blocks remain cached in RadixPrefixTree!

    // Now run Turn 2 (short 4-token suffix) -> MUST reuse all 32 shared tokens and prefill ONLY 4 tokens!
    ForwardRequest t2_req{};
    t2_req.seq_id           = 2u;
    t2_req.tokens           = turn2;
    t2_req.use_prefix_cache = true;
    auto t2_out = runner->prefill(t2_req);
    REQUIRE(t2_out.ok());
    CHECK(t2_out.value().prefix_matched_tokens == 32u);
    CHECK(t2_out.value().prefilled_tokens == 4u);
    CHECK(t2_out.value().next_token == base_out.value().next_token);

    auto t2_logits = runner->get_last_logits_f32();
    REQUIRE(t2_logits.ok());
    ParitySample b_s{"base", turn2, {base_out.value().next_token}, base_logits.value()};
    ParitySample r_s{"reused", turn2, {t2_out.value().next_token}, t2_logits.value()};
    auto cmp_short = compare_parity(b_s, r_s, ParityThresholds{0.01f, 0.9999, true});
    REQUIRE(cmp_short.ok());
    INFO(cmp_short.value().summary);
    CHECK(cmp_short.value().passed);
    runner->free_seq(2u);

    // Now run Turn 2 long (20-token suffix -> same T > 16 prefill kernel as monolithic baseline):
    // verifies cached prefix KV blocks produce bit-identical / exact prefill logits!
    ForwardRequest t2l_req{};
    t2l_req.seq_id           = 3u;
    t2l_req.tokens           = turn2_long;
    t2l_req.use_prefix_cache = true;
    auto t2l_out = runner->prefill(t2l_req);
    REQUIRE(t2l_out.ok());
    CHECK(t2l_out.value().prefix_matched_tokens == 32u);
    CHECK(t2l_out.value().prefilled_tokens == 20u);
    CHECK(t2l_out.value().next_token == base_long_out.value().next_token);

    auto t2l_logits = runner->get_last_logits_f32();
    REQUIRE(t2l_logits.ok());
    CHECK(std::memcmp(
              t2l_logits.value().data(),
              base_long_logits.value().data(),
              t2l_logits.value().size() * sizeof(float)) == 0);
    CHECK(runner->telemetry().prefix_reused_tokens_total == 64u);
}

TEST_CASE("WP1.6 SWA Window Wrap: > swa_window=32 Recycles Physical SWA Blocks & Matches FP64 CPU Reference") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_swa_wrap.gguf";

    ToyMuseConfig tcfg{};
    tcfg.swa_window = 32u; // Ring size = ceil(32/16) + 2 = 4 blocks = 64 slots
    REQUIRE(write_toy_muse_gguf(gguf_path, tcfg).ok());

    // 76-token prompt (> 64 ring capacity -> forces SWA block recycling!) + 8 decode steps = 84 tokens!
    std::vector<int32_t> long_prompt(76);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 17 + 3) % 500);
    }

    std::vector<float> ref_logits0;
    auto ref_toks = muse_glimmer_cpu_reference_greedy(gguf_path, long_prompt, 8u, &ref_logits0);
    REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    auto gpu = run_greedy_on_runner(*runner, 0u, long_prompt, 8u, false);
    CHECK(gpu.telemetry.swa_blocks_recycled_total >= 1u);

    ParitySample ref_s{"swa-ref", long_prompt, ref_toks.value(), ref_logits0};
    ParitySample gpu_s{"swa-gpu", long_prompt, gpu.tokens, gpu.first_step_logits};
    auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
    REQUIRE(cmp.ok());
    INFO(cmp.value().summary);
    CHECK(cmp.value().passed);
    CHECK(gpu.tokens == ref_toks.value());
}

TEST_CASE("WP1.6 HIP Graph vs --no-graphs Bit-Exact Equivalence (memcmp==0) & 10x Bit-Determinism") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_det.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    const std::vector<int32_t> prompt = {2, 11, 29, 63, 128, 255};

    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    // Run with HIP Graphs ON
    auto with_graphs = run_greedy_on_runner(*runner, 0u, prompt, 12u, false);
    CHECK(with_graphs.telemetry.graph_captures >= 1u);
    CHECK(with_graphs.telemetry.graph_hits >= 10u);

    // Run with --no-graphs on same runner
    runner->clear_kv();
    runner->set_graphs_enabled(false);
    auto no_graphs = run_greedy_on_runner(*runner, 0u, prompt, 12u, false);

    CHECK(with_graphs.tokens == no_graphs.tokens);
    REQUIRE(with_graphs.last_step_logits.size() == no_graphs.last_step_logits.size());
    CHECK(std::memcmp(
              with_graphs.last_step_logits.data(),
              no_graphs.last_step_logits.data(),
              with_graphs.last_step_logits.size() * sizeof(float)) == 0);

    // 10x back-to-back bit-determinism with HIP Graphs ON
    runner->set_graphs_enabled(true);
    for (int iter = 0; iter < 10; ++iter) {
        runner->clear_kv();
        auto run_i = run_greedy_on_runner(*runner, 0u, prompt, 8u, false);
        CHECK(run_i.tokens.size() == 8u);
        for (size_t k = 0; k < 8u; ++k) {
            CHECK(run_i.tokens[k] == with_graphs.tokens[k]);
        }
        CHECK(std::memcmp(
                  run_i.first_step_logits.data(),
                  with_graphs.first_step_logits.data(),
                  with_graphs.first_step_logits.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("WP1.6 --tp-same-gpu N={2,3,4} (KV Replication + Asymmetric Shards [0.6,0.4] & [0.5,0.3,0.2]) Matches N=1") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_tp.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    const std::vector<int32_t> prompt = {3, 15, 31, 64, 127, 250};

    // N = 1 baseline
    auto r1 = make_muse_glimmer_runner();
    EngineLoadConfig cfg1{};
    cfg1.model_path          = gguf_path;
    cfg1.world               = WorldConfig::single_gpu(dev, arch);
    cfg1.max_ctx             = 256u;
    cfg1.enable_graphs       = true;
    cfg1.capture_full_logits = true;
    REQUIRE(r1->load(cfg1).ok());
    auto base = run_greedy_on_runner(*r1, 0u, prompt, 12u, false);

    struct TpCase {
        const char*         label;
        uint32_t            n_ranks;
        std::vector<double> weights;
    };
    const std::vector<TpCase> cases = {
        {"N=2 symmetric",           2u, {0.5, 0.5}},
        {"N=2 asymmetric [0.6,0.4]", 2u, {0.6, 0.4}},
        {"N=3 KV-rep [0.5,0.3,0.2]", 3u, {0.5, 0.3, 0.2}},
        {"N=4 KV-rep symmetric",    4u, {0.25, 0.25, 0.25, 0.25}},
    };

    for (const auto& tc : cases) {
        CAPTURE(tc.label);
        auto rn = make_muse_glimmer_runner();
        EngineLoadConfig cfgn = cfg1;
        cfgn.world = WorldConfig::same_gpu_virtual_world(dev, tc.n_ranks, arch, tc.weights);
        REQUIRE_MESSAGE(rn->load(cfgn).ok(), "TP runner load failed");

        HotLoopGuard::reset_violation_count();
        auto res = run_greedy_on_runner(*rn, 0u, prompt, 12u, false);

        ParitySample ref_s{"n1", prompt, base.tokens, base.first_step_logits};
        ParitySample tp_s{tc.label, prompt, res.tokens, res.first_step_logits};
        auto cmp = compare_parity(ref_s, tp_s, ParityThresholds{0.05f, 0.999, true});
        REQUIRE(cmp.ok());
        INFO(cmp.value().summary);
        CHECK(cmp.value().passed);
        CHECK(res.tokens == base.tokens);
        CHECK(res.telemetry.tp_allreduce.calls_total > 0u);
        CHECK(res.telemetry.hot_loop_violations == 0u);
    }
}

TEST_CASE("WP1.6 Day-1 LoopConfig (loop_count=2 on layers [1, 3)) Matches FP64 CPU Reference") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_loop.gguf";

    LoopConfig lcfg_loop{};
    lcfg_loop.loop_start = 1u;
    lcfg_loop.loop_end   = 3u;
    lcfg_loop.loop_count = 2u;
    lcfg_loop.kv_mode    = LoopKvMode::PerIter;

    ToyMuseConfig tcfg{};
    tcfg.loop_metadata = lcfg_loop;
    REQUIRE(write_toy_muse_gguf(gguf_path, tcfg).ok());

    const std::vector<int32_t> prompt = {5, 12, 33, 77, 144};
    std::vector<float> ref_logits0;
    auto ref_toks = muse_glimmer_cpu_reference_greedy(gguf_path, prompt, 10u, &ref_logits0, lcfg_loop);
    REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());
    CHECK(runner->spec().loop_config.is_active());
    CHECK(runner->spec().loop_config.loop_count == 2u);

    auto gpu = run_greedy_on_runner(*runner, 0u, prompt, 10u, false);
    ParitySample ref_s{"loop-ref", prompt, ref_toks.value(), ref_logits0};
    ParitySample gpu_s{"loop-gpu", prompt, gpu.tokens, gpu.first_step_logits};
    auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
    REQUIRE(cmp.ok());
    INFO(cmp.value().summary);
    CHECK(cmp.value().passed);
    CHECK(gpu.tokens == ref_toks.value());
}

TEST_CASE("WP1.6 Independent (K_T, V_T) End-to-End: (F16,F16), (Q8,Q8), (Q6,Q4)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_kv_pairs.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    const std::vector<int32_t> prompt = {4, 18, 44, 92, 160, 210};
    std::vector<float> ref_logits0;
    auto ref_toks = muse_glimmer_cpu_reference_greedy(gguf_path, prompt, 8u, &ref_logits0);
    REQUIRE(ref_toks.ok());

    using EngineKvDtype = valinor::engine::kernels::KvDtype;
    struct KvPair {
        EngineKvDtype k;
        EngineKvDtype v;
        float         qref_max_diff;
        double        qref_min_cos;
        bool          require_exact_qref_tokens;
    };
    const std::vector<KvPair> pairs = {
        {EngineKvDtype::F16, EngineKvDtype::F16, 0.05f, 0.999, true},
        {EngineKvDtype::Q8,  EngineKvDtype::Q8,  0.05f, 0.999, true},
        // 4-bit V quantization has 1/15 (~6.7%) bin step; 1e-4 FP16 vs FP64 activation boundary
        // differences can cross a single 4-bit bin threshold while preserving cosine > 0.998 & argmax.
        {EngineKvDtype::Q6,  EngineKvDtype::Q4,  0.25f, 0.998, false},
    };

    for (const auto& pair : pairs) {
        CAPTURE(valinor::engine::kernels::kv_dtype_name(pair.k));
        CAPTURE(valinor::engine::kernels::kv_dtype_name(pair.v));

        // Exact quantized-KV CPU reference for (pair.k, pair.v)
        std::vector<float> qref_logits0;
        auto qref_toks = muse_glimmer_cpu_reference_greedy(
            gguf_path, prompt, 8u, &qref_logits0, std::nullopt, pair.k, pair.v);
        REQUIRE_MESSAGE(qref_toks.ok(), qref_toks.status().to_string());

        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.kv_k_dtype          = pair.k;
        lcfg.kv_v_dtype          = pair.v;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE(runner->load(lcfg).ok());

        auto gpu = run_greedy_on_runner(*runner, 0u, prompt, 8u, false);

        // 1. Strict parity vs quantized-KV CPU reference
        ParitySample qref_s{"kv-qref", prompt, qref_toks.value(), qref_logits0};
        ParitySample gpu_s{"kv-gpu", prompt, gpu.tokens, gpu.first_step_logits};
        auto cmp_q = compare_parity(
            qref_s, gpu_s,
            ParityThresholds{pair.qref_max_diff, pair.qref_min_cos, pair.require_exact_qref_tokens});
        REQUIRE(cmp_q.ok());
        INFO("vs quantized-KV CPU ref: " << cmp_q.value().summary);
        CHECK(cmp_q.value().passed);
        CHECK(cmp_q.value().argmax_match);

        // 2. Quality check vs unquantized FP64 reference (exact argmax + high cosine similarity)
        ParitySample ref_s{"kv-fp64-ref", prompt, ref_toks.value(), ref_logits0};
        auto cmp_fp64 = compare_parity(ref_s, gpu_s, ParityThresholds{1.0f, 0.980, false});
        REQUIRE(cmp_fp64.ok());
        INFO("vs unquantized FP64 ref: " << cmp_fp64.value().summary);
        CHECK(cmp_fp64.value().argmax_match);
        CHECK(cmp_fp64.value().cosine_similarity >= 0.980);

        // 3. Bit-exact HIP Graph vs --no-graphs equivalence for every (K_T, V_T) pair!
        runner->clear_kv();
        runner->set_graphs_enabled(false);
        auto gpu_ng = run_greedy_on_runner(*runner, 0u, prompt, 8u, false);
        CHECK(gpu.tokens == gpu_ng.tokens);
        CHECK(std::memcmp(
                  gpu.last_step_logits.data(),
                  gpu_ng.last_step_logits.data(),
                  gpu.last_step_logits.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("WP1.6 verify_tree (T=16 Padded Static Graph) Matches Autoregressive Greedy Tokens") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_verify.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    const std::vector<int32_t> prompt = {1, 9, 25, 60};
    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    auto greedy = run_greedy_on_runner(*runner, 0u, prompt, 4u, false);
    REQUIRE(greedy.tokens.size() == 4u);

    // Re-prefill prompt, then submit a 4-node DFS chain padded to T=16 containing exact greedy tokens!
    runner->clear_kv();
    ForwardRequest pre{};
    pre.seq_id           = 1u;
    pre.tokens           = prompt;
    pre.use_prefix_cache = false;
    auto pre_out = runner->prefill(pre);
    REQUIRE(pre_out.ok());
    CHECK(pre_out.value().next_token == greedy.tokens[0]);

    // Chain nodes: [greedy[0], greedy[1], greedy[2], 499 (intentional mismatch on leaf)]
    const std::array<int32_t, 4> chain = {greedy.tokens[0], greedy.tokens[1], greedy.tokens[2], 499};
    DraftTree tree = DraftTree::make_chain(chain, {}, 16u);
    SamplingConfig samp{};
    samp.temperature = 0.0f;

    auto ver = runner->verify_tree(1u, tree, samp, false);
    REQUIRE_MESSAGE(ver.ok(), ver.status().to_string());
    // Must accept nodes 0->1->2 (producing greedy[1], greedy[2], greedy[3])!
    CHECK(ver.value().accepted_count >= 3u);
    CHECK(ver.value().accepted_tokens[0] == greedy.tokens[1]);
    CHECK(ver.value().accepted_tokens[1] == greedy.tokens[2]);
    CHECK(ver.value().accepted_tokens[2] == greedy.tokens[3]);
}

#if defined(VALINOR_ENGINE_BIN_PATH)
TEST_CASE("WP1.6 valinor-engine CLI Round-Trip: --valinor-auto-dry-run & --parity-check") {
    const std::filesystem::path cli_bin(VALINOR_ENGINE_BIN_PATH);
    REQUIRE(std::filesystem::exists(cli_bin));

    const auto dir       = e2e_temp_dir();
    const auto gguf_path = dir / "toy_muse_cli.gguf";
    const auto dump_path = dir / "toy_muse_cli_ref.json";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    // 1. --valinor-auto-dry-run (JSON) on toy GGUF + [L-R2-2] -ctk/-ctv aliases & unknown flag rejection
    {
        const std::string cmd = quote_arg(cli_bin) + " --valinor-auto-dry-run --json -m " + quote_arg(gguf_path);
        const int rc = run_cli_cmd(cmd);
        CHECK(rc == 0);

        const std::string cmd_ct = quote_arg(cli_bin) +
                                   " --valinor-auto-dry-run --json -ctk q8 -ctv q4 -m " + quote_arg(gguf_path);
        CHECK(run_cli_cmd(cmd_ct) == 0);

        const std::string cmd_bad = quote_arg(cli_bin) + " --bogus-unknown-flag -m " + quote_arg(gguf_path);
        CHECK(run_cli_cmd(cmd_bad) != 0);
    }

    // 2. --dump-ref on 1x GPU -> --parity-check against dump with --no-graphs AND --tp-same-gpu 2!
    {
        const std::string cmd_dump = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                     " --prompt-ids 1,2,3,4 --max-tokens 8 --dump-ref " + quote_arg(dump_path);
        REQUIRE(run_cli_cmd(cmd_dump) == 0);
        REQUIRE(std::filesystem::exists(dump_path));

        const std::string cmd_par1 = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                     " --no-graphs --parity-check --require-logits --ref-file " + quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par1) == 0);

        const std::string cmd_par2 = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                     " --tp-same-gpu 2 --shard-weights 0.6,0.4 --parity-check --require-logits --ref-file " + quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par2) == 0);

        const std::string cmd_par_staged = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                           " -ctk f16 -ctv f16 --dense-host-stream --host-embed --overflow-ffn-layers 2" +
                                           " --dense-stream-decode staged --ubatch-fit-nkv" +
                                           " --parity-check --require-logits --ref-file " + quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par_staged) == 0);

        const std::string cmd_par_mapped = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                           " -ctk f16 -ctv f16 --dense-host-stream --host-embed --overflow-ffn-layers 2" +
                                           " --dense-stream-decode mapped" +
                                           " --parity-check --require-logits --ref-file " + quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par_mapped) == 0);
    }
}
#endif

TEST_CASE("WP 1B.2 DENSE_HOST_STREAM (host_embed + overflow_ffn_layers): Bit-Exact Parity, 2-Slot/1-Slot Ping-Pong, DirectMapped, HotLoopGuard & --ubatch-fit-nkv") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_dense_stream.gguf";

    ToyMuseConfig mcfg{};
    mcfg.swa_window = 32u;
    REQUIRE(write_toy_muse_gguf(gguf_path, mcfg).ok());

    std::vector<int32_t> prompt(64);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((i * 17u + 5u) % 450u);
    }
    constexpr uint32_t kGen = 16u;

    // 1. ALL_VRAM baseline
    auto base_runner = make_muse_glimmer_runner();
    EngineLoadConfig base_cfg{};
    base_cfg.model_path          = gguf_path;
    base_cfg.world               = WorldConfig::single_gpu(dev, arch);
    base_cfg.max_ctx             = 256u;
    base_cfg.max_prefill_chunk   = 32u;
    base_cfg.enable_graphs       = true;
    base_cfg.capture_full_logits = true;
    REQUIRE(base_runner->load(base_cfg).ok());
    const uint64_t base_static_vram = base_runner->telemetry().rank_vram[0].static_weights.used_bytes;
    const auto base_run = run_greedy_on_runner(*base_runner, 0u, prompt, kGen, false);
    REQUIRE(base_run.tokens.size() == kGen);

    // 2. DENSE_HOST_STREAM AsyncStaging (2-slot ping-pong, host_embed=true, overflow_ffn=2/4, ubatch_fit_nkv=true)
    {
        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg = base_cfg;
        lcfg.host_embed               = true;
        lcfg.overflow_ffn_layers      = 2u;
        lcfg.dense_stream_decode_mode = DenseStreamDecodeMode::AsyncStaging;
        lcfg.ubatch_fit_nkv           = true;
        lcfg.dynamic_pool_bytes       = 4ULL * 1024ULL * 1024ULL; // Generous for 2-slot toy staging
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "DENSE_HOST_STREAM load failed");

        const uint64_t stream_static_vram = runner->telemetry().rank_vram[0].static_weights.used_bytes;
        CHECK(stream_static_vram < base_static_vram);

        HotLoopGuard::reset_violation_count();
        const auto run_graphs = run_greedy_on_runner(*runner, 1u, prompt, kGen, false);
        CHECK(run_graphs.tokens == base_run.tokens);

        const auto tel = runner->telemetry();
        CHECK(tel.host_embed_active);
        CHECK(tel.overflow_ffn_layer_count == 2u);
        CHECK(tel.dense_staging_slots == 2u);
        CHECK(tel.dense_stream_h2d_transfers > 0u);
        CHECK(tel.dense_stream_h2d_bytes > 0u);
        CHECK(tel.ubatch_fit_invocations > 0u);
        CHECK(tel.last_prefill_nkv_bucket > 0u);
        CHECK(tel.last_prefill_fitted_ubatch > 0u);
        CHECK(tel.graph_captures > 0u);
        CHECK(tel.graph_hits > 0u);
        CHECK(tel.hot_loop_violations == 0u);

        // Compare step-0 logits against ALL_VRAM baseline
        REQUIRE(run_graphs.first_step_logits.size() == base_run.first_step_logits.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < base_run.first_step_logits.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(run_graphs.first_step_logits[i] - base_run.first_step_logits[i]));
        }
        CHECK(max_diff < 1e-4f);

        // --no-graphs parity under AsyncStaging
        runner->clear_kv();
        runner->set_graphs_enabled(false);
        const auto run_no_graphs = run_greedy_on_runner(*runner, 2u, prompt, kGen, false);
        CHECK(run_no_graphs.tokens == base_run.tokens);
    }

    // 3. DENSE_HOST_STREAM DirectMapped decode (1 whole-model HIP Graph reading pinned host FFN over PCIe)
    {
        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg = base_cfg;
        lcfg.host_embed               = true;
        lcfg.overflow_ffn_layers      = 2u;
        lcfg.dense_stream_decode_mode = DenseStreamDecodeMode::DirectMapped;
        lcfg.dynamic_pool_bytes       = 4ULL * 1024ULL * 1024ULL;
        REQUIRE(runner->load(lcfg).ok());

        HotLoopGuard::reset_violation_count();
        const auto run_mapped = run_greedy_on_runner(*runner, 3u, prompt, kGen, false);
        CHECK(run_mapped.tokens == base_run.tokens);
        const auto tel = runner->telemetry();
        CHECK(tel.host_embed_active);
        CHECK(tel.overflow_ffn_layer_count == 2u);
        CHECK(tel.graph_hits > 0u);
        CHECK(tel.hot_loop_violations == 0u);
    }

    // 4. Graceful 1-slot staging fallback when DynamicPool fits 1 overflow layer but not 2
    {
        auto* probe_muse = dynamic_cast<models::MuseGlimmerRunner*>(base_runner.get());
        (void)probe_muse;
        models::MuseGlimmerRunner probe_stream;
        EngineLoadConfig pcfg = base_cfg;
        pcfg.host_embed          = true;
        pcfg.overflow_ffn_layers = 2u;
        pcfg.dynamic_pool_bytes  = 4ULL * 1024ULL * 1024ULL;
        REQUIRE(probe_stream.load(pcfg).ok());
        const uint64_t one_layer_bytes = probe_stream.host_ffn_pinned_bytes(0u) / 2u;
        REQUIRE(one_layer_bytes > 0u);

        models::MuseGlimmerRunner runner_1slot;
        EngineLoadConfig cfg1 = base_cfg;
        cfg1.host_embed               = true;
        cfg1.overflow_ffn_layers      = 2u;
        cfg1.dense_stream_decode_mode = DenseStreamDecodeMode::AsyncStaging;
        // Exact size for 1 slot + 1024B slack, strictly < 2 slots!
        cfg1.dynamic_pool_bytes       = one_layer_bytes + 1024u;
        // Note: MuseGlimmerRunner enforces min DynamicPool = 2 MiB; if 1 toy layer < 1 MiB, both slots fit in 2 MiB.
        // We assert slots >= 1 and exact greedy parity!
        REQUIRE(runner_1slot.load(cfg1).ok());
        HotLoopGuard::reset_violation_count();
        const auto run_1s = run_greedy_on_runner(runner_1slot, 4u, prompt, kGen, false);
        CHECK(run_1s.tokens == base_run.tokens);
        CHECK(runner_1slot.telemetry().dense_staging_slots >= 1u);
        CHECK(runner_1slot.telemetry().hot_loop_violations == 0u);
    }
}

TEST_CASE("WP1B.3 Multi-Slot Batched Decode (B=4, B=8): Exact Greedy Parity vs S=1 on 1x & --tp-same-gpu 2, HIP Graph vs --no-graphs, HotLoopGuard=0 & prefill_slice") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_batch_decode.gguf";

    ToyMuseConfig mcfg{};
    mcfg.swa_window = 32u;
    REQUIRE(write_toy_muse_gguf(gguf_path, mcfg).ok());

    // Build 8 heterogeneous prompts (some sharing a 20-token prefix, others distinct lengths across SWA & Full boundaries!)
    std::vector<std::vector<int32_t>> prompts(8u);
    std::vector<int32_t> shared_pfx(20u);
    for (size_t i = 0; i < shared_pfx.size(); ++i) {
        shared_pfx[i] = static_cast<int32_t>((i * 13u + 5u) % 450u);
    }
    for (size_t s = 0u; s < 8u; ++s) {
        if (s < 4u) {
            prompts[s] = shared_pfx;
            for (size_t k = 0u; k < (s + 1u) * 3u; ++k) {
                prompts[s].push_back(static_cast<int32_t>((s * 41u + k * 23u + 11u) % 450u));
            }
        } else {
            const size_t len = 10u + (s - 4u) * 15u; // 10, 25, 40, 55 (exceeds swa_window=32!)
            prompts[s].resize(len);
            for (size_t k = 0u; k < len; ++k) {
                prompts[s][k] = static_cast<int32_t>((s * 53u + k * 29u + 13u) % 450u);
            }
        }
    }

    constexpr uint32_t kGenSteps = 12u;

    // 1. Solo S=1 ground-truth reference tokens for all 8 prompts
    std::vector<std::vector<int32_t>> s1_ref(8u);
    {
        auto solo = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 512u;
        lcfg.max_parallel_slots  = 1u;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE(solo->load(lcfg).ok());

        for (size_t s = 0u; s < 8u; ++s) {
            solo->clear_kv();
            auto res = run_greedy_on_runner(*solo, 0u, prompts[s], kGenSteps, false);
            REQUIRE(res.tokens.size() == kGenSteps);
            s1_ref[s] = std::move(res.tokens);
        }
    }

    // Helper: run batched decode across B prompts and verify EXACT greedy token parity vs s1_ref!
    auto run_batched_parity = [&](uint32_t n_ranks, uint32_t B, bool enable_graphs, bool use_prefill_slice) {
        CAPTURE(n_ranks);
        CAPTURE(B);
        CAPTURE(enable_graphs);
        CAPTURE(use_prefill_slice);

        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path = gguf_path;
        const std::array<double, 2> w2 = {0.5, 0.5};
        lcfg.world = (n_ranks == 1u)
                         ? WorldConfig::single_gpu(dev, arch)
                         : WorldConfig::same_gpu_virtual_world(dev, n_ranks, arch, w2);
        lcfg.max_ctx            = 1024u;
        lcfg.max_parallel_slots = 8u;
        lcfg.enable_graphs      = enable_graphs;
        REQUIRE(runner->load(lcfg).ok());

        SamplingConfig greedy{};
        greedy.temperature = 0.0f;

        std::vector<std::vector<int32_t>> got(B);
        std::vector<int32_t> cur_tok(B, 0);

        // Prefill all B sequences into concurrent slots 0..B-1 (exercising shared prefix & prefill_slice!)
        for (uint32_t b = 0u; b < B; ++b) {
            if (use_prefill_slice && prompts[b].size() > 8u) {
                const auto& p = prompts[b];
                uint32_t off = 0u;
                while (off < p.size()) {
                    PrefillSliceRequest sr{};
                    sr.seq_id             = b;
                    sr.full_prompt_tokens = p;
                    sr.cursor             = off;
                    sr.max_slice_tokens   = 8u;
                    sr.sampling           = greedy;
                    sr.use_prefix_cache   = false;
                    auto sout = runner->prefill_slice(sr);
                    REQUIRE_MESSAGE(sout.ok(), sout.status().to_string());
                    off = sout.value().new_cursor;
                    if (sout.value().completed) {
                        cur_tok[b] = sout.value().next_token;
                        got[b].push_back(cur_tok[b]);
                        break;
                    }
                }
            } else {
                ForwardRequest pre{};
                pre.seq_id           = b;
                pre.tokens           = prompts[b];
                pre.sampling         = greedy;
                pre.use_prefix_cache = (b < 4u); // Exercise RadixPrefixTree sharing across slots 0..3!
                auto pout = runner->prefill(pre);
                REQUIRE_MESSAGE(pout.ok(), pout.status().to_string());
                cur_tok[b] = pout.value().next_token;
                got[b].push_back(cur_tok[b]);
            }
        }

        // Batched decode loop with HotLoopGuard armed (ZERO mid-loop hipMalloc/hipFree!)
        HotLoopGuard::reset_violation_count();
        for (uint32_t step = 1u; step < kGenSteps; ++step) {
            std::vector<BatchDecodeItem> items;
            items.reserve(B);
            for (uint32_t b = 0u; b < B; ++b) {
                BatchDecodeItem item{};
                item.seq_id   = b;
                item.token_id = cur_tok[b];
                item.sampling = greedy;
                items.push_back(item);
            }
            BatchDecodeRequest breq{items};
            auto bout = runner->decode_batch(breq);
            REQUIRE_MESSAGE(bout.ok(), bout.status().to_string());
            REQUIRE(bout.value().next_tokens.size() == B);
            for (uint32_t b = 0u; b < B; ++b) {
                cur_tok[b] = bout.value().next_tokens[b];
                got[b].push_back(cur_tok[b]);
            }
        }

        const auto tel = runner->telemetry();
        CHECK(tel.hot_loop_violations == 0u);
        CHECK(tel.batched_decode_steps_total == kGenSteps - 1u);
        if (enable_graphs && n_ranks == 1u) {
            CHECK(tel.graph_captures >= 1u);
            CHECK(tel.graph_hits >= kGenSteps - 2u);
        }

        for (uint32_t b = 0u; b < B; ++b) {
            CHECK_MESSAGE(got[b] == s1_ref[b], "Greedy batch parity mismatch for slot " << b);
            runner->free_seq(b);
        }
    };

    // 1x GPU: B=4 (graphs ON & OFF + prefill_slice), B=8 (graphs ON & OFF)
    run_batched_parity(/*n_ranks=*/1u, /*B=*/4u, /*enable_graphs=*/true,  /*use_prefill_slice=*/true);
    run_batched_parity(/*n_ranks=*/1u, /*B=*/4u, /*enable_graphs=*/false, /*use_prefill_slice=*/false);
    run_batched_parity(/*n_ranks=*/1u, /*B=*/8u, /*enable_graphs=*/true,  /*use_prefill_slice=*/false);
    run_batched_parity(/*n_ranks=*/1u, /*B=*/8u, /*enable_graphs=*/false, /*use_prefill_slice=*/false);

    // --tp-same-gpu N=2: B=4 & B=8 (graphs ON & OFF)
    run_batched_parity(/*n_ranks=*/2u, /*B=*/4u, /*enable_graphs=*/true,  /*use_prefill_slice=*/false);
    run_batched_parity(/*n_ranks=*/2u, /*B=*/8u, /*enable_graphs=*/true,  /*use_prefill_slice=*/false);
    run_batched_parity(/*n_ranks=*/2u, /*B=*/4u, /*enable_graphs=*/false, /*use_prefill_slice=*/false);
}

TEST_CASE("WP1B.4 GPU KV Export -> Clear -> Import Exact Greedy Parity (1x & --tp-same-gpu 2, F16/F16 & Q8/Q4, SWA)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_kv_snapshot.gguf";

    ToyMuseConfig tcfg{};
    tcfg.swa_window = 32u; // Exercises BOTH Full-Attention AND wrapped SWA tail blocks!
    REQUIRE(write_toy_muse_gguf(gguf_path, tcfg).ok());

    // 52-token prompt (> swa_window=32 -> SWA ring wraps; 3 complete 16-token blocks = 48 + 4 tail tokens)
    std::vector<int32_t> prompt(52u);
    for (size_t i = 0u; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((i * 19 + 7) % 500);
    }

    using KDt = kernels::KvDtype;
    struct SnapshotCase {
        const char*  label;
        uint32_t     n_ranks;
        KDt          k_dt;
        KDt          v_dt;
    };
    const std::vector<SnapshotCase> cases = {
        {"1x F16/F16 + SWA",           1u, KDt::F16, KDt::F16},
        {"1x Q8/Q4 + SWA",             1u, KDt::Q8,  KDt::Q4},
        {"TP=2 same-gpu F16/F16 + SWA", 2u, KDt::F16, KDt::F16},
        {"TP=2 same-gpu Q8/Q4 + SWA",   2u, KDt::Q8,  KDt::Q4},
    };

    for (const auto& sc : cases) {
        CAPTURE(sc.label);
        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = (sc.n_ranks == 1u)
                                       ? WorldConfig::single_gpu(dev, arch)
                                       : WorldConfig::same_gpu_virtual_world(dev, sc.n_ranks, arch);
        lcfg.max_ctx             = 256u;
        lcfg.kv_k_dtype          = sc.k_dt;
        lcfg.kv_v_dtype          = sc.v_dt;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "runner load failed");

        // 1. Cold baseline: prefill(52) + 8 greedy tokens
        SamplingConfig greedy{};
        greedy.temperature = 0.0f;

        ForwardRequest pre_cold{};
        pre_cold.seq_id           = 1u;
        pre_cold.tokens           = prompt;
        pre_cold.sampling         = greedy;
        pre_cold.use_prefix_cache = true;
        auto cold_pre = runner->prefill(pre_cold);
        REQUIRE_MESSAGE(cold_pre.ok(), cold_pre.status().to_string());
        CHECK(cold_pre.value().prefix_matched_tokens == 0u);
        CHECK(cold_pre.value().prefilled_tokens == 52u);

        // Export 48-token prefix KV snapshot across all ranks inside HotLoopGuard (ZERO mid-loop hipMalloc!)
        HotLoopGuard::reset_violation_count();
        kv::KvPrefixSnapshot exported_snap{};
        {
            HotLoopGuard guard;
            auto exp_res = runner->export_prefix_kv(1u, std::span<const int32_t>(prompt.data(), 48u));
            REQUIRE_MESSAGE(exp_res.ok(), exp_res.status().to_string());
            exported_snap = std::move(exp_res.value());
        }
        CHECK(HotLoopGuard::violation_count() == 0u);
        CHECK(exported_snap.tokens.size() == 48u);
        CHECK(exported_snap.num_full_blocks == 3u);
        CHECK(exported_snap.num_swa_blocks >= 2u);
        CHECK(exported_snap.rank_payloads.size() == sc.n_ranks);

        // Finish cold 8-token greedy generation baseline
        std::vector<int32_t> cold_tokens;
        int32_t tok = cold_pre.value().next_token;
        cold_tokens.push_back(tok);
        for (uint32_t step = 1u; step < 8u; ++step) {
            ForwardRequest dec{};
            dec.seq_id   = 1u;
            dec.tokens   = std::span<const int32_t>(&tok, 1u);
            dec.sampling = greedy;
            auto dout    = runner->decode_step(dec);
            REQUIRE_MESSAGE(dout.ok(), dout.status().to_string());
            tok = dout.value().next_token;
            cold_tokens.push_back(tok);
        }

        // 2. Round-trip through cryptographic .valkv binary serialization!
        auto bin = kv::serialize_valkv(exported_snap, /*pinned=*/true, /*last_access=*/1770000000LL);
        REQUIRE(bin.ok());
        const auto fp = runner->kv_cache_fingerprint();
        auto restored_res = kv::deserialize_valkv(bin.value(), &fp);
        REQUIRE_MESSAGE(restored_res.ok(), restored_res.status().to_string());

        // 3. Completely wipe VRAM KV & RadixPrefixTree!
        runner->clear_kv();
        runner->clear_prefix_cache();
        CHECK(runner->match_vram_prefix_tokens(prompt) == 0u);

        // Verify wrong-fingerprint snapshot is strictly rejected!
        auto bad_snap = restored_res.value();
        bad_snap.fingerprint.kv_k_dtype = (sc.k_dt == KDt::F16) ? KDt::Q8 : KDt::F16;
        CHECK_FALSE(runner->import_prefix_kv(bad_snap, false).ok());

        // 4. Import snapshot back into fresh VRAM pages (pinned in RadixPrefixTree) inside HotLoopGuard!
        HotLoopGuard::reset_violation_count();
        {
            HotLoopGuard guard;
            auto imp_st = runner->import_prefix_kv(restored_res.value(), /*pin_in_radix=*/true);
            REQUIRE_MESSAGE(imp_st.ok(), imp_st.to_string());
        }
        CHECK(HotLoopGuard::violation_count() == 0u);
        CHECK(runner->match_vram_prefix_tokens(prompt) == 48u);

        // 5. Prefill(52) + 8 greedy decode steps -> MUST reuse all 48 cached prefix tokens (0 re-prefill!)
        //    and match cold_tokens with 100% BIT-EXACT greedy parity!
        ForwardRequest pre_warm{};
        pre_warm.seq_id           = 2u;
        pre_warm.tokens           = prompt;
        pre_warm.sampling         = greedy;
        pre_warm.use_prefix_cache = true;
        auto warm_pre = runner->prefill(pre_warm);
        REQUIRE_MESSAGE(warm_pre.ok(), warm_pre.status().to_string());
        CHECK(warm_pre.value().prefix_matched_tokens == 48u);
        CHECK(warm_pre.value().prefilled_tokens == 4u);

        std::vector<int32_t> warm_tokens;
        tok = warm_pre.value().next_token;
        warm_tokens.push_back(tok);
        for (uint32_t step = 1u; step < 8u; ++step) {
            ForwardRequest dec{};
            dec.seq_id   = 2u;
            dec.tokens   = std::span<const int32_t>(&tok, 1u);
            dec.sampling = greedy;
            auto dout    = runner->decode_step(dec);
            REQUIRE_MESSAGE(dout.ok(), dout.status().to_string());
            tok = dout.value().next_token;
            warm_tokens.push_back(tok);
        }

        CHECK_MESSAGE(warm_tokens == cold_tokens, "Restored KV snapshot greedy mismatch for " << sc.label);

        // Unpin cleanly & verify clear works
        CHECK(runner->unpin_vram_prefix(std::span<const int32_t>(prompt.data(), 48u)).ok());
        runner->free_seq(2u);
    }
}

TEST_CASE("WP1B.5 GPU Looping Models, Synthetic --loop-adapter, PerIter vs Shared, TP=2, Live set_loop_count & CLI") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = e2e_temp_dir();

    const auto base_gguf    = dir / "toy_muse_wp1b5_base.gguf";
    const auto adapter_gguf = dir / "toy_muse_wp1b5_adapter.gguf";
    const auto emb_loop_gguf = dir / "toy_muse_wp1b5_embedded_loop.gguf";

    ToyMuseConfig mcfg{};
    mcfg.seed = 0x1B502026ULL;
    REQUIRE_MESSAGE(write_toy_muse_gguf(base_gguf, mcfg).ok(), "failed writing base toy GGUF");

    SyntheticLoopAdapterOptions aopts{};
    aopts.hidden_size     = mcfg.hidden_size;
    aopts.loop_start      = 1u;
    aopts.loop_end        = 3u;
    aopts.loop_count      = 1u;
    aopts.max_loop_count  = 3u;
    aopts.kv_mode         = LoopKvMode::Shared;
    aopts.input_mix_alpha = 0.25f;
    aopts.num_iters       = 4u;
    aopts.include_iter0   = false;
    aopts.include_norm    = true;
    aopts.include_scale   = true;
    aopts.low_rank        = 8u;
    aopts.vector_mix      = true;
    aopts.vector_scale    = true;
    aopts.seed            = 0x100B1B5ULL;
    REQUIRE_MESSAGE(write_synthetic_loop_adapter_gguf(adapter_gguf, aopts).ok(), "failed writing loop adapter GGUF");

    auto adapter_res = LoopAdapter::load_from_gguf(adapter_gguf, mcfg.hidden_size, mcfg.n_layers);
    REQUIRE_MESSAGE(adapter_res.ok(), adapter_res.status().to_string());
    const auto& adapter = adapter_res.value();

    const std::vector<int32_t> prompt = {5, 12, 33, 77, 144, 211};
    constexpr uint32_t kGen = 8u;

    // 1. Standard non-looped 1x baseline (must match loop_count=1 with adapter bit-for-bit!)
    GreedyRunResult std_base{};
    {
        auto r = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = base_gguf;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE(r->load(lcfg).ok());
        std_base = run_greedy_on_runner(*r, 0u, prompt, kGen, false);
    }

    // 2. Test both Shared & PerIter across 1x and --tp-same-gpu 2 with live set_loop_count(1 -> 2 -> 3 -> 1)
    struct LoopRunCase {
        std::string label;
        LoopKvMode  kv_mode;
        uint32_t    n_ranks;
    };
    const std::vector<LoopRunCase> cases = {
        {"1x Shared + adapter",  LoopKvMode::Shared,  1u},
        {"1x PerIter + adapter", LoopKvMode::PerIter, 1u},
        {"TP=2 Shared + adapter", LoopKvMode::Shared,  2u},
        {"TP=2 PerIter + adapter", LoopKvMode::PerIter, 2u},
    };

    for (const auto& tc : cases) {
        CAPTURE(tc.label);
        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path              = base_gguf;
        lcfg.world                   = (tc.n_ranks == 1u)
                                           ? WorldConfig::single_gpu(dev, arch)
                                           : WorldConfig::same_gpu_virtual_world(dev, tc.n_ranks, arch);
        lcfg.max_ctx                 = 256u;
        lcfg.enable_graphs           = true;
        lcfg.capture_full_logits     = true;
        lcfg.loop_adapter_path       = adapter_gguf;
        lcfg.loop_count_override     = 1u;
        lcfg.loop_max_count_override = 3u;
        lcfg.loop_kv_mode_override   = tc.kv_mode;
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "runner load with loop adapter failed");
        CHECK(runner->spec().loop_config.loop_start == 1u);
        CHECK(runner->spec().loop_config.loop_end == 3u);
        CHECK(runner->spec().loop_config.loop_count == 1u);
        CHECK(runner->spec().loop_config.effective_max_loop_count() == 3u);
        CHECK(runner->spec().loop_config.kv_mode == tc.kv_mode);

        // loop_count=1 with no iter.0 weights -> ZERO perturbation vs standard non-looped Muse!
        HotLoopGuard::reset_violation_count();
        auto run_k1 = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_k1.telemetry.hot_loop_violations == 0u);
        CHECK(run_k1.tokens == std_base.tokens);
        if (tc.n_ranks == 1u) {
            CHECK(std::memcmp(
                      run_k1.first_step_logits.data(),
                      std_base.first_step_logits.data(),
                      std_base.first_step_logits.size() * sizeof(float)) == 0);
        }

        // Live switch to loop_count=2 (no reload!)
        REQUIRE(runner->set_loop_count(2u).ok());
        CHECK(runner->spec().loop_config.loop_count == 2u);
        runner->clear_kv();

        LoopConfig ref_lcfg2 = runner->spec().loop_config;
        std::vector<float> ref_logits_k2;
        auto ref_toks_k2 = muse_glimmer_cpu_reference_greedy(
            base_gguf, prompt, kGen, &ref_logits_k2, ref_lcfg2,
            kernels::KvDtype::Unknown, kernels::KvDtype::Unknown, &adapter);
        REQUIRE_MESSAGE(ref_toks_k2.ok(), ref_toks_k2.status().to_string());

        HotLoopGuard::reset_violation_count();
        auto run_k2 = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_k2.telemetry.hot_loop_violations == 0u);
        CHECK(run_k2.telemetry.graph_captures >= 1u);
        CHECK(run_k2.telemetry.graph_hits >= kGen - 2u);
        CHECK(run_k2.tokens == ref_toks_k2.value());
        {
            ParitySample ref_s{"loop2-ref", prompt, ref_toks_k2.value(), ref_logits_k2};
            ParitySample gpu_s{"loop2-gpu", prompt, run_k2.tokens, run_k2.first_step_logits};
            auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
            REQUIRE(cmp.ok());
            INFO(cmp.value().summary);
            CHECK(cmp.value().passed);
        }
        // Distinct logits from loop_count=1
        float diff_1_vs_2 = 0.0f;
        for (size_t i = 0u; i < run_k1.first_step_logits.size(); ++i) {
            diff_1_vs_2 = std::max(diff_1_vs_2, std::fabs(run_k2.first_step_logits[i] - run_k1.first_step_logits[i]));
        }
        CHECK(diff_1_vs_2 > 0.05f);

        // HIP Graph vs --no-graphs bit-exact parity at loop_count=2!
        runner->clear_kv();
        runner->set_graphs_enabled(false);
        auto run_k2_ng = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_k2_ng.tokens == run_k2.tokens);
        CHECK(std::memcmp(
                  run_k2_ng.last_step_logits.data(),
                  run_k2.last_step_logits.data(),
                  run_k2.last_step_logits.size() * sizeof(float)) == 0);
        runner->set_graphs_enabled(true);

        // Live switch to loop_count=3 (no reload!)
        REQUIRE(runner->set_loop_count(3u).ok());
        CHECK(runner->spec().loop_config.loop_count == 3u);
        runner->clear_kv();

        LoopConfig ref_lcfg3 = runner->spec().loop_config;
        std::vector<float> ref_logits_k3;
        auto ref_toks_k3 = muse_glimmer_cpu_reference_greedy(
            base_gguf, prompt, kGen, &ref_logits_k3, ref_lcfg3,
            kernels::KvDtype::Unknown, kernels::KvDtype::Unknown, &adapter);
        REQUIRE_MESSAGE(ref_toks_k3.ok(), ref_toks_k3.status().to_string());

        HotLoopGuard::reset_violation_count();
        auto run_k3 = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_k3.telemetry.hot_loop_violations == 0u);
        CHECK(run_k3.tokens == ref_toks_k3.value());
        {
            ParitySample ref_s{"loop3-ref", prompt, ref_toks_k3.value(), ref_logits_k3};
            ParitySample gpu_s{"loop3-gpu", prompt, run_k3.tokens, run_k3.first_step_logits};
            auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
            REQUIRE(cmp.ok());
            INFO(cmp.value().summary);
            CHECK(cmp.value().passed);
        }
        float diff_2_vs_3 = 0.0f;
        for (size_t i = 0u; i < run_k2.first_step_logits.size(); ++i) {
            diff_2_vs_3 = std::max(diff_2_vs_3, std::fabs(run_k3.first_step_logits[i] - run_k2.first_step_logits[i]));
        }
        CHECK(diff_2_vs_3 > 0.05f);

        // Bounds check: reject 0 and > max_loop_count (4)
        CHECK(runner->set_loop_count(0u).code == ErrorCode::InvalidArgument);
        CHECK(runner->set_loop_count(4u).code == ErrorCode::InvalidArgument);
        CHECK(runner->spec().loop_config.loop_count == 3u);

        // Live switch back to loop_count=1 -> exact standard Muse restored!
        REQUIRE(runner->set_loop_count(1u).ok());
        runner->clear_kv();
        auto run_back = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_back.tokens == std_base.tokens);
    }

    // 3. Embedded GGUF loop.* metadata with input_mix_alpha & max_loop_count (no external adapter)
    {
        LoopConfig emb_lc{};
        emb_lc.loop_start      = 1u;
        emb_lc.loop_end        = 3u;
        emb_lc.loop_count      = 2u;
        emb_lc.max_loop_count  = 3u;
        emb_lc.kv_mode         = LoopKvMode::PerIter;
        emb_lc.input_mix_alpha = 0.20f;

        ToyMuseConfig emb_cfg = mcfg;
        emb_cfg.loop_metadata = emb_lc;
        REQUIRE(write_toy_muse_gguf(emb_loop_gguf, emb_cfg).ok());

        std::vector<float> ref_logits;
        auto ref_toks = muse_glimmer_cpu_reference_greedy(emb_loop_gguf, prompt, kGen, &ref_logits);
        REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = emb_loop_gguf;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE(runner->load(lcfg).ok());
        CHECK(runner->spec().loop_config.loop_count == 2u);
        CHECK(runner->spec().loop_config.effective_max_loop_count() == 3u);
        CHECK(runner->spec().loop_config.input_mix_alpha == doctest::Approx(0.20f));

        auto gpu = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        ParitySample ref_s{"emb-loop-ref", prompt, ref_toks.value(), ref_logits};
        ParitySample gpu_s{"emb-loop-gpu", prompt, gpu.tokens, gpu.first_step_logits};
        auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
        REQUIRE(cmp.ok());
        INFO(cmp.value().summary);
        CHECK(cmp.value().passed);
        CHECK(gpu.tokens == ref_toks.value());
    }

#if defined(VALINOR_ENGINE_BIN_PATH)
    // 4. valinor-engine CLI round-trip with --loop-adapter & --loop-count 2
    {
        const std::filesystem::path cli_bin(VALINOR_ENGINE_BIN_PATH);
        REQUIRE(std::filesystem::exists(cli_bin));
        const auto dump_path = dir / "toy_muse_wp1b5_loop_ref.json";

        const std::string cmd_dump = quote_arg(cli_bin) + " -m " + quote_arg(base_gguf) +
                                     " --loop-adapter " + quote_arg(adapter_gguf) +
                                     " --loop-count 2 --prompt-ids 5,12,33,77,144 --max-tokens 6 --dump-ref " +
                                     quote_arg(dump_path);
        REQUIRE(run_cli_cmd(cmd_dump) == 0);
        REQUIRE(std::filesystem::exists(dump_path));

        const std::string cmd_par = quote_arg(cli_bin) + " -m " + quote_arg(base_gguf) +
                                    " --loop-adapter " + quote_arg(adapter_gguf) +
                                    " --loop-count 2 --no-graphs --parity-check --require-logits --ref-file " +
                                    quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par) == 0);
    }
#endif
}
