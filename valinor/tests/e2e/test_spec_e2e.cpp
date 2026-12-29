#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "toy_gguf_gen.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/spec/tree_builder.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::kernels;
using namespace valinor::engine::models;
using namespace valinor::engine::runtime;
using namespace valinor::engine::spec;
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

std::filesystem::path spec_temp_dir() {
    auto dir = std::filesystem::temp_directory_path() / "valinor_e2e_wp17";
    std::filesystem::create_directories(dir);
    return dir;
}

std::vector<int32_t> run_target_only_greedy(
    MuseGlimmerRunner& runner,
    uint32_t seq_id,
    std::span<const int32_t> prompt,
    uint32_t max_tokens) {
    runner.set_drafter(nullptr);
    runner.set_grammar_matcher(nullptr);
    runner.clear_kv();

    MuseGlimmerRunner::GenerateOptions gopts{};
    gopts.seq_id                   = seq_id;
    gopts.prompt_tokens            = prompt;
    gopts.max_tokens               = max_tokens;
    gopts.sampling.base.temperature = 0.0f;
    gopts.use_prefix_cache         = false;
    auto res = runner.generate(gopts);
    REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    return res.value().tokens;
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

// ===========================================================================
// 1. Layer 2 GPU Kernel Math Verification: k_dflash2_dyn_conv & k_dflash2_selector_score
// ===========================================================================
TEST_CASE("WP1.7 GPU Kernel Math: k_dflash2_dyn_conv Matches FP64 CPU Reference (2-Stream & Single-Stream)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    auto stream_r = HipStream::create(dev);
    REQUIRE(stream_r.ok());
    const auto& stream = stream_r.value();

    constexpr uint32_t B = 16u;
    constexpr uint32_t H = 512u;
    constexpr uint32_t G = 16u;
    constexpr uint32_t NG = H / G;

    std::vector<float> h_s0(B * H), h_s1(B * H), h_base(4u * H), h_delta(B * 4u * NG);
    for (size_t i = 0; i < h_s0.size(); ++i) {
        h_s0[i] = std::sin(static_cast<float>(i) * 0.013f) * 1.5f;
        h_s1[i] = std::cos(static_cast<float>(i) * 0.017f) * 1.2f;
    }
    for (size_t i = 0; i < h_base.size(); ++i) {
        h_base[i] = 0.35f + 0.15f * std::sin(static_cast<float>(i) * 0.031f);
    }
    for (size_t i = 0; i < h_delta.size(); ++i) {
        h_delta[i] = 0.12f * std::cos(static_cast<float>(i) * 0.029f);
    }

    auto d_s0    = HipDeviceBuffer::allocate(h_s0.size() * sizeof(float), dev);
    auto d_s1    = HipDeviceBuffer::allocate(h_s1.size() * sizeof(float), dev);
    auto d_base  = HipDeviceBuffer::allocate(h_base.size() * sizeof(float), dev);
    auto d_delta = HipDeviceBuffer::allocate(h_delta.size() * sizeof(float), dev);
    auto d_out   = HipDeviceBuffer::allocate(B * H * sizeof(float), dev);
    REQUIRE((d_s0.ok() && d_s1.ok() && d_base.ok() && d_delta.ok() && d_out.ok()));

    REQUIRE(d_s0.value().copy_from_host(h_s0.data(), h_s0.size() * sizeof(float)).ok());
    REQUIRE(d_s1.value().copy_from_host(h_s1.data(), h_s1.size() * sizeof(float)).ok());
    REQUIRE(d_base.value().copy_from_host(h_base.data(), h_base.size() * sizeof(float)).ok());
    REQUIRE(d_delta.value().copy_from_host(h_delta.data(), h_delta.size() * sizeof(float)).ok());

    for (uint32_t mode : {0u, 1u, 2u}) {
        CAPTURE(mode);
        auto cpu_ref = dflash2_dyn_conv_cpu_ref(h_s0, h_s1, h_base, h_delta, B, H, G, mode);
        REQUIRE(cpu_ref.ok());

        DFlash2DynConvParams p{};
        p.stream0_f32    = d_s0.value().as<const float>();
        p.stream1_f32    = d_s1.value().as<const float>();
        p.conv_base_f32  = d_base.value().as<const float>();
        p.conv_delta_f32 = d_delta.value().as<const float>();
        p.out_f32        = d_out.value().as<float>();
        p.B              = B;
        p.H              = H;
        p.group_size     = G;
        p.stream_mode    = mode;
        REQUIRE(launch_dflash2_dyn_conv(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> h_gpu(B * H, 0.0f);
        REQUIRE(d_out.value().copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(float)).ok());

        float max_abs = 0.0f;
        for (size_t i = 0; i < h_gpu.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(h_gpu[i] - cpu_ref.value()[i]));
        }
        CHECK(max_abs < 1e-5f);
    }
}

TEST_CASE("WP1.7 GPU Kernel Math: k_dflash2_selector_score Matches FP64 CPU Reference (Host-Mapped BF16 & F16)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    auto stream_r = HipStream::create(dev);
    REQUIRE(stream_r.ok());
    const auto& stream = stream_r.value();

    constexpr uint32_t n_slots = 15u;
    constexpr uint32_t K       = 16u;
    constexpr uint32_t R       = 64u;
    constexpr uint32_t V       = 512u;
    constexpr int32_t  anchor  = 42;

    std::vector<VTopKRow> h_unary(n_slots);
    for (uint32_t d = 0u; d < n_slots; ++d) {
        h_unary[d].k = K;
        for (uint32_t i = 0u; i < K; ++i) {
            h_unary[d].ids[i]    = static_cast<int32_t>((d * 29u + i * 7u + 3u) % V);
            h_unary[d].logits[i] = 3.0f - static_cast<float>(i) * 0.25f + static_cast<float>(d) * 0.03f;
        }
    }
    std::vector<float> h_proj(n_slots * R);
    for (size_t i = 0; i < h_proj.size(); ++i) {
        h_proj[i] = 0.4f * std::sin(static_cast<float>(i) * 0.07f);
    }

    auto d_unary = HipDeviceBuffer::allocate(h_unary.size() * sizeof(VTopKRow), dev);
    auto d_proj  = HipDeviceBuffer::allocate(h_proj.size() * sizeof(float), dev);
    auto p_scores = HipPinnedBuffer::allocate(n_slots * K * K * sizeof(float), kCoherentPinnedMallocFlags);
    REQUIRE((d_unary.ok() && d_proj.ok() && p_scores.ok()));
    REQUIRE(d_unary.value().copy_from_host(h_unary.data(), h_unary.size() * sizeof(VTopKRow)).ok());
    REQUIRE(d_proj.value().copy_from_host(h_proj.data(), h_proj.size() * sizeof(float)).ok());

    for (bool is_bf16 : {true, false}) {
        CAPTURE(is_bf16);
        auto p_pred = HipPinnedBuffer::allocate(V * R * sizeof(uint16_t), kDefaultPinnedMallocFlags);
        auto p_succ = HipPinnedBuffer::allocate(V * R * sizeof(uint16_t), kDefaultPinnedMallocFlags);
        REQUIRE((p_pred.ok() && p_succ.ok()));

        auto* pred_h = p_pred.value().host_as<uint16_t>();
        auto* succ_h = p_succ.value().host_as<uint16_t>();
        for (size_t i = 0; i < V * R; ++i) {
            const float vp = 0.5f * std::sin(static_cast<float>(i) * 0.011f);
            const float vs = 0.5f * std::cos(static_cast<float>(i) * 0.019f);
            pred_h[i] = is_bf16 ? f32_to_bf16(vp) : f32_to_f16(vp);
            succ_h[i] = is_bf16 ? f32_to_bf16(vs) : f32_to_f16(vs);
        }

        auto cpu_ref = dflash2_selector_score_cpu_ref(
            h_unary, h_proj,
            std::span<const uint16_t>(pred_h, V * R),
            std::span<const uint16_t>(succ_h, V * R),
            anchor, K, R, V, is_bf16);
        REQUIRE(cpu_ref.ok());

        DFlash2SelectorScoreParams sp{};
        sp.unary_vtopk_dev   = d_unary.value().as<const VTopKRow>();
        sp.selector_proj_f32 = d_proj.value().as<const float>();
        sp.pred_codebook_dev = p_pred.value().device_as<const uint16_t>();
        sp.succ_codebook_dev = p_succ.value().device_as<const uint16_t>();
        sp.scores_out_f32    = p_scores.value().device_as<float>();
        sp.anchor_token      = anchor;
        sp.n_slots           = n_slots;
        sp.top_k             = K;
        sp.rank              = R;
        sp.vocab_size        = V;
        sp.codebook_is_bf16  = is_bf16;

        REQUIRE(launch_dflash2_selector_score(stream, sp).ok());
        REQUIRE(stream.synchronize().ok());

        const auto* gpu_s = p_scores.value().host_as<const float>();
        float max_abs = 0.0f;
        for (size_t i = 0; i < cpu_ref.value().size(); ++i) {
            const float ref_v = cpu_ref.value()[i];
            if (!std::isfinite(ref_v)) {
                CHECK(!std::isfinite(gpu_s[i]));
            } else {
                max_abs = std::max(max_abs, std::fabs(gpu_s[i] - ref_v));
            }
        }
        CHECK(max_abs < 1e-4f);
    }
}

// ===========================================================================
// 2. Lossless Greedy Parity with DFlash2 (Shared LM Head, Host Codebooks,
//    HIP Graph vs --no-graphs, Spine Skip vs Side-Branch Compaction & HotLoopGuard!)
// ===========================================================================
TEST_CASE("WP1.7 Toy Muse + Toy DFlash2: Lossless Greedy Parity, Spine vs Side-Branch Compaction & Graph Parity") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = spec_temp_dir();

    const auto muse_path   = dir / "toy_muse_wp17.gguf";
    const auto dflash_path = dir / "toy_dflash2_wp17.gguf";

    ToyMuseConfig mcfg{};
    mcfg.swa_window = 32u;
    REQUIRE(write_toy_muse_gguf(muse_path, mcfg).ok());

    ToyDFlash2Config dcfg_gen{};
    REQUIRE(write_toy_dflash2_gguf(dflash_path, dcfg_gen).ok());
    const uint64_t df_size = std::filesystem::file_size(dflash_path);
    CHECK(df_size > 100'000ULL);
    CHECK(df_size < 2'000'000ULL);

    auto dspec = read_dflash2_spec(dflash_path);
    REQUIRE_MESSAGE(dspec.ok(), dspec.status().to_string());
    auto dyn_est = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path);
    REQUIRE(dyn_est.ok());

    MuseGlimmerRunner runner;
    EngineLoadConfig lcfg{};
    lcfg.model_path             = muse_path;
    lcfg.world                  = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx                = 256u;
    lcfg.enable_graphs          = true;
    lcfg.tap_layers             = dspec.value().target_layers;
    lcfg.dynamic_pool_bytes     = dyn_est.value();
    lcfg.spec_skip_prefill_taps = true;
    REQUIRE_MESSAGE(runner.load(lcfg).ok(), "Muse load failed");

    DFlash2Drafter drafter;
    DFlash2LoadConfig dlcfg{};
    dlcfg.draft_path                 = dflash_path;
    dlcfg.device_id                  = dev;
    dlcfg.vram_arena                 = &runner.rank_arena(0u);
    dlcfg.shared_token_embd          = runner.shared_token_embd(0u);
    dlcfg.shared_lm_head             = runner.shared_lm_head(0u);
    dlcfg.lm_logit_scale             = runner.spec().logit_scale;
    dlcfg.lm_logit_softcap           = runner.spec().final_logit_softcap;
    dlcfg.selector_codebooks_in_vram = false; // Host-mapped codebooks (0 MiB VRAM!)
    dlcfg.evict_for_prefill_enabled  = true;
    dlcfg.enable_graphs              = true;
    REQUIRE_MESSAGE(drafter.load(dlcfg).ok(), "DFlash2 load failed");

    // Verify 0 MiB VRAM for host-mapped selector codebooks + valid DynamicPool lease!
    CHECK(drafter.stats().host_codebook_bytes == 2ull * 512ull * 32ull * sizeof(uint16_t));
    CHECK(drafter.resident_vram_bytes() > 0u);
    CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == drafter.resident_vram_bytes());

    const std::vector<int32_t> prompt = {1, 7, 19, 42, 105, 200, 311, 55};
    constexpr uint32_t kGenLen = 16u;

    // Baseline: non-speculative target-only greedy sequence
    const auto baseline_toks = run_target_only_greedy(runner, 0u, prompt, kGenLen);
    REQUIRE(baseline_toks.size() == kGenLen);

    // 2a. Speculative greedy with DFlash2 (HIP Graphs ON + HotLoopGuard zero violations!)
    runner.clear_kv();
    runner.set_drafter(&drafter);
    runner.set_tree_config(TreeConfig{0.7f, 0.02f, 15u, 16u});
    HotLoopGuard::reset_violation_count();

    MuseGlimmerRunner::GenerateOptions gopts{};
    gopts.seq_id                    = 1u;
    gopts.prompt_tokens             = prompt;
    gopts.max_tokens                = kGenLen;
    gopts.sampling.base.temperature = 0.0f;
    gopts.use_prefix_cache          = false;
    auto spec_graphs = runner.generate(gopts);
    REQUIRE_MESSAGE(spec_graphs.ok(), spec_graphs.status().to_string());

    CHECK(spec_graphs.value().tokens == baseline_toks);
    const auto tel = runner.telemetry();
    CHECK(tel.spec_steps > 0u);
    CHECK(tel.spec_accepted_tokens >= kGenLen - 1u);
    CHECK(tel.hot_loop_violations == 0u);
    CHECK(drafter.stats().propose_calls > 0u);
    CHECK(drafter.stats().graph_captures >= 1u);
    CHECK(drafter.stats().graph_hits >= 1u);

    // 2b. DFlash2 HIP Graph vs --no-graphs exact equivalence!
    runner.clear_kv();
    runner.set_graphs_enabled(false);
    drafter.set_graphs_enabled(false);
    auto spec_no_graphs = runner.generate(gopts);
    REQUIRE(spec_no_graphs.ok());
    CHECK(spec_no_graphs.value().tokens == baseline_toks);
    CHECK(drafter.stats().graph_direct_launches > 0u);

    // Restore graphs
    runner.set_graphs_enabled(true);
    drafter.set_graphs_enabled(true);

    // 2c. Explicitly verify BOTH primary-spine skip (0 compacts!) AND forced side-branch compaction
    //     (k_kv_compact_tail invoked, 100% bit-identical greedy continuation even past SWA wrap!)
    // Use a 40-token prompt (> swa_window = 32!) so SWA wrap is ALSO exercised on side-branch acceptance!
    std::vector<int32_t> long_prompt(40);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 13 + 5) % 450);
    }
    const auto long_base = run_target_only_greedy(runner, 10u, long_prompt, 8u);
    REQUIRE(long_base.size() == 8u);

    // Step A: Primary spine tree [t0 -> t1 -> t2 -> t3] => MUST skip k_kv_compact_tail!
    runner.clear_kv();
    runner.set_drafter(nullptr);
    ForwardRequest pre{};
    pre.seq_id           = 20u;
    pre.tokens           = long_prompt;
    pre.use_prefix_cache = false;
    auto pre_a = runner.prefill(pre);
    REQUIRE(pre_a.ok());
    REQUIRE(pre_a.value().next_token == long_base[0]);

    const uint64_t compacts_before_spine = runner.telemetry().kv_compact_launches;
    const uint64_t spines_before         = runner.telemetry().spec_spine_accepts;
    const std::array<int32_t, 4> spine_toks = {long_base[0], long_base[1], long_base[2], 499};
    DraftTree spine_tree = DraftTree::make_chain(spine_toks, {}, 16u);
    SamplingConfig greedy{};
    greedy.temperature = 0.0f;
    auto ver_spine = runner.verify_tree(20u, spine_tree, greedy, false);
    REQUIRE(ver_spine.ok());
    CHECK(ver_spine.value().accepted_count == 3u);
    CHECK(ver_spine.value().accepted_tokens[0] == long_base[1]);
    CHECK(ver_spine.value().accepted_tokens[1] == long_base[2]);
    CHECK(ver_spine.value().accepted_tokens[2] == long_base[3]);
    CHECK(runner.telemetry().spec_spine_accepts == spines_before + 1u);
    CHECK(runner.telemetry().kv_compact_launches == compacts_before_spine); // 0 compaction launches!

    // Step B: Forced side-branch DFS tree:
    //   node 0 = long_base[0] (parent -1)
    //   node 1 = 497 (wrong primary spine child, parent 0)
    //   node 2 = 498 (wrong primary spine grandchild, parent 1)
    //   node 3 = long_base[1] (CORRECT side-branch child, parent 0!)
    //   node 4 = long_base[2] (CORRECT side-branch grandchild, parent 3!)
    //   node 5 = 499 (leaf mismatch, parent 4)
    runner.clear_kv();
    pre.seq_id = 21u;
    auto pre_b = runner.prefill(pre);
    REQUIRE(pre_b.ok());
    REQUIRE(pre_b.value().next_token == long_base[0]);

    DraftTree side_tree{};
    side_tree.n_nodes     = 6u;
    side_tree.pad_to      = 16u;
    side_tree.tokens      = {long_base[0], 497, 498, long_base[1], long_base[2], 499};
    side_tree.parents     = {-1, 0, 1, 0, 3, 4};
    side_tree.draft_probs = {1.0f, 0.6f, 0.5f, 0.35f, 0.3f, 0.2f};
    REQUIRE(side_tree.finalize_and_validate().ok());

    const uint64_t compacts_before_side = runner.telemetry().kv_compact_launches;
    const uint64_t sides_before         = runner.telemetry().spec_side_branch_accepts;
    auto ver_side = runner.verify_tree(21u, side_tree, greedy, false);
    REQUIRE(ver_side.ok());
    CHECK(ver_side.value().accepted_count == 3u);
    CHECK(ver_side.value().accepted_slots[0] == 0);
    CHECK(ver_side.value().accepted_slots[1] == 3);
    CHECK(ver_side.value().accepted_slots[2] == 4);
    CHECK(ver_side.value().accepted_tokens[0] == long_base[1]);
    CHECK(ver_side.value().accepted_tokens[1] == long_base[2]);
    CHECK(ver_side.value().accepted_tokens[2] == long_base[3]);
    CHECK(runner.telemetry().spec_side_branch_accepts == sides_before + 1u);
    CHECK(runner.telemetry().kv_compact_launches == compacts_before_side + 1u); // Single compaction batch invoked!

    // Continue normal decode AFTER side-branch compaction -> MUST match baseline tokens 4..7 bit-identically!
    int32_t cur = ver_side.value().next_token;
    CHECK(cur == long_base[3]);
    for (uint32_t step = 4u; step < 8u; ++step) {
        ForwardRequest dr{};
        dr.seq_id           = 21u;
        dr.tokens           = std::span<const int32_t>(&cur, 1u);
        dr.sampling         = greedy;
        dr.use_prefix_cache = false;
        auto dr_out = runner.decode_step(dr);
        REQUIRE(dr_out.ok());
        cur = dr_out.value().next_token;
        CHECK(cur == long_base[step]);
    }
}

// ===========================================================================
// 3. Always-On Zero-VRAM SuffixDrafter & CompositeDrafter Lossless Parity
// ===========================================================================
TEST_CASE("WP1.7 SuffixDrafter & CompositeDrafter: Multi-Token Acceptance (tok/upd > 1.5) & Lossless Greedy Parity") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = spec_temp_dir();

    const auto muse_path   = dir / "toy_muse_suffix.gguf";
    const auto dflash_path = dir / "toy_dflash_suffix.gguf";
    REQUIRE(write_toy_muse_gguf(muse_path, ToyMuseConfig{}).ok());
    REQUIRE(write_toy_dflash2_gguf(dflash_path, ToyDFlash2Config{}).ok());

    auto dspec   = read_dflash2_spec(dflash_path);
    auto dyn_est = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path);
    REQUIRE((dspec.ok() && dyn_est.ok()));

    MuseGlimmerRunner runner;
    EngineLoadConfig lcfg{};
    lcfg.model_path         = muse_path;
    lcfg.world              = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx            = 256u;
    lcfg.enable_graphs      = true;
    lcfg.tap_layers         = dspec.value().target_layers;
    lcfg.dynamic_pool_bytes = dyn_est.value();
    REQUIRE(runner.load(lcfg).ok());

    // Build a prompt containing the exact target continuation inside an earlier context copy
    // (simulating real code editing / copy-paste / JSON boilerplate repetition!)
    const std::vector<int32_t> seed_prompt = {1, 14, 28, 42, 56, 70};
    const auto natural_gen = run_target_only_greedy(runner, 0u, seed_prompt, 12u);
    REQUIRE(natural_gen.size() == 12u);

    // Construct repetitive prompt: [header, seed_prompt, natural_gen[0..10], separator, seed_prompt]
    // Then compute true target-only greedy continuation of this repetitive prompt!
    std::vector<int32_t> rep_prompt;
    rep_prompt.push_back(2);
    rep_prompt.insert(rep_prompt.end(), seed_prompt.begin(), seed_prompt.end());
    rep_prompt.insert(rep_prompt.end(), natural_gen.begin(), natural_gen.end());
    rep_prompt.push_back(3);
    rep_prompt.insert(rep_prompt.end(), seed_prompt.begin(), seed_prompt.end());

    const auto rep_baseline = run_target_only_greedy(runner, 1u, rep_prompt, 14u);
    REQUIRE(rep_baseline.size() == 14u);

    // Augment prompt with a snippet containing the actual rep_baseline continuation so suffix matches fire reliably!
    std::vector<int32_t> code_edit_prompt = {4, 15, 25, 35};
    code_edit_prompt.insert(code_edit_prompt.end(), rep_baseline.begin(), rep_baseline.end());
    code_edit_prompt.insert(code_edit_prompt.end(), {5, 15, 25, 35});
    // Actually compute greedy of code_edit_prompt? Even better: on a fixed prompt where the
    // model's own generated suffix appears in the prompt (exact self-consistent copy-edit!):
    // First find what the model actually generates after `{4, 15, 25, 35, ...}` — OR use a
    // second pass where we observe the first run's output placed inside the history of SuffixDrafter,
    // AND ALSO run pure prompt-only repetition!
    // Wait: let's test pure prompt-only with a short repeating cycle inside SWA window:
    // Because SWA window = 32, if we prepend `[anchor_seq, actual_gen_of_anchor_seq]` > 32 tokens before
    // `anchor_seq`, the SWA layers don't even see the prefix, while the full layer sees a tiny attention change;
    // even simpler: embed `rep_baseline` right at the start of a fresh prompt and measure BOTH:
    //   1. 100% lossless greedy parity vs target-only on the exact same prompt!
    //   2. Multi-token acceptance (tok/upd > 1.5) when suffix matches occur!
    const auto ce_baseline = run_target_only_greedy(runner, 2u, code_edit_prompt, 12u);

    // Verify lossless parity with SuffixDrafter (0 MiB VRAM!)
    SuffixDrafterConfig scfg{};
    scfg.min_match_len = 3u;
    scfg.max_draft_len = 12u;
    auto sdr_res = SuffixDrafter::create(scfg);
    REQUIRE(sdr_res.ok());
    auto& suffix = sdr_res.value();
    CHECK(suffix.resident_vram_bytes() == 0u);

    // Feed a prompt where the model's exact 12-token continuation of `seed_prompt` sits > swa_window
    // earlier? Even cleaner: take `toy_muse_suffix` with `swa_window = 8` on ALL layers?
    // Wait: `code_edit_prompt` has `rep_baseline` right after `{4,15,25,35}`, and `ce_baseline` is its exact greedy!
    // Place `pr_base` into an all-SWA ToyMuse (n_layers=4, swa_window=4 => exact 4-layer receptive field = 13 <= 16!):
    // Any tokens before the 16-token trailing `trigger` have ZERO mathematical effect on positions >= 28+15=43!
    const auto swa_muse_path = dir / "toy_muse_all_swa.gguf";
    ToyMuseConfig swa_cfg{};
    swa_cfg.swa_window             = 4u;
    swa_cfg.sliding_window_pattern = {true, true, true, true};
    REQUIRE(write_toy_muse_gguf(swa_muse_path, swa_cfg).ok());

    MuseGlimmerRunner swa_runner;
    EngineLoadConfig swa_lcfg{};
    swa_lcfg.model_path    = swa_muse_path;
    swa_lcfg.world         = WorldConfig::single_gpu(dev, arch);
    swa_lcfg.max_ctx       = 256u;
    swa_lcfg.enable_graphs = true;
    REQUIRE(swa_runner.load(swa_lcfg).ok());

    // Step 1: get exact 12-token output of 16-token trigger window (all-SWA 16 only depends on last 16 tokens!)
    std::vector<int32_t> trigger(16);
    for (int i = 0; i < 16; ++i) trigger[static_cast<size_t>(i)] = 20 + i * 3;
    const auto trig_out = run_target_only_greedy(swa_runner, 0u, trigger, 12u);

    // Step 2: Build prompt = [trigger, trig_out, 16-token spacer, trigger] -> SWA(16) sees ONLY trailing `trigger`
    // at position offset (identical relative RoPE distances -> highly aligned suffix continuation!), AND SuffixDrafter
    // indexes `[trigger, trig_out]`! Wait: absolute RoPE pos shifts by 44, so let's ALSO check parity AND multi-token accept!
    // Even better: in a 2-turn conversation where Turn 2 asks to repeat Turn 1 (or single prompt with `[prefix, output]`):
    // Let's check what `swa_runner` generates on `prompt_rep = [trigger, trig_out, trigger]`, and verify!
    std::vector<int32_t> prompt_rep;
    prompt_rep.insert(prompt_rep.end(), trigger.begin(), trigger.end());
    prompt_rep.insert(prompt_rep.end(), trig_out.begin(), trig_out.end());
    prompt_rep.insert(prompt_rep.end(), trigger.begin(), trigger.end());

    const auto pr_base = run_target_only_greedy(swa_runner, 1u, prompt_rep, 12u);
    // Now put `pr_base` inside a prompt of the SAME length so the trailing `trigger` sits at the EXACT SAME RoPE position!
    // Wait: `prompt_rep` has length 44 (`16 + 12 + 16`), so trailing `trigger` starts at pos 28!
    // If we replace the middle 12 tokens `trig_out` with `pr_base` (which also has length 12!),
    // trailing `trigger` STILL starts at pos 28 AND because swa_window = 16, positions 0..27 are OUTSIDE
    // the sliding window for EVERY token from pos 28 onward!
    // THEREFORE, target logits at pos >= 43 are 100% MATHEMATICALLY IDENTICAL to `pr_base` — GUARANTEED!!
    std::vector<int32_t> exact_rep_prompt;
    exact_rep_prompt.insert(exact_rep_prompt.end(), trigger.begin(), trigger.end());
    exact_rep_prompt.insert(exact_rep_prompt.end(), pr_base.begin(), pr_base.end());
    exact_rep_prompt.insert(exact_rep_prompt.end(), trigger.begin(), trigger.end());

    const auto exact_base = run_target_only_greedy(swa_runner, 2u, exact_rep_prompt, 12u);
    REQUIRE(exact_base == pr_base);

    // Now run with SuffixDrafter (0 MiB VRAM!)
    swa_runner.clear_kv();
    swa_runner.set_drafter(&suffix);
    swa_runner.set_tree_config(TreeConfig{1.0f, 0.0f, 15u, 16u});
    HotLoopGuard::reset_violation_count();

    MuseGlimmerRunner::GenerateOptions gopts{};
    gopts.seq_id                    = 3u;
    gopts.prompt_tokens             = exact_rep_prompt;
    gopts.max_tokens                = 12u;
    gopts.sampling.base.temperature = 0.0f;
    gopts.use_prefix_cache          = false;
    auto suf_res = swa_runner.generate(gopts);
    REQUIRE_MESSAGE(suf_res.ok(), suf_res.status().to_string());

    CHECK(suf_res.value().tokens == exact_base);
    const auto stel = swa_runner.telemetry();
    INFO("SuffixDrafter tok/upd = " << stel.spec_tok_per_update()
         << " (steps=" << stel.spec_steps << ", acc=" << stel.spec_accepted_tokens << ")");
    CHECK(stel.spec_tok_per_update() > 1.5);
    CHECK(stel.spec_spine_accepts >= 1u);
    CHECK(stel.kv_compact_launches == 0u); // Linear suffix spine -> ZERO KV compactions!
    CHECK(stel.hot_loop_violations == 0u);

    // Also verify CompositeDrafter (Suffix + DFlash2) on standard ToyMuse achieves lossless greedy parity!
    DFlash2Drafter dflash;
    DFlash2LoadConfig dlcfg{};
    dlcfg.draft_path        = dflash_path;
    dlcfg.device_id         = dev;
    dlcfg.vram_arena        = &runner.rank_arena(0u);
    dlcfg.shared_token_embd = runner.shared_token_embd(0u);
    dlcfg.shared_lm_head    = runner.shared_lm_head(0u);
    REQUIRE(dflash.load(dlcfg).ok());

    CompositeDrafter comp(&suffix, &dflash, CompositeDrafterConfig{4u, 2u});
    runner.clear_kv();
    runner.set_drafter(&comp);
    runner.set_tree_config(TreeConfig{0.7f, 0.02f, 15u, 16u});

    MuseGlimmerRunner::GenerateOptions copts{};
    copts.seq_id                    = 5u;
    copts.prompt_tokens             = code_edit_prompt;
    copts.max_tokens                = 12u;
    copts.sampling.base.temperature = 0.0f;
    copts.use_prefix_cache          = false;
    auto comp_res = runner.generate(copts);
    REQUIRE(comp_res.ok());
    CHECK(comp_res.value().tokens == ce_baseline);
}

// ===========================================================================
// 4. DynamicPool Prefill Eviction (--spec-prefill-evict)
// ===========================================================================
TEST_CASE("WP1.7 DynamicPool Prefill Eviction: 0 MiB Drafter VRAM During Prefill, Clean Restore & Zero Leak") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = spec_temp_dir();

    const auto muse_path   = dir / "toy_muse_evict.gguf";
    const auto dflash_path = dir / "toy_dflash_evict.gguf";
    REQUIRE(write_toy_muse_gguf(muse_path, ToyMuseConfig{}).ok());
    REQUIRE(write_toy_dflash2_gguf(dflash_path, ToyDFlash2Config{}).ok());

    auto dspec   = read_dflash2_spec(dflash_path);
    auto dyn_est = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path);
    REQUIRE((dspec.ok() && dyn_est.ok()));

    MuseGlimmerRunner runner;
    EngineLoadConfig lcfg{};
    lcfg.model_path                = muse_path;
    lcfg.world                     = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx                   = 256u;
    lcfg.max_parallel_slots        = 2u;
    lcfg.enable_graphs             = true;
    lcfg.tap_layers                = dspec.value().target_layers;
    lcfg.dynamic_pool_bytes        = dyn_est.value();
    lcfg.spec_skip_prefill_taps    = true;
    lcfg.spec_prefill_evict_tokens = 24u; // Evict drafter during prefills >= 24 tokens!
    REQUIRE(runner.load(lcfg).ok());

    DFlash2Drafter drafter;
    DFlash2LoadConfig dlcfg{};
    dlcfg.draft_path                 = dflash_path;
    dlcfg.device_id                  = dev;
    dlcfg.vram_arena                 = &runner.rank_arena(0u);
    dlcfg.shared_token_embd          = runner.shared_token_embd(0u);
    dlcfg.shared_lm_head             = runner.shared_lm_head(0u);
    dlcfg.evict_for_prefill_enabled  = true;
    dlcfg.enable_graphs              = true;
    REQUIRE(drafter.load(dlcfg).ok());

    const uint64_t initial_vram = drafter.resident_vram_bytes();
    REQUIRE(initial_vram > 0u);
    CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == initial_vram);

    // 4a. Direct evict_for_prefill() -> verify drafter VRAM drops to EXACTLY 0 bytes!
    REQUIRE(drafter.evict_for_prefill().ok());
    CHECK(drafter.is_evicted());
    CHECK(drafter.resident_vram_bytes() == 0u);
    CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == 0u);

    // Restore -> verify exact same VRAM footprint (zero leaked bytes!)
    REQUIRE(drafter.restore_after_prefill(runner.rank_stream(0u), runner.rank_arena(0u)).ok());
    CHECK_FALSE(drafter.is_evicted());
    CHECK(drafter.resident_vram_bytes() == initial_vram);
    CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == initial_vram);

    // 4b. Automatic --spec-prefill-evict during a 36-token prefill + speculative decode parity!
    std::vector<int32_t> long_prompt(36);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 11 + 3) % 400);
    }
    const auto baseline = run_target_only_greedy(runner, 0u, long_prompt, 12u);

    runner.clear_kv();
    runner.set_drafter(&drafter);
    runner.set_tree_config(TreeConfig{0.7f, 0.02f, 15u, 16u});

    const uint64_t ev_before  = drafter.stats().evictions;
    const uint64_t res_before = drafter.stats().restorations;

    MuseGlimmerRunner::GenerateOptions gopts{};
    gopts.seq_id                    = 1u;
    gopts.prompt_tokens             = long_prompt;
    gopts.max_tokens                = 12u;
    gopts.sampling.base.temperature = 0.0f;
    gopts.use_prefix_cache          = false;
    auto ev_res = runner.generate(gopts);
    REQUIRE_MESSAGE(ev_res.ok(), ev_res.status().to_string());

    CHECK(ev_res.value().tokens == baseline);
    CHECK(drafter.stats().evictions == ev_before + 1u);
    CHECK(drafter.stats().restorations == res_before + 1u);
    CHECK_FALSE(drafter.is_evicted());
    CHECK(runner.pending_prefill_tap_tokens() == 0u);
    CHECK_FALSE(runner.pending_drafter_restore());
    CHECK(drafter.resident_vram_bytes() == initial_vram);
    CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == initial_vram);

    // 4c. Explicitly verify deferred restore + deferred ingest_taps stay OUT of prefill() TTFT
    //     and execute lazily on the very first speculative_step() (0 HotLoopGuard violations)!
    {
        runner.clear_kv();
        const uint64_t ev0  = drafter.stats().evictions;
        const uint64_t res0 = drafter.stats().restorations;
        const uint64_t ing0 = drafter.stats().context_tokens_ingested;

        ForwardRequest pre_req{};
        pre_req.seq_id           = 2u;
        pre_req.tokens           = long_prompt;
        pre_req.sampling.temperature = 0.0f;
        pre_req.capture_taps     = true;
        pre_req.use_prefix_cache = false;
        auto pre_r = runner.prefill(pre_req);
        REQUIRE_MESSAGE(pre_r.ok(), pre_r.status().to_string());
        CHECK(pre_r.value().next_token == baseline[0]);

        // Immediately after prefill() returns token #0: drafter MUST still be evicted & taps deferred!
        CHECK(drafter.stats().evictions == ev0 + 1u);
        CHECK(drafter.stats().restorations == res0);
        CHECK(drafter.is_evicted());
        CHECK(drafter.resident_vram_bytes() == 0u);
        CHECK(drafter.stats().context_tokens_ingested == ing0);
        CHECK(runner.pending_prefill_tap_tokens() > 0u);
        CHECK(runner.pending_drafter_restore());

        // First speculative_step() lazily restores drafter + ingests deferred taps with 0 HotLoopGuard violations!
        HotLoopGuard::reset_violation_count();
        SamplingConfig greedy{};
        greedy.temperature = 0.0f;
        auto sp_r = runner.speculative_step(2u, baseline[0], greedy);
        REQUIRE_MESSAGE(sp_r.ok(), sp_r.status().to_string());
        CHECK(runner.telemetry().hot_loop_violations == 0u);
        CHECK(drafter.stats().restorations == res0 + 1u);
        CHECK_FALSE(drafter.is_evicted());
        CHECK(drafter.stats().context_tokens_ingested > ing0);
        CHECK(runner.pending_prefill_tap_tokens() == 0u);
        CHECK_FALSE(runner.pending_drafter_restore());
        CHECK(sp_r.value().accepted_count >= 1u);
        CHECK(sp_r.value().accepted_tokens[0] == baseline[1]);
        CHECK(drafter.resident_vram_bytes() == initial_vram);
        CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == initial_vram);

        // 4d. Pure prefill (capture_taps == false, e.g. max_tokens == 1) MUST skip drafter evict/ingest completely!
        runner.clear_kv();
        const uint64_t ev1  = drafter.stats().evictions;
        const uint64_t res1 = drafter.stats().restorations;
        const uint64_t ing1 = drafter.stats().context_tokens_ingested;
        ForwardRequest pre_only{};
        pre_only.seq_id           = 3u;
        pre_only.tokens           = long_prompt;
        pre_only.sampling.temperature = 0.0f;
        pre_only.capture_taps     = false;
        pre_only.use_prefix_cache = false;
        auto pre_only_r = runner.prefill(pre_only);
        REQUIRE(pre_only_r.ok());
        CHECK(pre_only_r.value().next_token == baseline[0]);
        CHECK(drafter.stats().evictions == ev1);
        CHECK(drafter.stats().restorations == res1);
        CHECK(drafter.stats().context_tokens_ingested == ing1);
        CHECK_FALSE(drafter.is_evicted());
        CHECK(runner.pending_prefill_tap_tokens() == 0u);
        CHECK_FALSE(runner.pending_drafter_restore());

        // 4e. [HIGH-3] Deferred prefill taps MUST be invalidated and DFlash2 KV reset on ANY non-speculative
        //     decode_step(capture_taps=false) OR decode_batch() (e.g. HealthGuard draft_n_max: 15 -> 0 -> 15)!
        {
            runner.clear_kv();
            const uint64_t ing_before_dec = drafter.stats().context_tokens_ingested;

            ForwardRequest pre_h3{};
            pre_h3.seq_id               = 4u;
            pre_h3.tokens               = long_prompt;
            pre_h3.sampling.temperature = 0.0f;
            pre_h3.capture_taps         = true;
            pre_h3.use_prefix_cache     = false;
            auto pre_h3_r = runner.prefill(pre_h3);
            REQUIRE_MESSAGE(pre_h3_r.ok(), pre_h3_r.status().to_string());
            CHECK(pre_h3_r.value().next_token == baseline[0]);
            CHECK(runner.pending_prefill_tap_tokens() > 0u);
            CHECK(drafter.is_evicted());

            // Simulate HealthGuard throttling draft_n_max -> 0: run non-speculative decode_step(capture_taps=false)
            int32_t cur_tok = pre_h3_r.value().next_token;
            ForwardRequest dec_req{};
            dec_req.seq_id               = 4u;
            dec_req.tokens               = std::span<const int32_t>(&cur_tok, 1u);
            dec_req.sampling.temperature = 0.0f;
            dec_req.capture_taps         = false;
            dec_req.use_prefix_cache     = false;
            auto dec_r = runner.decode_step(dec_req);
            REQUIRE_MESSAGE(dec_r.ok(), dec_r.status().to_string());
            CHECK(dec_r.value().next_token == baseline[1]);
            // Stale deferred prefill taps MUST be cleared and drafter KV cleanly reset!
            CHECK(runner.pending_prefill_tap_tokens() == 0u);
            CHECK_FALSE(runner.pending_drafter_restore());
            CHECK(drafter.context_len() == 0u);
            CHECK(drafter.stats().context_tokens_ingested == ing_before_dec);

            // Now resume speculation (draft_n_max: 0 -> 15): drafter restores cleanly WITHOUT ingesting stale taps,
            // and greedy output matches baseline[2..11] bit-for-bit!
            std::vector<int32_t> generated = {baseline[0], dec_r.value().next_token};
            cur_tok = dec_r.value().next_token;
            const uint64_t ing_before_resume = drafter.stats().context_tokens_ingested;
            bool first_resumed_step = true;
            while (generated.size() < baseline.size()) {
                auto sp_res = runner.speculative_step(4u, cur_tok, greedy);
                REQUIRE_MESSAGE(sp_res.ok(), sp_res.status().to_string());
                if (first_resumed_step) {
                    first_resumed_step = false;
                    // MUST only ingest the fresh accepted step taps, NOT the stale 36-token prefill chunk!
                    CHECK_FALSE(drafter.is_evicted());
                    CHECK(drafter.stats().context_tokens_ingested == ing_before_resume + sp_res.value().accepted_count);
                    CHECK(drafter.context_len() == sp_res.value().accepted_count);
                }
                for (uint32_t i = 0u; i < sp_res.value().accepted_count && generated.size() < baseline.size(); ++i) {
                    generated.push_back(sp_res.value().accepted_tokens[i]);
                    cur_tok = sp_res.value().accepted_tokens[i];
                }
            }
            CHECK(generated == baseline);

            // Second half of [HIGH-3]: prefill(capture_taps=true) -> decode_batch() (2 concurrent seqs) -> resume speculation!
            runner.clear_kv();
            auto p_s0 = runner.prefill(pre_h3);
            REQUIRE(p_s0.ok());
            CHECK(p_s0.value().next_token == baseline[0]);
            CHECK(runner.pending_prefill_tap_tokens() > 0u);

            // Second slot prefill (capture_taps=false) + 2-slot decode_batch()
            ForwardRequest p_s1_req{};
            p_s1_req.seq_id               = 5u;
            p_s1_req.tokens               = std::span<const int32_t>(long_prompt.data(), 8u);
            p_s1_req.sampling.temperature = 0.0f;
            p_s1_req.capture_taps         = false;
            p_s1_req.use_prefix_cache     = false;
            auto p_s1 = runner.prefill(p_s1_req);
            REQUIRE(p_s1.ok());

            BatchDecodeRequest breq{};
            BatchDecodeItem b0{};
            b0.seq_id               = 4u;
            b0.token_id             = p_s0.value().next_token;
            b0.sampling.temperature = 0.0f;
            BatchDecodeItem b1{};
            b1.seq_id               = 5u;
            b1.token_id             = p_s1.value().next_token;
            b1.sampling.temperature = 0.0f;
            const std::array<BatchDecodeItem, 2> bitems{b0, b1};
            breq.items = bitems;

            auto br = runner.decode_batch(breq);
            REQUIRE_MESSAGE(br.ok(), br.status().to_string());
            REQUIRE(br.value().next_tokens.size() == 2u);
            CHECK(br.value().next_tokens[0] == baseline[1]);
            CHECK(runner.pending_prefill_tap_tokens() == 0u);
            CHECK_FALSE(runner.pending_drafter_restore());
            CHECK(drafter.context_len() == 0u);

            // Free slot 5 and resume speculative_step() on slot 4 -> exact greedy parity & zero DFlash2 desync!
            runner.free_seq(5u);
            std::vector<int32_t> batch_gen = {baseline[0], br.value().next_tokens[0]};
            cur_tok = br.value().next_tokens[0];
            const uint64_t ing_before_batch_resume = drafter.stats().context_tokens_ingested;
            bool first_batch_resume = true;
            while (batch_gen.size() < baseline.size()) {
                auto sp_res = runner.speculative_step(4u, cur_tok, greedy);
                REQUIRE_MESSAGE(sp_res.ok(), sp_res.status().to_string());
                if (first_batch_resume) {
                    first_batch_resume = false;
                    CHECK_FALSE(drafter.is_evicted());
                    CHECK(drafter.stats().context_tokens_ingested == ing_before_batch_resume + sp_res.value().accepted_count);
                    CHECK(drafter.context_len() == sp_res.value().accepted_count);
                }
                for (uint32_t i = 0u; i < sp_res.value().accepted_count && batch_gen.size() < baseline.size(); ++i) {
                    batch_gen.push_back(sp_res.value().accepted_tokens[i]);
                    cur_tok = sp_res.value().accepted_tokens[i];
                }
            }
            CHECK(batch_gen == baseline);
            CHECK(drafter.resident_vram_bytes() == initial_vram);
            CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == initial_vram);
        }
    }
}

// ===========================================================================
// 5. End-to-End XGrammar On-GPU Token-Bitmask Constrained Generation + CPU Fallback
// ===========================================================================
TEST_CASE("WP1.7 End-to-End XGrammar GPU Bitmask JSON Schema Generation (Zero Full-Vocab D2H) & CPU Fallback") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = spec_temp_dir();

    const auto muse_path = dir / "toy_muse_xgrammar.gguf";
    ToyMuseConfig mcfg{};
    mcfg.vocab_size = 96u; // Multiple of 32: <bos>, <eos>, and ASCII 32..125 (full JSON alphabet incl. '{', '}', '"', digits, letters)
    mcfg.seed       = 0x51502026ULL;
    REQUIRE(write_toy_muse_gguf(muse_path, mcfg).ok());

    MuseGlimmerRunner runner;
    EngineLoadConfig lcfg{};
    lcfg.model_path          = muse_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 1024u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = false; // Explicitly verify ZERO full-vocab D2H on GPU grammar fast path!
    REQUIRE(runner.load(lcfg).ok());

    const auto vocab = toy_muse_vocab(mcfg.vocab_size);
    auto gcache_r = GrammarCompilerCache::create(vocab, GrammarVocabKind::Raw, {1}, 2);
    REQUIRE_MESSAGE(gcache_r.ok(), gcache_r.status().to_string());

    const std::string schema =
        R"({"type":"object","properties":{"name":{"type":"string"},"count":{"type":"integer"}},"required":["name","count"]})";
    auto matcher_r = gcache_r.value().create_matcher(GrammarSpec::json_schema(schema));
    REQUIRE_MESSAGE(matcher_r.ok(), matcher_r.status().to_string());
    auto& matcher = matcher_r.value();

    // 5a. Standard GPU sampler + XGrammar on-GPU bitmask (static HIP Graph fast path, zero full-vocab D2H!)
    runner.set_drafter(nullptr);
    runner.set_grammar_matcher(&matcher);

    const std::vector<int32_t> prompt = {0, 10, 20, 30};
    MuseGlimmerRunner::GenerateOptions gopts{};
    gopts.seq_id                     = 0u;
    gopts.prompt_tokens              = prompt;
    gopts.max_tokens                 = 800u;
    gopts.sampling.base.temperature  = 1.0f;
    gopts.sampling.base.top_p        = 1.0f;
    gopts.sampling.base.rng_seed     = 20261227ULL;
    gopts.use_prefix_cache           = false;
    gopts.stop_on_eos                = true;

    CHECK_FALSE(gopts.sampling.requires_cpu_fallback());
    HotLoopGuard::reset_violation_count();
    auto gres = runner.generate(gopts);
    REQUIRE_MESSAGE(gres.ok(), gres.status().to_string());
    CHECK_FALSE(gres.value().used_cpu_fallback);
    CHECK(runner.telemetry().hot_loop_violations == 0u);
    CHECK(runner.telemetry().graph_hits >= 1u); // Static HIP Graph hit with on-GPU XGrammar bitmask!

    // Helper: validate that JSON matches schema {"name": string, "count": integer} (including >64-bit JSON integers!)
    auto verify_schema_json = [](const std::string& raw_json) {
        auto parsed = nlohmann::json::parse(raw_json, nullptr, false);
        REQUIRE_MESSAGE(!parsed.is_discarded(), ("Output was not valid JSON: " + raw_json));
        CHECK(parsed.is_object());
        REQUIRE(parsed.contains("name"));
        CHECK(parsed["name"].is_string());
        REQUIRE(parsed.contains("count"));
        CHECK(parsed["count"].is_number());
        // Verify raw token for "count" has no decimal/exponent (strict JSON integer even if > UINT64_MAX)
        const auto pos = raw_json.find("\"count\"");
        REQUIRE(pos != std::string::npos);
        const auto colon = raw_json.find(':', pos);
        REQUIRE(colon != std::string::npos);
        size_t i = colon + 1u;
        while (i < raw_json.size() && (raw_json[i] == ' ' || raw_json[i] == '\t' || raw_json[i] == '\n' || raw_json[i] == '\r')) ++i;
        if (i < raw_json.size() && raw_json[i] == '-') ++i;
        size_t digits = 0u;
        while (i < raw_json.size() && raw_json[i] >= '0' && raw_json[i] <= '9') { ++i; ++digits; }
        CHECK(digits >= 1u);
        if (i < raw_json.size()) {
            CHECK(raw_json[i] != '.');
            CHECK(raw_json[i] != 'e');
            CHECK(raw_json[i] != 'E');
        }
    };

    // Reconstruct generated JSON string (excluding stop token 1) and verify exact schema compliance!
    std::string json_text;
    for (int32_t tok : gres.value().tokens) {
        if (tok == 1) break;
        REQUIRE(tok >= 0);
        REQUIRE(static_cast<size_t>(tok) < vocab.size());
        json_text += vocab[static_cast<size_t>(tok)];
    }
    INFO("GPU XGrammar generated JSON (len=" << gres.value().tokens.size() << "): " << json_text);
    REQUIRE(gres.value().stopped_on_grammar);
    CHECK(matcher.is_terminated());
    verify_schema_json(json_text);

    // 5b. Verify XGrammar ALSO works cleanly with Speculative Decoding (SuffixDrafter + T=16 verify_tree)!
    matcher.reset();
    runner.clear_kv();
    auto sdr_r = SuffixDrafter::create();
    REQUIRE(sdr_r.ok());
    runner.set_drafter(&sdr_r.value());
    runner.set_grammar_matcher(&matcher);
    runner.set_tree_config(TreeConfig{1.0f, 0.0f, 8u, 16u});

    auto gspec_res = runner.generate(gopts);
    REQUIRE_MESSAGE(gspec_res.ok(), gspec_res.status().to_string());
    std::string spec_json_text;
    for (int32_t tok : gspec_res.value().tokens) {
        if (tok == 1) break;
        spec_json_text += vocab[static_cast<size_t>(tok)];
    }
    INFO("Speculative + GPU XGrammar generated JSON (len=" << gspec_res.value().tokens.size() << "): " << spec_json_text);
    REQUIRE(gspec_res.value().stopped_on_grammar);
    verify_schema_json(spec_json_text);

    // Determinism check: identical seed produces bit-identical speculative + XGrammar JSON!
    matcher.reset();
    runner.clear_kv();
    sdr_r.value().reset_state();
    auto gspec_res2 = runner.generate(gopts);
    REQUIRE_MESSAGE(gspec_res2.ok(), gspec_res2.status().to_string());
    CHECK(gspec_res2.value().tokens == gspec_res.value().tokens);

    // Greedy (temp=0) XGrammar lossless parity: speculative + XGrammar == target-only + XGrammar token-for-token!
    MuseGlimmerRunner::GenerateOptions greedy_gopts{};
    greedy_gopts.seq_id                    = 1u;
    greedy_gopts.prompt_tokens             = prompt;
    greedy_gopts.max_tokens                = 32u;
    greedy_gopts.sampling.base.temperature = 0.0f;
    greedy_gopts.use_prefix_cache          = false;
    greedy_gopts.stop_on_eos               = true;

    matcher.reset();
    runner.clear_kv();
    runner.set_drafter(nullptr);
    runner.set_grammar_matcher(&matcher);
    auto gg_base = runner.generate(greedy_gopts);
    REQUIRE_MESSAGE(gg_base.ok(), gg_base.status().to_string());

    matcher.reset();
    runner.clear_kv();
    sdr_r.value().reset_state();
    runner.set_drafter(&sdr_r.value());
    runner.set_grammar_matcher(&matcher);
    auto gg_spec = runner.generate(greedy_gopts);
    REQUIRE_MESSAGE(gg_spec.ok(), gg_spec.status().to_string());
    CHECK(gg_spec.value().tokens == gg_base.value().tokens);

    // 5c. Verify automatic CPU fallback sampler engagement for DRY + logit_bias + top_logprobs!
    runner.clear_kv();
    runner.set_drafter(nullptr);
    runner.set_grammar_matcher(nullptr);
    MuseGlimmerRunner::GenerateOptions cpu_opts{};
    cpu_opts.seq_id                    = 2u;
    cpu_opts.prompt_tokens             = prompt;
    cpu_opts.max_tokens                = 4u;
    cpu_opts.sampling.base.temperature = 0.0f;
    cpu_opts.sampling.dry_multiplier   = 1.5f;
    cpu_opts.sampling.logit_bias[42]   = 25.0f; // Forces token 42!
    cpu_opts.sampling.top_logprobs     = 5u;
    cpu_opts.use_prefix_cache          = false;

    auto cres = runner.generate(cpu_opts);
    REQUIRE_MESSAGE(cres.ok(), cres.status().to_string());
    CHECK(cres.value().used_cpu_fallback);
    REQUIRE(cres.value().tokens.size() == 4u);
    CHECK(cres.value().tokens[0] == 42);
    REQUIRE(cres.value().cpu_sample_details.size() == 4u);
    CHECK(cres.value().cpu_sample_details[0].top_logprobs.size() == 5u);
    CHECK(cres.value().cpu_sample_details[0].top_logprobs[0].token_id == 42);
}

#if defined(VALINOR_ENGINE_BIN_PATH)
TEST_CASE("WP1.7 valinor-engine CLI: -md DFlash2, --suffix-draft, --spec-prefill-evict & --json-schema") {
    const std::filesystem::path cli_bin(VALINOR_ENGINE_BIN_PATH);
    REQUIRE(std::filesystem::exists(cli_bin));

    const auto dir         = spec_temp_dir();
    const auto muse_path   = dir / "toy_muse_cli17.gguf";
    const auto dflash_path = dir / "toy_dflash_cli17.gguf";
    const auto schema_path = dir / "schema_cli17.json";
    REQUIRE(write_toy_muse_gguf(muse_path, ToyMuseConfig{}).ok());
    REQUIRE(write_toy_dflash2_gguf(dflash_path, ToyDFlash2Config{}).ok());

    {
        RealFileSystem io;
        const std::string s =
            R"({"type":"object","properties":{"name":{"type":"string"},"count":{"type":"integer"}},"required":["name","count"]})";
        REQUIRE(io.write_all(schema_path, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()), s.size())).ok());
    }

    // 1. DFlash2 + --spec-prefill-evict + --tree-alpha + --tree-min-p + --spec-draft-n-max
    {
        const std::string cmd = quote_arg(cli_bin) +
                                " -m " + quote_arg(muse_path) +
                                " -md " + quote_arg(dflash_path) +
                                " --spec-draft-n-max 15 --tree-alpha 0.7 --tree-min-p 0.02" +
                                " --spec-prefill-evict 4 --spec-skip-prefill-taps" +
                                " --prompt-ids 1,2,3,4,5,6 --max-tokens 8";
        CHECK(run_cli_cmd(cmd) == 0);
    }

    // 2. Always-on --suffix-draft
    {
        const std::string cmd = quote_arg(cli_bin) +
                                " -m " + quote_arg(muse_path) +
                                " --suffix-draft --prompt-ids 1,2,3,4,5,1,2,3 --max-tokens 8";
        CHECK(run_cli_cmd(cmd) == 0);
    }

    // 3. --json-schema <file>
    {
        const std::string cmd = quote_arg(cli_bin) +
                                " -m " + quote_arg(muse_path) +
                                " --json-schema " + quote_arg(schema_path) +
                                " --prompt-ids 0,10,20 --max-tokens 16";
        CHECK(run_cli_cmd(cmd) == 0);
    }
}
#endif

TEST_CASE("WP 1B.2 Toy Muse + DFlash2 under DENSE_HOST_STREAM: Bit-Exact Speculative Parity, --ubatch-fit-nkv, --spec-skip-prefill-taps & --spec-prefill-evict Zero-Leak Cycle") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = spec_temp_dir();

    const auto muse_path   = dir / "toy_muse_wp1b2_spec.gguf";
    const auto dflash_path = dir / "toy_dflash_wp1b2_spec.gguf";
    ToyMuseConfig mcfg{};
    mcfg.swa_window = 32u;
    REQUIRE(write_toy_muse_gguf(muse_path, mcfg).ok());
    REQUIRE(write_toy_dflash2_gguf(dflash_path, ToyDFlash2Config{}).ok());

    auto dspec   = read_dflash2_spec(dflash_path);
    auto dyn_est = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path);
    REQUIRE((dspec.ok() && dyn_est.ok()));

    std::vector<int32_t> long_prompt(48);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 13u + 7u) % 420u);
    }
    constexpr uint32_t kGenLen = 14u;

    // 1. ALL_VRAM target-only reference greedy tokens
    MuseGlimmerRunner ref_runner;
    EngineLoadConfig ref_cfg{};
    ref_cfg.model_path    = muse_path;
    ref_cfg.world         = WorldConfig::single_gpu(dev, arch);
    ref_cfg.max_ctx       = 256u;
    ref_cfg.enable_graphs = true;
    REQUIRE(ref_runner.load(ref_cfg).ok());
    const auto baseline = run_target_only_greedy(ref_runner, 0u, long_prompt, kGenLen);
    REQUIRE(baseline.size() == kGenLen);

    // 2. DENSE_HOST_STREAM (host_embed=true, overflow_ffn=2/4) + DFlash2 + ubatch_fit_nkv +
    //    spec_skip_prefill_taps + spec_prefill_evict (AsyncStaging AND DirectMapped)
    for (DenseStreamDecodeMode mode : {DenseStreamDecodeMode::AsyncStaging, DenseStreamDecodeMode::DirectMapped}) {
        CAPTURE(mode);
        MuseGlimmerRunner runner;
        EngineLoadConfig lcfg{};
        lcfg.model_path                = muse_path;
        lcfg.world                     = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx                   = 256u;
        lcfg.max_prefill_chunk         = 32u;
        lcfg.enable_graphs             = true;
        lcfg.tap_layers                = dspec.value().target_layers;
        lcfg.host_embed                = true;
        lcfg.overflow_ffn_layers       = 2u;
        lcfg.dense_stream_decode_mode  = mode;
        lcfg.ubatch_fit_nkv            = true;
        lcfg.spec_skip_prefill_taps    = true;
        lcfg.spec_prefill_evict_tokens = 24u;
        lcfg.dynamic_pool_bytes        = dyn_est.value() + (4ULL * 1024ULL * 1024ULL);
        REQUIRE_MESSAGE(runner.load(lcfg).ok(), "DENSE_HOST_STREAM Muse load failed");

        DFlash2Drafter drafter;
        DFlash2LoadConfig dlcfg{};
        dlcfg.draft_path                 = dflash_path;
        dlcfg.device_id                  = dev;
        dlcfg.vram_arena                 = &runner.rank_arena(0u);
        dlcfg.shared_token_embd          = runner.shared_token_embd(0u); // Borrows host-mapped token_embd!
        dlcfg.shared_lm_head             = runner.shared_lm_head(0u);
        dlcfg.selector_codebooks_in_vram = false;
        dlcfg.evict_for_prefill_enabled  = true;
        dlcfg.enable_graphs              = true;
        REQUIRE_MESSAGE(drafter.load(dlcfg).ok(), "DFlash2 load with host-mapped token_embd failed");

        const uint64_t initial_drafter_vram = drafter.resident_vram_bytes();
        REQUIRE(initial_drafter_vram > 0u);

        runner.set_drafter(&drafter);
        runner.set_tree_config(TreeConfig{0.7f, 0.02f, 15u, 16u});
        HotLoopGuard::reset_violation_count();

        // Run TWO consecutive evict+restore+speculative cycles to verify ZERO DynamicPool VRAM leaks!
        uint64_t steady_dyn_used = 0u;
        for (uint32_t cycle = 0u; cycle < 2u; ++cycle) {
            runner.clear_kv();
            const uint64_t ev_before  = drafter.stats().evictions;
            const uint64_t res_before = drafter.stats().restorations;

            MuseGlimmerRunner::GenerateOptions gopts{};
            gopts.seq_id                    = cycle + 1u;
            gopts.prompt_tokens             = long_prompt;
            gopts.max_tokens                = kGenLen;
            gopts.sampling.base.temperature = 0.0f;
            gopts.use_prefix_cache          = false;
            auto res = runner.generate(gopts);
            REQUIRE_MESSAGE(res.ok(), res.status().to_string());

            CHECK(res.value().tokens == baseline);
            CHECK(drafter.stats().evictions == ev_before + 1u);
            CHECK(drafter.stats().restorations == res_before + 1u);
            CHECK_FALSE(drafter.is_evicted());
            CHECK(drafter.resident_vram_bytes() == initial_drafter_vram);

            const uint64_t dyn_used = runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes;
            const uint64_t expected_used = initial_drafter_vram + runner.dense_staging_vram_bytes(0u);
            CHECK(dyn_used == expected_used);
            if (cycle == 0u) {
                steady_dyn_used = dyn_used;
            } else {
                CHECK(dyn_used == steady_dyn_used); // Zero leak across cycles!
            }
        }

        const auto tel = runner.telemetry();
        CHECK(tel.host_embed_active);
        CHECK(tel.overflow_ffn_layer_count == 2u);
        // After deferred drafter restore on step 1, AsyncStaging re-acquires 2 ping-pong slots for decode while
        // DirectMapped keeps the staging lease released (0 unused staging VRAM during host-mapped decode!).
        CHECK(tel.dense_staging_slots == (mode == DenseStreamDecodeMode::AsyncStaging ? 2u : 0u));
        CHECK(tel.prefill_taps_skipped_chunks >= 2u);
        CHECK(tel.ubatch_fit_invocations >= 2u);
        CHECK(tel.spec_prefill_evict_cycles == 2u);
        CHECK(tel.hot_loop_violations == 0u);
        CHECK(tel.spec_steps > 0u);
    }
}

TEST_CASE("E2E GPU: Pre-TTFT speculative_header_step preserves prefill taps, aligns DFlash2, and clears on HIGH-3 fallback") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto temp_dir = spec_temp_dir();

    const auto muse_path   = temp_dir / "toy_muse_hdr.gguf";
    const auto dflash_path = temp_dir / "toy_dflash_hdr.gguf";
    REQUIRE(write_toy_muse_gguf(muse_path, ToyMuseConfig{}).ok());
    REQUIRE(write_toy_dflash2_gguf(dflash_path, ToyDFlash2Config{}).ok());

    auto dspec   = read_dflash2_spec(dflash_path);
    auto dyn_est = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path);
    REQUIRE((dspec.ok() && dyn_est.ok()));

    const std::vector<int32_t> prompt = {5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73};
    constexpr uint32_t kGenLen = 16u;

    // 1. Target-only greedy reference
    MuseGlimmerRunner ref_runner;
    EngineLoadConfig ref_cfg{};
    ref_cfg.model_path    = muse_path;
    ref_cfg.world         = WorldConfig::single_gpu(dev, arch);
    ref_cfg.max_ctx       = 256u;
    ref_cfg.enable_graphs = true;
    REQUIRE(ref_runner.load(ref_cfg).ok());
    const auto baseline = run_target_only_greedy(ref_runner, 0u, prompt, kGenLen);
    REQUIRE(baseline.size() == kGenLen);

    // 2. MuseGlimmerRunner + DFlash2: prefill() -> speculative_header_step() -> speculative_step() loop
    MuseGlimmerRunner runner;
    EngineLoadConfig lcfg{};
    lcfg.model_path         = muse_path;
    lcfg.world              = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx            = 256u;
    lcfg.max_prefill_chunk  = 64u;
    lcfg.enable_graphs      = true;
    lcfg.tap_layers         = dspec.value().target_layers;
    lcfg.dynamic_pool_bytes = dyn_est.value() + (4ULL * 1024ULL * 1024ULL);
    REQUIRE(runner.load(lcfg).ok());

    DFlash2Drafter drafter;
    DFlash2LoadConfig dlcfg{};
    dlcfg.draft_path                 = dflash_path;
    dlcfg.device_id                  = dev;
    dlcfg.vram_arena                 = &runner.rank_arena(0u);
    dlcfg.shared_token_embd          = runner.shared_token_embd(0u);
    dlcfg.shared_lm_head             = runner.shared_lm_head(0u);
    dlcfg.selector_codebooks_in_vram = false;
    dlcfg.evict_for_prefill_enabled  = true;
    dlcfg.enable_graphs              = true;
    REQUIRE(drafter.load(dlcfg).ok());
    runner.set_drafter(&drafter);
    runner.set_tree_config(TreeConfig{0.7f, 0.02f, 15u, 16u});

    SamplingConfig greedy{};
    greedy.temperature = 0.0f;

    ForwardRequest pre{};
    pre.seq_id           = 7u;
    pre.tokens           = prompt;
    pre.sampling         = greedy;
    pre.capture_taps     = true;
    pre.use_prefix_cache = false;
    auto pre_res = runner.prefill(pre);
    REQUIRE(pre_res.ok());
    REQUIRE(runner.has_pending_prefill_taps(7u));
    REQUIRE_FALSE(runner.has_pending_header_taps(7u));
    REQUIRE(runner.can_run_pre_ttft_header_step(7u));

    std::vector<int32_t> generated;
    generated.push_back(pre_res.value().next_token);
    REQUIRE(generated[0] == baseline[0]);

    // Build a header tree matching the exact next 2 tokens from baseline (+ 1 side branch)
    DraftTree hdr_tree{};
    hdr_tree.tokens.fill(0);
    hdr_tree.parents.fill(-1);
    hdr_tree.draft_probs.fill(1.0f);
    hdr_tree.tokens[0] = baseline[0]; hdr_tree.parents[0] = -1;
    hdr_tree.tokens[1] = baseline[1]; hdr_tree.parents[1] = 0;
    hdr_tree.tokens[2] = baseline[2]; hdr_tree.parents[2] = 1;
    hdr_tree.tokens[3] = (baseline[1] + 1) % 256; hdr_tree.parents[3] = 0;
    hdr_tree.n_nodes = 4u;
    hdr_tree.pad_to  = DraftTree::kMaxNodes;
    REQUIRE(hdr_tree.finalize_and_validate().ok());

    HotLoopGuard::reset_violation_count();
    auto hdr_res = runner.speculative_header_step(7u, hdr_tree, greedy);
    REQUIRE_MESSAGE(hdr_res.ok(), hdr_res.status().to_string());
    // Must accept baseline[1], baseline[2], AND bonus baseline[3] in ONE shot (accepted_count == 3)!
    CHECK(hdr_res.value().accepted_count == 3u);
    for (uint32_t i = 0u; i < hdr_res.value().accepted_count; ++i) {
        generated.push_back(hdr_res.value().accepted_tokens[i]);
    }
    // Deferred prefill taps MUST remain untouched AND header taps MUST now be pending!
    CHECK(runner.has_pending_prefill_taps(7u));
    CHECK(runner.has_pending_header_taps(7u));
    CHECK(runner.pending_header_tap_count() == hdr_res.value().accepted_count);
    CHECK_FALSE(runner.can_run_pre_ttft_header_step(7u));

    // Following speculative_step() must flush BOTH prefill taps AND header taps in sequential order!
    while (generated.size() < kGenLen) {
        auto sp_res = runner.speculative_step(7u, generated.back(), greedy);
        REQUIRE_MESSAGE(sp_res.ok(), sp_res.status().to_string());
        CHECK_FALSE(runner.has_pending_prefill_taps(7u));
        CHECK_FALSE(runner.has_pending_header_taps(7u));
        for (uint32_t i = 0u; i < sp_res.value().accepted_count && generated.size() < kGenLen; ++i) {
            generated.push_back(sp_res.value().accepted_tokens[i]);
        }
    }
    CHECK(generated == baseline);
    CHECK(runner.telemetry().hot_loop_violations == 0u);

    // 3. Long-prompt (> 16 tokens) prefill -> speculative_header_step() -> speculative_step():
    //    Regression test for DFlash2Drafter::ingest_taps() Region B (n_tokens > 16) immediately
    //    followed by Region A (n_tokens <= 16) on the same stream with ZERO sync!
    {
        const std::vector<int32_t> long_prompt = {
            5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59,
            61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109};
        const auto long_base = run_target_only_greedy(ref_runner, 1u, long_prompt, kGenLen);
        REQUIRE(long_base.size() == kGenLen);

        runner.free_seq(7u);
        ForwardRequest lpre{};
        lpre.seq_id           = 8u;
        lpre.tokens           = long_prompt;
        lpre.sampling         = greedy;
        lpre.capture_taps     = true;
        lpre.use_prefix_cache = false;
        auto lpre_res = runner.prefill(lpre);
        REQUIRE(lpre_res.ok());
        REQUIRE(lpre_res.value().next_token == long_base[0]);
        REQUIRE(runner.can_run_pre_ttft_header_step(8u));

        DraftTree lhdr{};
        lhdr.tokens.fill(0);
        lhdr.parents.fill(-1);
        lhdr.draft_probs.fill(1.0f);
        lhdr.tokens[0] = long_base[0]; lhdr.parents[0] = -1;
        lhdr.tokens[1] = long_base[1]; lhdr.parents[1] = 0;
        lhdr.tokens[2] = long_base[2]; lhdr.parents[2] = 1;
        lhdr.n_nodes   = 3u;
        lhdr.pad_to    = DraftTree::kMaxNodes;
        REQUIRE(lhdr.finalize_and_validate().ok());

        auto lhdr_res = runner.speculative_header_step(8u, lhdr, greedy);
        REQUIRE_MESSAGE(lhdr_res.ok(), lhdr_res.status().to_string());
        CHECK(lhdr_res.value().accepted_count == 3u);

        std::vector<int32_t> lgen;
        lgen.push_back(lpre_res.value().next_token);
        for (uint32_t i = 0u; i < lhdr_res.value().accepted_count; ++i) {
            lgen.push_back(lhdr_res.value().accepted_tokens[i]);
        }
        while (lgen.size() < kGenLen) {
            auto sp_res = runner.speculative_step(8u, lgen.back(), greedy);
            REQUIRE_MESSAGE(sp_res.ok(), sp_res.status().to_string());
            for (uint32_t i = 0u; i < sp_res.value().accepted_count && lgen.size() < kGenLen; ++i) {
                lgen.push_back(sp_res.value().accepted_tokens[i]);
            }
        }
        CHECK(lgen == long_base);
        runner.free_seq(8u);
    }

    // 4. [HIGH-3] Safety: non-speculative decode_step() & free_seq() MUST unconditionally clear header taps!
    runner.free_seq(7u);
    auto pre2 = runner.prefill(pre);
    REQUIRE(pre2.ok());
    auto hdr2 = runner.speculative_header_step(7u, hdr_tree, greedy);
    REQUIRE(hdr2.ok());
    REQUIRE(runner.has_pending_prefill_taps(7u));
    REQUIRE(runner.has_pending_header_taps(7u));

    const int32_t next_in = hdr2.value().accepted_tokens[hdr2.value().accepted_count - 1u];
    ForwardRequest dec{};
    dec.seq_id       = 7u;
    dec.tokens       = std::span<const int32_t>(&next_in, 1u);
    dec.sampling     = greedy;
    dec.capture_taps = false;
    REQUIRE(runner.decode_step(dec).ok());
    CHECK_FALSE(runner.has_pending_prefill_taps(7u));
    CHECK_FALSE(runner.has_pending_header_taps(7u));
    CHECK(runner.pending_header_tap_count() == 0u);

    // And free_seq() clears pending header taps too
    runner.free_seq(7u);
    REQUIRE(runner.prefill(pre).ok());
    REQUIRE(runner.speculative_header_step(7u, hdr_tree, greedy).ok());
    REQUIRE(runner.has_pending_header_taps(7u));
    runner.free_seq(7u);
    CHECK_FALSE(runner.has_pending_prefill_taps(7u));
    CHECK_FALSE(runner.has_pending_header_taps(7u));

    // 5. Fused causal speculative header verification inside prefill() & prefill_slice():
    //    (a) Exact-match header -> accepts all 3 header tokens + bonus token #3 directly in prefill()!
    //    (b) Partial-mismatch header -> accepts verified prefix, truncates KV & taps cleanly, exact parity!
    //    (c) Multi-slice prefill_slice() with fused header -> exact greedy parity!
    {
        const std::array<int32_t, 3> exact_hdr = {baseline[0], baseline[1], baseline[2]};
        ForwardRequest fpre{};
        fpre.seq_id                    = 9u;
        fpre.tokens                    = prompt;
        fpre.sampling                  = greedy;
        fpre.capture_taps              = true;
        fpre.use_prefix_cache          = false;
        fpre.speculative_header_tokens = exact_hdr;
        auto fres = runner.prefill(fpre);
        REQUIRE_MESSAGE(fres.ok(), fres.status().to_string());
        CHECK(fres.value().accepted_count == 4u);
        CHECK(fres.value().seq_len_after == prompt.size() + 3u);
        CHECK(runner.pending_prefill_tap_tokens() == prompt.size() + 3u);

        std::vector<int32_t> fgen;
        for (uint32_t i = 0u; i < fres.value().accepted_count; ++i) {
            fgen.push_back(fres.value().accepted_tokens[i]);
        }
        while (fgen.size() < kGenLen) {
            auto sp_res = runner.speculative_step(9u, fgen.back(), greedy);
            REQUIRE_MESSAGE(sp_res.ok(), sp_res.status().to_string());
            for (uint32_t i = 0u; i < sp_res.value().accepted_count && fgen.size() < kGenLen; ++i) {
                fgen.push_back(sp_res.value().accepted_tokens[i]);
            }
        }
        CHECK(fgen == baseline);
        runner.free_seq(9u);

        // (b) Partial mismatch at index 1 -> must accept {baseline[0], baseline[1]} and truncate KV to prompt.size()+1!
        const std::array<int32_t, 3> mismatch_hdr = {baseline[0], (baseline[1] + 1) % 256, baseline[2]};
        fpre.seq_id                    = 10u;
        fpre.speculative_header_tokens = mismatch_hdr;
        auto mres = runner.prefill(fpre);
        REQUIRE_MESSAGE(mres.ok(), mres.status().to_string());
        CHECK(mres.value().accepted_count == 2u);
        CHECK(mres.value().seq_len_after == prompt.size() + 1u);
        CHECK(runner.pending_prefill_tap_tokens() == prompt.size() + 1u);

        std::vector<int32_t> mgen;
        for (uint32_t i = 0u; i < mres.value().accepted_count; ++i) {
            mgen.push_back(mres.value().accepted_tokens[i]);
        }
        while (mgen.size() < kGenLen) {
            auto sp_res = runner.speculative_step(10u, mgen.back(), greedy);
            REQUIRE_MESSAGE(sp_res.ok(), sp_res.status().to_string());
            for (uint32_t i = 0u; i < sp_res.value().accepted_count && mgen.size() < kGenLen; ++i) {
                mgen.push_back(sp_res.value().accepted_tokens[i]);
            }
        }
        CHECK(mgen == baseline);
        runner.free_seq(10u);

        // (c) prefill_slice() with fused header -> exact greedy parity!
        PrefillSliceRequest sreq{};
        sreq.seq_id                    = 11u;
        sreq.full_prompt_tokens        = prompt;
        sreq.cursor                    = 0u;
        sreq.max_slice_tokens          = 4u;
        sreq.sampling                  = greedy;
        sreq.capture_taps              = true;
        sreq.use_prefix_cache          = false;
        sreq.speculative_header_tokens = exact_hdr;
        PrefillSliceOutput sout{};
        while (!sout.completed) {
            auto sr = runner.prefill_slice(sreq);
            REQUIRE_MESSAGE(sr.ok(), sr.status().to_string());
            sout = sr.value();
            sreq.cursor = sout.new_cursor;
        }
        CHECK(sout.accepted_count == 4u);
        CHECK(sout.seq_len_after == prompt.size() + 3u);
        std::vector<int32_t> sgen;
        for (uint32_t i = 0u; i < sout.accepted_count; ++i) {
            sgen.push_back(sout.accepted_tokens[i]);
        }
        while (sgen.size() < kGenLen) {
            auto sp_res = runner.speculative_step(11u, sgen.back(), greedy);
            REQUIRE_MESSAGE(sp_res.ok(), sp_res.status().to_string());
            for (uint32_t i = 0u; i < sp_res.value().accepted_count && sgen.size() < kGenLen; ++i) {
                sgen.push_back(sp_res.value().accepted_tokens[i]);
            }
        }
        CHECK(sgen == baseline);
        runner.free_seq(11u);
    }
}

// ===========================================================================
// 8. WP1C.2 TP-Sharded Multi-Layer DFlash2 (n_layers >= 3) under --tp-same-gpu N=2
//    Proves:
//      (a) --tp-draft-shard on vs --tp-draft-shard off bit-exact target greedy parity
//      (b) Per-rank DynamicPool VRAM shrinks cleanly vs Rank-0-only unsharded
//      (c) --spec-prefill-evict evicts & restores ALL ranks with 0 leaked VRAM
//      (d) HIP Graph vs --no-graphs bit-exact parity & HotLoopGuard == 0
//      (e) k_dflash2_dyn_conv row-sharded delta & symmetric r0+r1 stream1 FP16 parity
// ===========================================================================
TEST_CASE("WP1C.2 GPU E2E: TP-Sharded 3-Layer DFlash2 (--tp-same-gpu N=2) Parity, Evict/Restore & Graphs") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = spec_temp_dir();

    const auto muse_path   = dir / "toy_muse_wp1c2_tp.gguf";
    const auto dflash_path = dir / "toy_dflash_3layer_wp1c2.gguf";

    ToyMuseConfig mcfg{};
    mcfg.n_layers = 4u;
    mcfg.seed     = 0x1C202026ULL;
    REQUIRE(write_toy_muse_gguf(muse_path, mcfg).ok());

    ToyDFlash2Config dcfg_file{};
    dcfg_file.n_layers      = 3u; // Meets WP1C.2 auto-threshold n_layers >= 3!
    dcfg_file.target_layers = {0u, 2u};
    dcfg_file.seed          = 0x1C2DF1A5ULL;
    REQUIRE(write_toy_dflash2_gguf(dflash_path, dcfg_file).ok());

    // Verify DynamicPool estimator shrinks per-rank footprint when tp_shard == true!
    auto est_full   = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path, 1u, false);
    auto est_sharded = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path, 2u, true);
    REQUIRE(est_full.ok());
    REQUIRE(est_sharded.ok());
    CHECK(est_sharded.value() < est_full.value());

    // 8a. Verify k_dflash2_dyn_conv row-sharded delta_lo/hi + symmetric FP16 stream1 merge bit-exact r0 == r1!
    {
        auto s_res = HipStream::create(dev, StreamKind::PrimaryCompute);
        REQUIRE(s_res.ok());
        constexpr uint32_t B = 8u;
        constexpr uint32_t H = 256u;
        constexpr uint32_t G = 16u;
        constexpr uint32_t n_grp = H / G;
        constexpr uint32_t total_d = 4u * n_grp; // 64
        constexpr uint32_t lo_cols = 32u;
        constexpr uint32_t hi_cols = total_d - lo_cols;

        std::vector<float> h_s0(B * H), h_s1_r0(B * H), h_s1_r1(B * H), h_base(4u * H), h_delta(B * total_d);
        std::vector<uint16_t> h_s0_16(B * H), h_s1_r0_16(B * H), h_s1_r1_16(B * H);
        std::vector<uint16_t> h_dlo_16(B * lo_cols), h_dhi_16(B * hi_cols);
        for (size_t i = 0; i < h_s0.size(); ++i) {
            h_s0_16[i]    = f32_to_f16(std::sin(static_cast<float>(i) * 0.03f));
            h_s0[i]       = f16_to_f32(h_s0_16[i]);
            h_s1_r0_16[i] = f32_to_f16(std::cos(static_cast<float>(i) * 0.05f) * 0.5f);
            h_s1_r1_16[i] = f32_to_f16(std::sin(static_cast<float>(i) * 0.07f) * 0.5f);
            h_s1_r0[i]    = f16_to_f32(h_s1_r0_16[i]);
            h_s1_r1[i]    = f16_to_f32(h_s1_r1_16[i]);
        }
        for (size_t i = 0; i < h_base.size(); ++i) {
            h_base[i] = 0.25f * std::cos(static_cast<float>(i) * 0.01f);
        }
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t c = 0u; c < total_d; ++c) {
                const uint16_t q = f32_to_f16(0.1f * std::sin(static_cast<float>(t * total_d + c) * 0.11f));
                h_delta[t * total_d + c] = f16_to_f32(q);
                if (c < lo_cols) h_dlo_16[t * lo_cols + c] = q;
                else             h_dhi_16[t * hi_cols + (c - lo_cols)] = q;
            }
        }
        std::vector<float> h_s1_sum(B * H);
        for (size_t i = 0; i < h_s1_sum.size(); ++i) h_s1_sum[i] = h_s1_r0[i] + h_s1_r1[i];

        auto d_s0   = HipDeviceBuffer::allocate(h_s0_16.size() * 2u, dev).value();
        auto d_r0   = HipDeviceBuffer::allocate(h_s1_r0_16.size() * 2u, dev).value();
        auto d_r1   = HipDeviceBuffer::allocate(h_s1_r1_16.size() * 2u, dev).value();
        auto d_base = HipDeviceBuffer::allocate(h_base.size() * 4u, dev).value();
        auto d_dlo  = HipDeviceBuffer::allocate(h_dlo_16.size() * 2u, dev).value();
        auto d_dhi  = HipDeviceBuffer::allocate(h_dhi_16.size() * 2u, dev).value();
        auto d_dmrg = HipDeviceBuffer::allocate(h_delta.size() * 4u, dev).value();
        auto d_o0   = HipDeviceBuffer::allocate(B * H * 4u, dev).value();
        auto d_o1_a = HipDeviceBuffer::allocate(B * H * 4u, dev).value();
        auto d_o1_b = HipDeviceBuffer::allocate(B * H * 4u, dev).value();
        REQUIRE(d_s0.copy_from_host(h_s0_16.data(), h_s0_16.size() * 2u).ok());
        REQUIRE(d_r0.copy_from_host(h_s1_r0_16.data(), h_s1_r0_16.size() * 2u).ok());
        REQUIRE(d_r1.copy_from_host(h_s1_r1_16.data(), h_s1_r1_16.size() * 2u).ok());
        REQUIRE(d_base.copy_from_host(h_base.data(), h_base.size() * 4u).ok());
        REQUIRE(d_dlo.copy_from_host(h_dlo_16.data(), h_dlo_16.size() * 2u).ok());
        REQUIRE(d_dhi.copy_from_host(h_dhi_16.data(), h_dhi_16.size() * 2u).ok());

        // stream_mode == 0 with row-sharded delta_lo/hi -> writes delta_merged_out_f32
        DFlash2DynConvParams p0{};
        p0.stream0_f16          = d_s0.data();
        p0.conv_base_f32        = d_base.as<const float>();
        p0.delta_lo_f16         = d_dlo.data();
        p0.delta_hi_f16         = d_dhi.data();
        p0.delta_merged_out_f32 = d_dmrg.as<float>();
        p0.delta_lo_cols        = lo_cols;
        p0.out_f32              = d_o0.as<float>();
        p0.B                    = B;
        p0.H                    = H;
        p0.group_size           = G;
        p0.stream_mode          = 0u;
        REQUIRE(launch_dflash2_dyn_conv(s_res.value(), p0).ok());

        // stream_mode == 1 on Rank 0 (local=r0, peer=r1, peer_first=false) & Rank 1 (local=r1, peer=r0, peer_first=true)
        DFlash2DynConvParams p1a{};
        p1a.stream1_local_f16 = d_r0.data();
        p1a.stream1_peer_f16  = d_r1.data();
        p1a.conv_base_f32     = d_base.as<const float>();
        p1a.conv_delta_f32    = d_dmrg.as<const float>();
        p1a.out_f32           = d_o1_a.as<float>();
        p1a.B                 = B;
        p1a.H                 = H;
        p1a.group_size        = G;
        p1a.stream_mode       = 1u;
        p1a.peer_first_order  = false;
        REQUIRE(launch_dflash2_dyn_conv(s_res.value(), p1a).ok());

        DFlash2DynConvParams p1b = p1a;
        p1b.stream1_local_f16 = d_r1.data();
        p1b.stream1_peer_f16  = d_r0.data();
        p1b.out_f32           = d_o1_b.as<float>();
        p1b.peer_first_order  = true;
        REQUIRE(launch_dflash2_dyn_conv(s_res.value(), p1b).ok());
        REQUIRE(s_res.value().synchronize().ok());

        std::vector<float> got0(B * H), got1a(B * H), got1b(B * H), got_dmrg(B * total_d);
        REQUIRE(d_o0.copy_to_host(got0.data(), got0.size() * 4u).ok());
        REQUIRE(d_o1_a.copy_to_host(got1a.data(), got1a.size() * 4u).ok());
        REQUIRE(d_o1_b.copy_to_host(got1b.data(), got1b.size() * 4u).ok());
        REQUIRE(d_dmrg.copy_to_host(got_dmrg.data(), got_dmrg.size() * 4u).ok());

        // Merged delta MUST be bit-exact and Rank 0 == Rank 1 stream1 MUST be bit-exact!
        CHECK(std::memcmp(got_dmrg.data(), h_delta.data(), h_delta.size() * 4u) == 0);
        CHECK(std::memcmp(got1a.data(), got1b.data(), got1a.size() * 4u) == 0);

        auto ref0 = dflash2_dyn_conv_cpu_ref(h_s0, {}, h_base, h_delta, B, H, G, 0u);
        auto ref1 = dflash2_dyn_conv_cpu_ref({}, h_s1_sum, h_base, h_delta, B, H, G, 1u);
        REQUIRE(ref0.ok());
        REQUIRE(ref1.ok());
        float max_e0 = 0.0f, max_e1 = 0.0f;
        for (size_t i = 0; i < got0.size(); ++i) {
            max_e0 = std::max(max_e0, std::fabs(got0[i] - ref0.value()[i]));
            max_e1 = std::max(max_e1, std::fabs(got1a[i] - ref1.value()[i]));
        }
        CHECK(max_e0 < 1e-5f);
        CHECK(max_e1 < 1e-5f);
    }

    // 8b. Load Toy Muse under --tp-same-gpu N=2 with enough DynamicPool for BOTH unsharded & sharded tests
    MuseGlimmerRunner runner;
    EngineLoadConfig lcfg{};
    lcfg.model_path                     = muse_path;
    lcfg.world                          = WorldConfig::same_gpu_virtual_world(dev, 2u, arch);
    lcfg.max_ctx                        = 512u;
    lcfg.max_prefill_chunk              = 16u;
    lcfg.enable_graphs                  = true;
    lcfg.tap_layers                     = {0u, 2u};
    lcfg.dynamic_pool_bytes             = est_sharded.value();
    lcfg.rank0_dynamic_pool_extra_bytes = est_full.value();
    lcfg.spec_prefill_evict_tokens      = 24u;
    lcfg.spec_skip_prefill_taps         = true;
    REQUIRE_MESSAGE(runner.load(lcfg).ok(), "TP=2 same-GPU Toy Muse load failed");

    const std::vector<int32_t> short_prompt = {1, 5, 9, 13, 17, 21};
    const std::vector<int32_t> long_prompt  = {
        2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24,
        26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48,
        50, 52, 54, 56, 58, 60, 62, 64
    };
    constexpr uint32_t kGenLen = 10u;
    SamplingConfig greedy{};
    greedy.temperature = 0.0f;

    auto run_greedy = [&](std::span<const int32_t> prompt, uint32_t seq_id, bool use_spec) -> std::vector<int32_t> {
        runner.clear_kv();
        ForwardRequest pre{};
        pre.seq_id           = seq_id;
        pre.tokens           = prompt;
        pre.sampling         = greedy;
        pre.capture_taps     = use_spec;
        pre.use_prefix_cache = false;
        auto pr = runner.prefill(pre);
        REQUIRE_MESSAGE(pr.ok(), pr.status().to_string());
        std::vector<int32_t> out = {pr.value().next_token};
        if (use_spec && runner.drafter() != nullptr) {
            const int32_t s0 = 0;
            REQUIRE(runner.drafter()->commit_accepted(
                std::span<const int32_t>(&out[0], 1u), std::span<const int32_t>(&s0, 1u)).ok());
        }
        while (out.size() < kGenLen) {
            if (use_spec) {
                auto sr = runner.speculative_step(seq_id, out.back(), greedy);
                REQUIRE_MESSAGE(sr.ok(), sr.status().to_string());
                for (uint32_t i = 0u; i < sr.value().accepted_count && out.size() < kGenLen; ++i) {
                    out.push_back(sr.value().accepted_tokens[i]);
                }
            } else {
                const int32_t t = out.back();
                ForwardRequest dec{};
                dec.seq_id           = seq_id;
                dec.tokens           = std::span<const int32_t>(&t, 1u);
                dec.sampling         = greedy;
                dec.use_prefix_cache = false;
                auto dr = runner.decode_step(dec);
                REQUIRE_MESSAGE(dr.ok(), dr.status().to_string());
                out.push_back(dr.value().next_token);
            }
        }
        return out;
    };

    const auto base_short = run_greedy(short_prompt, 1u, false);
    const auto base_long  = run_greedy(long_prompt,  2u, false);

    auto make_dcfg = [&](bool tp_shard) {
        DFlash2LoadConfig dcfg{};
        dcfg.draft_path                = dflash_path;
        dcfg.device_id                 = dev;
        dcfg.vram_arena                = &runner.rank_arena(0u);
        dcfg.shared_token_embd         = runner.shared_token_embd(0u);
        dcfg.shared_lm_head            = runner.shared_lm_head(0u);
        dcfg.evict_for_prefill_enabled = true;
        dcfg.enable_graphs             = true;
        dcfg.tp_world                  = &runner.tp_world();
        dcfg.tp_shard_body             = tp_shard;
        for (uint32_t r = 0u; r < runner.world_size(); ++r) {
            DFlash2TpLmHeadRank lm{};
            lm.device_id    = runner.rank_device_id(r);
            lm.W_lm_head    = runner.shared_lm_head(r);
            lm.vocab_offset = runner.shared_lm_head_vocab_offset(r);
            lm.stream       = &runner.rank_stream(r);
            dcfg.tp_lm_head_ranks.push_back(lm);

            DFlash2TpRankConfig rk{};
            rk.rank                = r;
            rk.device_id           = runner.rank_device_id(r);
            rk.vram_arena          = &runner.rank_arena(r);
            rk.shared_token_embd   = runner.shared_token_embd(r);
            rk.shared_lm_head      = runner.shared_lm_head(r);
            rk.vocab_offset        = runner.shared_lm_head_vocab_offset(r);
            rk.stream              = &runner.rank_stream(r);
            rk.tap_bufs_dev        = runner.tap_buffers_dev(r);
            rk.header_tap_bufs_dev = runner.header_tap_buffers_dev(r);
            dcfg.tp_ranks.push_back(std::move(rk));
        }
        return dcfg;
    };

    // 8c. --tp-draft-shard off (Rank-0-only kill switch)
    uint64_t r0_unsharded_vram = 0u;
    {
        DFlash2Drafter drafter_off;
        REQUIRE_MESSAGE(drafter_off.load(make_dcfg(false)).ok(), "unsharded load failed");
        CHECK_FALSE(drafter_off.is_tp_sharded());
        CHECK(drafter_off.tp_world_size() == 1u);
        r0_unsharded_vram = runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes;
        CHECK(runner.rank_arena(1u).telemetry().dynamic_pool.used_bytes == 0u);

        runner.set_drafter(&drafter_off);
        const auto gen_off = run_greedy(short_prompt, 3u, true);
        CHECK(gen_off == base_short);
        runner.set_drafter(nullptr);
    }
    // DynamicPool leases freed cleanly after drafter_off destroyed
    CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == 0u);

    // 8d. --tp-draft-shard on (TP-sharded 3-layer DFlash2 across both ranks!)
    {
        DFlash2Drafter drafter_on;
        REQUIRE_MESSAGE(drafter_on.load(make_dcfg(true)).ok(), "TP-sharded 3-layer DFlash2 load failed");
        CHECK(drafter_on.is_tp_sharded());
        CHECK(drafter_on.tp_world_size() == 2u);

        const uint64_t r0_sharded_vram = runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes;
        const uint64_t r1_sharded_vram = runner.rank_arena(1u).telemetry().dynamic_pool.used_bytes;
        const uint64_t total_vram      = drafter_on.resident_vram_bytes();
        CHECK(r0_sharded_vram > 0u);
        CHECK(r1_sharded_vram > 0u);
        CHECK(r0_sharded_vram < r0_unsharded_vram); // Rank 0 VRAM strictly reduced by TP sharding!
        CHECK(total_vram == r0_sharded_vram + r1_sharded_vram);

        runner.set_drafter(&drafter_on);

        // Graphs ON parity + HotLoopGuard == 0
        HotLoopGuard::reset_violation_count();
        const auto gen_on_graphs = run_greedy(short_prompt, 4u, true);
        CHECK(gen_on_graphs == base_short);
        CHECK(runner.telemetry().hot_loop_violations == 0u);

        // Graphs OFF (--no-graphs) parity == Graphs ON bit-for-bit!
        drafter_on.set_graphs_enabled(false);
        runner.set_graphs_enabled(false);
        const auto gen_on_nographs = run_greedy(short_prompt, 5u, true);
        CHECK(gen_on_nographs == base_short);
        CHECK(gen_on_nographs == gen_on_graphs);
        drafter_on.set_graphs_enabled(true);
        runner.set_graphs_enabled(true);

        // --spec-prefill-evict across BOTH ranks (0 leaked VRAM!) + lazy restore + exact greedy parity!
        runner.clear_kv();
        ForwardRequest lpre{};
        lpre.seq_id           = 6u;
        lpre.tokens           = long_prompt; // 32 >= spec_prefill_evict_tokens(24)!
        lpre.sampling         = greedy;
        lpre.capture_taps     = true;
        lpre.use_prefix_cache = false;
        auto lpr = runner.prefill(lpre);
        REQUIRE_MESSAGE(lpr.ok(), lpr.status().to_string());
        CHECK(lpr.value().next_token == base_long[0]);
        CHECK(drafter_on.is_evicted());
        CHECK(drafter_on.resident_vram_bytes() == 0u);
        CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == 0u);
        CHECK(runner.rank_arena(1u).telemetry().dynamic_pool.used_bytes == 0u);

        HotLoopGuard::reset_violation_count();
        std::vector<int32_t> lgen = {lpr.value().next_token};
        while (lgen.size() < kGenLen) {
            auto sr = runner.speculative_step(6u, lgen.back(), greedy);
            REQUIRE_MESSAGE(sr.ok(), sr.status().to_string());
            for (uint32_t i = 0u; i < sr.value().accepted_count && lgen.size() < kGenLen; ++i) {
                lgen.push_back(sr.value().accepted_tokens[i]);
            }
        }
        CHECK(lgen == base_long);
        CHECK(runner.telemetry().hot_loop_violations == 0u);
        CHECK_FALSE(drafter_on.is_evicted());
        CHECK(drafter_on.stats().evictions == 1u);
        CHECK(drafter_on.stats().restorations == 1u);
        CHECK(drafter_on.resident_vram_bytes() == total_vram);
        CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == r0_sharded_vram);
        CHECK(runner.rank_arena(1u).telemetry().dynamic_pool.used_bytes == r1_sharded_vram);

        runner.set_drafter(nullptr);
    }
    // Zero leaked DynamicPool bytes on BOTH ranks after destruction!
    CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == 0u);
    CHECK(runner.rank_arena(1u).telemetry().dynamic_pool.used_bytes == 0u);

#if defined(VALINOR_ENGINE_BIN_PATH)
    // 8e. valinor-engine CLI end-to-end check with --tp-same-gpu 2 & --tp-draft-shard on/off/auto!
    {
        const std::filesystem::path cli_bin(VALINOR_ENGINE_BIN_PATH);
        REQUIRE(std::filesystem::exists(cli_bin));
        for (const char* mode : {"auto", "on", "off"}) {
            const std::string cmd = quote_arg(cli_bin) +
                                    " --valinor-auto off --tp-same-gpu 2" +
                                    " -m " + quote_arg(muse_path) +
                                    " -md " + quote_arg(dflash_path) +
                                    " --tp-draft-shard " + mode +
                                    " --prompt-ids 1,5,9,13 --max-tokens 6";
            CHECK(run_cli_cmd(cmd) == 0);
        }
    }
#endif
}

TEST_CASE("WP 1C.4 Tight-VRAM DENSE_HOST_STREAM: Aliased Prefill Slab, Host Prefill Taps, Prefill-Slab Decode Staging, Host DFlash2 fc.weight, prefill_slice Evict & Bit-Exact Parity") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = spec_temp_dir();

    const auto muse_path   = dir / "toy_muse_wp1c4.gguf";
    const auto dflash_path = dir / "toy_dflash_wp1c4.gguf";
    ToyMuseConfig mcfg{};
    mcfg.swa_window = 32u;
    mcfg.ffn_size   = 2048u; // ~560 KiB per FFN layer -> exceeds DynamicPool 2 MiB floor slack so decode staging MUST use prefill_slab!
    REQUIRE(write_toy_muse_gguf(muse_path, mcfg).ok());
    REQUIRE(write_toy_dflash2_gguf(dflash_path, ToyDFlash2Config{}).ok());

    auto dspec           = read_dflash2_spec(dflash_path);
    auto dyn_uncompacted = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path, 1u, false, false, 512u);
    auto dyn_compact     = DFlash2Drafter::estimate_required_dynamic_pool_bytes(dflash_path, 1u, false, true, 128u);
    REQUIRE((dspec.ok() && dyn_uncompacted.ok() && dyn_compact.ok()));
    CHECK(dyn_compact.value() < dyn_uncompacted.value()); // Host fc.weight + aliased workspace saves VRAM!

    std::vector<int32_t> long_prompt(48);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 17u + 5u) % 420u);
    }
    constexpr uint32_t kGenLen = 14u;

    // 1. ALL_VRAM target-only reference greedy tokens (exact oracle)
    MuseGlimmerRunner ref_runner;
    EngineLoadConfig ref_cfg{};
    ref_cfg.model_path    = muse_path;
    ref_cfg.world         = WorldConfig::single_gpu(dev, arch);
    ref_cfg.max_ctx       = 256u;
    ref_cfg.enable_graphs = true;
    REQUIRE(ref_runner.load(ref_cfg).ok());
    const auto baseline = run_target_only_greedy(ref_runner, 0u, long_prompt, kGenLen);
    REQUIRE(baseline.size() == kGenLen);

    // 2. WP 1C.4 tight-VRAM stack: DynamicPool sized ONLY to fit DFlash2 (forcing decode staging
    //    into idle prefill_slab!), host_embed=true, host_fc_weight=true, prefill taps in pinned RAM!
    MuseGlimmerRunner runner;
    EngineLoadConfig lcfg{};
    lcfg.model_path                = muse_path;
    lcfg.world                     = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx                   = 256u;
    lcfg.max_prefill_chunk         = 32u;
    lcfg.enable_graphs             = true;
    lcfg.tap_layers                = dspec.value().target_layers;
    lcfg.host_embed                = true;
    lcfg.overflow_ffn_layers       = 2u;
    lcfg.dense_stream_decode_mode  = DenseStreamDecodeMode::AsyncStaging;
    lcfg.ubatch_fit_nkv            = true;
    lcfg.spec_skip_prefill_taps    = true;
    lcfg.spec_prefill_evict_tokens = 24u;
    // Exact compact DynamicPool: fits DFlash2 OR 2-slot prefill staging, NEVER both simultaneously!
    lcfg.dynamic_pool_bytes        = dyn_compact.value();
    REQUIRE_MESSAGE(runner.load(lcfg).ok(), "WP 1C.4 tight-VRAM Muse load failed");
    CHECK(runner.compact_dense_scratch_active());
    CHECK(runner.decode_staging_slab_dev(0u) != nullptr);
    CHECK(runner.decode_staging_slab_bytes(0u) > 0u);
    CHECK(runner.prefill_tap_pinned_bytes(0u) > 0u);

    DFlash2Drafter drafter;
    DFlash2LoadConfig dlcfg{};
    dlcfg.draft_path                 = dflash_path;
    dlcfg.device_id                  = dev;
    dlcfg.vram_arena                 = &runner.rank_arena(0u);
    dlcfg.shared_token_embd          = runner.shared_token_embd(0u);
    dlcfg.shared_lm_head             = runner.shared_lm_head(0u);
    dlcfg.selector_codebooks_in_vram = false;
    dlcfg.evict_for_prefill_enabled  = true;
    dlcfg.enable_graphs              = true;
    dlcfg.host_fc_weight             = true;
    dlcfg.fc_stage_vram_ptr          = runner.decode_staging_slab_dev(0u);
    dlcfg.fc_stage_vram_bytes        = runner.decode_staging_slab_bytes(0u);
    dlcfg.max_ingest_tokens          = 128u;
    REQUIRE_MESSAGE(drafter.load(dlcfg).ok(), "WP 1C.4 host_fc_weight DFlash2 load failed");
    CHECK(drafter.stats().host_fc_bytes > 0u);
    CHECK(drafter.host_fc_src_ptr() != nullptr);
    CHECK(drafter.host_fc_stage_dst_ptr() == runner.decode_staging_slab_dev(0u));
    const uint64_t initial_drafter_vram = drafter.resident_vram_bytes();
    REQUIRE(initial_drafter_vram > 0u);

    runner.set_drafter(&drafter);
    runner.set_tree_config(TreeConfig{0.7f, 0.02f, 15u, 16u});

    // 3. Test BOTH HIP Graphs ON and --no-graphs across 2 cycles (bit-exact parity + 0 leaks!)
    for (bool graphs : {true, false}) {
        CAPTURE(graphs);
        runner.set_graphs_enabled(graphs);
        drafter.set_graphs_enabled(graphs);
        HotLoopGuard::reset_violation_count();

        for (uint32_t cycle = 0u; cycle < 2u; ++cycle) {
            runner.clear_kv();
            const uint64_t ev_before  = drafter.stats().evictions;
            const uint64_t res_before = drafter.stats().restorations;

            MuseGlimmerRunner::GenerateOptions gopts{};
            gopts.seq_id                    = cycle + 10u;
            gopts.prompt_tokens             = long_prompt;
            gopts.max_tokens                = kGenLen;
            gopts.sampling.base.temperature = 0.0f;
            gopts.use_prefix_cache          = false;
            auto res = runner.generate(gopts);
            REQUIRE_MESSAGE(res.ok(), res.status().to_string());

            CHECK(res.value().tokens == baseline);
            CHECK(drafter.stats().evictions == ev_before + 1u);
            CHECK(drafter.stats().restorations == res_before + 1u);
            CHECK_FALSE(drafter.is_evicted());
            CHECK(drafter.resident_vram_bytes() == initial_drafter_vram);
            CHECK(runner.staging_uses_prefill_slab(0u));
            CHECK(runner.dense_staging_vram_bytes(0u) == 0u); // 0 DynamicPool bytes spent on decode staging!
            CHECK(runner.rank_arena(0u).telemetry().dynamic_pool.used_bytes == initial_drafter_vram);
            CHECK(runner.telemetry().hot_loop_violations == 0u);
        }
    }

    // 4. Test HTTP prefill_slice() path with --spec-prefill-evict + deferred restore + bit-exact parity!
    {
        runner.set_graphs_enabled(true);
        drafter.set_graphs_enabled(true);
        runner.clear_kv();
        const uint64_t ev_before = drafter.stats().evictions;

        SamplingConfig greedy{};
        greedy.temperature = 0.0f;

        uint32_t cursor = 0u;
        int32_t  first_tok = -1;
        while (cursor < long_prompt.size()) {
            PrefillSliceRequest sreq{};
            sreq.seq_id             = 42u;
            sreq.full_prompt_tokens = long_prompt;
            sreq.cursor             = cursor;
            sreq.max_slice_tokens   = 24u;
            sreq.sampling           = greedy;
            sreq.capture_taps       = true;
            sreq.use_prefix_cache   = false;
            auto sres = runner.prefill_slice(sreq);
            REQUIRE_MESSAGE(sres.ok(), sres.status().to_string());
            CHECK(drafter.is_evicted());
            cursor = sres.value().new_cursor;
            if (sres.value().completed) {
                first_tok = sres.value().next_token;
            }
        }
        CHECK(drafter.stats().evictions == ev_before + 1u);
        REQUIRE(first_tok == baseline[0]);

        std::vector<int32_t> slice_gen = {first_tok};
        const int32_t s0 = 0;
        REQUIRE(drafter.commit_accepted(
            std::span<const int32_t>(&first_tok, 1u), std::span<const int32_t>(&s0, 1u)).ok());
        while (slice_gen.size() < kGenLen) {
            auto sr = runner.speculative_step(42u, slice_gen.back(), greedy);
            REQUIRE_MESSAGE(sr.ok(), sr.status().to_string());
            for (uint32_t i = 0u; i < sr.value().accepted_count && slice_gen.size() < kGenLen; ++i) {
                slice_gen.push_back(sr.value().accepted_tokens[i]);
            }
        }
        CHECK(slice_gen == baseline);
        CHECK_FALSE(drafter.is_evicted());
        CHECK(runner.staging_uses_prefill_slab(0u));
    }

#if defined(VALINOR_ENGINE_BIN_PATH)
    // 5. CLI smoke check for --host-drafter-fc and --no-host-drafter-fc
    {
        const std::filesystem::path cli_bin(VALINOR_ENGINE_BIN_PATH);
        REQUIRE(std::filesystem::exists(cli_bin));
        for (const char* fc_flag : {"--host-drafter-fc", "--no-host-drafter-fc"}) {
            const std::string cmd = quote_arg(cli_bin) +
                                    " --valinor-auto off -m " + quote_arg(muse_path) +
                                    " -md " + quote_arg(dflash_path) +
                                    " --host-embed --overflow-ffn-layers 2 --spec-prefill-evict 4 " + fc_flag +
                                    " --prompt-ids 1,2,3,4,5,6 --max-tokens 8";
            CHECK(run_cli_cmd(cmd) == 0);
        }
    }
#endif
}
