#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "toy_gguf_gen.hpp"
#include "valinor/core/autopilot.hpp"
#include "valinor/engine/bench/auto_tuner.hpp"
#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/http_server.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::bench;
using namespace valinor::engine::models;
using namespace valinor::engine::runtime;
using namespace valinor::engine::spec;
using namespace valinor::server;
using namespace valinor::test_e2e;

std::filesystem::path make_temp_dir(const std::string& tag) {
    auto dir = std::filesystem::temp_directory_path() / ("valinor_e2e_wp19_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    REQUIRE_MESSAGE(ifs.good(), "failed to read file: " << p.string());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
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

struct ToyArtifacts {
    std::filesystem::path dir;
    std::filesystem::path model_path;
    std::filesystem::path draft_path;

    ~ToyArtifacts() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

ToyArtifacts build_toy_muse_and_dflash2(const std::string& tag) {
    ToyArtifacts a{};
    a.dir        = make_temp_dir(tag);
    a.model_path = a.dir / "toy_muse.gguf";
    a.draft_path = a.dir / "toy_dflash2.gguf";

    ToyMuseConfig mcfg{};
    mcfg.n_layers       = 4u;
    mcfg.hidden_size    = 256u;
    mcfg.ffn_size       = 512u;
    mcfg.n_head_q       = 4u;
    mcfg.n_head_kv      = 2u;
    mcfg.head_dim       = 64u;
    mcfg.vocab_size     = 512u;
    mcfg.context_length = 2048u;
    mcfg.swa_window     = 256u;
    REQUIRE(write_toy_muse_gguf(a.model_path, mcfg).ok());

    ToyDFlash2Config dcfg{};
    dcfg.n_layers       = 2u;
    dcfg.hidden_size    = 256u;
    dcfg.ffn_size       = 512u;
    dcfg.n_head_q       = 4u;
    dcfg.n_head_kv      = 2u;
    dcfg.head_dim       = 64u;
    dcfg.vocab_size     = 512u;
    dcfg.target_layers  = {0u, 2u};
    REQUIRE(write_toy_dflash2_gguf(a.draft_path, dcfg).ok());
    return a;
}

} // namespace

// ===========================================================================
// 1. CLI E2E: valinor-engine --bench --bench-quick --profile-roofline --bench-json
// ===========================================================================
TEST_CASE("WP1.9 E2E: valinor-engine --bench --bench-quick --profile-roofline on Toy-Muse + Toy-DFlash2") {
    const auto toy        = build_toy_muse_and_dflash2("bench_cli");
    const auto json_out   = toy.dir / "bench_report.json";
    const auto stdout_out = toy.dir / "bench_stdout.txt";

    const std::filesystem::path bin(VALINOR_ENGINE_BIN_PATH);
    REQUIRE(std::filesystem::exists(bin));

    const std::string cmd =
        quote_arg(bin) +
        " -m " + quote_arg(toy.model_path) +
        " -md " + quote_arg(toy.draft_path) +
        " --ctx 256" +
        " --bench --bench-quick --bench-scale toy" +
        " --bench-prefill-lens 32,64" +
        " --profile-roofline" +
        " --bench-json " + quote_arg(json_out) +
        " > " + quote_arg(stdout_out) + " 2>&1";

    const int rc = run_cli_cmd(cmd);
    const std::string out_txt = read_text_file(stdout_out);
    REQUIRE_MESSAGE(rc == 0, "valinor-engine --bench failed (rc=" << rc << "):\n" << out_txt);

    // Verify ready-to-paste HARDWARE-REPORTS.md Markdown table on stdout
    CHECK(out_txt.find("| Hardware Config (GPU(s), RAM, PCIe Gen, CPU) | Quant(s) Tested | Decode (Weighted Avg / Peak) | Prefill (by Prompt Size) | Commit / Date |") != std::string::npos);
    CHECK(out_txt.find("#### Per-Phase Roofline Breakdown") != std::string::npos);
    CHECK(out_txt.find("GEMM") != std::string::npos);

    // Verify machine-readable JSON output
    REQUIRE(std::filesystem::exists(json_out));
    const auto j = nlohmann::json::parse(read_text_file(json_out));
    CHECK(j.at("engine").get<std::string>() == "valinor-native");
    CHECK(j.at("weight_profile").get<std::string>() == "agentic_v1");
    REQUIRE(j.at("weights").is_object());
    CHECK(j.at("weights").size() == 8u);
    CHECK(j.at("speculative_active").get<bool>());
    CHECK(j.at("bench_wall_ms").get<double>() > 0.0);
    REQUIRE(j.at("categories").size() == 8u);
    for (const auto& cat : j.at("categories")) {
        CHECK(cat.at("generated_tokens").get<uint32_t>() > 0u);
        CHECK(cat.at("decode_tok_s").get<double>() > 0.0);
        CHECK(cat.at("ttft_ms").get<double>() >= 0.0);
    }

    REQUIRE(j.at("prefill").size() == 2u);
    CHECK(j.at("prefill")[0].at("prompt_tokens").get<uint32_t>() == 32u);
    CHECK(j.at("prefill")[0].at("prefill_tok_s").get<double>() > 0.0);
    CHECK(j.at("prefill")[1].at("prompt_tokens").get<uint32_t>() == 64u);
    CHECK(j.at("prefill")[1].at("prefill_tok_s").get<double>() > 0.0);

    CHECK(j.at("summary").at("weighted_decode_tok_s").get<double>() > 0.0);
    CHECK(j.at("summary").at("achieved_gbps").get<double>() > 0.0);

    // Verify live per-phase RooflineProfiler captured real GPU/host timings across all active phases!
    REQUIRE(j.contains("roofline_profile"));
    const auto& rl = j.at("roofline_profile");
    CHECK(rl.at("enabled").get<bool>());
    CHECK(rl.at("total_ms").get<double>() > 0.0);
    const auto& phases = rl.at("phases");
    CHECK(phases.at("GEMM").at("calls").get<uint64_t>() > 0u);
    CHECK(phases.at("GEMM").at("total_ms").get<double>() > 0.0);
    CHECK(phases.at("Attention").at("calls").get<uint64_t>() > 0u);
    CHECK(phases.at("Attention").at("total_ms").get<double>() > 0.0);
    CHECK(phases.at("Norm").at("calls").get<uint64_t>() > 0u);
    CHECK(phases.at("Norm").at("total_ms").get<double>() > 0.0);
    CHECK(phases.at("Draft").at("calls").get<uint64_t>() > 0u);
    CHECK(phases.at("Draft").at("total_ms").get<double>() > 0.0);
    CHECK(phases.at("Sample").at("calls").get<uint64_t>() > 0u);
    CHECK(phases.at("Sample").at("total_ms").get<double>() > 0.0);
}

// ===========================================================================
// 2. CLI E2E: valinor-engine --auto-tune --auto-tune-quick -> Autopilot Auto-Load
// ===========================================================================
TEST_CASE("WP1.9 E2E: valinor-engine --auto-tune Persists Profile & --valinor-auto-dry-run Auto-Loads It") {
    const auto toy        = build_toy_muse_and_dflash2("autotune_cli");
    const auto cfg_dir    = toy.dir / "config";
    const auto at_json    = toy.dir / "autotune_report.json";
    const auto at_stdout  = toy.dir / "autotune_stdout.txt";
    const auto dry_stdout = toy.dir / "dryrun_stdout.json";

    const std::filesystem::path bin(VALINOR_ENGINE_BIN_PATH);
    REQUIRE(std::filesystem::exists(bin));

    const std::string tune_cmd =
        quote_arg(bin) +
        " -m " + quote_arg(toy.model_path) +
        " -md " + quote_arg(toy.draft_path) +
        " --ctx 256" +
        " --auto-tune --auto-tune-quick" +
        " --auto-tune-dir " + quote_arg(cfg_dir) +
        " --auto-tune-json " + quote_arg(at_json) +
        " > " + quote_arg(at_stdout) + " 2>&1";

    const int rc1 = run_cli_cmd(tune_cmd);
    const std::string at_out_txt = read_text_file(at_stdout);
    REQUIRE_MESSAGE(rc1 == 0, "valinor-engine --auto-tune failed (rc=" << rc1 << "):\n" << at_out_txt);

    REQUIRE(std::filesystem::exists(at_json));
    const auto j_at = nlohmann::json::parse(read_text_file(at_json));
    CHECK(j_at.at("disk_reloads").get<uint32_t>() == 0u);
    CHECK(j_at.at("trials_evaluated").get<uint32_t>() >= 3u);
    CHECK(j_at.at("winner").at("decode_tok_s").get<double>() > 0.0);

    const std::string profile_key = j_at.at("profile_key").get<std::string>();
    const std::filesystem::path saved_profile = j_at.at("saved_profile_path").get<std::string>();
    CHECK_FALSE(profile_key.empty());
    CHECK(std::filesystem::exists(saved_profile));
    CHECK(saved_profile.parent_path().filename() == "tuned-profiles");

    // Now run --valinor-auto-dry-run --json against the SAME config dir and verify Autopilot picks up the tuned profile!
    const std::string dry_cmd =
        quote_arg(bin) +
        " --valinor-auto-dry-run --json" +
        " --auto-tune-dir " + quote_arg(cfg_dir) +
        " -m " + quote_arg(toy.model_path) +
        " -md " + quote_arg(toy.draft_path) +
        " > " + quote_arg(dry_stdout);

    const int rc2 = run_cli_cmd(dry_cmd);
    const std::string dry_txt = read_text_file(dry_stdout);
    REQUIRE_MESSAGE(rc2 == 0, "valinor-engine --valinor-auto-dry-run failed (rc=" << rc2 << "):\n" << dry_txt);

    const auto j_dry = nlohmann::json::parse(dry_txt);
    CHECK(j_dry.at("tuned_profile_applied").get<bool>());
    CHECK(j_dry.at("tuned_profile_key").get<std::string>() == profile_key);
    CHECK(j_dry.at("draft_n_max_source").get<std::string>() == "tuned-profile");
    CHECK(j_dry.at("gemm_split_k_source").get<std::string>() == "tuned-profile");
    CHECK(j_dry.at("draft_n_max").get<int32_t>() == j_at.at("winner").at("candidate").at("draft_n_max").get<int32_t>());
    CHECK(j_dry.at("gemm_split_k").get<int32_t>() == j_at.at("winner").at("candidate").at("gemm_split_k").get<int32_t>());
}

// ===========================================================================
// 3. Server Live /dev/reconfigure profile_roofline Toggle & /api/snapshot
// ===========================================================================
TEST_CASE("WP1.9 E2E: Server Live /dev/reconfigure profile_roofline & /api/snapshot Breakdown") {
    const auto toy = build_toy_muse_and_dflash2("server_roofline");

    auto devs = query_hip_device_info();
    REQUIRE(devs.ok());
    auto pref = select_preferred_hip_device(devs.value());
    REQUIRE(pref.ok());
    const int dev_id = pref.value();
    GpuArch arch = GpuArch::Unknown;
    for (const auto& d : devs.value()) {
        if (d.device_id == dev_id) {
            arch = d.arch;
            break;
        }
    }

    auto runner_res = ModelRegistry::global().create_for_gguf(toy.model_path);
    REQUIRE(runner_res.ok());
    auto runner = std::move(runner_res.value());

    auto dspec = read_dflash2_spec(toy.draft_path);
    REQUIRE(dspec.ok());
    auto dyn_est = DFlash2Drafter::estimate_required_dynamic_pool_bytes(toy.draft_path);
    REQUIRE(dyn_est.ok());

    EngineLoadConfig lcfg{};
    lcfg.model_path         = toy.model_path;
    lcfg.world              = WorldConfig::single_gpu(dev_id, arch);
    lcfg.max_ctx            = 512u;
    lcfg.kv_k_dtype         = kernels::KvDtype::F16;
    lcfg.kv_v_dtype         = kernels::KvDtype::F16;
    lcfg.enable_graphs      = true;
    lcfg.tap_layers         = dspec.value().target_layers;
    lcfg.dynamic_pool_bytes = std::max(lcfg.dynamic_pool_bytes, dyn_est.value());
    REQUIRE(runner->load(lcfg).ok());

    auto* muse = dynamic_cast<MuseGlimmerRunner*>(runner.get());
    REQUIRE(muse != nullptr);

    auto drafter = std::make_unique<DFlash2Drafter>();
    DFlash2LoadConfig dlcfg{};
    dlcfg.draft_path       = toy.draft_path;
    dlcfg.device_id        = dev_id;
    dlcfg.vram_arena       = &muse->rank_arena(0u);
    dlcfg.shared_token_embd = muse->shared_token_embd(0u);
    dlcfg.shared_lm_head   = muse->shared_lm_head(0u);
    dlcfg.lm_logit_scale   = muse->spec().logit_scale;
    dlcfg.lm_logit_softcap = muse->spec().final_logit_softcap;
    dlcfg.enable_graphs    = true;
    REQUIRE(drafter->load(dlcfg).ok());

    auto tok_res = vocab::Tokenizer::load_from_gguf_path(toy.model_path);
    REQUIRE(tok_res.ok());
    auto tmpl_res = ChatTemplateEngine::create("", "<|bos|>", "<|eos|>");
    REQUIRE(tmpl_res.ok());

    RuntimeConfigStore runtime_store;
    RuntimeConfigSnapshot rc{};
    rc.dev_reconfigure_enabled = true;
    rc.profile_roofline        = false;
    rc.default_temp            = 0.0f;
    rc.draft_n_max             = 7u;
    runtime_store.reset(rc);

    ApiKeyStore api_keys;
    SchedulerConfig scfg{};
    scfg.model_id  = "Toy-Muse-Roofline";
    scfg.num_slots = 1u;
    auto scheduler = std::make_unique<ServerScheduler>(
        scfg,
        std::move(runner),
        std::move(drafter),
        std::move(tok_res.value()),
        std::move(tmpl_res.value()),
        &runtime_store);
    scheduler->start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0;
    hcfg.http_threads = 8u;
    auto http = std::make_unique<ValinorHttpServer>(hcfg, scheduler.get(), &runtime_store, &api_keys);
    auto p_res = http->start_async();
    REQUIRE(p_res.ok());
    const int port = p_res.value();

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30, 0);

    // 1) Initially roofline profiling is disabled (zero overhead; omitted from snapshot).
    auto s0 = cli.Get("/api/snapshot");
    REQUIRE(s0 != nullptr);
    REQUIRE(s0->status == 200);
    auto j0 = nlohmann::json::parse(s0->body);
    CHECK(j0.at("engine").get<std::string>() == "valinor-native");
    CHECK_FALSE(j0.contains("roofline_profile"));

    // 2) Live-enable profile_roofline via /dev/reconfigure (zero restart!)
    auto r_on = cli.Post("/dev/reconfigure", R"({"profile_roofline": true})", "application/json");
    REQUIRE(r_on != nullptr);
    REQUIRE(r_on->status == 200);
    auto j_on = nlohmann::json::parse(r_on->body);
    CHECK(j_on.at("status").get<std::string>() == "ok");
    CHECK(j_on.at("profile_roofline").get<bool>());

    // 3) Run a live completion request so GPU/host phases execute under the roofline profiler.
    auto comp = cli.Post(
        "/v1/completions",
        R"({"model":"Toy-Muse-Roofline","prompt":"hello world","max_tokens":6,"temperature":0.0})",
        "application/json");
    REQUIRE(comp != nullptr);
    REQUIRE(comp->status == 200);

    // 4) Inspect /api/snapshot and verify live per-phase breakdown!
    auto s1 = cli.Get("/api/snapshot");
    REQUIRE(s1 != nullptr);
    REQUIRE(s1->status == 200);
    auto j1 = nlohmann::json::parse(s1->body);
    const auto& rl = j1.at("roofline_profile");
    CHECK(rl.at("enabled").get<bool>());
    CHECK(rl.at("total_ms").get<double>() > 0.0);
    CHECK(rl.at("phases").at("GEMM").at("calls").get<uint64_t>() > 0u);
    CHECK(rl.at("phases").at("Attention").at("calls").get<uint64_t>() > 0u);
    CHECK(rl.at("phases").at("Norm").at("calls").get<uint64_t>() > 0u);
    CHECK(rl.at("phases").at("Draft").at("calls").get<uint64_t>() > 0u);
    CHECK(rl.at("phases").at("Sample").at("calls").get<uint64_t>() > 0u);

    // 5) Live-disable profile_roofline cleanly (snapshot remains readable with enabled==false until reset).
    auto r_off = cli.Post("/dev/reconfigure", R"({"profile_roofline": false})", "application/json");
    REQUIRE(r_off != nullptr);
    REQUIRE(r_off->status == 200);
    CHECK_FALSE(nlohmann::json::parse(r_off->body).at("profile_roofline").get<bool>());
    auto s2 = cli.Get("/api/snapshot");
    REQUIRE(s2 != nullptr);
    REQUIRE(s2->status == 200);
    auto j2 = nlohmann::json::parse(s2->body);
    REQUIRE(j2.contains("roofline_profile"));
    CHECK_FALSE(j2.at("roofline_profile").at("enabled").get<bool>());

    // 6) reset_metrics clears captured roofline stats completely.
    auto r_rst = cli.Post("/dev/reconfigure", R"({"reset_metrics": true})", "application/json");
    REQUIRE(r_rst != nullptr);
    REQUIRE(r_rst->status == 200);
    auto s3 = cli.Get("/api/snapshot");
    REQUIRE(s3 != nullptr);
    REQUIRE(s3->status == 200);
    CHECK_FALSE(nlohmann::json::parse(s3->body).contains("roofline_profile"));

    http->stop();
    scheduler->stop();
}

// ===========================================================================
// 4. WP-B1 Tier 1 E2E: Concurrency, Pure-Prefill, Temp/Seed, PromptFormatFn & --bench-compare
// ===========================================================================
TEST_CASE("WP-B1 E2E: Tier 1 Concurrency, Pure-Prefill, Sampling, PromptFormatFn & --bench-compare Pass/Fail") {
    const auto toy          = build_toy_muse_and_dflash2("wpb1_tier1");
    const auto base_json    = toy.dir / "base.json";
    const auto faster_json  = toy.dir / "faster_base.json";
    const auto out_base     = toy.dir / "out_base.txt";
    const auto out_pass     = toy.dir / "out_pass.txt";
    const auto out_fail     = toy.dir / "out_fail.txt";

    const std::filesystem::path bin(VALINOR_ENGINE_BIN_PATH);
    REQUIRE(std::filesystem::exists(bin));

    // 1. CLI run with concurrency=2, pure-prefill, raw-prompts, temp=0.7, seed=123, no-bench-hw-cal
    const std::string cmd_base =
        quote_arg(bin) +
        " -m " + quote_arg(toy.model_path) +
        " -md " + quote_arg(toy.draft_path) +
        " --ctx 256" +
        " --bench-scale toy" +
        " --bench-prefill-lens 32,64" +
        " --bench-concurrency 2" +
        " --bench-raw-prompts" +
        " --bench-pure-prefill" +
        " --bench-temp 0.7 --bench-seed 123" +
        " --no-bench-hw-cal" +
        " --bench-json " + quote_arg(base_json) +
        " > " + quote_arg(out_base) + " 2>&1";
    const int rc_base = run_cli_cmd(cmd_base);
    REQUIRE_MESSAGE(rc_base == 0, "WP-B1 toy base run failed (rc=" << rc_base << "):\n" << read_text_file(out_base));

    auto parsed_base = parse_bench_report_json(read_text_file(base_json));
    REQUIRE_MESSAGE(parsed_base.ok(), parsed_base.status().to_string());
    const auto& br = parsed_base.value();
    CHECK(br.weight_profile == "agentic_v1");
    CHECK(br.weights.size() == 8u);
    CHECK(br.categories.size() == 8u);
    CHECK(br.pure_prefill);
    CHECK_FALSE(br.chat_template_applied);
    CHECK(br.temperature == doctest::Approx(0.7f));
    CHECK(br.seed == 123u);
    REQUIRE(br.concurrency.has_value());
    CHECK(br.concurrency->n_slots == 2u);
    CHECK(br.concurrency->steps > 0u);
    CHECK(br.concurrency->generated_tokens == br.concurrency->n_slots * br.concurrency->steps);
    CHECK(br.concurrency->aggregate_tok_s > 0.0);

    // 2. --bench-compare PASS against baseline (generous tolerance for <5ms toy jitter)
    const std::string cmd_pass =
        quote_arg(bin) +
        " -m " + quote_arg(toy.model_path) +
        " -md " + quote_arg(toy.draft_path) +
        " --ctx 256" +
        " --bench-scale toy" +
        " --bench-prefill-lens 32,64" +
        " --bench-concurrency 2" +
        " --bench-pure-prefill" +
        " --no-bench-hw-cal" +
        " --bench-compare " + quote_arg(base_json) +
        " --bench-max-regress-pct 500.0" +
        " > " + quote_arg(out_pass) + " 2>&1";
    const int rc_pass = run_cli_cmd(cmd_pass);
    const std::string pass_txt = read_text_file(out_pass);
    REQUIRE_MESSAGE(rc_pass == 0, "--bench-compare expected PASS (rc=" << rc_pass << "):\n" << pass_txt);
    CHECK(pass_txt.find("VERDICT: PASS") != std::string::npos);

    // 3. --bench-compare FAIL against synthetic 10x-faster baseline (guarantees >2% regression -> exit 1!)
    BenchReport synthetic_fast = br;
    synthetic_fast.summary.update_p50_ms         *= 0.1;
    synthetic_fast.summary.weighted_decode_tok_s *= 10.0;
    for (auto& p : synthetic_fast.prefill) {
        p.prefill_tok_s *= 10.0;
    }
    REQUIRE(save_bench_report_json(faster_json, synthetic_fast).ok());

    const std::string cmd_fail =
        quote_arg(bin) +
        " -m " + quote_arg(toy.model_path) +
        " -md " + quote_arg(toy.draft_path) +
        " --ctx 256" +
        " --bench-scale toy" +
        " --bench-prefill-lens 32,64" +
        " --bench-pure-prefill" +
        " --no-bench-hw-cal" +
        " --bench-compare " + quote_arg(faster_json) +
        " --bench-max-regress-pct 2.0" +
        " > " + quote_arg(out_fail) + " 2>&1";
    const int rc_fail = run_cli_cmd(cmd_fail);
    const std::string fail_txt = read_text_file(out_fail);
    CHECK(rc_fail != 0);
    CHECK(fail_txt.find("REGRESS") != std::string::npos);
    CHECK(fail_txt.find("VERDICT: FAIL") != std::string::npos);

    // 4. Direct C++ IModelRunner& call exercising PromptFormatFn callback vs raw_prompts toggle
    auto devs = query_hip_device_info();
    REQUIRE(devs.ok());
    auto pref = select_preferred_hip_device(devs.value());
    REQUIRE(pref.ok());
    const int dev_id = pref.value();
    GpuArch arch = GpuArch::Unknown;
    for (const auto& d : devs.value()) {
        if (d.device_id == dev_id) {
            arch = d.arch;
            break;
        }
    }
    auto runner_res = ModelRegistry::global().create_for_gguf(toy.model_path);
    REQUIRE(runner_res.ok());
    std::unique_ptr<IModelRunner> irunner = std::move(runner_res.value());
    EngineLoadConfig lcfg{};
    lcfg.model_path         = toy.model_path;
    lcfg.world              = WorldConfig::single_gpu(dev_id, arch);
    lcfg.max_ctx            = 256u;
    lcfg.max_parallel_slots = 2u;
    lcfg.enable_graphs      = true;
    REQUIRE(irunner->load(lcfg).ok());

    auto tok_res = vocab::Tokenizer::load_from_gguf_path(toy.model_path);
    REQUIRE(tok_res.ok());

    uint32_t format_calls = 0u;
    uint32_t max_chat_msgs = 0u;
    BenchConfig bcfg{};
    bcfg.scale             = BenchScale::Toy;
    bcfg.prefill_lengths   = {32u};
    bcfg.concurrency       = 2u;
    bcfg.concurrency_steps = 4u;
    bcfg.auto_hw_cal       = false;
    bcfg.raw_prompts       = false;
    bcfg.conversation_formatter = [&](std::string_view cat, const std::vector<BenchChatMessage>& msgs) -> std::string {
        ++format_calls;
        if (cat == "chat") {
            max_chat_msgs = std::max<uint32_t>(max_chat_msgs, static_cast<uint32_t>(msgs.size()));
        }
        std::string out;
        for (const auto& m : msgs) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        out += "<|im_start|>assistant\n";
        return out;
    };
    auto r1 = run_benchmark(*irunner, &tok_res.value(), bcfg);
    REQUIRE_MESSAGE(r1.ok(), r1.status().to_string());
    // ADR-0012 Rev 2: chat runs 4 turns + 7 single-turn categories = 11 formatted prompts; Turn 4 has 7 messages (4 user + 3 assistant)
    CHECK(format_calls == 11u);
    CHECK(max_chat_msgs == 7u);
    CHECK(r1.value().weight_profile == "agentic_v1");
    CHECK(r1.value().weights.size() == 8u);
    REQUIRE(r1.value().categories.size() == 8u);
    CHECK(r1.value().categories[0].category == "chat");
    CHECK(r1.value().categories[0].turns == 4u);
    CHECK(r1.value().categories[0].warm_ttft_ms > 0.0);
    CHECK(r1.value().chat_template_applied);
    REQUIRE(r1.value().concurrency.has_value());
    CHECK(r1.value().concurrency->n_slots == 2u);
    CHECK(r1.value().concurrency->generated_tokens == 8u);

    // Setting legacy_weights=true runs exact 6-category single-turn legacy_bb6 corpus & weights
    format_calls        = 0u;
    bcfg.legacy_weights = true;
    bcfg.concurrency    = 0u;
    auto r_leg = run_benchmark(*irunner, &tok_res.value(), bcfg);
    REQUIRE_MESSAGE(r_leg.ok(), r_leg.status().to_string());
    CHECK(format_calls == 6u);
    CHECK(r_leg.value().weight_profile == "legacy_bb6");
    CHECK(r_leg.value().weights.size() == 6u);
    CHECK(r_leg.value().categories.size() == 6u);
    CHECK(r_leg.value().categories[0].turns == 1u);
    CHECK_FALSE(compare_bench_reports(r_leg.value(), r1.value(), 2.0).passed);

    // Setting raw_prompts=true skips formatters completely
    format_calls        = 0u;
    bcfg.legacy_weights = false;
    bcfg.raw_prompts    = true;
    bcfg.concurrency    = 0u;
    auto r2 = run_benchmark(*irunner, &tok_res.value(), bcfg);
    REQUIRE_MESSAGE(r2.ok(), r2.status().to_string());
    CHECK(format_calls == 0u);
    CHECK_FALSE(r2.value().chat_template_applied);
    CHECK_FALSE(r2.value().concurrency.has_value());
}
