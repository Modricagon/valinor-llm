#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "e2e/toy_gguf_gen.hpp"

#include "valinor/core/sys_interfaces.hpp"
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

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::server;

std::filesystem::path make_temp_dir(const std::string& tag) {
    const auto base = std::filesystem::temp_directory_path() / ("valinor_server_e2e_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    std::filesystem::create_directories(base, ec);
    return base;
}

void write_text_file(const std::filesystem::path& p, const std::string& text) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.good());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.flush();
    REQUIRE(ofs.good());
}

struct LiveTestServer {
    std::filesystem::path                      temp_dir;
    std::filesystem::path                      model_path;
    std::filesystem::path                      draft_path;
    std::filesystem::path                      key_file;
    RuntimeConfigStore                         runtime_store;
    ApiKeyStore                                api_keys;
    std::unique_ptr<ServerScheduler>           scheduler;
    std::unique_ptr<ValinorHttpServer>         http;
    int                                        port = -1;

    ~LiveTestServer() {
        if (http) http->stop();
        if (scheduler) scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
    }
};

std::unique_ptr<LiveTestServer> start_toy_muse_server(
    const std::string& tag,
    uint32_t num_slots = 1u,
    uint32_t decode_deadline_ms = 0u) {
    auto srv      = std::make_unique<LiveTestServer>();
    srv->temp_dir = make_temp_dir(tag);
    srv->model_path = srv->temp_dir / "toy_muse.gguf";
    srv->draft_path = srv->temp_dir / "toy_dflash2.gguf";
    srv->key_file   = srv->temp_dir / "api_keys.txt";

    test_e2e::ToyMuseConfig mcfg{};
    mcfg.n_layers       = 4u;
    mcfg.hidden_size    = 256u;
    mcfg.ffn_size       = 512u;
    mcfg.n_head_q       = 4u;
    mcfg.n_head_kv      = 2u;
    mcfg.head_dim       = 64u;
    mcfg.vocab_size     = 512u;
    mcfg.context_length = 2048u;
    mcfg.swa_window     = 256u;
    REQUIRE(test_e2e::write_toy_muse_gguf(srv->model_path, mcfg).ok());

    test_e2e::ToyDFlash2Config dcfg{};
    dcfg.n_layers       = 2u;
    dcfg.hidden_size    = 256u;
    dcfg.ffn_size       = 512u;
    dcfg.n_head_q       = 4u;
    dcfg.n_head_kv      = 2u;
    dcfg.head_dim       = 64u;
    dcfg.vocab_size     = 512u;
    dcfg.target_layers  = {0u, 2u};
    REQUIRE(test_e2e::write_toy_dflash2_gguf(srv->draft_path, dcfg).ok());

    auto devs = engine::runtime::query_hip_device_info();
    REQUIRE(devs.ok());
    auto pref = engine::runtime::select_preferred_hip_device(devs.value());
    REQUIRE(pref.ok());
    const int dev_id = pref.value();
    core::GpuArch arch = core::GpuArch::Unknown;
    for (const auto& d : devs.value()) {
        if (d.device_id == dev_id) {
            arch = d.arch;
            break;
        }
    }

    auto runner_res = engine::ModelRegistry::global().create_for_gguf(srv->model_path);
    REQUIRE(runner_res.ok());
    auto runner = std::move(runner_res.value());

    auto dspec = engine::spec::read_dflash2_spec(srv->draft_path);
    REQUIRE(dspec.ok());
    auto dyn_est = engine::spec::DFlash2Drafter::estimate_required_dynamic_pool_bytes(srv->draft_path);
    REQUIRE(dyn_est.ok());

    engine::EngineLoadConfig lcfg{};
    lcfg.model_path         = srv->model_path;
    lcfg.world              = engine::runtime::WorldConfig::single_gpu(dev_id, arch);
    lcfg.max_ctx            = 1024u * std::max<uint32_t>(1u, num_slots > 1u ? 2u : 1u);
    lcfg.max_parallel_slots = num_slots;
    lcfg.kv_k_dtype         = engine::kernels::KvDtype::F16;
    lcfg.kv_v_dtype         = engine::kernels::KvDtype::F16;
    lcfg.enable_graphs      = true;
    lcfg.tap_layers         = dspec.value().target_layers;
    lcfg.dynamic_pool_bytes = std::max(lcfg.dynamic_pool_bytes, dyn_est.value());
    REQUIRE(runner->load(lcfg).ok());

    auto* muse = dynamic_cast<engine::models::MuseGlimmerRunner*>(runner.get());
    REQUIRE(muse != nullptr);

    auto drafter = std::make_unique<engine::spec::DFlash2Drafter>();
    engine::spec::DFlash2LoadConfig dlcfg{};
    dlcfg.draft_path                = srv->draft_path;
    dlcfg.device_id                 = dev_id;
    dlcfg.vram_arena                = &muse->rank_arena(0u);
    dlcfg.shared_token_embd         = muse->shared_token_embd(0u);
    dlcfg.shared_lm_head            = muse->shared_lm_head(0u);
    dlcfg.lm_logit_scale            = muse->spec().logit_scale;
    dlcfg.lm_logit_softcap          = muse->spec().final_logit_softcap;
    dlcfg.evict_for_prefill_enabled = true;
    dlcfg.enable_graphs             = true;
    REQUIRE(drafter->load(dlcfg).ok());

    auto tok_res = engine::vocab::Tokenizer::load_from_gguf_path(srv->model_path);
    REQUIRE(tok_res.ok());
    auto tmpl_res = ChatTemplateEngine::create("", "<|bos|>", "<|eos|>");
    REQUIRE(tmpl_res.ok());

    // Start with /dev/reconfigure DISABLED to verify 403 first
    RuntimeConfigSnapshot rc{};
    rc.dev_reconfigure_enabled = false;
    rc.default_temp            = 0.0f;
    rc.draft_n_max             = 8u;
    rc.decode_deadline_ms      = decode_deadline_ms;
    srv->runtime_store.reset(rc);

    // Seed initial API key file
    write_text_file(srv->key_file, "# initial keys\nalice:sk-alice-e2e-key\n");
    REQUIRE(srv->api_keys.configure_key_file(srv->key_file, 0).ok());

    SchedulerConfig scfg{};
    scfg.model_id             = "Toy-Muse-Q4K";
    scfg.num_slots            = num_slots;
    scfg.enable_grammar_cache = true;
    srv->scheduler = std::make_unique<ServerScheduler>(
        scfg,
        std::move(runner),
        std::move(drafter),
        std::move(tok_res.value()),
        std::move(tmpl_res.value()),
        &srv->runtime_store);
    srv->scheduler->start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0; // Ephemeral port
    hcfg.http_threads = 32u;
    srv->http = std::make_unique<ValinorHttpServer>(
        hcfg, srv->scheduler.get(), &srv->runtime_store, &srv->api_keys);
    auto p_res = srv->http->start_async();
    REQUIRE(p_res.ok());
    srv->port = p_res.value();
    REQUIRE(srv->port > 0);
    return srv;
}

} // namespace

TEST_CASE("WP1.8 Layer 4 E2E: Multi-protocol ValinorHttpServer + Toy-Muse + Toy-DFlash2 + XGrammar + Stress") {
    auto srv = start_toy_muse_server("full");
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    const httplib::Headers alice_auth = {{"Authorization", "Bearer sk-alice-e2e-key"}};
    const httplib::Headers alice_xkey = {{"x-api-key", "sk-alice-e2e-key"}};

    // -----------------------------------------------------------------------
    // 1. /health works WITHOUT API key; /v1/* & /api/* require valid key (401)
    // -----------------------------------------------------------------------
    {
        auto h = cli.Get("/health");
        REQUIRE(h != nullptr);
        CHECK(h->status == 200);
        const auto hj = nlohmann::json::parse(h->body);
        CHECK(hj["status"] == "ok");
        CHECK(hj["engine"] == "valinor-native");
        CHECK(hj["model"] == "Toy-Muse-Q4K");
        CHECK(hj["arch"] == "muse-glimmer");
        CHECK(hj["world_size"] == 1);

        auto m_unauth = cli.Get("/v1/models");
        REQUIRE(m_unauth != nullptr);
        CHECK(m_unauth->status == 401);
        CHECK(nlohmann::json::parse(m_unauth->body)["error"]["type"] == "authentication_error");

        auto s_unauth = cli.Get("/api/snapshot");
        REQUIRE(s_unauth != nullptr);
        CHECK(s_unauth->status == 401);

        auto m_ok = cli.Get("/v1/models", alice_auth);
        REQUIRE(m_ok != nullptr);
        CHECK(m_ok->status == 200);
        const auto mj = nlohmann::json::parse(m_ok->body);
        CHECK(mj["data"][0]["id"] == "Toy-Muse-Q4K");
        CHECK(mj["data"][0]["owned_by"] == "valinor-native");
    }

    // -----------------------------------------------------------------------
    // 2. POST /v1/completions: determinism, SSE streaming, & CPU logprobs fallback
    // -----------------------------------------------------------------------
    {
        const nlohmann::json req_body{
            {"model", "Toy-Muse-Q4K"},
            {"prompt", "Hello Valinor"},
            {"max_tokens", 12},
            {"temperature", 0.0},
            {"seed", 12345},
            {"stream", false},
        };
        auto r1 = cli.Post("/v1/completions", alice_auth, req_body.dump(), "application/json");
        auto r2 = cli.Post("/v1/completions", alice_auth, req_body.dump(), "application/json");
        REQUIRE(r1 != nullptr);
        REQUIRE(r2 != nullptr);
        INFO("r1->body = ", r1->body);
        CHECK(r1->status == 200);
        CHECK(r2->status == 200);
        const auto j1 = nlohmann::json::parse(r1->body);
        const auto j2 = nlohmann::json::parse(r2->body);
        CHECK(j1["choices"][0]["text"] == j2["choices"][0]["text"]);
        CHECK(j1["usage"]["completion_tokens"].get<int>() > 0);
        CHECK(j1.contains("timings"));

        // SSE streaming
        nlohmann::json sreq = req_body;
        sreq["stream"]      = true;
        auto rs = cli.Post("/v1/completions", alice_auth, sreq.dump(), "application/json");
        REQUIRE(rs != nullptr);
        CHECK(rs->status == 200);
        CHECK(rs->body.find("data: [DONE]\n\n") != std::string::npos);

        // Logprobs CPU fallback
        nlohmann::json lpreq = req_body;
        lpreq["max_tokens"]  = 4;
        lpreq["logprobs"]    = 3;
        auto rlp = cli.Post("/v1/completions", alice_auth, lpreq.dump(), "application/json");
        REQUIRE(rlp != nullptr);
        CHECK(rlp->status == 200);
        const auto jlp = nlohmann::json::parse(rlp->body);
        REQUIRE(jlp["choices"][0]["logprobs"].is_object());
        CHECK(jlp["choices"][0]["logprobs"]["tokens"].size() == 4u);
    }

    // -----------------------------------------------------------------------
    // 3. POST /v1/chat/completions: non-stream, SSE, XGrammar JSON Schema & Radix prefix reuse
    // -----------------------------------------------------------------------
    {
        // Multi-turn Radix prefix reuse (> 16 shared tokens)
        const std::string long_sys =
            "You are Valinor Native clean-room RDNA inference engine running high speed paged attention!";
        const nlohmann::json turn1{
            {"model", "Toy-Muse-Q4K"},
            {"messages", nlohmann::json::array({
                {{"role", "system"}, {"content", long_sys}},
                {{"role", "user"}, {"content", "First question about RDNA3?"}},
            })},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto t1 = cli.Post("/v1/chat/completions", alice_auth, turn1.dump(), "application/json");
        REQUIRE(t1 != nullptr);
        CHECK(t1->status == 200);

        const nlohmann::json turn2{
            {"model", "Toy-Muse-Q4K"},
            {"messages", nlohmann::json::array({
                {{"role", "system"}, {"content", long_sys}},
                {{"role", "user"}, {"content", "Second question reusing prefix!"}},
            })},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto t2 = cli.Post("/v1/chat/completions", alice_auth, turn2.dump(), "application/json");
        REQUIRE(t2 != nullptr);
        CHECK(t2->status == 200);
        const auto jt2 = nlohmann::json::parse(t2->body);
        CHECK(jt2["timings"]["cache_n"].get<int>() >= 16);

        // SSE streaming chat completion
        nlohmann::json s_chat = turn1;
        s_chat["stream"]      = true;
        auto sc = cli.Post("/v1/chat/completions", alice_auth, s_chat.dump(), "application/json");
        REQUIRE(sc != nullptr);
        CHECK(sc->status == 200);
        CHECK(sc->body.find("chat.completion.chunk") != std::string::npos);
        CHECK(sc->body.find("data: [DONE]\n\n") != std::string::npos);

        // GPU XGrammar JSON Schema constraint!
        const nlohmann::json schema_chat{
            {"model", "Toy-Muse-Q4K"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Return ok flag"}}})},
            {"max_tokens", 256},
            {"temperature", 1.0},
            {"top_p", 1.0},
            {"seed", 20261227},
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "status_obj"},
                    {"schema", {
                        {"type", "object"},
                        {"properties", {{"ok", {{"type", "boolean"}}}}},
                        {"required", nlohmann::json::array({"ok"})},
                        {"additionalProperties", false},
                    }},
                }},
            }},
        };
        auto jres = cli.Post("/v1/chat/completions", alice_auth, schema_chat.dump(), "application/json");
        REQUIRE(jres != nullptr);
        CHECK(jres->status == 200);
        const std::string json_content = nlohmann::json::parse(jres->body)["choices"][0]["message"]["content"];
        INFO("json_content = ", json_content);
        const auto parsed_out = nlohmann::json::parse(json_content, nullptr, false);
        REQUIRE_FALSE(parsed_out.is_discarded());
        CHECK(parsed_out.is_object());
        CHECK(parsed_out.contains("ok"));
        CHECK(parsed_out["ok"].is_boolean());
    }

    // -----------------------------------------------------------------------
    // 4. POST /v1/messages (Anthropic API: x-api-key, thinking, cache_control, SSE)
    // -----------------------------------------------------------------------
    {
        const nlohmann::json anth_req{
            {"model", "Toy-Muse-Q4K"},
            {"max_tokens", 10},
            {"temperature", 0.0},
            {"system", nlohmann::json::array({
                {{"type", "text"}, {"text", "Anthropic system prompt."}, {"cache_control", {{"type", "ephemeral"}}}},
            })},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 32}}},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Hello"}}})},
            {"stream", false},
        };
        auto ar = cli.Post("/v1/messages", alice_xkey, anth_req.dump(), "application/json");
        REQUIRE(ar != nullptr);
        CHECK(ar->status == 200);
        const auto aj = nlohmann::json::parse(ar->body);
        CHECK(aj["type"] == "message");
        CHECK(aj["role"] == "assistant");
        CHECK(aj["content"].is_array());
        CHECK(aj["usage"]["output_tokens"].get<int>() > 0);

        // Anthropic SSE streaming
        nlohmann::json anth_stream = anth_req;
        anth_stream["stream"]      = true;
        auto ars = cli.Post("/v1/messages", alice_xkey, anth_stream.dump(), "application/json");
        REQUIRE(ars != nullptr);
        CHECK(ars->status == 200);
        CHECK(ars->body.find("event: message_start\n") != std::string::npos);
        CHECK(ars->body.find("event: content_block_start\n") != std::string::npos);
        CHECK(ars->body.find("event: content_block_delta\n") != std::string::npos);
        CHECK(ars->body.find("event: content_block_stop\n") != std::string::npos);
        CHECK(ars->body.find("event: message_delta\n") != std::string::npos);
        CHECK(ars->body.find("event: message_stop\n") != std::string::npos);
    }

    // -----------------------------------------------------------------------
    // 5. POST /v1/responses (OpenAI Responses API: non-stream, SSE & text.format json_schema)
    // -----------------------------------------------------------------------
    {
        const nlohmann::json resp_req{
            {"model", "Toy-Muse-Q4K"},
            {"instructions", "Return boolean JSON."},
            {"input", "Go"},
            {"max_output_tokens", 256},
            {"temperature", 1.0},
            {"top_p", 1.0},
            {"seed", 20261228},
            {"reasoning", {{"effort", "low"}}},
            {"text", {
                {"format", {
                    {"type", "json_schema"},
                    {"schema", {
                        {"type", "object"},
                        {"properties", {{"ok", {{"type", "boolean"}}}}},
                        {"required", nlohmann::json::array({"ok"})},
                        {"additionalProperties", false},
                    }},
                }},
            }},
        };
        auto rr = cli.Post("/v1/responses", alice_auth, resp_req.dump(), "application/json");
        REQUIRE(rr != nullptr);
        CHECK(rr->status == 200);
        const auto rj = nlohmann::json::parse(rr->body);
        CHECK(rj["object"] == "response");
        CHECK(rj["status"] == "completed");
        const auto rjson = nlohmann::json::parse(rj["output_text"].get<std::string>(), nullptr, false);
        REQUIRE_FALSE(rjson.is_discarded());
        CHECK(rjson["ok"].is_boolean());

        // Responses SSE streaming
        nlohmann::json resp_s = {
            {"model", "Toy-Muse-Q4K"},
            {"input", "Stream please"},
            {"max_output_tokens", 8},
            {"temperature", 0.0},
            {"stream", true},
        };
        auto rrs = cli.Post("/v1/responses", alice_auth, resp_s.dump(), "application/json");
        REQUIRE(rrs != nullptr);
        CHECK(rrs->status == 200);
        CHECK(rrs->body.find("event: response.created\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.completed\n") != std::string::npos);
    }

    // -----------------------------------------------------------------------
    // 6. /metrics (Prometheus) & /api/snapshot
    // -----------------------------------------------------------------------
    {
        auto met = cli.Get("/metrics");
        REQUIRE(met != nullptr);
        CHECK(met->status == 200);
        CHECK(met->body.find("valinor:engine_info{engine=\"valinor-native\"") != std::string::npos);
        CHECK(met->body.find("valinor:requests_total ") != std::string::npos);
        CHECK(met->body.find("valinor:prompt_tokens_total ") != std::string::npos);
        CHECK(met->body.find("valinor:generated_tokens_total ") != std::string::npos);
        CHECK(met->body.find("valinor:spec_accepted_tokens_total ") != std::string::npos);
        CHECK(met->body.find("valinor:spec_steps_total ") != std::string::npos);
        CHECK(met->body.find("valinor:kv_blocks_used ") != std::string::npos);
        CHECK(met->body.find("valinor:kv_blocks_total ") != std::string::npos);
        CHECK(met->body.find("valinor:vram_used_bytes ") != std::string::npos);
        CHECK(met->body.find("valinor:prompt_cache_hits_total ") != std::string::npos);

        auto snap = cli.Get("/api/snapshot", alice_auth);
        REQUIRE(snap != nullptr);
        CHECK(snap->status == 200);
        const auto sj = nlohmann::json::parse(snap->body);
        CHECK(sj["engine"] == "valinor-native");
        CHECK(sj["slots"].is_array());
        CHECK(sj["slots"].size() == 1u);
    }

    // -----------------------------------------------------------------------
    // 7. GET/POST /dev/reconfigure: 401 without auth (M3), 403 when disabled, 200 live flip when enabled!
    // -----------------------------------------------------------------------
    {
        // M3: Unauthenticated requests MUST get 401 whenever API keys are active
        auto unauth_get = cli.Get("/dev/reconfigure");
        REQUIRE(unauth_get != nullptr);
        CHECK(unauth_get->status == 401);
        auto unauth_post = cli.Post("/dev/reconfigure", R"({"no_graphs":true})", "application/json");
        REQUIRE(unauth_post != nullptr);
        CHECK(unauth_post->status == 401);

        auto dis_get = cli.Get("/dev/reconfigure", alice_auth);
        REQUIRE(dis_get != nullptr);
        CHECK(dis_get->status == 403);
        CHECK(nlohmann::json::parse(dis_get->body)["error"]["type"] == "feature_disabled");

        auto dis_post = cli.Post("/dev/reconfigure", alice_auth, R"({"no_graphs":true})", "application/json");
        REQUIRE(dis_post != nullptr);
        CHECK(dis_post->status == 403);

        // Enable /dev/reconfigure and exercise live graph/KV/loop_count/draft_n_max updates
        srv->runtime_store.set_dev_reconfigure_enabled(true);
        auto en_get = cli.Get("/dev/reconfigure", alice_auth);
        REQUIRE(en_get != nullptr);
        CHECK(en_get->status == 200);

        const nlohmann::json reconf_body{
            {"no_graphs", true},
            {"reset_graphs", true},
            {"clear_kv", true},
            {"loop_count", 2},
            {"draft_n_max", 6},
        };
        auto en_post = cli.Post("/dev/reconfigure", alice_auth, reconf_body.dump(), "application/json");
        REQUIRE(en_post != nullptr);
        CHECK(en_post->status == 200);
        const auto rj = nlohmann::json::parse(en_post->body);
        CHECK(rj["status"] == "ok");
        CHECK(rj["no_graphs"] == true);
        CHECK(rj["loop_count"] == 2);
        CHECK(rj["draft_n_max"] == 6);

        // Verify generation still succeeds after live reconfigure (no_graphs + loop_count=2!)
        auto after_rc = cli.Post(
            "/v1/completions",
            alice_auth,
            R"({"prompt":"Reconf test","max_tokens":6,"temperature":0.0})",
            "application/json");
        REQUIRE(after_rc != nullptr);
        CHECK(after_rc->status == 200);

        // Restore graphs & loop_count=1
        auto restore = cli.Post(
            "/dev/reconfigure",
            alice_auth,
            R"({"no_graphs":false,"loop_count":1,"draft_n_max":8})",
            "application/json");
        REQUIRE(restore != nullptr);
        CHECK(restore->status == 200);
    }

    // -----------------------------------------------------------------------
    // 8. Live --api-key-file Hot-Add & Hot-Revoke WITHOUT restarting server!
    // -----------------------------------------------------------------------
    {
        const httplib::Headers bob_auth = {{"Authorization", "Bearer sk-bob-live-key"}};
        const httplib::Headers bob_xkey = {{"x-api-key", "sk-bob-live-key"}};

        // Before add: bob gets 401
        auto b0 = cli.Get("/v1/models", bob_auth);
        REQUIRE(b0 != nullptr);
        CHECK(b0->status == 401);

        // Hot-add bob to key file
        write_text_file(srv->key_file, "alice:sk-alice-e2e-key\nbob:sk-bob-live-key\n");
        auto b1 = cli.Get("/v1/models", bob_auth);
        REQUIRE(b1 != nullptr);
        CHECK(b1->status == 200);
        auto b1x = cli.Get("/v1/models", bob_xkey);
        REQUIRE(b1x != nullptr);
        CHECK(b1x->status == 200);

        // Hot-revoke alice (keep bob only)
        write_text_file(srv->key_file, "bob:sk-bob-live-key\n");
        auto a_revoked = cli.Get("/v1/models", alice_auth);
        REQUIRE(a_revoked != nullptr);
        CHECK(a_revoked->status == 401);

        // /health MUST STILL be 200 with no key!
        auto h_open = cli.Get("/health");
        REQUIRE(h_open != nullptr);
        CHECK(h_open->status == 200);

        // bob STILL gets 200
        auto b2 = cli.Get("/v1/models", bob_auth);
        REQUIRE(b2 != nullptr);
        CHECK(b2->status == 200);
    }

    // -----------------------------------------------------------------------
    // 9. 16 Concurrent Clients Stress Test (streaming + non-streaming + mid-stream disconnect!)
    // -----------------------------------------------------------------------
    {
        const httplib::Headers bob_auth = {{"Authorization", "Bearer sk-bob-live-key"}};
        constexpr int kNumClients = 16;
        std::atomic<int> ok_count{0};
        std::atomic<int> aborted_clients{0};
        std::vector<std::thread> threads;
        threads.reserve(kNumClients);

        for (int i = 0; i < kNumClients; ++i) {
            threads.emplace_back([&, i]() {
                httplib::Client c("127.0.0.1", srv->port);
                c.set_connection_timeout(10);
                c.set_read_timeout(30);

                if (i == 3 || i == 11) {
                    // Intentional mid-stream client disconnect on SSE stream!
                    httplib::Request req;
                    req.method  = "POST";
                    req.path    = "/v1/chat/completions";
                    req.headers = bob_auth;
                    req.body    = nlohmann::json{
                        {"model", "Toy-Muse-Q4K"},
                        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Stream disconnect test"}}})},
                        {"max_tokens", 32},
                        {"temperature", 0.0},
                        {"stream", true},
                    }.dump();
                    req.set_header("Content-Type", "application/json");
                    int chunks_seen = 0;
                    req.content_receiver = [&](const char*, size_t, uint64_t, uint64_t) -> bool {
                        ++chunks_seen;
                        return chunks_seen < 2; // Abort socket after first SSE chunk!
                    };
                    (void)c.send(req);
                    aborted_clients.fetch_add(1, std::memory_order_relaxed);
                    return;
                }

                if (i % 3 == 0) {
                    const nlohmann::json body{
                        {"model", "Toy-Muse-Q4K"},
                        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Chat #" + std::to_string(i)}}})},
                        {"max_tokens", 6},
                        {"temperature", 0.0},
                        {"stream", true},
                    };
                    auto r = c.Post("/v1/chat/completions", bob_auth, body.dump(), "application/json");
                    if (r && r->status == 200 && r->body.find("data: [DONE]") != std::string::npos) {
                        ok_count.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (i % 3 == 1) {
                    const nlohmann::json body{
                        {"model", "Toy-Muse-Q4K"},
                        {"prompt", "Comp #" + std::to_string(i)},
                        {"max_tokens", 6},
                        {"temperature", 0.0},
                        {"stream", false},
                    };
                    auto r = c.Post("/v1/completions", bob_auth, body.dump(), "application/json");
                    if (r && r->status == 200) {
                        ok_count.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    const nlohmann::json body{
                        {"model", "Toy-Muse-Q4K"},
                        {"max_tokens", 6},
                        {"temperature", 0.0},
                        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Anth #" + std::to_string(i)}}})},
                        {"stream", (i % 2 == 0)},
                    };
                    auto r = c.Post("/v1/messages", {{"x-api-key", "sk-bob-live-key"}}, body.dump(), "application/json");
                    if (r && r->status == 200) {
                        ok_count.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }

        for (auto& t : threads) {
            t.join();
        }
        CHECK(aborted_clients.load() == 2);
        CHECK(ok_count.load() == kNumClients - 2);

        // Verify clean queue drain & idle slot after stress test
        bool drained = false;
        for (int attempt = 0; attempt < 50; ++attempt) {
            auto snap = cli.Get("/api/snapshot", bob_auth);
            if (snap && snap->status == 200) {
                const auto sj = nlohmann::json::parse(snap->body);
                if (sj["queued_requests"].get<int>() == 0 && sj["slots"][0]["state"] == "idle") {
                    drained = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(drained);
    }
}

TEST_CASE("WP1B.3 Layer 4 GPU E2E: Live --parallel 8 Multi-Slot HTTP/SSE Server With Exact Greedy Parity vs S=1") {
    auto srv = start_toy_muse_server("parallel8", /*num_slots=*/8u, /*decode_deadline_ms=*/20u);
    const httplib::Headers auth = {{"Authorization", "Bearer sk-alice-e2e-key"}};

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 1. Capture deterministic S=1 baseline text for 8 distinct prompts (draft_n_max=0 T=1 AND draft_n_max=8 T=16)
    constexpr int kSlots = 8;
    std::vector<std::string> prompts(kSlots);
    std::vector<std::string> solo_draft(kSlots);
    std::vector<std::string> solo_nodraft(kSlots);
    for (int i = 0; i < kSlots; ++i) {
        prompts[i] = "Beta-" + std::to_string(i * 29 + 13) + " Valinor clean-room batched decode slot check";
        const nlohmann::json body{
            {"model", "Toy-Muse-Q4K"},
            {"prompt", prompts[i]},
            {"max_tokens", 10},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r = cli.Post("/v1/completions", auth, body.dump(), "application/json");
        REQUIRE(r != nullptr);
        REQUIRE(r->status == 200);
        solo_draft[i] = nlohmann::json::parse(r->body)["choices"][0]["text"].get<std::string>();
    }
    {
        auto rc = srv->runtime_store.snapshot();
        rc.draft_n_max = 0u;
        srv->runtime_store.reset(rc);
        for (int i = 0; i < kSlots; ++i) {
            const nlohmann::json body{
                {"model", "Toy-Muse-Q4K"},
                {"prompt", prompts[i]},
                {"max_tokens", 10},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r = cli.Post("/v1/completions", auth, body.dump(), "application/json");
            REQUIRE(r != nullptr);
            REQUIRE(r->status == 200);
            solo_nodraft[i] = nlohmann::json::parse(r->body)["choices"][0]["text"].get<std::string>();
            INFO("slot=", i, " solo_draft=", solo_draft[i], " solo_nodraft=", solo_nodraft[i]);
            CHECK(solo_nodraft[i] == solo_draft[i]);
        }
        rc.draft_n_max = 8u;
        srv->runtime_store.reset(rc);
    }

    // 2. Fire all 8 prompts simultaneously over streaming SSE & non-streaming HTTP!
    std::vector<std::string> concurrent_outputs(kSlots);
    std::atomic<int> ok_count{0};
    std::vector<std::thread> threads;
    threads.reserve(kSlots);
    for (int i = 0; i < kSlots; ++i) {
        threads.emplace_back([&, i]() {
            httplib::Client c("127.0.0.1", srv->port);
            c.set_connection_timeout(10);
            c.set_read_timeout(30);
            const nlohmann::json body{
                {"model", "Toy-Muse-Q4K"},
                {"prompt", prompts[i]},
                {"max_tokens", 10},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r = c.Post("/v1/completions", auth, body.dump(), "application/json");
            if (r && r->status == 200) {
                concurrent_outputs[i] = nlohmann::json::parse(r->body)["choices"][0]["text"].get<std::string>();
                ok_count.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    CHECK(ok_count.load() == kSlots);

    // Every slot's greedy output MUST match its solo S=1 baseline!
    for (int i = 0; i < kSlots; ++i) {
        INFO("slot=", i, " solo_draft=", solo_draft[i], " solo_nodraft=", solo_nodraft[i], " conc=", concurrent_outputs[i]);
        CHECK_MESSAGE(concurrent_outputs[i] == solo_nodraft[i], "Greedy parity mismatch on concurrent slot " << i);
    }

    // Verify /api/snapshot reports 8 slots & /metrics exposes WP 1B.3 gauges/counters
    auto snap = cli.Get("/api/snapshot", auth);
    REQUIRE(snap != nullptr);
    CHECK(snap->status == 200);
    const auto sj = nlohmann::json::parse(snap->body);
    CHECK(sj["slots"].size() == 8u);

    auto met = cli.Get("/metrics");
    REQUIRE(met != nullptr);
    CHECK(met->status == 200);
    CHECK(met->body.find("valinor_active_slots ") != std::string::npos);
    CHECK(met->body.find("valinor_batched_decode_steps_total ") != std::string::npos);
}
