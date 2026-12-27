#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "server/mock_runner.hpp"

#include "valinor/core/sys_interfaces.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/http_server.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::server;
using namespace valinor::test_server;

std::filesystem::path make_temp_dir(const std::string& tag) {
    const auto base = std::filesystem::temp_directory_path() / ("valinor_server_cpu_" + tag);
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

// Parse all JSON objects from SSE `data: {...}` lines (ignoring `[DONE]`)
std::vector<nlohmann::json> parse_sse_json_frames(const std::string& body) {
    std::vector<nlohmann::json> frames;
    size_t pos = 0u;
    while (pos < body.size()) {
        size_t nl = body.find('\n', pos);
        if (nl == std::string::npos) {
            nl = body.size();
        }
        std::string line = body.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        pos = (nl < body.size()) ? (nl + 1u) : body.size();
        if (line.rfind("data: ", 0u) == 0u) {
            const std::string payload = line.substr(6u);
            if (payload == "[DONE]") {
                continue;
            }
            auto j = nlohmann::json::parse(payload, nullptr, false);
            if (!j.is_discarded()) {
                frames.push_back(std::move(j));
            }
        }
    }
    return frames;
}

struct CpuTestServer {
    std::filesystem::path              temp_dir;
    std::filesystem::path              key_file;
    RuntimeConfigStore                 runtime_store;
    ApiKeyStore                        api_keys;
    MockModelRunner*                   runner_raw  = nullptr;
    MockDrafter*                       drafter_raw = nullptr;
    std::unique_ptr<ServerScheduler>   scheduler;
    std::unique_ptr<ValinorHttpServer> http;
    int                                port = -1;

    ~CpuTestServer() {
        if (http) http->stop();
        if (scheduler) scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
    }
};

std::unique_ptr<CpuTestServer> start_cpu_server(
    const std::string& tag,
    bool attach_drafter = false,
    bool enable_grammar = true,
    const std::string& initial_key_file_content =
        "# Valinor Managed API Keys (open access - authentication disabled)\n") {
    auto srv      = std::make_unique<CpuTestServer>();
    srv->temp_dir = make_temp_dir(tag);
    srv->key_file = srv->temp_dir / "api-keys.active.txt";
    write_text_file(srv->key_file, initial_key_file_content);
    REQUIRE(srv->api_keys.configure_key_file(srv->key_file, 0).ok());

    auto tok = make_cpu_server_tokenizer();
    const uint32_t vocab_sz = static_cast<uint32_t>(tok.vocab_size());
    const int32_t  eos_id   = tok.eos_token_id();

    auto runner = std::make_unique<MockModelRunner>(vocab_sz, 2048u, eos_id);
    srv->runner_raw = runner.get();

    std::unique_ptr<engine::IDrafter> drafter;
    if (attach_drafter) {
        auto md = std::make_unique<MockDrafter>();
        srv->drafter_raw = md.get();
        drafter          = std::move(md);
    }

    auto tmpl_res = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
    REQUIRE(tmpl_res.ok());

    RuntimeConfigSnapshot rc{};
    rc.dev_reconfigure_enabled = false;
    rc.default_temp            = 0.0f;
    rc.draft_n_max             = 8u;
    srv->runtime_store.reset(rc);

    SchedulerConfig scfg{};
    scfg.model_id             = "Mock-Muse-CPU";
    scfg.num_slots            = 1u;
    scfg.enable_grammar_cache = enable_grammar;
    scfg.auto_detect_parser   = false;
    scfg.forced_parser_format = ParserFormat::MuseAtem;

    srv->scheduler = std::make_unique<ServerScheduler>(
        scfg,
        std::move(runner),
        std::move(drafter),
        std::move(tok),
        std::move(tmpl_res.value()),
        &srv->runtime_store);
    srv->scheduler->start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0;
    hcfg.http_threads = 32u;
    srv->http = std::make_unique<ValinorHttpServer>(
        hcfg, srv->scheduler.get(), &srv->runtime_store, &srv->api_keys);

    auto p_res = srv->http->start_async();
    REQUIRE(p_res.ok());
    srv->port = p_res.value();
    REQUIRE(srv->port > 0);
    CHECK(srv->http->bound_port() == srv->port);
    CHECK(srv->http->is_running());
    return srv;
}

std::vector<int32_t> encode_script(const std::string& text) {
    auto tok = make_cpu_server_tokenizer();
    auto res = tok.encode(text, engine::vocab::EncodeOptions{false, false, true});
    REQUIRE(res.ok());
    return std::move(res.value());
}

} // namespace

TEST_CASE("B3/B4/L3/M3: Open-Access Comment-Only --api-key-file, Hot-Add/Hot-Revoke & /dev/reconfigure Auth") {
    auto srv = start_cpu_server("auth_lifecycle");
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 1. B4 regression: comment-only --api-key-file MUST be open access (HTTP 200, NOT 401!)
    CHECK_FALSE(srv->api_keys.auth_enabled());
    {
        auto h = cli.Get("/health");
        REQUIRE(h != nullptr);
        CHECK(h->status == 200);
        const auto hj = nlohmann::json::parse(h->body);
        CHECK(hj["status"] == "ok");
        CHECK(hj["engine"] == "valinor-native");
        CHECK(hj["model"] == "Mock-Muse-CPU");
        CHECK(hj["arch"] == "muse-glimmer");

        auto m = cli.Get("/v1/models");
        REQUIRE(m != nullptr);
        CHECK(m->status == 200);
        CHECK(nlohmann::json::parse(m->body)["data"][0]["id"] == "Mock-Muse-CPU");

        auto s = cli.Get("/api/snapshot");
        REQUIRE(s != nullptr);
        CHECK(s->status == 200);
        CHECK(nlohmann::json::parse(s->body)["engine"] == "valinor-native");

        // CORS OPTIONS preflight -> 204
        auto opt = cli.Options("/v1/chat/completions");
        REQUIRE(opt != nullptr);
        CHECK(opt->status == 204);

        // /dev/reconfigure disabled + open access -> 403
        auto dget = cli.Get("/dev/reconfigure");
        REQUIRE(dget != nullptr);
        CHECK(dget->status == 403);
        auto dpost = cli.Post("/dev/reconfigure", R"({"no_graphs":true})", "application/json");
        REQUIRE(dpost != nullptr);
        CHECK(dpost->status == 403);
    }

    // 2. B4 + L3 + M3: Hot-write Launcher `# <name>\n<key>\n` format -> auth turns ON live!
    write_text_file(
        srv->key_file,
        "# Valinor Managed API Keys (auto-generated by valinor-launcher)\n"
        "# Chris Laptop\n"
        "sk-laptop-live-123\n");

    const httplib::Headers laptop_bearer = {{"Authorization", "Bearer sk-laptop-live-123"}};
    const httplib::Headers laptop_xkey   = {{"x-api-key", "sk-laptop-live-123"}};
    {
        // Unauthenticated requests MUST now get 401 across ALL protected endpoints (incl. /dev/reconfigure!)
        CHECK(cli.Get("/v1/models")->status == 401);
        CHECK(cli.Get("/api/snapshot")->status == 401);
        CHECK(cli.Post("/v1/completions", R"({"prompt":"hi"})", "application/json")->status == 401);
        CHECK(cli.Post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}]})", "application/json")->status == 401);
        CHECK(cli.Post("/v1/messages", R"({"max_tokens":4,"messages":[{"role":"user","content":"hi"}]})", "application/json")->status == 401);
        CHECK(cli.Post("/v1/responses", R"({"input":"hi"})", "application/json")->status == 401);
        CHECK(cli.Get("/dev/reconfigure")->status == 401);
        CHECK(cli.Post("/dev/reconfigure", R"({"no_graphs":true})", "application/json")->status == 401);

        // /health & /metrics remain open without API key
        CHECK(cli.Get("/health")->status == 200);
        CHECK(cli.Get("/metrics")->status == 200);

        // Auth works with both Bearer and x-api-key, and L3 parses Launcher name "Chris Laptop"!
        CHECK(cli.Get("/v1/models", laptop_bearer)->status == 200);
        CHECK(cli.Get("/v1/models", laptop_xkey)->status == 200);
        CHECK(srv->api_keys.authorize("Bearer sk-laptop-live-123", "").key_name == "Chris Laptop");

        // M3: authenticated /dev/reconfigure still returns 403 while feature disabled
        CHECK(cli.Get("/dev/reconfigure", laptop_bearer)->status == 403);
        CHECK(cli.Post("/dev/reconfigure", laptop_bearer, R"({"no_graphs":true})", "application/json")->status == 403);

        // Enable /dev/reconfigure -> unauthenticated still 401, authenticated returns 200!
        srv->runtime_store.set_dev_reconfigure_enabled(true);
        CHECK(cli.Get("/dev/reconfigure")->status == 401);
        CHECK(cli.Post("/dev/reconfigure", R"({"no_graphs":true})", "application/json")->status == 401);
        CHECK(cli.Get("/dev/reconfigure", laptop_bearer)->status == 200);
    }

    // 3. B4: Hot-remove all keys (back to Launcher comment-only open-access file) -> 200 again!
    write_text_file(
        srv->key_file,
        "# Valinor Managed API Keys (open access - authentication disabled)\n");
    {
        auto m_open = cli.Get("/v1/models");
        REQUIRE(m_open != nullptr);
        CHECK(m_open->status == 200);
        auto s_open = cli.Get("/api/snapshot");
        REQUIRE(s_open != nullptr);
        CHECK(s_open->status == 200);
        CHECK_FALSE(srv->api_keys.auth_enabled());
    }
}

TEST_CASE("B3/L1/M5: All 4 API Protocols, Multi-Token Stop Holdback, ATEM Tools/Reasoning, XGrammar & Reconfigure") {
    auto srv = start_cpu_server("all_protocols", /*attach_drafter=*/true, /*enable_grammar=*/true);
    srv->runtime_store.set_dev_reconfigure_enabled(true);

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // -----------------------------------------------------------------------
    // 1. /v1/completions: non-stream, SSE unique IDs (L1), logprobs, M5 stop holdback, errors
    // -----------------------------------------------------------------------
    {
        // Multi-token stop sequence split across tokens: "Hello " + "ST" + "OP" + "!"
        // Also test a false-alarm prefix "ST" followed by "AR " BEFORE the real "ST" + "OP"!
        srv->drafter_raw->set_enabled(false);
        std::vector<int32_t> stop_tokens;
        auto push_str = [&](const std::string& s) {
            auto ids = encode_script(s);
            stop_tokens.insert(stop_tokens.end(), ids.begin(), ids.end());
        };
        push_str("Hello ");
        push_str("ST");
        push_str("AR ");
        push_str("ST");
        push_str("OP");
        push_str("LEAKED");
        srv->runner_raw->set_scripted_tokens(stop_tokens);

        const nlohmann::json stop_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Say hi"},
            {"max_tokens", 32},
            {"temperature", 0.0},
            {"stop", nlohmann::json::array({"STOP"})},
            {"stream", false},
        };
        auto r_ns = cli.Post("/v1/completions", stop_req.dump(), "application/json");
        REQUIRE(r_ns != nullptr);
        CHECK(r_ns->status == 200);
        const auto j_ns = nlohmann::json::parse(r_ns->body);
        CHECK(j_ns["choices"][0]["text"] == "Hello STAR ");
        CHECK(j_ns["choices"][0]["finish_reason"] == "stop");

        // M5 SSE regression: stream MUST NOT leak "ST" prefix before "STOP" triggers!
        nlohmann::json stop_s = stop_req;
        stop_s["stream"]      = true;
        auto r_s1 = cli.Post("/v1/completions", stop_s.dump(), "application/json");
        REQUIRE(r_s1 != nullptr);
        CHECK(r_s1->status == 200);
        CHECK(r_s1->body.find("data: [DONE]\n\n") != std::string::npos);
        const auto frames1 = parse_sse_json_frames(r_s1->body);
        REQUIRE(frames1.size() >= 2u);
        std::string streamed_text;
        const std::string id1 = frames1[0]["id"].get<std::string>();
        CHECK(id1.rfind("cmpl-valinor-", 0u) == 0u);
        CHECK(id1 != "cmpl-stream");
        for (const auto& f : frames1) {
            // L1: Every chunk in the stream shares the exact same unique request_id!
            CHECK(f["id"].get<std::string>() == id1);
            streamed_text += f["choices"][0]["text"].get<std::string>();
        }
        CHECK(streamed_text == "Hello STAR ");

        // Second streaming request MUST receive a distinct request_id (L1)
        auto r_s2 = cli.Post("/v1/completions", stop_s.dump(), "application/json");
        REQUIRE(r_s2 != nullptr);
        const auto frames2 = parse_sse_json_frames(r_s2->body);
        REQUIRE(!frames2.empty());
        CHECK(frames2[0]["id"].get<std::string>() != id1);

        // Logprobs CPU fallback
        srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));
        const nlohmann::json lp_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Logprobs"},
            {"max_tokens", 4},
            {"temperature", 0.0},
            {"logprobs", 2},
            {"stream", false},
        };
        auto r_lp = cli.Post("/v1/completions", lp_req.dump(), "application/json");
        REQUIRE(r_lp != nullptr);
        CHECK(r_lp->status == 200);
        const auto j_lp = nlohmann::json::parse(r_lp->body);
        REQUIRE(j_lp["choices"][0]["logprobs"].is_object());
        CHECK(j_lp["choices"][0]["logprobs"]["tokens"].size() >= 1u);

        // Invalid JSON / empty body / bad schema -> 400
        CHECK(cli.Post("/v1/completions", "", "application/json")->status == 400);
        CHECK(cli.Post("/v1/completions", "{bad", "application/json")->status == 400);
        CHECK(cli.Post("/v1/completions", R"({"max_tokens":4})", "application/json")->status == 400);

        // Runner error paths (non-stream 500 + 503 + SSE error frame)
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::OutOfMemory);
        CHECK(cli.Post("/v1/completions", stop_req.dump(), "application/json")->status == 503);
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::NotFound);
        CHECK(cli.Post("/v1/completions", stop_req.dump(), "application/json")->status == 404);
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::InternalError);
        auto r_serr = cli.Post("/v1/completions", stop_s.dump(), "application/json");
        REQUIRE(r_serr != nullptr);
        CHECK(r_serr->body.find("mock prefill error") != std::string::npos);
        srv->runner_raw->set_fail_prefill(false);
    }

    // -----------------------------------------------------------------------
    // 2. /v1/chat/completions: ATEM reasoning + content + tool_calls (non-stream & SSE),
    //    unique SSE IDs (L1), multi-turn prefix reuse, XGrammar JSON Schema, Speculative drafter!
    // -----------------------------------------------------------------------
    {
        const std::string atem_script =
            " to=self<|message|>step 1<|eom|>"
            "<|start|>assistant to=user<|message|>Checking weather.<|eom|>"
            "<|start|>assistant to=tool<|message|><atem:function_calls>"
            "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eom|><|eot|>";
        const auto atem_ids = encode_script(atem_script);
        srv->runner_raw->set_scripted_tokens(atem_ids);

        // Enable MockDrafter with first 3 tokens matching -> exercises speculative verify_tree path!
        std::vector<int32_t> draft_prefix(atem_ids.begin() + 1, atem_ids.begin() + std::min<size_t>(atem_ids.size(), 5u));
        srv->drafter_raw->set_draft_chain(draft_prefix);
        srv->drafter_raw->set_enabled(true);

        const std::string long_sys =
            "You are Valinor Native clean-room RDNA inference engine running high speed paged attention!";
        const nlohmann::json chat_req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({
                {{"role", "system"}, {"content", long_sys}},
                {{"role", "user"}, {"content", "Weather in Tokyo?"}},
            })},
            {"max_tokens", 256},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto c1 = cli.Post("/v1/chat/completions", chat_req.dump(), "application/json");
        REQUIRE(c1 != nullptr);
        CHECK(c1->status == 200);
        const auto jc1 = nlohmann::json::parse(c1->body);
        CHECK(jc1["choices"][0]["finish_reason"] == "tool_calls");
        CHECK(jc1["choices"][0]["message"]["reasoning_content"] == "step 1");
        CHECK(jc1["choices"][0]["message"]["content"] == "Checking weather.");
        REQUIRE(jc1["choices"][0]["message"]["tool_calls"].size() == 1u);
        CHECK(jc1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather");
        CHECK(srv->drafter_raw->propose_calls.load() > 0u);
        CHECK(srv->drafter_raw->commit_calls.load() > 0u);

        // Turn 2 with shared system prompt -> multi-turn Radix prefix reuse!
        nlohmann::json chat_t2 = chat_req;
        chat_t2["messages"][1]["content"] = "Different second turn question!";
        auto c2 = cli.Post("/v1/chat/completions", chat_t2.dump(), "application/json");
        REQUIRE(c2 != nullptr);
        CHECK(c2->status == 200);
        CHECK(nlohmann::json::parse(c2->body)["timings"]["cache_n"].get<int>() >= 16);

        // SSE streaming with Reasoning + Content + ToolCall deltas & L1 unique request_id
        nlohmann::json chat_s = chat_req;
        chat_s["stream"]      = true;
        auto cs = cli.Post("/v1/chat/completions", chat_s.dump(), "application/json");
        REQUIRE(cs != nullptr);
        CHECK(cs->status == 200);
        CHECK(cs->body.find("data: [DONE]\n\n") != std::string::npos);
        const auto cframes = parse_sse_json_frames(cs->body);
        REQUIRE(cframes.size() >= 4u);
        const std::string cid = cframes[0]["id"].get<std::string>();
        CHECK(cid.rfind("chatcmpl-valinor-", 0u) == 0u);
        CHECK(cid != "chatcmpl-stream");
        bool saw_role = false, saw_reason = false, saw_content = false, saw_tool = false;
        for (const auto& f : cframes) {
            CHECK(f["id"].get<std::string>() == cid);
            const auto& d = f["choices"][0]["delta"];
            if (d.contains("role")) saw_role = true;
            if (d.contains("reasoning_content")) saw_reason = true;
            if (d.contains("content")) saw_content = true;
            if (d.contains("tool_calls")) saw_tool = true;
        }
        CHECK(saw_role);
        CHECK(saw_reason);
        CHECK(saw_content);
        CHECK(saw_tool);

        // Real XGrammar JSON Schema enforcement on CPU MockModelRunner!
        srv->drafter_raw->set_enabled(false);
        srv->runner_raw->set_scripted_tokens(encode_script(R"({"ok":true})"));
        const nlohmann::json schema_req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Return JSON"}}})},
            {"max_tokens", 128},
            {"temperature", 0.0},
            {"seed", 42},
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
        auto jres = cli.Post("/v1/chat/completions", schema_req.dump(), "application/json");
        REQUIRE(jres != nullptr);
        CHECK(jres->status == 200);
        const std::string jcontent = nlohmann::json::parse(jres->body)["choices"][0]["message"]["content"];
        const auto parsed_j = nlohmann::json::parse(jcontent, nullptr, false);
        REQUIRE_FALSE(parsed_j.is_discarded());
        CHECK(parsed_j["ok"].is_boolean());

        // Chat error paths (400 bad request, 500 runner fail, SSE error frame)
        CHECK(cli.Post("/v1/chat/completions", "", "application/json")->status == 400);
        CHECK(cli.Post("/v1/chat/completions", R"({"messages":[]})", "application/json")->status == 400);
        srv->runner_raw->set_fail_prefill(true);
        CHECK(cli.Post("/v1/chat/completions", chat_req.dump(), "application/json")->status == 500);
        auto cs_err = cli.Post("/v1/chat/completions", chat_s.dump(), "application/json");
        REQUIRE(cs_err != nullptr);
        CHECK(cs_err->body.find("mock prefill error") != std::string::npos);
        srv->runner_raw->set_fail_prefill(false);
    }

    // -----------------------------------------------------------------------
    // 3. /v1/messages (Anthropic): thinking + text + tool_use + cache_control + SSE + L1 ID
    // -----------------------------------------------------------------------
    {
        const std::string anth_script =
            " to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=user<|message|>Answer.<|eom|>"
            "<|start|>assistant to=tool<|message|><atem:function_calls>"
            "<atem:invoke name=\"calc\"><atem:parameter name=\"x\">7</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eom|><|eot|>";
        srv->runner_raw->set_scripted_tokens(encode_script(anth_script));

        const nlohmann::json anth_req{
            {"model", "Mock-Muse-CPU"},
            {"max_tokens", 256},
            {"temperature", 0.0},
            {"system", nlohmann::json::array({
                {{"type", "text"}, {"text", "Anthropic sys"}, {"cache_control", {{"type", "ephemeral"}}}},
            })},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 64}}},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Compute"}}})},
            {"stream", false},
        };
        auto ar = cli.Post("/v1/messages", anth_req.dump(), "application/json");
        REQUIRE(ar != nullptr);
        CHECK(ar->status == 200);
        const auto aj = nlohmann::json::parse(ar->body);
        CHECK(aj["type"] == "message");
        CHECK(aj["stop_reason"] == "tool_use");
        CHECK(aj["content"].size() == 3u);

        // Anthropic SSE streaming: thinking -> text -> tool_use + unique L1 msg_valinor_N ID
        nlohmann::json anth_s = anth_req;
        anth_s["stream"]      = true;
        auto ars = cli.Post("/v1/messages", anth_s.dump(), "application/json");
        REQUIRE(ars != nullptr);
        CHECK(ars->status == 200);
        CHECK(ars->body.find("event: message_start\n") != std::string::npos);
        CHECK(ars->body.find("thinking_delta") != std::string::npos);
        CHECK(ars->body.find("text_delta") != std::string::npos);
        CHECK(ars->body.find("input_json_delta") != std::string::npos);
        CHECK(ars->body.find("event: message_stop\n") != std::string::npos);
        const auto aframes = parse_sse_json_frames(ars->body);
        REQUIRE(!aframes.empty());
        const std::string mid = aframes[0]["message"]["id"].get<std::string>();
        CHECK(mid.rfind("msg_valinor_", 0u) == 0u);
        CHECK(mid != "msg_valinor_stream");

        // Also cover max_tokens ("length") stop_reason in Anthropic SSE
        srv->runner_raw->set_scripted_tokens(encode_script(" to=user<|message|>hello world hello world"));
        nlohmann::json anth_len = anth_s;
        anth_len["max_tokens"]  = 3;
        auto arl = cli.Post("/v1/messages", anth_len.dump(), "application/json");
        REQUIRE(arl != nullptr);
        CHECK(arl->body.find("max_tokens") != std::string::npos);

        // Anthropic errors (400, 500, SSE error)
        CHECK(cli.Post("/v1/messages", "", "application/json")->status == 400);
        CHECK(cli.Post("/v1/messages", R"({"max_tokens":4,"messages":[]})", "application/json")->status == 400);
        srv->runner_raw->set_fail_prefill(true);
        CHECK(cli.Post("/v1/messages", anth_req.dump(), "application/json")->status == 500);
        auto ars_err = cli.Post("/v1/messages", anth_s.dump(), "application/json");
        REQUIRE(ars_err != nullptr);
        CHECK(ars_err->body.find("event: error\n") != std::string::npos);
        srv->runner_raw->set_fail_prefill(false);
    }

    // -----------------------------------------------------------------------
    // 4. /v1/responses (OpenAI Responses): non-stream json_schema, SSE reasoning+text+tool & L1 ID
    // -----------------------------------------------------------------------
    {
        srv->runner_raw->set_scripted_tokens(encode_script(R"({"ok":false})"));
        const nlohmann::json resp_req{
            {"model", "Mock-Muse-CPU"},
            {"instructions", "Return boolean JSON"},
            {"input", "Go"},
            {"max_output_tokens", 128},
            {"temperature", 0.0},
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
        auto rr = cli.Post("/v1/responses", resp_req.dump(), "application/json");
        REQUIRE(rr != nullptr);
        CHECK(rr->status == 200);
        const auto rj = nlohmann::json::parse(rr->body);
        CHECK(rj["object"] == "response");
        CHECK(rj["status"] == "completed");
        CHECK(nlohmann::json::parse(rj["output_text"].get<std::string>())["ok"].is_boolean());

        // Responses SSE with reasoning + text + tool_call & unique L1 resp_valinor_N ID
        const std::string resp_script =
            " to=self<|message|>think<|eom|>"
            "<|start|>assistant to=user<|message|>Done.<|eom|>"
            "<|start|>assistant to=tool<|message|><atem:function_calls>"
            "<atem:invoke name=\"ping\"><atem:parameter name=\"n\">1</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eom|><|eot|>";
        srv->runner_raw->set_scripted_tokens(encode_script(resp_script));
        const nlohmann::json resp_s{
            {"model", "Mock-Muse-CPU"},
            {"input", "Stream all blocks"},
            {"max_output_tokens", 256},
            {"temperature", 0.0},
            {"stream", true},
        };
        auto rrs = cli.Post("/v1/responses", resp_s.dump(), "application/json");
        REQUIRE(rrs != nullptr);
        CHECK(rrs->status == 200);
        CHECK(rrs->body.find("event: response.created\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.reasoning_summary_text.delta\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.output_text.delta\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.function_call_arguments.done\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.completed\n") != std::string::npos);
        const auto rframes = parse_sse_json_frames(rrs->body);
        REQUIRE(!rframes.empty());
        const std::string rid = rframes[0]["response"]["id"].get<std::string>();
        CHECK(rid.rfind("resp_valinor_", 0u) == 0u);
        CHECK(rid != "resp_valinor_stream");

        // Responses errors (400, 500, SSE error)
        CHECK(cli.Post("/v1/responses", "", "application/json")->status == 400);
        CHECK(cli.Post("/v1/responses", R"({})", "application/json")->status == 400);
        srv->runner_raw->set_fail_prefill(true);
        CHECK(cli.Post("/v1/responses", resp_req.dump(), "application/json")->status == 500);
        auto rrs_err = cli.Post("/v1/responses", resp_s.dump(), "application/json");
        REQUIRE(rrs_err != nullptr);
        CHECK(rrs_err->body.find("event: error\n") != std::string::npos);
        srv->runner_raw->set_fail_prefill(false);
    }

    // -----------------------------------------------------------------------
    // 5. /dev/reconfigure live toggles, roofline_profile, validation errors & wait:false 409 busy!
    // -----------------------------------------------------------------------
    {
        // Enable profile_roofline + toggle graphs + tree config + loop_count + clear_kv
        const nlohmann::json rc_on{
            {"no_graphs", true},
            {"reset_graphs", true},
            {"clear_kv", true},
            {"loop_count", 2},
            {"draft_n_max", 6},
            {"tree_alpha", 0.8},
            {"tree_min_p", 0.05},
            {"profile_roofline", true},
            {"wait", false}, // Idle -> succeeds with 200!
        };
        auto r1 = cli.Post("/dev/reconfigure", rc_on.dump(), "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        CHECK_FALSE(srv->runner_raw->graphs_enabled());
        CHECK_FALSE(srv->drafter_raw->graphs_enabled.load());
        CHECK(srv->drafter_raw->reset_graphs_calls.load() >= 1u);
        CHECK(srv->runner_raw->loop_count.load() == 2u);

        // Run a completion so roofline_profiler records phases, then inspect GET /dev/reconfigure & /api/snapshot
        srv->runner_raw->set_scripted_tokens(encode_script("hello<|end_of_text|>"));
        CHECK(cli.Post("/v1/completions", R"({"prompt":"hi","max_tokens":4})", "application/json")->status == 200);
        auto rget = cli.Get("/dev/reconfigure");
        REQUIRE(rget != nullptr);
        CHECK(rget->status == 200);
        const auto rgj = nlohmann::json::parse(rget->body);
        CHECK(rgj.contains("roofline_profile"));

        auto snap = cli.Get("/api/snapshot");
        REQUIRE(snap != nullptr);
        CHECK(snap->status == 200);
        CHECK(nlohmann::json::parse(snap->body).contains("roofline_profile"));

        // Reconfigure validation errors (400 on bad JSON, bad wait type, bad field, runner failure)
        CHECK(cli.Post("/dev/reconfigure", "", "application/json")->status == 400);
        CHECK(cli.Post("/dev/reconfigure", R"({"wait":"nope"})", "application/json")->status == 400);
        CHECK(cli.Post("/dev/reconfigure", R"({"draft_n_max":99})", "application/json")->status == 400);

        srv->runner_raw->set_fail_loop_count(true);
        CHECK(cli.Post("/dev/reconfigure", R"({"loop_count":3})", "application/json")->status == 400);
        srv->runner_raw->set_fail_loop_count(false);

        // wait:false busy handling -> HTTP 409 server_busy while a request is executing!
        std::mutex              gate_mu;
        std::condition_variable gate_cv;
        bool                    in_prefill   = false;
        bool                    release_job  = false;
        srv->runner_raw->set_prefill_hook([&]() {
            std::unique_lock<std::mutex> lk(gate_mu);
            in_prefill = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&]() { return release_job; });
        });

        std::thread busy_client([&]() {
            httplib::Client c2("127.0.0.1", srv->port);
            c2.set_connection_timeout(10);
            c2.set_read_timeout(30);
            (void)c2.Post("/v1/completions", R"({"prompt":"hold","max_tokens":2})", "application/json");
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&]() { return in_prefill; });
        }

        auto busy_res = cli.Post("/dev/reconfigure", R"({"wait":false,"clear_prompt_cache":true})", "application/json");
        REQUIRE(busy_res != nullptr);
        CHECK(busy_res->status == 409);
        CHECK(nlohmann::json::parse(busy_res->body)["error"]["type"] == "server_busy");

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_job = true;
        }
        gate_cv.notify_all();
        busy_client.join();
        srv->runner_raw->set_prefill_hook(nullptr);

        // Reset metrics & restore defaults
        auto r_rst = cli.Post(
            "/dev/reconfigure",
            R"({"no_graphs":false,"loop_count":1,"profile_roofline":false,"reset_metrics":true,"clear_prompt_cache":true})",
            "application/json");
        REQUIRE(r_rst != nullptr);
        CHECK(r_rst->status == 200);
    }
}

TEST_CASE("B3: Layer 4 16-Stream Simultaneous SSE Concurrency + Mid-Stream Disconnects (ASan/UBSan/TSan)") {
    auto srv = start_cpu_server("stress_16", /*attach_drafter=*/false, /*enable_grammar=*/true);
    srv->runner_raw->set_scripted_tokens(
        encode_script(" to=user<|message|>hello world hello world hello world hello world<|eot|>"));
    srv->runner_raw->set_step_delay_ms(2u);

    constexpr int kNumStreams = 16;
    std::atomic<int> ok_streams{0};
    std::atomic<int> disconnected_streams{0};
    std::vector<std::thread> threads;
    threads.reserve(kNumStreams);

    for (int i = 0; i < kNumStreams; ++i) {
        threads.emplace_back([&, i]() {
            httplib::Client c("127.0.0.1", srv->port);
            c.set_connection_timeout(10);
            c.set_read_timeout(30);

            if (i == 2 || i == 7 || i == 13) {
                // Intentional mid-stream socket disconnect across SSE protocols!
                httplib::Request req;
                req.method = "POST";
                if (i == 2) {
                    req.path = "/v1/chat/completions";
                    req.body = nlohmann::json{
                        {"model", "Mock-Muse-CPU"},
                        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Abort chat"}}})},
                        {"max_tokens", 24},
                        {"stream", true},
                    }.dump();
                } else if (i == 7) {
                    req.path = "/v1/messages";
                    req.body = nlohmann::json{
                        {"model", "Mock-Muse-CPU"},
                        {"max_tokens", 24},
                        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Abort anth"}}})},
                        {"stream", true},
                    }.dump();
                } else {
                    req.path = "/v1/responses";
                    req.body = nlohmann::json{
                        {"model", "Mock-Muse-CPU"},
                        {"input", "Abort resp"},
                        {"max_output_tokens", 24},
                        {"stream", true},
                    }.dump();
                }
                req.set_header("Content-Type", "application/json");
                int chunks = 0;
                req.content_receiver = [&](const char*, size_t, uint64_t, uint64_t) -> bool {
                    return (++chunks) < 2; // Abort socket mid-stream!
                };
                (void)c.send(req);
                disconnected_streams.fetch_add(1, std::memory_order_relaxed);
                return;
            }

            if (i % 4 == 0) {
                auto r = c.Post(
                    "/v1/chat/completions",
                    R"({"model":"Mock-Muse-CPU","messages":[{"role":"user","content":"Stream chat"}],"max_tokens":12,"stream":true})",
                    "application/json");
                if (r != nullptr && r->status == 200 && r->body.find("data: [DONE]\n\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (i % 4 == 1) {
                auto r = c.Post(
                    "/v1/completions",
                    R"({"model":"Mock-Muse-CPU","prompt":"Stream cmpl","max_tokens":10,"stream":true})",
                    "application/json");
                if (r != nullptr && r->status == 200 && r->body.find("data: [DONE]\n\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (i % 4 == 2) {
                auto r = c.Post(
                    "/v1/messages",
                    R"({"model":"Mock-Muse-CPU","max_tokens":10,"messages":[{"role":"user","content":"Stream anth"}],"stream":true})",
                    "application/json");
                if (r != nullptr && r->status == 200 && r->body.find("event: message_stop\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                auto r = c.Post(
                    "/v1/responses",
                    R"({"model":"Mock-Muse-CPU","input":"Stream resp","max_output_tokens":10,"stream":true})",
                    "application/json");
                if (r != nullptr && r->status == 200 && r->body.find("event: response.completed\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }
    CHECK(disconnected_streams.load() == 3);
    CHECK(ok_streams.load() == kNumStreams - 3);

    // Server MUST remain completely healthy after 16-stream burst & mid-stream disconnects!
    srv->runner_raw->set_step_delay_ms(0u);
    httplib::Client post_cli("127.0.0.1", srv->port);
    auto post_ok = post_cli.Post(
        "/v1/completions",
        R"({"model":"Mock-Muse-CPU","prompt":"Healthy","max_tokens":6,"stream":false})",
        "application/json");
    REQUIRE(post_ok != nullptr);
    CHECK(post_ok->status == 200);
}

TEST_CASE("B3: ValinorHttpServer Edge Cases (Null Scheduler 503, Explicit Port, Double Bind, Invalid Host & Blocking Stop)") {
    struct FixedClock final : public core::IClock {
        int64_t steady_ns() const override { return 1'000'000'000LL; }
        int64_t system_epoch_ns() const override { return 1'772'000'000'000'000'000LL; }
    };
    FixedClock clk;

    // 1. Null scheduler + null api_keys + null runtime_config -> clean 503/403/200 fallbacks
    {
        HttpServerConfig hcfg{};
        hcfg.host         = "127.0.0.1";
        hcfg.port         = 0;
        hcfg.http_threads = 16u;
        ValinorHttpServer null_srv(hcfg, nullptr, nullptr, nullptr, &clk);
        auto p1 = null_srv.bind();
        REQUIRE(p1.ok());
        // Second bind() returns cached bound_port_ immediately
        auto p2 = null_srv.bind();
        REQUIRE(p2.ok());
        CHECK(p2.value() == p1.value());

        auto ps = null_srv.start_async();
        REQUIRE(ps.ok());

        httplib::Client cli("127.0.0.1", ps.value());
        CHECK(cli.Get("/health")->status == 200);
        CHECK(cli.Get("/metrics")->status == 200);
        CHECK(cli.Get("/api/snapshot")->status == 200);
        CHECK(cli.Get("/v1/models")->status == 200);
        CHECK(cli.Get("/dev/reconfigure")->status == 403);
        CHECK(cli.Post("/dev/reconfigure", R"({})", "application/json")->status == 403);
        CHECK(cli.Post("/v1/completions", R"({"prompt":"a"})", "application/json")->status == 503);
        CHECK(cli.Post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"a"}]})", "application/json")->status == 503);
        CHECK(cli.Post("/v1/messages", R"({"max_tokens":4,"messages":[{"role":"user","content":"a"}]})", "application/json")->status == 503);
        CHECK(cli.Post("/v1/responses", R"({"input":"a"})", "application/json")->status == 503);

        // Test bind/start_async/run_blocking failure on invalid host (deterministic on Windows & Linux)
        HttpServerConfig bad_port_cfg{};
        bad_port_cfg.host = "256.256.256.256";
        bad_port_cfg.port = ps.value();
        ValinorHttpServer bad_port_srv(bad_port_cfg, nullptr, nullptr, nullptr, &clk);
        CHECK_FALSE(bad_port_srv.bind().ok());
        CHECK_FALSE(bad_port_srv.start_async().ok());
        CHECK_FALSE(bad_port_srv.run_blocking().ok());

        null_srv.stop();
        CHECK_FALSE(null_srv.is_running());

        // Test run_blocking() + graceful stop() from another thread (explicit port path)
        HttpServerConfig blk_cfg{};
        blk_cfg.host = "127.0.0.1";
        blk_cfg.port = 0;
        ValinorHttpServer blk_srv(blk_cfg, nullptr, nullptr, nullptr, &clk);
        auto bp = blk_srv.bind();
        REQUIRE(bp.ok());
        std::thread stopper([&]() {
            for (int k = 0; k < 200 && !blk_srv.is_running(); ++k) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            blk_srv.stop();
        });
        auto run_st = blk_srv.run_blocking();
        stopper.join();
        CHECK(run_st.ok());
    }

    // 2. Explicit port bind success + invalid host bind failure (port == 0 path)
    {
        HttpServerConfig tmp_cfg{};
        tmp_cfg.host = "127.0.0.1";
        tmp_cfg.port = 0;
        ValinorHttpServer probe_srv(tmp_cfg, nullptr, nullptr, nullptr, &clk);
        auto free_p = probe_srv.bind();
        REQUIRE(free_p.ok());
        const int chosen_port = free_p.value();
        probe_srv.stop();

        HttpServerConfig exp_cfg{};
        exp_cfg.host = "127.0.0.1";
        exp_cfg.port = chosen_port;
        ValinorHttpServer exp_srv(exp_cfg, nullptr, nullptr, nullptr, &clk);
        auto ep = exp_srv.bind();
        CHECK(ep.ok());
        exp_srv.stop();

        HttpServerConfig bad_host{};
        bad_host.host = "256.256.256.256";
        bad_host.port = 0;
        ValinorHttpServer bad_srv(bad_host, nullptr, nullptr, nullptr, &clk);
        CHECK_FALSE(bad_srv.bind().ok());
    }
}

TEST_CASE("B3: Scheduler & HTTP Server Error/Edge Branches (Spec+Grammar, Stop Flush, Faults, Reconfigure Wait)") {
    auto srv = start_cpu_server("edge_cov", /*attach_drafter=*/true, /*enable_grammar=*/true);
    srv->runtime_store.set_dev_reconfigure_enabled(true);
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 1. Speculative decoding + XGrammar JSON Schema TOGETHER (exercises fill_draft_tree_bitmasks + speculative termination)
    {
        const std::string valid_json = R"({"v":true})";
        const auto json_toks = encode_script(valid_json);
        srv->runner_raw->set_scripted_tokens(json_toks);
        // Supply matching draft tokens so verify_tree_with_constraints accepts multiple grammar-constrained tokens
        std::vector<int32_t> draft_toks(json_toks.begin() + 1, json_toks.end());
        srv->drafter_raw->set_draft_chain(draft_toks);
        srv->drafter_raw->set_enabled(true);

        const nlohmann::json spec_gram_req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Return json"}}})},
            {"max_tokens", 64},
            {"temperature", 0.0},
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "bool_v"},
                    {"schema", {
                        {"type", "object"},
                        {"properties", {{"v", {{"type", "boolean"}}}}},
                        {"required", nlohmann::json::array({"v"})},
                        {"additionalProperties", false},
                    }},
                }},
            }},
        };
        auto r = cli.Post("/v1/chat/completions", spec_gram_req.dump(), "application/json");
        REQUIRE(r != nullptr);
        CHECK(r->status == 200);
        const auto j = nlohmann::json::parse(r->body);
        const auto parsed = nlohmann::json::parse(j["choices"][0]["message"]["content"].get<std::string>());
        CHECK(parsed["v"].is_boolean());
        CHECK(srv->drafter_raw->propose_calls.load() >= 1u);
    }

    // 2. M5 stop_sequences edge cases:
    //    - empty stop string "" skipped
    //    - 1-char stop string "!" skipped in multi-char holdback loop
    //    - partial stop prefix ("END_") held back at max_tokens then flushed via is_final_flush!
    //    - multiple stops where second matches earlier than first
    {
        srv->drafter_raw->set_enabled(false); // exercise single-root tree fallback -> decode_step

        // Partial prefix held back at max_tokens -> flushed cleanly on completion!
        srv->runner_raw->set_scripted_tokens(encode_script("hello END_"));
        const nlohmann::json flush_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Flush test"},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stop", nlohmann::json::array({"", "!", "END_NOW"})},
            {"stream", true},
        };
        auto rf = cli.Post("/v1/completions", flush_req.dump(), "application/json");
        REQUIRE(rf != nullptr);
        CHECK(rf->status == 200);
        const auto frames = parse_sse_json_frames(rf->body);
        std::string streamed;
        for (const auto& f : frames) {
            streamed += f["choices"][0]["text"].get<std::string>();
        }
        CHECK(streamed == "hello END_");

        // Second stop matches earlier in buffer than first stop
        srv->runner_raw->set_scripted_tokens(encode_script("alpha B_STOP A_STOP"));
        const nlohmann::json order_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Order test"},
            {"max_tokens", 32},
            {"temperature", 0.0},
            {"stop", nlohmann::json::array({"A_STOP", "B_STOP"})},
            {"stream", false},
        };
        auto ro = cli.Post("/v1/completions", order_req.dump(), "application/json");
        REQUIRE(ro != nullptr);
        CHECK(ro->status == 200);
        const auto oj = nlohmann::json::parse(ro->body);
        CHECK(oj["choices"][0]["text"] == "alpha ");
        CHECK(oj["choices"][0]["finish_reason"] == "stop");
    }

    // 3. Fault & fallback paths in scheduler + status_to_http_code (403 PermissionDenied, decode/verify/propose/logits failures)
    {
        // PermissionDenied -> HTTP 403
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::PermissionDenied);
        auto r403 = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4})", "application/json");
        REQUIRE(r403 != nullptr);
        CHECK(r403->status == 403);
        srv->runner_raw->set_fail_prefill(false);

        // decode_step failure (non-stream 500 + SSE error)
        srv->runner_raw->set_scripted_tokens(encode_script("hello world"));
        srv->drafter_raw->set_enabled(false);
        srv->runner_raw->set_fail_decode(true);
        auto rdec = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4})", "application/json");
        REQUIRE(rdec != nullptr);
        CHECK(rdec->status == 500);
        auto rdec_sse = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4,"stream":true})", "application/json");
        REQUIRE(rdec_sse != nullptr);
        CHECK(rdec_sse->body.find("mock decode error") != std::string::npos);
        srv->runner_raw->set_fail_decode(false);

        // verify_tree_with_constraints failure with drafter enabled -> HTTP 500
        srv->drafter_raw->set_draft_chain(encode_script("world"));
        srv->drafter_raw->set_enabled(true);
        srv->runner_raw->set_fail_verify(true);
        auto rver = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":8})", "application/json");
        REQUIRE(rver != nullptr);
        CHECK(rver->status == 500);
        srv->runner_raw->set_fail_verify(false);

        // propose_tree failure -> falls back cleanly to decode_step and succeeds with 200!
        srv->drafter_raw->set_fail_propose(true);
        auto rprop = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4})", "application/json");
        REQUIRE(rprop != nullptr);
        CHECK(rprop->status == 200);
        srv->drafter_raw->set_fail_propose(false);

        // get_last_logits_f32 failure with logprobs requested -> falls back gracefully to runner token!
        srv->runner_raw->set_fail_logits(true);
        auto rlog = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4,"logprobs":2})", "application/json");
        REQUIRE(rlog != nullptr);
        CHECK(rlog->status == 200);
        srv->runner_raw->set_fail_logits(false);

        // Invalid JSON schema -> grammar compiler error -> HTTP 400
        const nlohmann::json bad_gram{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "bad"}}})},
            {"max_tokens", 8},
            {"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "bad"}, {"schema", {{"type", "nonexistent_type_xyz"}}}}}}},
        };
        auto rbg = cli.Post("/v1/chat/completions", bad_gram.dump(), "application/json");
        REQUIRE(rbg != nullptr);
        CHECK(rbg->status >= 400);

        // Prompt exceeding max_ctx -> HTTP 400 InvalidArgument
        const std::string huge_prompt(2200u, 'a');
        const nlohmann::json huge_req{{"model", "Mock-Muse-CPU"}, {"prompt", huge_prompt}, {"max_tokens", 4}};
        auto rhuge = cli.Post("/v1/completions", huge_req.dump(), "application/json");
        REQUIRE(rhuge != nullptr);
        CHECK(rhuge->status == 400);
    }

    // 4. Anthropic SSE finishing on EOS ("end_turn"), POST /dev/reconfigure with wait:true,
    //    /v1/completions mid-stream disconnect, and idempotent start_async/stop
    {
        srv->drafter_raw->set_enabled(false);
        srv->runner_raw->set_scripted_tokens(encode_script(" to=user<|message|>Short reply.<|eom|><|eot|>"));
        const nlohmann::json anth_eos{
            {"model", "Mock-Muse-CPU"},
            {"max_tokens", 64},
            {"temperature", 0.0},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Hi"}}})},
            {"stream", true},
        };
        auto ra = cli.Post("/v1/messages", anth_eos.dump(), "application/json");
        REQUIRE(ra != nullptr);
        CHECK(ra->status == 200);
        CHECK(ra->body.find("end_turn") != std::string::npos);

        // POST /dev/reconfigure with wait:true (exercises !body["wait"].get<bool>() false branch)
        auto rw = cli.Post("/dev/reconfigure", R"({"wait":true,"no_graphs":false})", "application/json");
        REQUIRE(rw != nullptr);
        CHECK(rw->status == 200);

        // Mid-stream disconnect on /v1/completions SSE
        srv->runner_raw->set_scripted_tokens(encode_script("hello world hello world hello world hello world"));
        srv->runner_raw->set_step_delay_ms(2u);
        httplib::Request disc_req;
        disc_req.method = "POST";
        disc_req.path   = "/v1/completions";
        disc_req.body   = R"({"model":"Mock-Muse-CPU","prompt":"Abort","max_tokens":32,"stream":true})";
        disc_req.set_header("Content-Type", "application/json");
        int seen = 0;
        disc_req.content_receiver = [&](const char*, size_t, uint64_t, uint64_t) -> bool {
            return (++seen) < 2;
        };
        (void)cli.send(disc_req);
        srv->runner_raw->set_step_delay_ms(0u);

        // Idempotent start_async() on already-running server returns bound port cleanly
        auto again = srv->http->start_async();
        REQUIRE(again.ok());
        CHECK(again.value() == srv->port);
        CHECK(srv->http->is_running());
    }
}
