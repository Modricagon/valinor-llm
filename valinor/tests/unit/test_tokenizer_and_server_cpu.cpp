#include <doctest.h>

#include "valinor/core/gguf.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/memd_client.hpp"
#include "valinor/server/output_parser.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::engine::vocab;
using namespace valinor::server;

// Deterministic in-memory clock & filesystem for Zone 1 unit tests (ADR-0010)
class FakeClock final : public core::IClock {
public:
    int64_t steady = 1'000'000'000LL;
    int64_t epoch  = 1'772'000'000'000'000'000LL;

    int64_t steady_ns() const override { return steady; }
    int64_t system_epoch_ns() const override { return epoch; }
};

class FakeFs final : public core::IFileSystem {
public:
    struct Entry {
        std::vector<uint8_t> bytes;
        int64_t              mtime = 1000;
    };
    std::map<std::string, Entry> files;

    void put(const std::filesystem::path& p, std::string_view text, int64_t mtime) {
        Entry e;
        e.bytes.assign(text.begin(), text.end());
        e.mtime          = mtime;
        files[p.string()] = std::move(e);
    }

    bool exists(const std::filesystem::path& p) const override {
        return files.contains(p.string());
    }
    bool is_regular_file(const std::filesystem::path& p) const override {
        return files.contains(p.string());
    }
    core::Result<uint64_t> file_size(const std::filesystem::path& p) const override {
        auto it = files.find(p.string());
        if (it == files.end()) return core::Status::Error(core::ErrorCode::NotFound, "not found");
        return static_cast<uint64_t>(it->second.bytes.size());
    }
    core::Result<int64_t> mtime_ns(const std::filesystem::path& p) const override {
        auto it = files.find(p.string());
        if (it == files.end()) return core::Status::Error(core::ErrorCode::NotFound, "not found");
        return it->second.mtime;
    }
    core::Result<std::vector<uint8_t>> read_all(const std::filesystem::path& p) const override {
        auto it = files.find(p.string());
        if (it == files.end()) return core::Status::Error(core::ErrorCode::NotFound, "not found");
        return it->second.bytes;
    }
    core::Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& p, uint64_t off, size_t sz) const override {
        auto it = files.find(p.string());
        if (it == files.end()) return core::Status::Error(core::ErrorCode::NotFound, "not found");
        if (off >= it->second.bytes.size()) return std::vector<uint8_t>{};
        const size_t take = std::min<size_t>(sz, it->second.bytes.size() - static_cast<size_t>(off));
        return std::vector<uint8_t>(
            it->second.bytes.begin() + static_cast<ptrdiff_t>(off),
            it->second.bytes.begin() + static_cast<ptrdiff_t>(off + take));
    }
    core::Status write_all(const std::filesystem::path& p, std::span<const uint8_t> d) const override {
        (void)p; (void)d;
        return core::Status::Ok();
    }
    core::Status create_directories(const std::filesystem::path&) const override {
        return core::Status::Ok();
    }
    bool remove_file(const std::filesystem::path&) const override {
        return false;
    }
};

// Build a complete byte-level GPT-2 BPE test vocabulary covering all 256 bytes + merges + Muse specials
Tokenizer make_test_bpe_tokenizer(PreTokenizerKind pre = PreTokenizerKind::Inkling2) {
    TokenizerSpec spec{};
    spec.model         = TokenizerModel::ByteBpe;
    spec.pre_tokenizer = pre;

    // 0..255: all 256 GPT-2 byte-unicode base tokens
    for (int b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        spec.tokens.push_back(gpt2_bytes_to_unicode(std::string_view(&ch, 1u)));
        spec.token_types.push_back(static_cast<int32_t>(TokenType::Normal));
    }

    auto add_merged = [&](const std::string& a, const std::string& b) {
        spec.tokens.push_back(a + b);
        spec.token_types.push_back(static_cast<int32_t>(TokenType::Normal));
        spec.merges.push_back(a + " " + b);
    };
    const std::string g_sp = gpt2_bytes_to_unicode(" ");
    add_merged("h", "e");           // 256: "he"
    add_merged("l", "l");           // 257: "ll"
    add_merged("he", "ll");         // 258: "hell"
    add_merged("hell", "o");        // 259: "hello"
    add_merged(g_sp, "w");          // 260: "Ġw"
    add_merged(g_sp + "w", "o");    // 261: "Ġwo"
    add_merged(g_sp + "wo", "r");   // 262: "Ġwor"
    add_merged(g_sp + "wor", "l");  // 263: "Ġworl"
    add_merged(g_sp + "worl", "d"); // 264: "Ġworld"
    add_merged("'", "s");           // 265: "'s"
    add_merged("1", "2");           // 266: "12"
    add_merged("12", "3");          // 267: "123"

    auto add_ctrl = [&](const std::string& s) -> int32_t {
        const int32_t id = static_cast<int32_t>(spec.tokens.size());
        spec.tokens.push_back(s);
        spec.token_types.push_back(static_cast<int32_t>(TokenType::Control));
        return id;
    };
    spec.bos_token_id     = add_ctrl("<|begin_of_text|>");
    spec.eos_token_id     = add_ctrl("<|end_of_text|>");
    spec.eom_token_id     = add_ctrl("<|eom|>");
    spec.eot_token_id     = add_ctrl("<|eot|>");
    (void)add_ctrl("<|start|>");
    (void)add_ctrl("<|message|>");
    spec.padding_token_id = add_ctrl("<|pad|>");
    spec.add_bos_token    = true;

    auto res = Tokenizer::from_spec(std::move(spec));
    REQUIRE(res.ok());
    return std::move(res.value());
}

// Fast CPU mock IModelRunner emitting a scripted token sequence for Zone 1 scheduler tests
class MockRunner final : public engine::IModelRunner {
public:
    explicit MockRunner(std::vector<int32_t> scripted_tokens)
        : scripted_(std::move(scripted_tokens)) {
        spec_.architecture = "muse-glimmer";
        spec_.model_name   = "mock-muse";
        spec_.vocab_size   = 512u;
        spec_.max_ctx      = 1024u;
        spec_.n_layers     = 2u;
    }

    core::Status load(const engine::EngineLoadConfig&) override { return core::Status::Ok(); }

    core::Result<engine::StepOutput> prefill(const engine::ForwardRequest& req) override {
        cursor_ = 0u;
        last_prompt.assign(req.tokens.begin(), req.tokens.end());
        engine::StepOutput out{};
        out.prefilled_tokens = static_cast<uint32_t>(req.tokens.size());
        out.next_token       = scripted_.empty() ? 0 : scripted_[cursor_++];
        return out;
    }

    core::Result<engine::StepOutput> decode_step(const engine::ForwardRequest&) override {
        engine::StepOutput out{};
        out.next_token = (cursor_ < scripted_.size()) ? scripted_[cursor_++] : 0;
        return out;
    }

    core::Result<engine::StepOutput> verify_tree(
        uint32_t, const engine::DraftTree&, const engine::SamplingConfig&, bool) override {
        return engine::StepOutput{};
    }

    core::Result<std::vector<float>> get_last_logits_f32() const override {
        return std::vector<float>(spec_.vocab_size, 0.0f);
    }

    void reset_graphs() noexcept override { ++reset_graphs_calls; }
    void clear_kv() noexcept override { ++clear_kv_calls; }
    void clear_prefix_cache() noexcept override { ++clear_prefix_calls; }
    void free_seq(uint32_t) noexcept override { ++free_seq_calls; }
    void set_graphs_enabled(bool enabled) noexcept override { graphs_enabled = enabled; }
    core::Status set_loop_count(uint32_t lc) override {
        if (lc == 0u) return core::Status::Error(core::ErrorCode::InvalidArgument, "bad loop_count");
        loop_count = lc;
        return core::Status::Ok();
    }

    const engine::ModelSpec& spec() const noexcept override { return spec_; }
    engine::RunnerTelemetry  telemetry() const noexcept override {
        engine::RunnerTelemetry t{};
        t.kv_blocks_used  = 2u;
        t.kv_blocks_total = 64u;
        return t;
    }

    std::vector<int32_t> scripted_;
    size_t               cursor_            = 0u;
    std::vector<int32_t> last_prompt;
    engine::ModelSpec    spec_{};
    bool                 graphs_enabled     = true;
    uint32_t             loop_count         = 1u;
    uint32_t             reset_graphs_calls = 0u;
    uint32_t             clear_kv_calls     = 0u;
    uint32_t             clear_prefix_calls = 0u;
    uint32_t             free_seq_calls     = 0u;
};

} // namespace

// ===========================================================================
// 1. Clean-Room DFA UTF-8 BPE Tokenizer & Streaming Detokenizer Tests
// ===========================================================================
TEST_CASE("WP1.8: GPT-2 byte-unicode bijection and UTF-8 decoder edge cases") {
    // Bijection over ALL 256 byte values
    std::string all_bytes(256u, '\0');
    for (int i = 0; i < 256; ++i) {
        all_bytes[static_cast<size_t>(i)] = static_cast<char>(i);
    }
    const std::string encoded = gpt2_bytes_to_unicode(all_bytes);
    const std::string decoded = gpt2_unicode_to_bytes(encoded);
    CHECK(decoded == all_bytes);
    CHECK(gpt2_bytes_to_unicode(" ") == "\xC4\xA0");  // U+0120 'Ġ'
    CHECK(gpt2_bytes_to_unicode("\n") == "\xC4\x8A"); // U+010A 'Ċ'

    // Non-GPT2 raw Unicode passthrough in gpt2_unicode_to_bytes
    CHECK(gpt2_unicode_to_bytes("\xE4\xB8\xAD") == "\xE4\xB8\xAD");

    // UTF-8 valid 1/2/3/4-byte codepoints
    {
        auto r1 = decode_utf8_at("A", 0u);
        CHECK(r1.valid);
        CHECK(r1.codepoint == 'A');
        CHECK(r1.length == 1u);

        auto r2 = decode_utf8_at("\xC3\xA9", 0u); // 'é'
        CHECK(r2.valid);
        CHECK(r2.codepoint == 0xE9u);
        CHECK(r2.length == 2u);

        auto r3 = decode_utf8_at("\xE4\xB8\xAD", 0u); // '中'
        CHECK(r3.valid);
        CHECK(r3.codepoint == 0x4E2Du);
        CHECK(r3.length == 3u);

        auto r4 = decode_utf8_at("\xF0\x9F\x9A\x80", 0u); // '🚀'
        CHECK(r4.valid);
        CHECK(r4.codepoint == 0x1F680u);
        CHECK(r4.length == 4u);
    }

    // Invalid UTF-8: overlong, surrogate, > U+10FFFF, stray continuation, truncated, OOB
    CHECK_FALSE(decode_utf8_at("", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\x80", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\xC0\xAF", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\xE0\x80\x80", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\xED\xA0\x80", 0u).valid); // surrogate
    CHECK_FALSE(decode_utf8_at("\xF0\x80\x80\x80", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\xF4\x90\x80\x80", 0u).valid); // > U+10FFFF
    CHECK_FALSE(decode_utf8_at("\xF0\x9F", 0u).valid);
}

TEST_CASE("WP1.8: Hand-written DFA UTF-8 pre-tokenizer (Inkling2 / Llama3 / Qwen2 / DefaultGpt2)") {
    CHECK(pretokenize_dfa("", PreTokenizerKind::Inkling2).empty());

    // Inkling2 / Llama3: contractions (case-insensitive), 3-digit chunking, punct+newline, whitespace lookahead
    {
        const auto p = pretokenize_dfa("Don't  stop! 1234567\n\n  hello'RE\t\t(foo)", PreTokenizerKind::Inkling2);
        std::string joined;
        for (auto sv : p) joined.append(sv);
        CHECK(joined == "Don't  stop! 1234567\n\n  hello'RE\t\t(foo)");
        CHECK(p[0] == "Don");
        CHECK(p[1] == "'t");
        CHECK(p[2] == " ");
        CHECK(p[3] == " stop");
        CHECK(p[4] == "!");
        CHECK(p[5] == " ");
        CHECK(p[6] == "123");
        CHECK(p[7] == "456");
        CHECK(p[8] == "7");
        CHECK(p[9] == "\n\n");
    }

    // Qwen2: 1-digit chunking
    {
        const auto p = pretokenize_dfa("987", PreTokenizerKind::Qwen2);
        REQUIRE(p.size() == 3u);
        CHECK(p[0] == "9");
        CHECK(p[1] == "8");
        CHECK(p[2] == "7");
    }

    // DefaultGpt2: unbounded digit chunking, space-only letter prefix, case-sensitive contractions
    {
        const auto p = pretokenize_dfa("123456 (hello) 've 'VE", PreTokenizerKind::DefaultGpt2);
        CHECK(p[0] == "123456");
        bool saw_ve = false;
        for (auto sv : p) {
            if (sv == "'ve") saw_ve = true;
        }
        CHECK(saw_ve);
    }

    // Multilingual Unicode + emojis + trailing whitespace + invalid UTF-8 bytes
    {
        const std::string text = "caf\xC3\xA9 \xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 "
                                 "\xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x9A\x80  \xFF ";
        const auto p = pretokenize_dfa(text, PreTokenizerKind::Llama3);
        std::string joined;
        for (auto sv : p) joined.append(sv);
        CHECK(joined == text);
    }
}

TEST_CASE("WP1.8: BPE merge engine, special-token trie, EOG/EOM, and SentencePiece fallback") {
    Tokenizer tok = make_test_bpe_tokenizer();
    CHECK(tok.valid());
    CHECK(tok.uses_gpt2_byte_encoding());
    CHECK(tok.is_eog(tok.eos_token_id(), false));
    CHECK(tok.is_eog(tok.eot_token_id(), false));
    CHECK_FALSE(tok.is_eog(tok.eom_token_id(), false)); // Critical ATEM invariant!
    CHECK(tok.is_eog(tok.eom_token_id(), true));
    CHECK(tok.is_special(tok.bos_token_id()));
    CHECK_FALSE(tok.is_special(0));
    CHECK(tok.eog_token_ids(false).size() == 2u);
    CHECK(tok.eog_token_ids(true).size() == 3u);

    // BPE merges: "hello world" -> BOS + ["hello", " world"]
    auto enc = tok.encode("hello world", EncodeOptions{true, false, true});
    REQUIRE(enc.ok());
    REQUIRE(enc.value().size() == 3u);
    CHECK(enc.value()[0] == tok.bos_token_id());
    CHECK(enc.value()[1] == 259); // "hello"
    CHECK(enc.value()[2] == 264); // "Ġworld"
    CHECK(tok.decode(enc.value(), true) == "hello world");

    // Special token splitting (parse_special=true vs false) + non-duplicated BOS!
    const std::string atem = "<|begin_of_text|><|start|>assistant to=self<|message|>hello<|eom|><|eot|>";
    auto enc_sp = tok.encode(atem, EncodeOptions{true, true, true});
    REQUIRE(enc_sp.ok());
    CHECK(enc_sp.value().front() == tok.bos_token_id());
    // BOS must NOT be duplicated when input already begins with <|begin_of_text|>
    CHECK(enc_sp.value()[1] == tok.find_token_id("<|start|>"));
    CHECK(enc_sp.value().back() == tok.eos_token_id());
    CHECK(tok.decode(enc_sp.value(), false) == atem + "<|end_of_text|>");

    // parse_special=false encodes `<|start|>` as ordinary subword bytes instead of control token ID
    auto enc_no_sp = tok.encode("<|start|>hello", EncodeOptions{false, false, false});
    REQUIRE(enc_no_sp.ok());
    const int32_t start_id = tok.find_token_id("<|start|>");
    for (int32_t id : enc_no_sp.value()) {
        CHECK(id != start_id);
    }
    CHECK(tok.decode(enc_no_sp.value(), false) == "<|start|>hello");

    // Partial special prefix `<|star` must NOT stall or lose bytes
    auto enc_partial = tok.encode("<|star hello", EncodeOptions{false, false, true});
    REQUIRE(enc_partial.ok());
    CHECK(tok.decode(enc_partial.value(), false) == "<|star hello");

    // SentencePiece / Unigram Viterbi fallback (model == "llama")
    TokenizerSpec spm{};
    spm.model = TokenizerModel::SentencePiece;
    spm.tokens = {"<unk>", "<s>", "</s>", "\xE2\x96\x81", "\xE2\x96\x81hello", "\xE2\x96\x81world", "h", "e", "l", "o", "<0x21>"};
    spm.scores = {-100.0f, 0.0f, 0.0f, -5.0f, -1.0f, -1.0f, -4.0f, -4.0f, -4.0f, -4.0f, -10.0f};
    spm.bos_token_id  = 1;
    spm.eos_token_id  = 2;
    spm.unk_token_id  = 0;
    spm.add_bos_token = true;
    auto spm_res = Tokenizer::from_spec(std::move(spm));
    REQUIRE(spm_res.ok());
    auto spm_enc = spm_res.value().encode_prompt("hello world!", true);
    REQUIRE(spm_enc.ok());
    CHECK(spm_enc.value()[0] == 1);
    CHECK(spm_enc.value()[1] == 4); // ▁hello
    CHECK(spm_enc.value()[2] == 5); // ▁world
    CHECK(spm_enc.value()[3] == 10); // <0x21> '!'
    CHECK(spm_res.value().decode(spm_enc.value(), true) == "hello world!");

    // Error paths: empty vocab & uninitialized tokenizer
    Tokenizer empty;
    CHECK_FALSE(empty.encode("hi").ok());
    CHECK(empty.token_text(999).empty());
    CHECK(empty.decode_token_bytes(-1).empty());
    CHECK_FALSE(Tokenizer::from_spec(TokenizerSpec{}).ok());
}

TEST_CASE("WP1.8: StreamingDetokenizer 1-byte-at-a-time UTF-8 boundary fuzzing") {
    Tokenizer tok = make_test_bpe_tokenizer();
    const std::string sample = "Hi caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x9A\x80\xF0\x9F\x94\xA5 end!";

    // Feed 1 raw byte token at a time (splitting every 2-, 3-, and 4-byte UTF-8 sequence!)
    StreamingDetokenizer detok(&tok);
    std::string reassembled;
    for (unsigned char b : sample) {
        const std::string chunk = detok.push_token(static_cast<int32_t>(b), false);
        // Every emitted chunk MUST be 100% valid complete UTF-8!
        size_t pos = 0u;
        while (pos < chunk.size()) {
            const auto d = decode_utf8_at(chunk, pos);
            CHECK(d.valid);
            pos += d.length;
        }
        reassembled += chunk;
    }
    CHECK_FALSE(detok.has_pending_bytes());
    reassembled += detok.flush();
    CHECK(reassembled == sample);

    // Truncated trailing 4-byte emoji (only first 2 bytes) -> buffered until flush(), emits U+FFFD!
    detok.reset();
    CHECK(detok.push_bytes("\xF0\x9F").empty());
    CHECK(detok.has_pending_bytes());
    CHECK(detok.flush() == "\xEF\xBF\xBD");
    CHECK_FALSE(detok.has_pending_bytes());

    // Definitely invalid byte in middle -> emits U+FFFD immediately without stalling valid following ASCII
    detok.reset();
    CHECK(detok.push_bytes("\xFF""ok") == "\xEF\xBF\xBD""ok");
    CHECK(detok.push_bytes("\xE0\x80""a") == "\xEF\xBF\xBD\xEF\xBF\xBD""a");
}

TEST_CASE("WP1.8: Real Muse-Glimmer 202k inkling2 tokenizer & 17 KiB chat template (if present)") {
    const std::filesystem::path muse_path =
        R"(M:\pyroclast\Muse-Glimmer-1.5-30B-INT4\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)";
    if (!std::filesystem::exists(muse_path)) {
        MESSAGE("Skipping optional real Muse GGUF test (file not present)");
        return;
    }

    auto tok_res = Tokenizer::load_from_gguf_path(muse_path);
    REQUIRE(tok_res.ok());
    const auto& tok = tok_res.value();
    CHECK(tok.vocab_size() == 202048u);
    CHECK(tok.bos_token_id() == 200000);
    CHECK(tok.eos_token_id() == 200001);
    CHECK(tok.eom_token_id() == 200007);
    CHECK(tok.eot_token_id() == 200008);
    CHECK(tok.is_eog(200001, false));
    CHECK(tok.is_eog(200008, false));
    CHECK_FALSE(tok.is_eog(200007, false));
    CHECK(tok.is_eog(200007, true));

    // Round-trip ASCII, code, JSON, multilingual UTF-8, emojis, and ATEM control tokens
    const std::string probe =
        "<|begin_of_text|><|start|>assistant to=self<|message|>"
        "Let's check {\"x\": 123456, \"msg\": \"caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x9A\x80\"}!"
        "<|eom|><|start|>assistant to=user<|message|>All good.<|eot|>";
    auto ids = tok.encode(probe, EncodeOptions{true, false, true});
    REQUIRE(ids.ok());
    CHECK(ids.value().front() == 200000);
    CHECK(ids.value().back() == 200008);
    CHECK(tok.decode(ids.value(), false) == probe);

    // Render the REAL 17 KiB Muse Jinja template with system, tools (including namespace!), tool_calls
    // (with JSON-string arguments!), tool_result, reasoning_effort, and response_format!
    auto eng_res = ChatTemplateEngine::create(
        tok.chat_template(),
        std::string(tok.token_text(tok.bos_token_id())),
        std::string(tok.token_text(tok.eos_token_id())));
    REQUIRE(eng_res.ok());
    CHECK(eng_res.value().is_muse_atem());
    CHECK(eng_res.value().recommended_parser_format() == ParserFormat::MuseAtem);

    ChatTemplateInput ci{};
    ci.epoch_seconds_override = 1772000000LL;
    ci.reasoning_effort       = "medium";
    ci.add_generation_prompt  = true;
    ci.messages = nlohmann::ordered_json::array({
        {{"role", "system"}, {"content", "Be concise."}},
        {{"role", "user"}, {"content", "Weather in Seattle?"}},
        {
            {"role", "assistant"},
            {"reasoning_content", "Need to query weather tool."},
            {"content", "Checking now."},
            {"tool_calls", nlohmann::ordered_json::array({
                {
                    {"id", "call_w1"},
                    {"type", "function"},
                    {"function", {
                        {"name", "get_weather"},
                        {"arguments", "{\"city\":\"Seattle\",\"units\":\"metric\"}"}, // string -> auto-deserialized!
                    }},
                },
            })},
        },
        {
            {"role", "tool"},
            {"tool_call_id", "call_w1"},
            {"content", "58F and rainy"},
        },
    });
    ci.tools = nlohmann::ordered_json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "get_weather"},
                {"description", "Fetch weather"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {{"city", {{"type", "string"}}}}},
                    {"required", nlohmann::ordered_json::array({"city"})},
                }},
            }},
        },
        {
            {"type", "namespace"},
            {"name", "fs"},
            {"description", "Filesystem ops"},
            {"defer_loading", true},
            {"tools", nlohmann::ordered_json::array({
                {
                    {"type", "function"},
                    {"function", {
                        {"name", "read"},
                        {"description", "Read file"},
                        {"defer_loading", false},
                        {"parameters", {{"type", "object"}}},
                    }},
                },
            })},
        },
    });
    ci.response_format = {
        {"type", "json_schema"},
        {"json_schema", {{"schema", {{"type", "object"}}}}},
    };

    auto rendered = eng_res.value().render(ci);
    REQUIRE(rendered.ok());
    const std::string& out = rendered.value();
    CHECK(out.find("<|begin_of_text|><|start|>system<|message|>") == 0u);
    CHECK(out.find("Reasoning strength: 32.") != std::string::npos);
    CHECK(out.find("<atem:function_calls>") != std::string::npos);
    CHECK(out.find("<atem:parameter name=\"city\">Seattle</atem:parameter>") != std::string::npos);
    CHECK(out.find("<tool_output name=\"get_weather\">") != std::string::npos);
    CHECK(out.ends_with("<|start|>assistant"));
}

// ===========================================================================
// 2. ChatTemplateEngine Unit Tests (Synthetic + Fallback + Extensions)
// ===========================================================================
TEST_CASE("WP1.8: ChatTemplateEngine preprocessing, filters, tool-call arg coercion & fallback") {
    // Generation tags & sameas preprocessing
    const std::string pre = preprocess_jinja_template(
        "{%- generation %}hello{%- endgeneration %} "
        "{% if a is sameas false and b is not sameas false and c is sameas true and d is not sameas none %}ok{% endif %}");
    CHECK(pre.find("generation") == std::string::npos);
    CHECK(pre.find("sameas") == std::string::npos);

    // Fallback ChatML when template source is empty
    {
        auto fb = ChatTemplateEngine::create("", "<|bos|>", "<|eos|>");
        REQUIRE(fb.ok());
        CHECK(fb.value().uses_fallback());
        CHECK(fb.value().recommended_parser_format() == ParserFormat::Plain);
        ChatTemplateInput ci{};
        ci.messages = nlohmann::ordered_json::array({
            {{"role", "system"}, {"content", "Sys"}},
            {{"role", "user"}, {"content", nlohmann::ordered_json::array({{{"type", "text"}, {"text", "Hi"}}})}},
        });
        auto r = fb.value().render(ci);
        REQUIRE(r.ok());
        CHECK(r.value() == "<|bos|><|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }

    // Custom Jinja template exercising replace, unique(case_sensitive), sort, strftime_now, object tool args
    {
        FakeClock clk;
        const std::string tmpl =
            "{{ bos_token }}"
            "{%- set items = ['b', 'A', 'a', 'b'] | unique(case_sensitive=true) | sort(case_sensitive=true) -%}"
            "{{ items | join(',') }}|{{ 'x<|y' | replace('<|', '< |') }}|{{ strftime_now('%Y') }}|"
            "{%- for m in messages -%}"
            "{%- if m.tool_calls is defined -%}"
            "{%- for tc in m.tool_calls -%}"
            "{{ tc.function.name }}:{{ tc.function.arguments.k }}"
            "{%- endfor -%}"
            "{%- endif -%}"
            "{%- endfor -%}";
        auto eng = ChatTemplateEngine::create(tmpl, "<BOS>", "<EOS>", &clk);
        REQUIRE(eng.ok());
        ChatTemplateInput ci{};
        ci.messages = nlohmann::ordered_json::array({
            {
                {"role", "assistant"},
                {"tool_calls", nlohmann::ordered_json::array({
                    {{"id", "c0"}, {"type", "function"}, {"function", {{"name", "fn"}, {"arguments", "{\"k\":\"val\"}"}}}},
                })},
            },
        });
        auto r = eng.value().render(ci);
        REQUIRE(r.ok());
        CHECK(r.value() == "<BOS>A,a,b|x< |y|2026|fn:val");
    }

    // Invalid Jinja template returns CorruptFormat
    CHECK_FALSE(ChatTemplateEngine::create("{% if unclosed").ok());
}

// ===========================================================================
// 3. Streaming ATEM & <think> Output Parsers — 1-Byte-At-A-Time Fuzzing!
// ===========================================================================
TEST_CASE("WP1.8: StreamingOutputParser ATEM & <think> 1-byte-at-a-time streaming invariance") {
    CHECK(parser_format_name(ParserFormat::Plain) == "plain");
    CHECK(parser_format_name(ParserFormat::MuseAtem) == "muse_atem");
    CHECK(parser_format_name(ParserFormat::GenericThink) == "generic_think");
    CHECK(unescape_xml_entities("A &amp; B &lt;C&gt; &quot;D&quot; &#39;E&#39; &apos;F&apos; &#65; &#x42; &unknown;") ==
          "A & B <C> \"D\" 'E' 'F' A B &unknown;");

    const std::string atem_stream =
        " to=self<|message|>Let me check the weather.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Looking it up!<|eom|>"
        "<|start|>assistant to=get_weather<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">San &amp; Francisco</atem:parameter>\n"
        "<atem:parameter name=\"padded\">  keep spaces  </atem:parameter>\n"
        "<atem:parameter name=\"days\">3</atem:parameter>\n"
        "<atem:parameter name=\"zip\">007</atem:parameter>\n"
        "<atem:parameter name=\"metric\">true</atem:parameter>\n"
        "<atem:parameter name=\"raw\">false</atem:parameter>\n"
        "<atem:parameter name=\"extra\">null</atem:parameter>\n"
        "<atem:parameter name=\"meta\">{\"k\":[1,2]}</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
        "<|start|>assistant to=calc<|message|>{\"a\":10,\"b\":20}<|eom|>"
        "<|start|>assistant to=user<|message|>It is sunny!<|eot|>";

    auto run_atem = [&](size_t step_size) {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, 0u, true});
        std::string content;
        std::string reasoning;
        std::vector<ToolCallDelta> tools;
        auto collect = [&](const std::vector<OutputDelta>& ds) {
            for (const auto& d : ds) {
                if (d.kind == DeltaKind::Content) content += d.text;
                else if (d.kind == DeltaKind::Reasoning) reasoning += d.text;
                else tools.push_back(d.tool_call);
            }
        };
        for (size_t i = 0u; i < atem_stream.size(); i += step_size) {
            collect(p.feed(std::string_view(atem_stream).substr(i, std::min(step_size, atem_stream.size() - i))));
        }
        collect(p.finish());
        return std::tuple{content, reasoning, tools};
    };

    const auto [c_full, r_full, t_full] = run_atem(atem_stream.size());
    const auto [c_1b,   r_1b,   t_1b]   = run_atem(1u);
    const auto [c_3b,   r_3b,   t_3b]   = run_atem(3u);

    CHECK(r_full == "Let me check the weather.");
    CHECK(c_full == "Looking it up!It is sunny!");
    REQUIRE(t_full.size() == 2u);
    CHECK(t_full[0].id == "call_0");
    CHECK(t_full[0].name == "get_weather");
    const auto args0 = nlohmann::json::parse(t_full[0].arguments);
    CHECK(args0["city"] == "San & Francisco");
    CHECK(args0["padded"] == "  keep spaces  ");
    CHECK(args0["days"] == 3);
    CHECK(args0["zip"] == "007");
    CHECK(args0["metric"] == true);
    CHECK(args0["raw"] == false);
    CHECK(args0["extra"].is_null());
    CHECK(args0["meta"]["k"][1] == 2);
    CHECK(t_full[1].id == "call_1");
    CHECK(t_full[1].name == "calc");
    CHECK(nlohmann::json::parse(t_full[1].arguments)["b"] == 20);

    // Exact 1-byte and 3-byte chunk invariance!
    CHECK(c_1b == c_full);
    CHECK(r_1b == r_full);
    REQUIRE(t_1b.size() == t_full.size());
    CHECK(t_1b[0].arguments == t_full[0].arguments);
    CHECK(t_1b[1].arguments == t_full[1].arguments);
    CHECK(c_3b == c_full);
    CHECK(r_3b == r_full);

    // Plain fallback on non-ATEM text (e.g. Toy-Muse) + reasoning_budget_tokens enforcement
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, 0u, true});
        std::string out;
        for (char ch : std::string("testing plain text")) {
            for (const auto& d : p.feed(std::string_view(&ch, 1u))) out += d.text;
        }
        for (const auto& d : p.finish()) out += d.text;
        CHECK(out == "testing plain text");
    }
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, 2u, true});
        (void)p.feed(" to=self<|message|>");
        CHECK(p.in_reasoning());
        CHECK_FALSE(p.note_token_generated());
        auto d1 = p.feed("tok1 ");
        CHECK(p.note_token_generated()); // Hits budget of 2
        CHECK(p.reasoning_budget_exceeded());
        auto d2 = p.feed("suppressed");
        CHECK(d2.empty());
        CHECK(d1.size() == 1u);
    }

    // Generic <think>...</think> + <tool_call>{...}</tool_call> 1-byte-at-a-time invariance
    const std::string think_stream =
        "<think>step 1</think>Hello <tool_call>{\"name\":\"search\",\"arguments\":{\"q\":\"rocm\"}}</tool_call> world!";
    StreamingOutputParser gt(OutputParserConfig{ParserFormat::GenericThink, 0u, true});
    std::string gc, gr;
    std::vector<ToolCallDelta> gtools;
    for (char ch : think_stream) {
        for (const auto& d : gt.feed(std::string_view(&ch, 1u))) {
            if (d.kind == DeltaKind::Content) gc += d.text;
            else if (d.kind == DeltaKind::Reasoning) gr += d.text;
            else gtools.push_back(d.tool_call);
        }
    }
    for (const auto& d : gt.finish()) {
        if (d.kind == DeltaKind::Content) gc += d.text;
        else if (d.kind == DeltaKind::Reasoning) gr += d.text;
        else gtools.push_back(d.tool_call);
    }
    CHECK(gr == "step 1");
    CHECK(gc == "Hello  world!");
    REQUIRE(gtools.size() == 1u);
    CHECK(gtools[0].name == "search");
    CHECK(nlohmann::json::parse(gtools[0].arguments)["q"] == "rocm");
}

// ===========================================================================
// 4. Live ApiKeyStore, RuntimeConfigStore & MemdClient Tests
// ===========================================================================
TEST_CASE("WP1.8: ApiKeyStore parsing, auth headers & live hot-reload via FakeFs/FakeClock") {
    FakeFs    fs;
    FakeClock clk;
    const std::filesystem::path kf = "/etc/valinor/keys.txt";
    fs.put(kf, "# comment\n\nalice:sk-alice-123\nsk-bob-456 # bob\nsk-bare-789\n", 100);

    ApiKeyStore store(&fs, &clk);
    CHECK_FALSE(store.auth_enabled());
    CHECK(store.authorize("", "").allowed);

    REQUIRE(store.configure_key_file(kf, 0).ok());
    CHECK(store.auth_enabled());
    CHECK(store.key_count() == 3u);
    CHECK(store.reload_count() == 1u);

    // Authorization: Bearer (case-insensitive) & Anthropic x-api-key
    auto a1 = store.authorize("Bearer sk-alice-123", "");
    CHECK(a1.allowed);
    CHECK(a1.key_name == "alice");

    auto a2 = store.authorize("", "sk-bob-456");
    CHECK(a2.allowed);
    CHECK(a2.key_name == "bob");

    auto a3 = store.authorize("bearer sk-bare-789", "");
    CHECK(a3.allowed);
    CHECK(a3.key_name == "key_1");

    CHECK_FALSE(store.authorize("", "").allowed);
    CHECK_FALSE(store.authorize("Bearer wrong", "").allowed);

    // Hot-add charlie & revoke alice without recreating store!
    fs.put(kf, "charlie:sk-charlie-999\n", 200);
    auto a_revoked = store.authorize("Bearer sk-alice-123", "");
    CHECK_FALSE(a_revoked.allowed);
    CHECK(store.reload_count() == 2u);

    auto a_added = store.authorize("Bearer sk-charlie-999", "");
    CHECK(a_added.allowed);
    CHECK(a_added.key_name == "charlie");

    // Inline key fallback
    store.set_inline_key("sk-inline-000", "cli");
    CHECK(store.authorize("Bearer sk-inline-000", "").key_name == "cli");
}

TEST_CASE("WP1.8: RuntimeConfigStore /dev/reconfigure validation & actions") {
    RuntimeConfigStore store;
    CHECK_FALSE(store.dev_reconfigure_enabled());
    auto denied = store.apply_json({{"no_graphs", true}});
    CHECK_FALSE(denied.ok());
    CHECK(denied.error_code() == core::ErrorCode::PermissionDenied);

    store.set_dev_reconfigure_enabled(true);
    auto act = store.apply_json({
        {"no_graphs", true},
        {"reasoning_effort", "xhigh"},
        {"reasoning_budget", 512},
        {"default_temp", 0.4},
        {"default_top_p", 0.9},
        {"default_top_k", 40},
        {"default_min_p", 0.05},
        {"draft_n_max", 12},
        {"tree_alpha", 0.8},
        {"tree_min_p", 0.01},
        {"decode_deadline_ms", 25},
        {"loop_count", 2},
        {"profile_roofline", true},
        {"env", {{"FOO", "bar"}, {"NUM", 7}, {"FLAG", true}}},
        {"reset_graphs", true},
        {"clear_kv", true},
        {"clear_prompt_cache", true},
        {"reset_metrics", true},
    });
    REQUIRE(act.ok());
    CHECK(act.value().graphs_toggled);
    CHECK(act.value().tree_config_changed);
    CHECK(act.value().loop_count_changed);
    CHECK(act.value().reset_graphs);
    CHECK(act.value().clear_kv);
    CHECK(act.value().clear_prompt_cache);
    CHECK(act.value().reset_metrics);

    const auto j = store.to_json();
    CHECK(j["generation"] == 1);
    CHECK(j["no_graphs"] == true);
    CHECK(j["reasoning_effort"] == "xhigh");
    CHECK(j["loop_count"] == 2);
    CHECK(j["env"]["FOO"] == "bar");
    CHECK(j["env"]["NUM"] == "7");
    CHECK(j["env"]["FLAG"] == "1");

    // Delete env key via null
    REQUIRE(store.apply_json({{"env", {{"FOO", nullptr}}}}).ok());
    CHECK_FALSE(store.to_json()["env"].contains("FOO"));

    // Invalid field rejections
    CHECK_FALSE(store.apply_json({{"reasoning_effort", "invalid"}}).ok());
    CHECK_FALSE(store.apply_json({{"draft_n_max", 99}}).ok());
    CHECK_FALSE(store.apply_json({{"loop_count", 0}}).ok());
    CHECK_FALSE(store.apply_json({{"default_temp", -1.0}}).ok());
    CHECK_FALSE(store.apply_json({{"default_top_p", 0.0}}).ok());
    CHECK_FALSE(store.apply_json({{"default_min_p", 2.0}}).ok());
    CHECK_FALSE(store.apply_json(nlohmann::json::array()).ok());
}

TEST_CASE("WP1.8: valinor-memd wire protocol framing & parsers") {
    auto req = format_memd_open_request("/models/muse.gguf");
    REQUIRE(req.ok());
    CHECK(req.value() == "OPEN /models/muse.gguf\n");
    CHECK_FALSE(format_memd_open_request("").ok());
    CHECK_FALSE(format_memd_open_request("/bad\npath").ok());
    CHECK(format_memd_status_request() == "STATUS\n");

    auto ok_rep = parse_memd_open_response("OK 12345678\r\n");
    REQUIRE(ok_rep.ok());
    CHECK(ok_rep.value().ok);
    CHECK(ok_rep.value().size_bytes == 12345678u);

    auto err_rep = parse_memd_open_response("ERR not cached\n");
    REQUIRE(err_rep.ok());
    CHECK_FALSE(err_rep.value().ok);
    CHECK(err_rep.value().error_reason == "not cached");
    CHECK_FALSE(parse_memd_open_response("GARBAGE").ok());

    auto st_rep = parse_memd_status_response("OK\nFILE 1048576 /models/a.gguf\n2097152 /models/b.gguf\n");
    REQUIRE(st_rep.ok());
    CHECK(st_rep.value().files.size() == 2u);
    CHECK(st_rep.value().total_resident_bytes == 3145728u);
    CHECK_FALSE(parse_memd_status_response("ERR daemon busy\n").ok());
    CHECK_FALSE(parse_memd_status_response("").ok());

    MappedMemdFile mf;
    CHECK_FALSE(mf.valid());
    MappedMemdFile mf2(std::move(mf));
    CHECK_FALSE(mf2.valid());
#if !defined(__linux__)
    CHECK_FALSE(MemdClient::is_supported_platform());
    CHECK(MemdClient::open_file("/run/valinor-memd.sock", "/m.gguf").error_code() ==
          core::ErrorCode::UnsupportedHardware);
    CHECK(MemdClient::query_status("/run/valinor-memd.sock").error_code() ==
          core::ErrorCode::UnsupportedHardware);
#endif
}

// ===========================================================================
// 5. Multi-Protocol JSON Translation & CPU ServerScheduler End-to-End Tests
// ===========================================================================
TEST_CASE("WP1.8: OpenAI, Anthropic, Responses & Control-Plane protocol formatters") {
    RuntimeConfigSnapshot defaults{};

    // OpenAI completions
    {
        auto r = parse_openai_completions_request({
            {"prompt", nlohmann::json::array({1, 2, 3})},
            {"max_tokens", 16},
            {"temperature", 0.0},
            {"seed", 42},
            {"logprobs", 3},
            {"logit_bias", {{"5", 1.5}}},
            {"stop", "END"},
            {"loop_count", 2},
        }, defaults, "toy-muse");
        REQUIRE(r.ok());
        CHECK(r.value().raw_prompt_tokens.size() == 3u);
        CHECK(r.value().sampling.top_logprobs == 3u);
        CHECK(r.value().sampling.logit_bias.at(5) == doctest::Approx(1.5f));
        CHECK(r.value().loop_count_override.value() == 2u);
    }

    // Anthropic /v1/messages (system array + cache_control + thinking + tool_use + tool_result)
    {
        auto r = parse_anthropic_messages_request({
            {"model", "muse-1.5"},
            {"max_tokens", 128},
            {"system", nlohmann::json::array({
                {{"type", "text"}, {"text", "You are Valinor."}, {"cache_control", {{"type", "ephemeral"}}}},
            })},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 512}}},
            {"tools", nlohmann::json::array({
                {{"name", "ping"}, {"description", "Ping host"}, {"input_schema", {{"type", "object"}}}},
            })},
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", "ping localhost"}},
                {{"role", "assistant"}, {"content", nlohmann::json::array({
                    {{"type", "thinking"}, {"thinking", "Need ping"}},
                    {{"type", "tool_use"}, {"id", "tu_1"}, {"name", "ping"}, {"input", {{"host", "localhost"}}}},
                })}},
                {{"role", "user"}, {"content", nlohmann::json::array({
                    {{"type", "tool_result"}, {"tool_use_id", "tu_1"}, {"tool_call_id", "tu_1"}, {"content", "ok"}},
                })}},
            })},
            {"stop_sequences", nlohmann::json::array({"HALT"})},
        }, defaults, "muse-1.5");
        REQUIRE(r.ok());
        CHECK(r.value().has_ephemeral_cache_hint);
        CHECK(r.value().reasoning_budget_tokens == 512u);
        CHECK(r.value().chat_input.reasoning_effort == "medium");
        CHECK(r.value().chat_input.tools.size() == 1u);
        CHECK(r.value().stop_sequences.size() == 1u);
    }

    // OpenAI /v1/responses (instructions + input items + text.format json_schema + reasoning.effort)
    {
        auto r = parse_openai_responses_request({
            {"instructions", "Return JSON."},
            {"input", nlohmann::json::array({
                {{"type", "message"}, {"role", "user"}, {"content", nlohmann::json::array({
                    {{"type", "input_text"}, {"text", "Give status"}},
                })}},
            })},
            {"reasoning", {{"effort", "low"}}},
            {"text", {{"format", {{"type", "json_schema"}, {"schema", {{"type", "object"}}}}}}},
            {"max_output_tokens", 64},
        }, defaults, "muse-1.5");
        REQUIRE(r.ok());
        CHECK(r.value().chat_input.reasoning_effort == "low");
        CHECK(r.value().grammar_spec.has_value());
        CHECK(r.value().max_tokens == 64u);
    }

    // Response & control-plane formatting
    InferenceResult ir{};
    ir.request_id        = "req_1";
    ir.model             = "toy-muse";
    ir.created_unix      = 1772000000LL;
    ir.reasoning_content = "thought";
    ir.content           = "answer";
    ir.tool_calls.push_back(ToolCallDelta{0u, "call_0", "fn", "{\"a\":1}"});
    ir.finish_reason     = "tool_calls";
    ir.prompt_tokens     = 10u;
    ir.completion_tokens = 5u;
    ir.prompt_ms         = 10.0;
    ir.predicted_ms      = 20.0;
    ir.logprobs.push_back(TokenLogprobEntry{"ans", 42, -0.25f, {{"ans", -0.25f}}});

    const auto j_cmpl = format_openai_completions_json(ir);
    CHECK(j_cmpl["choices"][0]["text"] == "answer");
    CHECK(j_cmpl["timings"]["predicted_n"] == 5);
    const auto j_chat = format_openai_chat_json(ir);
    CHECK(j_chat["choices"][0]["message"]["reasoning_content"] == "thought");
    CHECK(j_chat["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "fn");
    const auto j_anth = format_anthropic_message_json(ir);
    CHECK(j_anth["stop_reason"] == "tool_use");
    CHECK(j_anth["content"].size() == 3u);
    const auto j_resp = format_openai_responses_json(ir);
    CHECK(j_resp["object"] == "response");
    CHECK(j_resp["output"].size() == 3u);

    ServerMetricsSnapshot ms{};
    ms.model_id     = "toy-muse";
    ms.architecture = "muse-glimmer";
    ms.world_size   = 2u;
    ms.slots.push_back(SlotSnapshot{0u, SlotPhase::Decode, "req_1", "alice", 10u, 10u, 5u, 100.0, 50.0, 3.2, false});
    const std::string prom = format_prometheus_metrics(ms);
    CHECK(prom.find("valinor:engine_info{engine=\"valinor-native\"") != std::string::npos);
    CHECK(prom.find("valinor:requests_total") != std::string::npos);
    const auto snap_j = format_snapshot_json(ms);
    CHECK(snap_j["engine"] == "valinor-native");
    CHECK(snap_j["slots"][0]["state"] == "decode");
    CHECK(format_health_json("toy-muse", "muse-glimmer", 1u)["engine"] == "valinor-native");
    CHECK(format_models_json("toy-muse", "muse-glimmer", 2048u, 100)["data"][0]["owned_by"] == "valinor-native");
}

TEST_CASE("WP1.8: ServerScheduler CPU end-to-end streaming, ATEM parsing, cancel & reconfigure") {
    Tokenizer tok = make_test_bpe_tokenizer();
    const std::string scripted_text =
        " to=self<|message|>hello<|eom|><|start|>assistant to=user<|message|>hello world<|eot|>";
    auto scripted_ids = tok.encode(scripted_text, EncodeOptions{false, false, true});
    REQUIRE(scripted_ids.ok());

    auto mock_runner = std::make_unique<MockRunner>(scripted_ids.value());
    MockRunner* raw_runner = mock_runner.get();

    auto tmpl = ChatTemplateEngine::create("{{ bos_token }}<|start|>assistant", "<|begin_of_text|>", "<|end_of_text|>");
    REQUIRE(tmpl.ok());
    RuntimeConfigStore rcfg;
    rcfg.set_dev_reconfigure_enabled(true);

    SchedulerConfig scfg{};
    scfg.model_id             = "mock-muse";
    scfg.enable_grammar_cache = false;
    scfg.auto_detect_parser   = false;
    scfg.forced_parser_format = ParserFormat::MuseAtem;

    ServerScheduler sched(scfg, std::move(mock_runner), nullptr, std::move(tok), std::move(tmpl.value()), &rcfg);
    sched.start();

    InferenceRequest req{};
    req.protocol            = ApiProtocol::OpenAiChatCompletions;
    req.is_chat             = true;
    req.stream              = true;
    req.max_tokens          = 64u;
    req.chat_input.messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}});
    req.loop_count_override = 2u;

    auto handle = sched.submit(req);
    std::string streamed_content;
    std::string streamed_reasoning;
    bool completed = false;
    StreamEvent ev{};
    while (handle.pop_event(ev)) {
        if (ev.kind == StreamEvent::Kind::Delta) {
            if (ev.delta.kind == DeltaKind::Content) streamed_content += ev.delta.text;
            if (ev.delta.kind == DeltaKind::Reasoning) streamed_reasoning += ev.delta.text;
        } else if (ev.kind == StreamEvent::Kind::Completed) {
            completed = true;
            CHECK(ev.result.content == "hello world");
            CHECK(ev.result.reasoning_content == "hello");
            CHECK(ev.result.finish_reason == "stop");
        }
    }
    CHECK(completed);
    CHECK(streamed_content == "hello world");
    CHECK(streamed_reasoning == "hello");
    CHECK(raw_runner->loop_count == 1u); // Restored after per-request override!

    // Apply live reconfigure actions via worker thread
    auto act = rcfg.apply_json({
        {"no_graphs", true},
        {"reset_graphs", true},
        {"clear_kv", true},
        {"loop_count", 3},
        {"reset_metrics", true},
    });
    REQUIRE(act.ok());
    REQUIRE(sched.apply_reconfigure(act.value()).ok());
    CHECK_FALSE(raw_runner->graphs_enabled);
    CHECK(raw_runner->reset_graphs_calls >= 1u);
    CHECK(raw_runner->clear_kv_calls >= 1u);
    CHECK(raw_runner->loop_count == 3u);
    CHECK(sched.metrics_snapshot().requests_total == 0u);

    // clear_prompt_cache reconfigure path + stop-sequence + length finish + non-streaming wait_for_result
    auto act_pc = rcfg.apply_json({{"clear_prompt_cache", true}, {"draft_n_max", 10}});
    REQUIRE(act_pc.ok());
    REQUIRE(sched.apply_reconfigure(act_pc.value()).ok());
    CHECK(raw_runner->clear_prefix_calls >= 1u);

    // Non-streaming raw prompt with stop sequence
    {
        InferenceRequest r_stop{};
        r_stop.protocol       = ApiProtocol::OpenAiCompletions;
        r_stop.is_chat        = false;
        r_stop.stream         = false;
        r_stop.raw_prompt     = "hi";
        r_stop.max_tokens     = 32u;
        r_stop.stop_sequences = {"world"};
        auto res = sched.submit(r_stop).wait_for_result();
        REQUIRE(res.ok());
        CHECK(res.value().finish_reason == "stop");
    }

    // Raw token array prompt hitting max_tokens length limit + ephemeral cache hint
    {
        InferenceRequest r_len{};
        r_len.protocol                 = ApiProtocol::OpenAiCompletions;
        r_len.is_chat                  = false;
        r_len.stream                   = false;
        r_len.raw_prompt_tokens        = {10, 11, 12};
        r_len.max_tokens               = 2u;
        r_len.has_ephemeral_cache_hint = true;
        auto res = sched.submit(r_len).wait_for_result();
        REQUIRE(res.ok());
        CHECK(res.value().finish_reason == "length");
        CHECK(sched.metrics_snapshot().ephemeral_cache_hints >= 1u);
    }

    // Empty prompt fallback & prompt > max_ctx error & bad loop_count_override error
    {
        InferenceRequest r_empty{};
        r_empty.protocol   = ApiProtocol::OpenAiCompletions;
        r_empty.is_chat    = false;
        r_empty.raw_prompt = "";
        r_empty.max_tokens = 1u;
        CHECK(sched.submit(r_empty).wait_for_result().ok());

        InferenceRequest r_big{};
        r_big.protocol = ApiProtocol::OpenAiCompletions;
        r_big.is_chat  = false;
        r_big.raw_prompt_tokens.assign(2000u, 10);
        r_big.max_tokens = 1u;
        CHECK_FALSE(sched.submit(r_big).wait_for_result().ok());

        InferenceRequest r_bad_lc{};
        r_bad_lc.protocol            = ApiProtocol::OpenAiCompletions;
        r_bad_lc.is_chat             = false;
        r_bad_lc.raw_prompt          = "hi";
        r_bad_lc.max_tokens          = 1u;
        r_bad_lc.loop_count_override = 0u;
        CHECK_FALSE(sched.submit(r_bad_lc).wait_for_result().ok());

        // Grammar requested when cache disabled -> error
        InferenceRequest r_gram{};
        r_gram.protocol     = ApiProtocol::OpenAiCompletions;
        r_gram.is_chat      = false;
        r_gram.raw_prompt   = "hi";
        r_gram.max_tokens   = 1u;
        r_gram.grammar_spec = engine::spec::GrammarSpec::json_builtin();
        CHECK_FALSE(sched.submit(r_gram).wait_for_result().ok());
    }

    // Cancel handle before / during processing & submit when stopped
    sched.stop();
    CHECK(sched.apply_reconfigure(ReconfigureActions{}).ok());
    {
        InferenceRequest r_stopped{};
        r_stopped.protocol   = ApiProtocol::OpenAiCompletions;
        r_stopped.is_chat    = false;
        r_stopped.raw_prompt = "hi";
        auto h = sched.submit(r_stopped);
        h.cancel();
        CHECK(h.is_cancelled());
        CHECK_FALSE(h.wait_for_result().ok());
    }
    JobHandle null_h(nullptr);
    StreamEvent dummy_ev{};
    CHECK_FALSE(null_h.pop_event(dummy_ev));
    null_h.cancel();
}

// ===========================================================================
// 6. Exhaustive Zone 1 Branch & Edge-Case Coverage Suite (ADR-0010 >=95%/90%)
// ===========================================================================
TEST_CASE("WP1.8 Zone 1: Tokenizer GGUF loading variants, malformed merges, Unicode digits & UTF-8 errors") {
    // Direct GgufFile construction covering all model/pre branches, scores, merges, chat_template, add_eos
    auto make_gguf = [](std::string model, std::string pre) {
        core::GgufFile g{};
        auto str_kv = [](std::string s) {
            core::GgufValue v;
            v.type = core::GgufValueType::String;
            v.data = std::move(s);
            return v;
        };
        auto i32_kv = [](int32_t x) {
            core::GgufValue v;
            v.type = core::GgufValueType::Int32;
            v.data = x;
            return v;
        };
        auto bool_kv = [](bool b) {
            core::GgufValue v;
            v.type = core::GgufValueType::Bool;
            v.data = b;
            return v;
        };
        g.kv["tokenizer.model"]          = str_kv(std::move(model));
        g.kv["tokenizer.pre"]            = str_kv(std::move(pre));
        g.kv["tokenizer.bos_token_id"]   = i32_kv(0);
        g.kv["tokenizer.eos_token_id"]   = i32_kv(1);
        g.kv["tokenizer.padding_token_id"] = i32_kv(2);
        g.kv["tokenizer.mask_token_id"]  = i32_kv(3);
        g.kv["tokenizer.unknown_token_id"] = i32_kv(4);
        g.kv["tokenizer.add_bos_token"]  = bool_kv(true);
        g.kv["tokenizer.add_eos_token"]  = bool_kv(true);
        g.kv["tokenizer.chat_template"]  = str_kv("{{ bos_token }}hi");

        core::GgufArray toks;
        toks.element_type = core::GgufValueType::String;
        for (const char* s : {"<|bos|>", "<|eos|>", "<|eom_id|>", "<|eot_id|>", "<unk>", "a", "b", "ab", " ", "<0xab>", "<0xAB>", "<0xZZ>"}) {
            toks.elements.push_back(str_kv(s));
        }
        toks.element_count = toks.elements.size();
        g.kv["tokenizer.tokens"] = core::GgufValue{core::GgufValueType::Array, toks};

        core::GgufArray tts;
        tts.element_type = core::GgufValueType::Int32;
        for (int32_t t : {3, 3, 3, 3, 2, 1, 1, 1, 1, 6, 6, 1}) {
            tts.elements.push_back(i32_kv(t));
        }
        tts.element_count = tts.elements.size();
        g.kv["tokenizer.token_type"] = core::GgufValue{core::GgufValueType::Array, tts};

        core::GgufArray scs;
        scs.element_type = core::GgufValueType::Float32;
        for (size_t i = 0; i < toks.elements.size(); ++i) {
            scs.elements.push_back(core::GgufValue{core::GgufValueType::Float32, -1.0f});
        }
        scs.element_count = scs.elements.size();
        g.kv["tokenizer.scores"] = core::GgufValue{core::GgufValueType::Array, scs};

        core::GgufArray mgs;
        mgs.element_type = core::GgufValueType::String;
        // Include valid merge + malformed merges (no space, missing operand, missing merged result)
        for (const char* m : {"a b", "nospace", "missing b", "b a"}) {
            mgs.elements.push_back(str_kv(m));
        }
        mgs.element_count = mgs.elements.size();
        g.kv["tokenizer.merges"] = core::GgufValue{core::GgufValueType::Array, mgs};
        return g;
    };

    {
        auto t_l3 = Tokenizer::from_gguf_file(make_gguf("gpt2", "llama3"));
        REQUIRE(t_l3.ok());
        CHECK(t_l3.value().pre_tokenizer() == PreTokenizerKind::Llama3);
        CHECK(t_l3.value().eom_token_id() == 2);
        CHECK(t_l3.value().eot_token_id() == 3);
        CHECK(t_l3.value().padding_token_id() == 2);
        CHECK(t_l3.value().mask_token_id() == 3);
        CHECK(t_l3.value().unk_token_id() == 4);
        CHECK(t_l3.value().default_add_bos());
        CHECK(t_l3.value().default_add_eos());
        CHECK(t_l3.value().model_type() == TokenizerModel::ByteBpe);
        CHECK_FALSE(t_l3.value().uses_gpt2_byte_encoding());
        CHECK(t_l3.value().decode_token_bytes(9, false) == std::string(1, '\xAB'));
        // Encode repeated merge pairs "abab" (tests priority queue left_idx tie-break!) + unknown/byte fallback
        auto enc_unk = t_l3.value().encode("abab z \xAB", EncodeOptions{false, false, false});
        REQUIRE(enc_unk.ok());
        CHECK(t_l3.value().decode(enc_unk.value(), false).find("abab") != std::string::npos);

        // Also test <|eot|> auto-discovery and punct + newline run ("!\n\r")
        TokenizerSpec eot_spec{};
        eot_spec.tokens = {"a", "<|eot|>"};
        auto t_eot = Tokenizer::from_spec(std::move(eot_spec));
        REQUIRE(t_eot.ok());
        CHECK(t_eot.value().eot_token_id() == 1);
        CHECK(pretokenize_dfa("!\n\r", PreTokenizerKind::Inkling2).size() == 1u);
    }
    {
        auto t_q2 = Tokenizer::from_gguf_file(make_gguf("llama", "qwen2"));
        REQUIRE(t_q2.ok());
        CHECK(t_q2.value().model_type() == TokenizerModel::SentencePiece);
        CHECK(t_q2.value().pre_tokenizer() == PreTokenizerKind::Qwen2);
    }
    {
        auto t_unk = Tokenizer::from_gguf_file(make_gguf("custom_unknown", "other"));
        REQUIRE(t_unk.ok());
        CHECK(t_unk.value().model_type() == TokenizerModel::Unknown);
        CHECK(t_unk.value().pre_tokenizer() == PreTokenizerKind::DefaultGpt2);
    }

    // GgufShardedModel + missing tokens + missing path errors
    core::GgufShardedModel sharded;
    CHECK_FALSE(Tokenizer::from_gguf_sharded(sharded).ok());
    sharded.shards.push_back(core::GgufFile{});
    CHECK_FALSE(Tokenizer::from_gguf_sharded(sharded).ok());
    FakeFs empty_fs;
    CHECK_FALSE(Tokenizer::load_from_gguf_path("/nonexistent.gguf", &empty_fs).ok());

    // Pre-tokenizer edge cases: Unicode digits (Arabic/Devanagari/Fullwidth), Unicode whitespace, punct->contraction
    const std::string uni =
        "\xD9\xA1\xE0\xA5\xA8\xEF\xBC\x93"          // Arabic 1, Devanagari 2, Fullwidth 3
        "\xC2\xA0\xE3\x80\x80"                      // NBSP + Ideographic space
        "foo,'s bar!!'ll \n\r  "
        "A'm B'd C're D've";
    const auto pieces = pretokenize_dfa(uni, PreTokenizerKind::Inkling2);
    std::string joined;
    for (auto sv : pieces) joined.append(sv);
    CHECK(joined == uni);

    // StreamingDetokenizer edge cases: nullptr tokenizer, empty push, incomplete 2/3/4-byte prefixes & bad continuations
    StreamingDetokenizer null_detok(nullptr);
    CHECK(null_detok.push_token(0).empty());
    CHECK(null_detok.push_bytes("").empty());
    CHECK(null_detok.flush().empty());

    StreamingDetokenizer d2;
    CHECK(d2.push_bytes("\xC3").empty()); // Incomplete 2-byte -> flush gives U+FFFD
    CHECK(d2.flush() == "\xEF\xBF\xBD");
    CHECK(d2.push_bytes("\xE4\xB8").empty()); // Incomplete 3-byte
    CHECK(d2.push_bytes("\xAD") == "\xE4\xB8\xAD");
    CHECK(d2.push_bytes("\xF0\x9F\x9A").empty()); // Incomplete 4-byte
    CHECK(d2.flush() == "\xEF\xBF\xBD");
    CHECK(d2.push_bytes("\xED\xA0""x") == "\xEF\xBF\xBD\xEF\xBF\xBD""x");
    CHECK(d2.push_bytes("\xF0\x80""x") == "\xEF\xBF\xBD\xEF\xBF\xBD""x");
    CHECK(d2.push_bytes("\xF4\x90""x") == "\xEF\xBF\xBD\xEF\xBF\xBD""x");
    CHECK(d2.push_bytes("\xF0\x9F\x20") == "\xEF\xBF\xBD\xEF\xBF\xBD ");
}

TEST_CASE("WP1.8 Zone 1: ChatTemplateEngine filters, errors & edge branches") {
    // replace with count limit & empty needle, unique case-insensitive + non-string, sort reverse + attribute, strftime_now default
    const std::string tmpl =
        "{{ 'aaa' | replace('a', 'b', 2) }}|"
        "{{ 'abc' | replace('', 'x') }}|"
        "{{ ['A', 'a', 1, 1] | unique | join(',') }}|"
        "{{ [{'k':'b'}, {'k':'a'}] | sort(attribute='k', reverse=true) | map(attribute='k') | join(',') }}|"
        "{{ strftime_now() }}|{{ extra_v }}<think>";
    auto eng_res = ChatTemplateEngine::create(tmpl, "<B>", "<E>");
    REQUIRE(eng_res.ok());
    CHECK(eng_res.value().recommended_parser_format() == ParserFormat::GenericThink);
    CHECK(eng_res.value().bos_token() == "<B>");
    CHECK(eng_res.value().eos_token() == "<E>");
    CHECK_FALSE(eng_res.value().source().empty());

    ChatTemplateInput ci{};
    ci.messages = nlohmann::ordered_json::array({
        nlohmann::ordered_json("non_object_ignored"),
        {
            {"role", "assistant"},
            {"tool_calls", nlohmann::ordered_json::array({
                nlohmann::ordered_json("bad_tc"),
                {{"id", "1"}, {"type", "function"}, {"function", {{"name", "f1"}}}}, // missing args -> {}
                {{"id", "2"}, {"type", "function"}, {"function", {{"name", "f2"}, {"arguments", "{bad json"}}}}, // invalid -> {}
            })},
        },
    });
    ci.extra_context = {{"extra_v", "OK"}};
    auto r = eng_res.value().render(ci);
    REQUIRE(r.ok());
    CHECK(r.value().find("bba|abc|A,1|b,a|") == 0u);
    CHECK(r.value().find("|OK<think>") != std::string::npos);

    // Non-array messages + runtime raise_exception + filter errors (caught as InvalidArgument)
    ChatTemplateInput bad_msgs{};
    bad_msgs.messages = "not_an_array";
    CHECK(eng_res.value().render(bad_msgs).ok());

    auto e_raise = ChatTemplateEngine::create("{{ raise_exception('boom') }}");
    REQUIRE(e_raise.ok());
    CHECK_FALSE(e_raise.value().render(ci).ok());

    auto e_bad_repl = ChatTemplateEngine::create("{{ 'a' | replace('a') }}");
    REQUIRE(e_bad_repl.ok());
    CHECK_FALSE(e_bad_repl.value().render(ci).ok());

    auto e_bad_uniq = ChatTemplateEngine::create("{{ 123 | unique }}");
    REQUIRE(e_bad_uniq.ok());
    CHECK_FALSE(e_bad_uniq.value().render(ci).ok());

    auto e_bad_sort = ChatTemplateEngine::create("{{ 123 | sort }}");
    REQUIRE(e_bad_sort.ok());
    CHECK_FALSE(e_bad_sort.value().render(ci).ok());

    // Fallback with non-object message & add_generation_prompt=false + move assignment + generation right-strip
    auto fb = ChatTemplateEngine::create("", "", "");
    REQUIRE(fb.ok());
    ChatTemplateEngine fb_moved;
    fb_moved = std::move(fb.value());
    ChatTemplateInput fb_in{};
    fb_in.add_generation_prompt = false;
    fb_in.messages = nlohmann::ordered_json::array({nlohmann::ordered_json(42), {{"role", "user"}, {"content", "x"}}});
    CHECK(fb_moved.render(fb_in).value() == "<|im_start|>user\nx<|im_end|>\n");
    CHECK(preprocess_jinja_template("{% generation -%}  hi{% endgeneration %} () is sameas false").find("hi") != std::string::npos);
    auto e_u0 = ChatTemplateEngine::create("{{ unique() }}");
    REQUIRE(e_u0.ok());
    CHECK_FALSE(e_u0.value().render(ci).ok());
    auto e_s0 = ChatTemplateEngine::create("{{ sort() }}");
    REQUIRE(e_s0.ok());
    CHECK_FALSE(e_s0.value().render(ci).ok());
}

TEST_CASE("WP1.8 Zone 1: OutputParser exhaustive ATEM, GenericThink, Plain & XML entity edge cases") {
    // 2/3/4-byte numeric XML entities & malformed entities
    CHECK(unescape_xml_entities("&#233;&#20013;&#x1F680;&#xZZ;&#abc;&#x99999999;&unclosed") ==
          "\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x9A\x80&#xZZ;&#abc;&#x99999999;&unclosed");

    // Plain format
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::Plain});
        CHECK(p.format() == ParserFormat::Plain);
        CHECK_FALSE(p.in_reasoning());
        CHECK_FALSE(p.note_token_generated());
        CHECK(p.feed("").empty());
        auto d = p.feed("abc");
        REQUIRE(d.size() == 1u);
        CHECK(d[0].text == "abc");
        CHECK(p.finish().empty());
    }

    // ATEM edge cases: commentary as reasoning, floats/exponents/invalid numbers, single quotes, stray tags,
    // oversized header, 64+ spaces, <|start|> mid-body, JSON {"name":...,"arguments":...}, finish in all states!
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, 0u, false});
        const std::string s =
            "<|eom|> to=commentary<|message|>comm<|start|>assistant to=tool<|message|>"
            "<atem:function_calls><atem:invoke name='f'>"
            "<atem:parameter name='neg'>-3.14e-2</atem:parameter>"
            "<atem:parameter name='pos'>1e+5</atem:parameter>"
            "<atem:parameter name='dash'>-</atem:parameter>"
            "<atem:parameter name='badf'>1.</atem:parameter>"
            "<atem:parameter name='bade'>1e</atem:parameter>"
            "<atem:parameter name='bade2'>1e+</atem:parameter>"
            "<atem:parameter name='empty'></atem:parameter>"
            "</atem:invoke></atem:function_calls><|eom|>"
            "<|start|>assistant to=t2<|message|>{\"name\":\"explicit\",\"arguments\":{\"k\":1}}<|eom|>"
            "<|start|>assistant to=user<|message|>done<|end_of_text|>ignored_after_done";
        std::string rsn, cnt;
        std::vector<ToolCallDelta> tcs;
        for (const auto& d : p.feed(s)) {
            if (d.kind == DeltaKind::Reasoning) rsn += d.text;
            else if (d.kind == DeltaKind::Content) cnt += d.text;
            else tcs.push_back(d.tool_call);
        }
        for (const auto& d : p.finish()) {
            if (d.kind == DeltaKind::Content) cnt += d.text;
        }
        CHECK(rsn == "comm");
        CHECK(cnt == "done");
        REQUIRE(tcs.size() == 2u);
        CHECK(tcs[1].name == "explicit");
        CHECK(p.tool_calls_emitted() == 2u);
        CHECK(p.reasoning_tokens_used() == 0u);
        p.reset();
        CHECK(p.tool_calls_emitted() == 0u);
    }

    // ATEM oversized malformed header (>256B) + >64 leading spaces + finish() in Self/Commentary/Tool/ExpectHeader
    {
        StreamingOutputParser p1(OutputParserConfig{ParserFormat::MuseAtem});
        const std::string huge_hdr = "to=" + std::string(260u, 'x');
        CHECK_FALSE(p1.feed(huge_hdr).empty());

        StreamingOutputParser p2(OutputParserConfig{ParserFormat::MuseAtem});
        CHECK_FALSE(p2.feed(std::string(70u, ' ')).empty());

        StreamingOutputParser p3(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p3.feed("to");
        auto f3 = p3.finish();
        REQUIRE(f3.size() == 1u);
        CHECK(f3[0].text == "to");

        StreamingOutputParser p4(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p4.feed(" to=self<|message|>partial_<|e");
        CHECK(p4.in_reasoning());
        const auto f4 = p4.finish();
        REQUIRE(f4.size() == 1u);
        CHECK(f4[0].kind == DeltaKind::Reasoning);
        CHECK(f4[0].text == "<|e");

        StreamingOutputParser p4c(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p4c.feed(" to=commentary<|message|>comm_<|e");
        const auto f4c = p4c.finish();
        REQUIRE(f4c.size() == 1u);
        CHECK(f4c[0].kind == DeltaKind::Content);

        StreamingOutputParser p4u(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p4u.feed(" to=user<|message|>usr_<|e");
        const auto f4u = p4u.finish();
        REQUIRE(f4u.size() == 1u);
        CHECK(f4u[0].kind == DeltaKind::Content);

        StreamingOutputParser p5(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p5.feed(" to=tool<|message|>{\"x\":9}");
        auto f5 = p5.finish();
        REQUIRE(f5.size() == 1u);
        CHECK(f5[0].kind == DeltaKind::ToolCall);

        StreamingOutputParser p6(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p6.feed("<|eot|>");
        CHECK(p6.finish().empty());
        StreamingOutputParser p7(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p7.feed("<|end_of_text|>");
        CHECK(p7.finish().empty());
    }

    // GenericThink edge cases: nested function JSON, bad JSON tool fallback, missing name fallback,
    // finish() inside <think> and <tool_call>, and reasoning budget
    {
        StreamingOutputParser g(OutputParserConfig{ParserFormat::GenericThink, 1u, true});
        (void)g.feed("<think>a");
        CHECK(g.in_reasoning());
        CHECK(g.note_token_generated());
        CHECK(g.feed("suppressed").empty());
        (void)g.feed("</think><tool_call>{\"function\":{\"name\":\"nf\",\"arguments\":\"{}\"}}</tool_call>"
                     "<tool_call>not_json</tool_call><tool_call>{}</tool_call>");
        auto f = g.finish();
        CHECK(g.tool_calls_emitted() == 1u);

        StreamingOutputParser g2(OutputParserConfig{ParserFormat::GenericThink});
        (void)g2.feed("<think>unclosed</th");
        REQUIRE(g2.finish().size() == 1u);

        StreamingOutputParser g3(OutputParserConfig{ParserFormat::GenericThink});
        (void)g3.feed("<tool_call>{\"name\":\"late\",\"arguments\":{}}");
        auto f3 = g3.finish();
        REQUIRE(f3.size() == 1u);
        CHECK(f3[0].kind == DeltaKind::ToolCall);
    }
}

TEST_CASE("WP1.8 Zone 1: ApiKeyStore, RuntimeConfigStore, MemdClient & Protocol error/edge coverage") {
    // ApiKeyStore: CRLF, no trailing NL, throttled poll interval, missing file, non-Bearer header
    {
        FakeFs    fs;
        FakeClock clk;
        ApiKeyStore store(&fs, &clk);
        CHECK(store.reload_if_changed(false).value() == false);
        CHECK_FALSE(store.configure_key_file("/missing.txt", 1000).ok());

        const std::filesystem::path kf = "/keys_crlf.txt";
        fs.put(kf, "k1 # comment1\r\n:empty_lhs\r\nempty_rhs:\r\n# just comment\r\n  # \r\nnamed:secret", 10);
        REQUIRE(store.configure_key_file(kf, 500).ok());
        // Within poll interval -> skips reload
        fs.put(kf, "named:secret2", 20);
        CHECK(store.reload_if_changed(false).value() == false);
        // Advance clock past poll interval -> reloads!
        clk.steady += 1000;
        CHECK(store.reload_if_changed(false).value() == true);
        CHECK_FALSE(store.authorize("Basic dXNlcjpwYXNz", "").allowed);
        CHECK(store.authorize("Bearer secret2", "").allowed);
    }

    // RuntimeConfigStore: reset() + all invalid type/range branches
    {
        RuntimeConfigStore store;
        RuntimeConfigSnapshot s{};
        s.dev_reconfigure_enabled = true;
        store.reset(s);
        for (const auto& bad : std::vector<nlohmann::json>{
                 {{"no_graphs", "yes"}},
                 {{"reasoning_effort", 123}},
                 {{"reasoning_budget", -1}},
                 {{"default_temp", "hot"}},
                 {{"default_top_p", "high"}},
                 {{"default_top_k", -5}},
                 {{"default_min_p", "low"}},
                 {{"draft_n_max", "five"}},
                 {{"tree_alpha", "half"}},
                 {{"tree_alpha", 0.0}},
                 {{"tree_min_p", "zero"}},
                 {{"tree_min_p", -0.5}},
                 {{"decode_deadline_ms", -1}},
                 {{"profile_roofline", 1}},
                 {{"env", nlohmann::json::array()}},
                 {{"env", {{"k", nlohmann::json::array()}}}},
                 {{"reset_graphs", "true"}},
             }) {
            CHECK_FALSE(store.apply_json(bad).ok());
        }
    }

    // MemdClient: remaining reply/status branches & move assignment
    {
        CHECK_FALSE(parse_memd_open_response("").ok());
        CHECK(parse_memd_open_response("OK").value().ok);
        CHECK_FALSE(parse_memd_open_response("OK abc").ok());
        CHECK_FALSE(parse_memd_open_response("ERR").value().ok);

        auto st1 = parse_memd_status_response("OK 4096\n\nbadline\nnotnum /a\n1024 /b\n");
        REQUIRE(st1.ok());
        CHECK(st1.value().total_resident_bytes == 4096u);
        CHECK_FALSE(parse_memd_status_response("BADHDR\n").ok());

        MappedMemdFile a(-1, nullptr, 0u, "x"), b;
        b = std::move(a);
        CHECK(b.fd() == -1);
        CHECK(b.data() == nullptr);
        CHECK(b.size() == 0u);
        CHECK(b.path() == "x");
    }

    // Protocol parsers & formatters: all remaining valid + error paths + SSE chunks
    {
        RuntimeConfigSnapshot defs{};
        CHECK(slot_phase_name(SlotPhase::Idle) == "idle");
        CHECK(slot_phase_name(SlotPhase::Prefill) == "prefill");
        CHECK(slot_phase_name(SlotPhase::Decode) == "decode");

        // Completions variants & errors
        CHECK_FALSE(parse_openai_completions_request(nlohmann::json::array(), defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request(nlohmann::json::object(), defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", nlohmann::json::array()}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", nlohmann::json::array({1, "x"})}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", nlohmann::json::array({true})}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "x"}, {"loop_count", 0}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "x"}, {"logit_bias", {{"bad", 1.0}}}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "x"}, {"response_format", {{"type", "json_schema"}}}}, defs, "m").ok());

        auto c_full = parse_openai_completions_request({
            {"prompt", nlohmann::json::array({"hello"})},
            {"n_predict", 32},
            {"top_p", 0.8},
            {"top_k", 20},
            {"min_p", 0.05},
            {"repeat_penalty", 1.1},
            {"presence_penalty", 0.2},
            {"frequency_penalty", 0.3},
            {"stream", true},
            {"logprobs", true},
            {"top_logprobs", 5},
            {"stop", nlohmann::json::array({"A", "B"})},
            {"response_format", {{"type", "json_object"}}},
        }, defs, "m");
        REQUIRE(c_full.ok());
        CHECK(c_full.value().grammar_spec.has_value());
        CHECK(c_full.value().stop_sequences.size() == 2u);

        auto c_js = parse_openai_completions_request({
            {"prompt", "hi"},
            {"json_schema", {{"type", "object"}}},
        }, defs, "m");
        REQUIRE(c_js.ok());
        CHECK(c_js.value().grammar_spec.has_value());

        // Chat variants & errors
        CHECK_FALSE(parse_openai_chat_request(nlohmann::json::array(), defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request(nlohmann::json::object(), defs, "m").ok());
        auto ch = parse_openai_chat_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"tools", nlohmann::json::array()},
            {"tool_choice", "none"},
            {"max_completion_tokens", 50},
            {"reasoning_budget", 100},
            {"response_format", {{"type", "json_schema"}, {"schema", {{"type", "object"}}}}},
        }, defs, "m");
        REQUIRE(ch.ok());
        CHECK(ch.value().max_tokens == 50u);
        CHECK(ch.value().tool_choice == "none");

        // Anthropic variants & errors
        CHECK_FALSE(parse_anthropic_messages_request(nlohmann::json::array(), defs, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request(nlohmann::json::object(), defs, "m").ok());
        auto anth = parse_anthropic_messages_request({
            {"system", "plain system"},
            {"thinking", {{"type", "disabled"}}},
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({
                    {{"type", "text"}, {"text", "hi"}, {"cache_control", {{"type", "ephemeral"}}}},
                    {{"type", "tool_result"}, {"tool_call_id", "c1"}, {"content", nlohmann::json::array({{{"type", "text"}, {"text", "r"}}})}},
                    {{"type", "tool_result"}, {"tool_call_id", "c2"}, {"content", {{"k", 1}}}},
                })}},
            })},
        }, defs, "m");
        REQUIRE(anth.ok());
        CHECK(anth.value().has_ephemeral_cache_hint);

        auto anth_low = parse_anthropic_messages_request({
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 128}}},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
        }, defs, "m");
        REQUIRE(anth_low.ok());
        CHECK(anth_low.value().chat_input.reasoning_effort == "low");

        auto anth_high = parse_anthropic_messages_request({
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 2048}}},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
        }, defs, "m");
        REQUIRE(anth_high.ok());
        CHECK(anth_high.value().chat_input.reasoning_effort == "high");

        // Responses variants & errors
        CHECK_FALSE(parse_openai_responses_request(nlohmann::json::array(), defs, "m").ok());
        CHECK_FALSE(parse_openai_responses_request(nlohmann::json::object(), defs, "m").ok());
        CHECK_FALSE(parse_openai_responses_request({{"input", 123}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_responses_request({{"input", nlohmann::json::array()}}, defs, "m").ok());
        auto rsp = parse_openai_responses_request({
            {"input", nlohmann::json::array({
                "plain str item",
                {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "42"}},
                {{"type", "message"}, {"role", "user"}, {"content", "direct str"}},
            })},
            {"tools", nlohmann::json::array({
                {{"type", "function"}, {"name", "flat_fn"}, {"description", "d"}, {"parameters", {{"type", "object"}}}},
                {{"type", "function"}, {"function", {{"name", "nested_fn"}}}},
            })},
        }, defs, "m");
        REQUIRE(rsp.ok());
        CHECK(rsp.value().chat_input.tools.size() == 2u);

        // SSE helpers & Anthropic length/stop + malformed tool args fallback
        InferenceResult ir2{};
        ir2.request_id        = "r2";
        ir2.model             = "m";
        ir2.finish_reason     = "length";
        ir2.prompt_tokens     = 5u;
        ir2.completion_tokens = 2u;
        ir2.tool_calls.push_back(ToolCallDelta{0u, "c0", "fn", "not_json"});
        CHECK(format_anthropic_message_json(ir2)["stop_reason"] == "max_tokens");
        CHECK(format_openai_completion_chunk("id", "m", 1, "hi", std::string("stop"), &ir2).find("timings") != std::string::npos);
        CHECK(format_openai_chat_chunk("id", "m", 1, {{"content", "hi"}}, std::string("stop"), &ir2).find("usage") != std::string::npos);
        CHECK(format_openai_completion_chunk("id", "m", 1, "hi").find("timings") == std::string::npos);
        CHECK(format_openai_chat_chunk("id", "m", 1, {{"content", "hi"}}).find("usage") == std::string::npos);
        CHECK(format_sse_event("ping", {{"ok", true}}).find("event: ping\n") == 0u);
        CHECK(format_error_json("bad", "msg")["error"]["type"] == "bad");

        // Real-world OpenAI SDK payloads often explicitly send `null` for unset optional fields!
        auto c_nulls = parse_openai_completions_request({
            {"prompt", "hi"},
            {"max_tokens", nullptr},
            {"n_predict", nullptr},
            {"temperature", nullptr},
            {"top_p", nullptr},
            {"top_k", nullptr},
            {"min_p", nullptr},
            {"repeat_penalty", nullptr},
            {"presence_penalty", nullptr},
            {"frequency_penalty", nullptr},
            {"seed", nullptr},
            {"stream", nullptr},
            {"loop_count", nullptr},
            {"logit_bias", {{"1", "not_num"}}},
            {"logprobs", false},
            {"top_logprobs", 0},
            {"stop", nlohmann::json::array({123, ""})},
            {"response_format", nullptr},
            {"json_schema", nullptr},
        }, defs, "m");
        REQUIRE(c_nulls.ok());

        auto c_null_stop = parse_openai_completions_request({
            {"prompt", "hi"},
            {"stop", ""},
            {"logprobs", 0},
            {"logit_bias", nullptr},
            {"response_format", {{"type", "text"}}},
        }, defs, "m");
        REQUIRE(c_null_stop.ok());

        auto ch_nulls = parse_openai_chat_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"tools", nullptr},
            {"tool_choice", nullptr},
            {"max_completion_tokens", nullptr},
            {"max_tokens", nullptr},
            {"reasoning_budget", -5},
            {"response_format", {{"type", "json_schema"}, {"json_schema", {{"schema", {{"type", "object"}}}}}}},
        }, defs, "m");
        REQUIRE(ch_nulls.ok());
        CHECK(ch_nulls.value().grammar_spec.has_value());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"loop_count", 0},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"response_format", {{"type", "json_schema"}}},
        }, defs, "m").ok());

        // Anthropic & Responses malformed/optional null field handling
        auto anth_edge = parse_anthropic_messages_request({
            {"max_tokens", nullptr},
            {"system", nlohmann::json::array({42, {{"type", "text"}, {"text", "s1"}}, {{"type", "text"}, {"text", "s2"}}})},
            {"tools", nlohmann::json::array({42, {{"name", "t"}}})},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 0}}},
            {"stop_sequences", nlohmann::json::array({42, ""})},
            {"messages", nlohmann::json::array({
                42,
                {{"role", "user"}, {"content", 99}},
                {{"role", "user"}, {"content", nlohmann::json::array({
                    42,
                    {{"type", "text"}, {"text", "a"}},
                    {{"type", "tool_result"}, {"tool_call_id", "c1"}, {"content", nlohmann::json::array({42})}},
                })}},
            })},
        }, defs, "m");
        REQUIRE(anth_edge.ok());
        CHECK_FALSE(parse_anthropic_messages_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"loop_count", 0},
        }, defs, "m").ok());

        auto rsp_edge = parse_openai_responses_request({
            {"instructions", ""},
            {"reasoning", {{"effort", nullptr}}},
            {"tools", nlohmann::json::array({42})},
            {"text", {{"format", {{"type", "text"}}}}},
            {"max_output_tokens", nullptr},
            {"input", nlohmann::json::array({
                42,
                {{"type", "message"}, {"role", "user"}, {"content", nlohmann::json::array({42, {{"type", "input_text"}, {"text", "ok"}}})}},
            })},
        }, defs, "m");
        REQUIRE(rsp_edge.ok());
        CHECK_FALSE(parse_openai_responses_request({
            {"input", "hi"},
            {"text", {{"format", {{"type", "json_schema"}}}}},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_responses_request({
            {"input", "hi"},
            {"loop_count", 0},
        }, defs, "m").ok());

        // Non-streaming formatters with empty logprobs, empty content/reasoning, and stop finish_reason
        InferenceResult ir3{};
        ir3.request_id    = "r3";
        ir3.model         = "m";
        ir3.finish_reason = "stop";
        CHECK(format_openai_completions_json(ir3)["choices"][0]["logprobs"].is_null());
        CHECK(format_anthropic_message_json(ir3)["stop_reason"] == "end_turn");
        CHECK(format_openai_responses_json(ir3)["output"].size() == 1u);

        // ATEM malformed XML attributes edge cases (prefix collision `xname`, unquoted, unclosed, missing `>`)
        StreamingOutputParser px(OutputParserConfig{ParserFormat::MuseAtem});
        const auto dx = px.feed(
            " to=fallback_fn<|message|><atem:function_calls>"
            "<atem:invoke xname=\"ignored\" name = 'good_fn'>"
            "<atem:parameter xname=\"a\" name = unquoted>v1</atem:parameter>"
            "<atem:parameter name=\"unclosed>v2</atem:parameter>"
            "<atem:parameter name=\"ok\">1.5e2</atem:parameter>"
            "<atem:parameter name=\"bad_n\">0.a</atem:parameter>"
            "<atem:parameter name=\"zero\">0</atem:parameter>"
            "</atem:invoke>"
            "<atem:invoke name=\"unclosed_inv\"><atem:parameter name=\"k\">v</atem:parameter>"
            "<|eom|>");
        REQUIRE(dx.size() >= 1u);
        CHECK(dx[0].tool_call.name == "good_fn");
    }
}
