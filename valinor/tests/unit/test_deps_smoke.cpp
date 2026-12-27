#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include <httplib.h>
#include <minja/minja.hpp>
#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

// Verify stb_image header parses cleanly under C++20 without defining impl yet.
#define STBI_NO_SIMD
#include <stb_image.h>

#include <string>
#include <vector>

TEST_CASE("Pinned nlohmann_json smoke test") {
    nlohmann::json j = {{"engine", "valinor-native"}, {"milestone", 1}};
    CHECK(j["engine"] == "valinor-native");
    CHECK(j["milestone"] == 1);
}

TEST_CASE("Pinned google/minja Jinja template smoke test") {
    auto root = minja::Parser::parse("Hello {{ name }}!", {});
    auto ctx  = minja::Context::make(nlohmann::ordered_json{{"name", "Valinor"}});
    CHECK(root->render(ctx) == "Hello Valinor!");
}

TEST_CASE("Pinned cpp-httplib type availability smoke test") {
    httplib::Server srv;
    CHECK_FALSE(srv.is_running());
}

TEST_CASE("Pinned XGrammar C++20 standalone compilation and JSON grammar test") {
    std::vector<std::string> vocab = {"{", "}", "\"", "a", ":", "1", " ", ","};
    xgrammar::TokenizerInfo tok_info(vocab, xgrammar::VocabType::RAW, static_cast<int>(vocab.size()));
    xgrammar::GrammarCompiler compiler(tok_info);
    auto compiled = compiler.CompileBuiltinJSONGrammar();
    xgrammar::GrammarMatcher matcher(compiled);
    CHECK_FALSE(matcher.IsTerminated());
    CHECK(matcher.AcceptToken(0)); // '{'
}
