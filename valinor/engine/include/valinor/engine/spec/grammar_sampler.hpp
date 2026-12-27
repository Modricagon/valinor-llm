#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace valinor::engine::spec {

// ---------------------------------------------------------------------------
// 1. XGrammar GPU Token-Bitmask Engine (ADR-0007, Zone 1 Host + GPU Hook)
//    Wraps standalone Apache-2.0 XGrammar behind a clean PIMPL boundary so
//    zero third-party headers leak into Valinor engine public headers.
// ---------------------------------------------------------------------------
enum class GrammarVocabKind : uint8_t {
    Raw          = 0,
    ByteFallback = 1,
    ByteLevel    = 2,
};

enum class GrammarKind : uint8_t {
    JsonBuiltin = 0,
    JsonSchema  = 1,
    Regex       = 2,
    Ebnf        = 3,
};

struct GrammarSpec {
    GrammarKind kind           = GrammarKind::JsonBuiltin;
    std::string source;
    std::string root_rule      = "root";
    bool        any_whitespace = true;
    bool        strict_mode    = true;

    [[nodiscard]] static GrammarSpec json_builtin();
    [[nodiscard]] static GrammarSpec json_schema(
        std::string schema_json,
        bool any_whitespace = true,
        bool strict_mode = true);
    [[nodiscard]] static GrammarSpec regex(std::string pattern);
    [[nodiscard]] static GrammarSpec ebnf(
        std::string grammar_ebnf,
        std::string root_rule_name = "root");

    [[nodiscard]] uint64_t cache_key_hash() const noexcept;
};

class GrammarMatcher;

class GrammarCompilerCache {
public:
    GrammarCompilerCache();
    ~GrammarCompilerCache();

    GrammarCompilerCache(const GrammarCompilerCache&) = delete;
    GrammarCompilerCache& operator=(const GrammarCompilerCache&) = delete;
    GrammarCompilerCache(GrammarCompilerCache&&) noexcept;
    GrammarCompilerCache& operator=(GrammarCompilerCache&&) noexcept;

    [[nodiscard]] static core::Result<GrammarCompilerCache> create(
        const std::vector<std::string>& encoded_vocab,
        GrammarVocabKind vocab_kind = GrammarVocabKind::Raw,
        std::vector<int32_t> stop_token_ids = {},
        int max_threads = 4);

    [[nodiscard]] core::Result<GrammarMatcher> create_matcher(
        const GrammarSpec& spec,
        bool terminate_without_stop_token = false);

    void clear_cache() noexcept;

    [[nodiscard]] bool     valid() const noexcept;
    [[nodiscard]] uint32_t vocab_size() const noexcept;
    [[nodiscard]] uint32_t bitmask_words() const noexcept;
    [[nodiscard]] uint64_t cache_hits() const noexcept;
    [[nodiscard]] uint64_t cache_misses() const noexcept;
    [[nodiscard]] size_t   cached_grammars() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class GrammarMatcher {
public:
    GrammarMatcher();
    ~GrammarMatcher();

    GrammarMatcher(const GrammarMatcher&) = delete;
    GrammarMatcher& operator=(const GrammarMatcher&) = delete;
    GrammarMatcher(GrammarMatcher&&) noexcept;
    GrammarMatcher& operator=(GrammarMatcher&&) noexcept;

    // Advance state with one accepted token (returns false if token violates grammar).
    [[nodiscard]] core::Result<bool> accept_token(int32_t token_id);

    // Roll back n_tokens previously accepted tokens (for speculative tree rejection).
    [[nodiscard]] core::Status rollback(uint32_t n_tokens);

    void reset() noexcept;

    // Fills out_words[0..bitmask_words()-1] with packed uint32 allowed-token bits (< 100 us/token).
    // Returns true if masking is required (not all tokens allowed), false if all tokens allowed
    // (still populates all-ones into out_words so downstream GPU kernels see valid bits).
    [[nodiscard]] core::Result<bool> fill_next_token_bitmask(std::span<uint32_t> out_words);

    // Convenience helper writing bitmask directly into a HipPinnedBuffer for 25 KiB async H2D.
    [[nodiscard]] core::Result<bool> fill_next_token_bitmask_pinned(runtime::HipPinnedBuffer& dst);

    // Populates [tree.pad_to, bitmask_words()] bitmasks along every DFS tree path cleanly
    // while leaving matcher state unchanged (for GPU-constrained speculative verify_tree!).
    [[nodiscard]] core::Status fill_draft_tree_bitmasks(
        const DraftTree& tree,
        std::span<uint32_t> out_masks);

    [[nodiscard]] bool     valid() const noexcept;
    [[nodiscard]] bool     is_terminated() const noexcept;
    [[nodiscard]] bool     is_completed() const noexcept;
    [[nodiscard]] uint32_t vocab_size() const noexcept;
    [[nodiscard]] uint32_t bitmask_words() const noexcept;
    [[nodiscard]] uint32_t accepted_depth() const noexcept;

private:
    friend class GrammarCompilerCache;
    struct Impl;
    explicit GrammarMatcher(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// 2. Extended Sampling & Complete CPU Fallback Sampler (ADR-0006, ADR-0009)
//
//    Standard requests (temp, top_k, top_p, min_p, repeat/presence/frequency,
//    AND XGrammar JSON-schema/regex/CFG!) stay 100% on the fast GPU sampler!
//    CpuFallbackSampler engages ONLY when DRY, XTC, logit_bias, or logprobs
//    are requested, using the exact same deterministic Philox4x32-10 RNG.
// ---------------------------------------------------------------------------
struct ExtendedSamplingConfig {
    SamplingConfig base{};

    // DRY (Don't Repeat Yourself) n-gram sequence penalty
    float                dry_multiplier        = 0.0f;  // <= 0 => disabled
    float                dry_base              = 1.75f; // Exponential base > 1
    uint32_t             dry_allowed_length    = 2u;    // Minimum match length before penalty triggers
    uint32_t             dry_penalty_last_n    = 0u;    // 0 => scan full provided history
    std::vector<int32_t> dry_sequence_breakers;         // Token IDs breaking n-gram continuity

    // XTC (Exclude Top Choices) sampler
    float                xtc_probability       = 0.0f;  // <= 0 => disabled
    float                xtc_threshold         = 0.1f;  // Threshold in (0, 0.5]

    // Explicit additive per-token logit bias
    std::unordered_map<int32_t, float> logit_bias;

    // Request top-N logprobs returned alongside chosen token
    uint32_t             top_logprobs          = 0u;

    [[nodiscard]] bool requires_cpu_fallback() const noexcept {
        return (dry_multiplier > 0.0f) ||
               (xtc_probability > 0.0f) ||
               !logit_bias.empty() ||
               (top_logprobs > 0u);
    }
};

struct TokenLogprob {
    int32_t token_id = -1;
    float   logprob  = 0.0f;
};

struct CpuSampleResult {
    int32_t                   token_id       = -1;
    float                     chosen_logprob = 0.0f;
    std::vector<TokenLogprob> top_logprobs;
};

class CpuFallbackSampler {
public:
    [[nodiscard]] static core::Result<CpuSampleResult> sample(
        std::span<const float> logits_f32,
        const ExtendedSamplingConfig& cfg,
        std::span<const int32_t> history_tokens = {},
        std::span<const uint32_t> grammar_bitmask = {});
};

} // namespace valinor::engine::spec
