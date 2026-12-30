#include "valinor/engine/spec/grammar_sampler.hpp"

#include "valinor/engine/kernels/tp_sampler.hpp"

#include <dlpack/dlpack.h>
#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <unordered_set>

namespace valinor::engine::spec {

namespace {

uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

xgrammar::VocabType to_xgrammar_vocab_type(GrammarVocabKind kind) noexcept {
    switch (kind) {
        case GrammarVocabKind::Raw:          return xgrammar::VocabType::RAW;
        case GrammarVocabKind::ByteFallback: return xgrammar::VocabType::BYTE_FALLBACK;
        case GrammarVocabKind::ByteLevel:    return xgrammar::VocabType::BYTE_LEVEL;
    }
    return xgrammar::VocabType::RAW;
}

void fill_all_allowed(std::span<uint32_t> words, uint32_t vocab_size) noexcept {
    std::fill(words.begin(), words.end(), 0xFFFFFFFFu);
    const uint32_t rem = vocab_size & 31u;
    if (rem != 0u && !words.empty()) {
        words.back() = (1u << rem) - 1u;
    }
}

void mask_trailing_bits(std::span<uint32_t> words, uint32_t vocab_size) noexcept {
    const uint32_t rem = vocab_size & 31u;
    if (rem != 0u && !words.empty()) {
        words.back() &= (1u << rem) - 1u;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// GrammarSpec
// ---------------------------------------------------------------------------
GrammarSpec GrammarSpec::json_builtin() {
    GrammarSpec s{};
    s.kind = GrammarKind::JsonBuiltin;
    return s;
}

GrammarSpec GrammarSpec::json_schema(std::string schema_json, bool any_ws, bool strict) {
    GrammarSpec s{};
    s.kind           = GrammarKind::JsonSchema;
    s.source         = std::move(schema_json);
    s.any_whitespace = any_ws;
    s.strict_mode    = strict;
    return s;
}

GrammarSpec GrammarSpec::regex(std::string pattern) {
    GrammarSpec s{};
    s.kind   = GrammarKind::Regex;
    s.source = std::move(pattern);
    return s;
}

GrammarSpec GrammarSpec::ebnf(std::string grammar_ebnf, std::string root_rule_name) {
    GrammarSpec s{};
    s.kind      = GrammarKind::Ebnf;
    s.source    = std::move(grammar_ebnf);
    s.root_rule = std::move(root_rule_name);
    return s;
}

uint64_t GrammarSpec::cache_key_hash() const noexcept {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t k = static_cast<uint8_t>(kind);
    const uint8_t flags = (any_whitespace ? 1u : 0u) | (strict_mode ? 2u : 0u);
    h = fnv1a_64_update(h, &k, sizeof(k));
    h = fnv1a_64_update(h, &flags, sizeof(flags));
    h = fnv1a_64_update(h, source.data(), source.size());
    constexpr uint8_t sep = 0xFFu;
    h = fnv1a_64_update(h, &sep, sizeof(sep));
    h = fnv1a_64_update(h, root_rule.data(), root_rule.size());
    return h;
}

// ---------------------------------------------------------------------------
// GrammarMatcher::Impl & GrammarCompilerCache::Impl
// ---------------------------------------------------------------------------
struct GrammarMatcher::Impl {
    xgrammar::GrammarMatcher matcher;
    uint32_t                 vocab_size     = 0u;
    uint32_t                 bitmask_words  = 0u;
    uint32_t                 accepted_depth = 0u;

    Impl(const xgrammar::CompiledGrammar& compiled, bool term_no_stop, uint32_t vs, uint32_t bw)
        : matcher(compiled, std::nullopt, term_no_stop),
          vocab_size(vs),
          bitmask_words(bw) {}
};

struct GrammarCompilerCache::Impl {
    xgrammar::TokenizerInfo   tok_info;
    xgrammar::GrammarCompiler compiler;
    uint32_t                  vocab_size    = 0u;
    uint32_t                  bitmask_words = 0u;
    std::unordered_map<uint64_t, xgrammar::CompiledGrammar> compiled_cache;
    uint64_t                  hits          = 0u;
    uint64_t                  misses        = 0u;

    Impl(xgrammar::TokenizerInfo ti, int max_threads, uint32_t vs, uint32_t bw)
        : tok_info(std::move(ti)),
          compiler(tok_info, max_threads, true),
          vocab_size(vs),
          bitmask_words(bw) {}
};

GrammarCompilerCache::GrammarCompilerCache() = default;
GrammarCompilerCache::~GrammarCompilerCache() = default;
GrammarCompilerCache::GrammarCompilerCache(GrammarCompilerCache&&) noexcept = default;
GrammarCompilerCache& GrammarCompilerCache::operator=(GrammarCompilerCache&&) noexcept = default;

core::Result<GrammarCompilerCache> GrammarCompilerCache::create(
    const std::vector<std::string>& encoded_vocab,
    GrammarVocabKind vocab_kind,
    std::vector<int32_t> stop_token_ids,
    int max_threads) {
    if (encoded_vocab.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "GrammarCompilerCache::create: vocabulary must be non-empty");
    }
    if (max_threads <= 0) {
        max_threads = 1;
    }

    try {
        std::optional<std::vector<int32_t>> stops;
        if (!stop_token_ids.empty()) {
            stops = std::move(stop_token_ids);
        }
        const uint32_t vs = static_cast<uint32_t>(encoded_vocab.size());
        xgrammar::TokenizerInfo tok_info(
            encoded_vocab,
            to_xgrammar_vocab_type(vocab_kind),
            static_cast<int>(vs),
            stops);
        const uint32_t bw = static_cast<uint32_t>(xgrammar::GetBitmaskSize(static_cast<int>(vs)));

        GrammarCompilerCache out;
        out.impl_ = std::make_unique<Impl>(std::move(tok_info), max_threads, vs, bw);
        return out;
    } catch (const std::exception& ex) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            std::string("XGrammar TokenizerInfo init failed: ") + ex.what());
    }
}

core::Result<GrammarMatcher> GrammarCompilerCache::create_matcher(
    const GrammarSpec& spec,
    bool terminate_without_stop_token) {
    if (!impl_) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "GrammarCompilerCache not initialized");
    }

    const uint64_t key = spec.cache_key_hash();
    auto it = impl_->compiled_cache.find(key);
    if (it != impl_->compiled_cache.end()) {
        ++impl_->hits;
        auto m_impl = std::make_unique<GrammarMatcher::Impl>(
            it->second, terminate_without_stop_token, impl_->vocab_size, impl_->bitmask_words);
        return GrammarMatcher(std::move(m_impl));
    }

    // Validate spec inputs before calling XGrammar
    if (spec.kind == GrammarKind::JsonSchema) {
        if (spec.source.empty()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "empty JSON schema");
        }
        auto parsed = nlohmann::json::parse(spec.source, nullptr, false);
        if (parsed.is_discarded() || (!parsed.is_object() && !parsed.is_boolean())) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid JSON schema syntax");
        }
    } else if (spec.kind == GrammarKind::Regex || spec.kind == GrammarKind::Ebnf) {
        if (spec.source.empty()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "empty regex/EBNF grammar source");
        }
    }

    try {
        xgrammar::CompiledGrammar compiled = [&]() {
            switch (spec.kind) {
                case GrammarKind::JsonBuiltin:
                    return impl_->compiler.CompileBuiltinJSONGrammar();
                case GrammarKind::JsonSchema:
                    return impl_->compiler.CompileJSONSchema(
                        spec.source,
                        spec.any_whitespace,
                        std::nullopt,
                        std::nullopt,
                        spec.strict_mode);
                case GrammarKind::Regex:
                    return impl_->compiler.CompileRegex(spec.source);
                case GrammarKind::Ebnf:
                    return impl_->compiler.CompileGrammar(spec.source, spec.root_rule);
            }
            return impl_->compiler.CompileBuiltinJSONGrammar();
        }();

        ++impl_->misses;
        auto [ins_it, inserted] = impl_->compiled_cache.emplace(key, std::move(compiled));
        (void)inserted;
        auto m_impl = std::make_unique<GrammarMatcher::Impl>(
            ins_it->second, terminate_without_stop_token, impl_->vocab_size, impl_->bitmask_words);
        return GrammarMatcher(std::move(m_impl));
    } catch (const std::exception& ex) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            std::string("XGrammar compile failed: ") + ex.what());
    }
}

void GrammarCompilerCache::clear_cache() noexcept {
    if (impl_) {
        impl_->compiled_cache.clear();
        impl_->compiler.ClearCache();
    }
}

bool GrammarCompilerCache::valid() const noexcept {
    return impl_ != nullptr;
}

uint32_t GrammarCompilerCache::vocab_size() const noexcept {
    return impl_ ? impl_->vocab_size : 0u;
}

uint32_t GrammarCompilerCache::bitmask_words() const noexcept {
    return impl_ ? impl_->bitmask_words : 0u;
}

uint64_t GrammarCompilerCache::cache_hits() const noexcept {
    return impl_ ? impl_->hits : 0u;
}

uint64_t GrammarCompilerCache::cache_misses() const noexcept {
    return impl_ ? impl_->misses : 0u;
}

size_t GrammarCompilerCache::cached_grammars() const noexcept {
    return impl_ ? impl_->compiled_cache.size() : 0u;
}

// ---------------------------------------------------------------------------
// GrammarMatcher
// ---------------------------------------------------------------------------
GrammarMatcher::GrammarMatcher() = default;
GrammarMatcher::GrammarMatcher(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GrammarMatcher::~GrammarMatcher() = default;
GrammarMatcher::GrammarMatcher(GrammarMatcher&&) noexcept = default;
GrammarMatcher& GrammarMatcher::operator=(GrammarMatcher&&) noexcept = default;

core::Result<bool> GrammarMatcher::accept_token(int32_t token_id) {
    if (!impl_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GrammarMatcher not initialized");
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= impl_->vocab_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GrammarMatcher::accept_token: token_id out of range");
    }
    if (impl_->matcher.IsTerminated()) {
        return false;
    }
    const bool accepted = impl_->matcher.AcceptToken(token_id);
    if (accepted) {
        ++impl_->accepted_depth;
    }
    return accepted;
}

core::Status GrammarMatcher::rollback(uint32_t n_tokens) {
    if (!impl_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GrammarMatcher not initialized");
    }
    if (n_tokens == 0u) {
        return core::Status::Ok();
    }
    if (n_tokens > impl_->accepted_depth) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "GrammarMatcher::rollback: requested rollback exceeds accepted depth");
    }
    impl_->matcher.Rollback(static_cast<int>(n_tokens));
    impl_->accepted_depth -= n_tokens;
    return core::Status::Ok();
}

void GrammarMatcher::reset() noexcept {
    if (impl_) {
        impl_->matcher.Reset();
        impl_->accepted_depth = 0u;
    }
}

core::Result<bool> GrammarMatcher::fill_next_token_bitmask(std::span<uint32_t> out_words) {
    if (!impl_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GrammarMatcher not initialized");
    }
    if (out_words.size() < impl_->bitmask_words) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "GrammarMatcher::fill_next_token_bitmask: output buffer too small");
    }
    auto target = out_words.subspan(0, impl_->bitmask_words);
    if (impl_->matcher.IsTerminated()) {
        fill_all_allowed(target, impl_->vocab_size);
        return false;
    }

    int64_t  shape[1] = {static_cast<int64_t>(impl_->bitmask_words)};
    DLTensor dl{};
    dl.data        = target.data();
    dl.device      = DLDevice{kDLCPU, 0};
    dl.ndim        = 1;
    dl.dtype       = xgrammar::GetBitmaskDLType();
    dl.shape       = shape;
    dl.strides     = nullptr;
    dl.byte_offset = 0;

    const bool needs_mask = impl_->matcher.FillNextTokenBitmask(&dl, 0);
    if (!needs_mask) {
        fill_all_allowed(target, impl_->vocab_size);
    } else {
        mask_trailing_bits(target, impl_->vocab_size);
    }
    return needs_mask;
}

core::Result<bool> GrammarMatcher::fill_next_token_bitmask_pinned(runtime::HipPinnedBuffer& dst) {
    if (!impl_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GrammarMatcher not initialized");
    }
    const size_t req_bytes = static_cast<size_t>(impl_->bitmask_words) * sizeof(uint32_t);
    if (!dst.valid() || dst.size_bytes() < req_bytes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "GrammarMatcher::fill_next_token_bitmask_pinned: HipPinnedBuffer invalid or too small");
    }
    return fill_next_token_bitmask(
        std::span<uint32_t>(dst.host_as<uint32_t>(), impl_->bitmask_words));
}

core::Status GrammarMatcher::fill_draft_tree_bitmasks(
    const DraftTree& tree,
    std::span<uint32_t> out_masks) {
    if (!impl_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "GrammarMatcher not initialized");
    }
    DraftTree validated = tree;
    if (auto st = validated.finalize_and_validate(); !st.ok()) {
        return st;
    }
    const uint32_t words  = impl_->bitmask_words;
    const size_t   needed = static_cast<size_t>(validated.pad_to) * words;
    if (out_masks.size() < needed) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "GrammarMatcher::fill_draft_tree_bitmasks: out_masks smaller than pad_to * bitmask_words");
    }

    // Initialize all rows to all-allowed (so dummy/unreachable nodes are safe no-ops)
    for (uint32_t i = 0u; i < validated.pad_to; ++i) {
        fill_all_allowed(out_masks.subspan(static_cast<size_t>(i) * words, words), impl_->vocab_size);
    }

    // Pre-build child adjacency list (at most 16 nodes, stack-allocated zero heap!)
    std::array<std::array<uint32_t, DraftTree::kMaxNodes>, DraftTree::kMaxNodes> children{};
    std::array<uint32_t, DraftTree::kMaxNodes> child_counts{};
    for (uint32_t c = 1u; c < validated.n_nodes; ++c) {
        const uint32_t p = static_cast<uint32_t>(validated.parents[c]);
        children[p][child_counts[p]++] = c;
    }

    // DFS traversal matching DraftTree topology; restores exact matcher state before returning!
    auto visit = [&](auto& self, uint32_t node) -> core::Status {
        auto row = out_masks.subspan(static_cast<size_t>(node) * words, words);
        auto fm  = fill_next_token_bitmask(row);
        if (!fm.ok()) {
            return fm.status();
        }
        if (impl_->matcher.IsTerminated()) {
            return core::Status::Ok();
        }
        for (uint32_t ci = 0u; ci < child_counts[node]; ++ci) {
            const uint32_t child = children[node][ci];
            const int32_t  tok   = validated.tokens[child];
            if (tok < 0 || static_cast<uint32_t>(tok) >= impl_->vocab_size) {
                continue;
            }
            if (impl_->matcher.AcceptToken(tok)) {
                ++impl_->accepted_depth;
                core::Status st = self(self, child);
                impl_->matcher.Rollback(1);
                --impl_->accepted_depth;
                if (!st.ok()) {
                    return st;
                }
            }
        }
        return core::Status::Ok();
    };

    return visit(visit, 0u);
}

bool GrammarMatcher::valid() const noexcept { return impl_ != nullptr; }
bool GrammarMatcher::is_terminated() const noexcept { return impl_ && impl_->matcher.IsTerminated(); }
bool GrammarMatcher::is_completed() const noexcept { return impl_ && impl_->matcher.IsCompleted(); }
uint32_t GrammarMatcher::vocab_size() const noexcept { return impl_ ? impl_->vocab_size : 0u; }
uint32_t GrammarMatcher::bitmask_words() const noexcept { return impl_ ? impl_->bitmask_words : 0u; }
uint32_t GrammarMatcher::accepted_depth() const noexcept { return impl_ ? impl_->accepted_depth : 0u; }

// ---------------------------------------------------------------------------
// CpuFallbackSampler — DRY, XTC, logit_bias, logprobs + Exact Philox Gumbel-Max
// ---------------------------------------------------------------------------
core::Result<CpuSampleResult> CpuFallbackSampler::sample(
    std::span<const float> logits_f32,
    const ExtendedSamplingConfig& cfg,
    std::span<const int32_t> history_tokens,
    std::span<const uint32_t> grammar_bitmask) {
    if (logits_f32.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "CpuFallbackSampler::sample: empty logits");
    }

    const uint32_t vocab_size = static_cast<uint32_t>(logits_f32.size());
    std::vector<float> work(logits_f32.begin(), logits_f32.end());

    // 1. Optional grammar allowed-token bitmask (matches GPU k_apply_grammar_bitmask semantics)
    if (!grammar_bitmask.empty()) {
        const uint32_t req_words = (vocab_size + 31u) / 32u;
        if (grammar_bitmask.size() < req_words) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "CpuFallbackSampler::sample: grammar_bitmask smaller than ceil(vocab/32)");
        }
        bool any_allowed = false;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (((grammar_bitmask[v >> 5u] >> (v & 31u)) & 1u) != 0u) {
                any_allowed = true;
                break;
            }
        }
        if (any_allowed) {
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                if (((grammar_bitmask[v >> 5u] >> (v & 31u)) & 1u) == 0u) {
                    work[v] = -std::numeric_limits<float>::infinity();
                }
            }
        }
    }

    // 2. Explicit additive logit_bias
    for (const auto& [tok_id, bias] : cfg.logit_bias) {
        if (tok_id >= 0 && static_cast<uint32_t>(tok_id) < vocab_size &&
            std::isfinite(work[static_cast<size_t>(tok_id)]) && std::isfinite(bias)) {
            work[static_cast<size_t>(tok_id)] += bias;
        }
    }

    // 3. Standard repeat / presence / frequency penalties over repeat_last_n window
    const bool has_std_penalties =
        (cfg.base.repeat_last_n != 0) &&
        ((cfg.base.repeat_penalty != 1.0f) ||
         (cfg.base.presence_penalty != 0.0f) ||
         (cfg.base.frequency_penalty != 0.0f));
    if (has_std_penalties && !history_tokens.empty()) {
        std::span<const int32_t> pen_window = history_tokens;
        if (cfg.base.repeat_last_n > 0 && static_cast<size_t>(cfg.base.repeat_last_n) < pen_window.size()) {
            pen_window = pen_window.subspan(pen_window.size() - static_cast<size_t>(cfg.base.repeat_last_n));
        }
        std::unordered_map<int32_t, uint32_t> counts;
        counts.reserve(std::min<size_t>(pen_window.size(), 1024u));
        for (int32_t tok : pen_window) {
            if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size) {
                counts[tok] += 1u;
            }
        }
        for (const auto& [tok, cnt] : counts) {
            float& lg = work[static_cast<size_t>(tok)];
            if (!std::isfinite(lg)) {
                continue;
            }
            if (cfg.base.repeat_penalty != 1.0f) {
                lg = (lg > 0.0f) ? (lg / cfg.base.repeat_penalty) : (lg * cfg.base.repeat_penalty);
            }
            lg -= cfg.base.presence_penalty + cfg.base.frequency_penalty * static_cast<float>(cnt);
        }
    }

    // 4. DRY (Don't Repeat Yourself) n-gram sequence repetition penalty
    if (cfg.dry_multiplier > 0.0f && cfg.dry_base > 1.0f && history_tokens.size() >= 2u) {
        const size_t scan_len = (cfg.dry_penalty_last_n > 0u)
                                    ? std::min<size_t>(history_tokens.size(), cfg.dry_penalty_last_n)
                                    : history_tokens.size();
        const auto window = history_tokens.subspan(history_tokens.size() - scan_len);

        std::unordered_set<int32_t> breakers(
            cfg.dry_sequence_breakers.begin(),
            cfg.dry_sequence_breakers.end());

        const int32_t last_tok = window.back();
        if (breakers.find(last_tok) == breakers.end()) {
            std::unordered_map<int32_t, uint32_t> max_match_for_next;
            for (size_t i = 0; i + 1u < window.size(); ++i) {
                if (window[i] != last_tok) {
                    continue;
                }
                const int32_t next_tok = window[i + 1u];
                if (next_tok < 0 || static_cast<uint32_t>(next_tok) >= vocab_size ||
                    breakers.find(next_tok) != breakers.end()) {
                    continue;
                }
                uint32_t mlen = 1u;
                while (mlen <= i && (window.size() - 1u) >= mlen) {
                    const int32_t a = window[i - mlen];
                    const int32_t b = window[window.size() - 1u - mlen];
                    if (a != b || breakers.find(a) != breakers.end()) {
                        break;
                    }
                    ++mlen;
                }
                if (mlen >= cfg.dry_allowed_length) {
                    auto& cur_best = max_match_for_next[next_tok];
                    cur_best = std::max(cur_best, mlen);
                }
            }
            for (const auto& [tok, mlen] : max_match_for_next) {
                float& lg = work[static_cast<size_t>(tok)];
                if (std::isfinite(lg)) {
                    const double exp_pow = static_cast<double>(mlen - cfg.dry_allowed_length);
                    const double penalty = static_cast<double>(cfg.dry_multiplier) *
                                           std::pow(static_cast<double>(cfg.dry_base), exp_pow);
                    lg -= static_cast<float>(penalty);
                }
            }
        }
    }

    // 5. Build sorted candidate table (strict descending logit, lowest token ID tie-break)
    struct Cand {
        float   logit = -std::numeric_limits<float>::infinity();
        int32_t id    = 0;
        float   prob  = 0.0f;
    };
    std::vector<Cand> cands(vocab_size);
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const float lg = std::isnan(work[v]) ? -std::numeric_limits<float>::infinity() : work[v];
        cands[v]       = Cand{lg, static_cast<int32_t>(v), 0.0f};
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.logit != b.logit) {
            return a.logit > b.logit;
        }
        return a.id < b.id;
    });

    // Compute exact log-softmax LSE for logprobs reporting (before temperature/truncation)
    double base_lse = -std::numeric_limits<double>::infinity();
    if (std::isfinite(cands[0].logit)) {
        const double m0 = static_cast<double>(cands[0].logit);
        double sum_e = 0.0;
        for (const auto& c : cands) {
            if (std::isfinite(c.logit)) {
                sum_e += std::exp(static_cast<double>(c.logit) - m0);
            }
        }
        base_lse = m0 + std::log(sum_e);
    }

    CpuSampleResult out{};
    if (cfg.top_logprobs > 0u) {
        const uint32_t n_lp = std::min<uint32_t>(cfg.top_logprobs, vocab_size);
        out.top_logprobs.reserve(n_lp);
        for (uint32_t i = 0u; i < n_lp; ++i) {
            const float lp = std::isfinite(cands[i].logit) && std::isfinite(base_lse)
                                 ? static_cast<float>(static_cast<double>(cands[i].logit) - base_lse)
                                 : -std::numeric_limits<float>::infinity();
            out.top_logprobs.push_back(TokenLogprob{cands[i].id, lp});
        }
    }

    // 6. Greedy path (temperature <= 0)
    if (cfg.base.temperature <= 0.0f) {
        out.token_id       = cands[0].id;
        out.chosen_logprob = std::isfinite(cands[0].logit) && std::isfinite(base_lse)
                                 ? static_cast<float>(static_cast<double>(cands[0].logit) - base_lse)
                                 : -std::numeric_limits<float>::infinity();
        return out;
    }

    // 7. Stochastic path: top_k -> temperature softmax -> min_p -> top_p -> XTC -> Philox Gumbel-Max
    uint32_t active_k = vocab_size;
    if (cfg.base.top_k > 0 && static_cast<uint32_t>(cfg.base.top_k) < active_k) {
        active_k = static_cast<uint32_t>(cfg.base.top_k);
    }

    const float inv_t = 1.0f / cfg.base.temperature;
    const float max_s = std::isfinite(cands[0].logit) ? (cands[0].logit * inv_t) : 0.0f;
    double sum_w = 0.0;
    for (uint32_t i = 0u; i < active_k; ++i) {
        if (std::isfinite(cands[i].logit)) {
            const double w = std::exp(static_cast<double>(cands[i].logit * inv_t - max_s));
            cands[i].prob  = static_cast<float>(w);
            sum_w += w;
        }
    }
    if (sum_w <= 0.0) {
        out.token_id       = cands[0].id;
        out.chosen_logprob = -std::numeric_limits<float>::infinity();
        return out;
    }
    const double inv_sum = 1.0 / sum_w;
    for (uint32_t i = 0u; i < active_k; ++i) {
        cands[i].prob = static_cast<float>(static_cast<double>(cands[i].prob) * inv_sum);
    }

    uint32_t kept = active_k;
    if (cfg.base.min_p > 0.0f && kept > 1u) {
        const float thresh = cfg.base.min_p * cands[0].prob;
        uint32_t m = 1u;
        while (m < kept && cands[m].prob >= thresh) {
            ++m;
        }
        kept = m;
    }
    if (cfg.base.top_p > 0.0f && cfg.base.top_p < 1.0f && kept > 1u) {
        float cum = 0.0f;
        uint32_t m = 0u;
        while (m < kept) {
            cum += cands[m].prob;
            ++m;
            if (cum >= cfg.base.top_p) {
                break;
            }
        }
        kept = std::max<uint32_t>(1u, m);
    }

    // Locally Typical Sampling (Meister et al. 2023)
    if (cfg.base.typical_p > 0.0f && cfg.base.typical_p < 1.0f && kept > 1u) {
        double sum_t = 0.0;
        for (uint32_t i = 0u; i < kept; ++i) {
            sum_t += static_cast<double>(cands[i].prob);
        }
        const double inv_t_norm = (sum_t > 0.0) ? (1.0 / sum_t) : 0.0;
        double entropy = 0.0;
        for (uint32_t i = 0u; i < kept; ++i) {
            cands[i].prob = static_cast<float>(static_cast<double>(cands[i].prob) * inv_t_norm);
            if (cands[i].prob > 0.0f) {
                entropy -= static_cast<double>(cands[i].prob) * std::log(static_cast<double>(cands[i].prob));
            }
        }
        struct TypOrder {
            float    neg_shift;
            uint32_t orig_idx;
        };
        std::vector<TypOrder> ord(kept);
        for (uint32_t i = 0u; i < kept; ++i) {
            const float ns = (cands[i].prob > 0.0f)
                                 ? -std::fabs(-std::log(cands[i].prob) - static_cast<float>(entropy))
                                 : -std::numeric_limits<float>::infinity();
            ord[i] = TypOrder{ns, i};
        }
        std::sort(ord.begin(), ord.end(), [](const TypOrder& a, const TypOrder& b) {
            if (a.neg_shift != b.neg_shift) {
                return a.neg_shift > b.neg_shift;
            }
            return a.orig_idx < b.orig_idx;
        });
        std::vector<Cand> re_cands(kept);
        for (uint32_t i = 0u; i < kept; ++i) {
            re_cands[i] = cands[ord[i].orig_idx];
        }
        for (uint32_t i = 0u; i < kept; ++i) {
            cands[i] = re_cands[i];
        }
        float    cum = 0.0f;
        uint32_t m   = 0u;
        while (m < kept) {
            cum += cands[m].prob;
            ++m;
            if (cum >= cfg.base.typical_p) {
                break;
            }
        }
        kept = std::max<uint32_t>(1u, m);
    }

    // Renormalize surviving [0..kept)
    double sum_kept = 0.0;
    for (uint32_t i = 0u; i < kept; ++i) {
        sum_kept += static_cast<double>(cands[i].prob);
    }
    if (sum_kept > 0.0) {
        for (uint32_t i = 0u; i < kept; ++i) {
            cands[i].prob = static_cast<float>(static_cast<double>(cands[i].prob) / sum_kept);
        }
    }

    // XTC (Exclude Top Choices) using deterministic Philox4x32-10
    uint32_t start_idx = 0u;
    if (cfg.xtc_probability > 0.0f && cfg.xtc_threshold > 0.0f && cfg.xtc_threshold <= 0.5f && kept >= 2u) {
        const float u_xtc = kernels::philox_uniform_f32_cpu(cfg.base.rng_seed, cfg.base.rng_counter, 512u);
        if (u_xtc < cfg.xtc_probability) {
            uint32_t above_count = 0u;
            while (above_count < kept && cands[above_count].prob >= cfg.xtc_threshold) {
                ++above_count;
            }
            if (above_count >= 2u) {
                // Drop top (above_count - 1) most probable tokens, preserving the lowest-prob one above threshold!
                start_idx = above_count - 1u;
                double sum_rem = 0.0;
                for (uint32_t i = start_idx; i < kept; ++i) {
                    sum_rem += static_cast<double>(cands[i].prob);
                }
                if (sum_rem > 0.0) {
                    for (uint32_t i = start_idx; i < kept; ++i) {
                        cands[i].prob = static_cast<float>(static_cast<double>(cands[i].prob) / sum_rem);
                    }
                }
            }
        }
    }

    // Exact Philox4x32-10 Gumbel-Max sampling (identical formula to GPU k_gpu_dfs_reject_sample!)
    float   best_score = -std::numeric_limits<float>::infinity();
    int32_t best_id    = cands[start_idx].id;
    float   best_logit = cands[start_idx].logit;
    for (uint32_t i = start_idx; i < kept; ++i) {
        if (cands[i].prob <= 0.0f) {
            continue;
        }
        const float u = kernels::philox_uniform_f32_cpu(
            cfg.base.rng_seed, cfg.base.rng_counter, 1024u + i);
        const float g = std::log(cands[i].prob) - std::log(-std::log(u));
        if (g > best_score || (g == best_score && cands[i].id < best_id)) {
            best_score = g;
            best_id    = cands[i].id;
            best_logit = cands[i].logit;
        }
    }

    out.token_id       = best_id;
    out.chosen_logprob = std::isfinite(best_logit) && std::isfinite(base_lse)
                             ? static_cast<float>(static_cast<double>(best_logit) - base_lse)
                             : -std::numeric_limits<float>::infinity();
    return out;
}

} // namespace valinor::engine::spec
