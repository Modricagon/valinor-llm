#include "valinor/engine/bench/bench_runner.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>

namespace valinor::engine::bench {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string format_ctx_label(uint32_t tokens) {
    if (tokens >= 1024u && (tokens % 1024u) == 0u) {
        return std::to_string(tokens / 1024u) + "k";
    }
    return std::to_string(tokens);
}

std::string format_int_commas(double val) {
    const long long n = static_cast<long long>(std::llround(val));
    std::string s = std::to_string(std::llabs(n));
    std::string out;
    const size_t len = s.size();
    for (size_t i = 0u; i < len; ++i) {
        if (i > 0u && ((len - i) % 3u) == 0u) {
            out.push_back(',');
        }
        out.push_back(s[i]);
    }
    return (n < 0) ? ("-" + out) : out;
}

double compute_gbps(uint64_t bytes, double ms) noexcept {
    if (bytes == 0u || ms <= 0.0 || !std::isfinite(ms)) {
        return 0.0;
    }
    return static_cast<double>(bytes) / (ms * 1.0e6);
}

template <typename T>
T json_get_or(const nlohmann::json& obj, const char* key, T fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return fallback;
    }
    try {
        return it->get<T>();
    } catch (...) {
        return fallback;
    }
}

} // namespace

std::string_view bench_scale_name(BenchScale scale) noexcept {
    switch (scale) {
        case BenchScale::Standard: return "standard";
        case BenchScale::Quick:    return "quick";
        case BenchScale::Toy:      return "toy";
    }
    return "standard";
}

std::optional<BenchScale> parse_bench_scale(std::string_view text) noexcept {
    const std::string low = to_lower_ascii(text);
    if (low == "standard" || low == "std") return BenchScale::Standard;
    if (low == "quick" || low == "fast")   return BenchScale::Quick;
    if (low == "toy" || low == "tiny")     return BenchScale::Toy;
    return std::nullopt;
}

std::string_view bench_weight_profile_name(bool legacy) noexcept {
    return legacy ? kWeightProfileLegacyBb6 : kWeightProfileAgenticV1;
}

std::vector<BenchPromptSpec> builtin_bench_prompts(bool legacy) {
    if (legacy) {
        return {
            {
                "code",
                "Write a clean C++20 lock-free ring buffer with power-of-two capacity, "
                "acquire/release atomics, try_push, try_pop, and unit tests.",
                0.30,
                {},
            },
            {
                "reasoning",
                "Prove step by step that the sum of the first n odd positive integers equals n^2, "
                "then solve 3x^2 - 14x + 8 = 0 and verify both roots.",
                0.20,
                {},
            },
            {
                "prose",
                "Write three vivid paragraphs describing an early autumn morning in a quiet coastal "
                "lighthouse town as the fog lifts off the harbor and fishing boats head out to sea.",
                0.15,
                {},
            },
            {
                "json",
                "Output a valid JSON object listing four AMD RDNA GPUs with fields name, arch, "
                "vram_gib, bandwidth_gbps, and recommended_quant.",
                0.15,
                {},
            },
            {
                "file_edit",
                "Refactor the following function to return early on empty input and avoid copies:\n"
                "std::vector<int> scale_vec(std::vector<int> v, int k) {\n"
                "  std::vector<int> out;\n"
                "  for (size_t i = 0; i < v.size(); ++i) out.push_back(v[i] * k);\n"
                "  return out;\n"
                "}\nProvide the updated C++20 function and a brief diff summary.",
                0.10,
                {},
            },
            {
                "summarization",
                "Summarize the following release note in four concise bullet points focusing on "
                "memory, throughput, and compatibility:\n"
                "Version 2.4 introduces paged key-value cache blocks with copy-on-write radix prefix "
                "sharing, cutting memory fragmentation by 38% during concurrent long-context serving. "
                "Sliding-window attention layers recycle physical blocks automatically once tokens exit "
                "the 4096-token window, keeping VRAM flat on multi-turn chats. Tensor-parallel decode "
                "uses fused FP16 peer reduction over PCIe P2P, lowering median update latency from "
                "28.5 ms to 18.8 ms on dual GPUs while maintaining identical greedy token outputs across "
                "single-GPU and multi-GPU runs.",
                0.10,
                {},
            },
        };
    }

    // ADR-0012 Rev 2 default internal profile: `agentic_v1` (8 categories, weights sum to 1.00)
    //   - `chat`: 4 sequential short conversational user turns (~10-25 words each)
    //   - `thinking`: concise non-echoing ~40-65-word engineering diagnosis / trade-off prompt
    constexpr std::string_view kChatTurn1 =
        "I'm building a quiet home server for local coding models and backups. "
        "Should I buy a second NVMe drive or a UPS first?";
    return {
        {
            "chat",
            kChatTurn1,
            0.25,
            {
                std::string(kChatTurn1),
                "Makes sense. What battery size would I actually need for a 300-watt machine to shut down cleanly during a power blip?",
                "Got it. Once the UPS is covered, is it better to separate the OS and model weights onto two drives?",
                "Thanks! What single monthly maintenance check would you put on a reminder so those backups don't silently fail?",
            },
        },
        {
            "thinking",
            "After a connection-pool refactor, our API holds 18 ms median latency, but p99 spikes to "
            "2.4 s every five minutes when a background metrics job flushes. CPU stays low, heap is "
            "flat, and SQL plans didn't change, yet active sockets briefly double. Diagnose the likely "
            "cause, weigh timeout tuning versus pool isolation, and outline a quick verification test.",
            0.20,
            {},
        },
        {
            "code",
            "Write a clean C++20 lock-free ring buffer with power-of-two capacity, "
            "acquire/release atomics, try_push, try_pop, and unit tests.",
            0.15,
            {},
        },
        {
            "prose",
            "Write three vivid paragraphs describing an early autumn morning in a quiet coastal "
            "lighthouse town as the fog lifts off the harbor and fishing boats head out to sea.",
            0.10,
            {},
        },
        {
            "file_edit",
            "Refactor the following function to return early on empty input and avoid copies:\n"
            "std::vector<int> scale_vec(std::vector<int> v, int k) {\n"
            "  std::vector<int> out;\n"
            "  for (size_t i = 0; i < v.size(); ++i) out.push_back(v[i] * k);\n"
            "  return out;\n"
            "}\nProvide the updated C++20 function and a brief diff summary.",
            0.10,
            {},
        },
        {
            "summarization",
            "Summarize the following release note in four concise bullet points focusing on "
            "memory, throughput, and compatibility:\n"
            "Version 2.4 introduces paged key-value cache blocks with copy-on-write radix prefix "
            "sharing, cutting memory fragmentation by 38% during concurrent long-context serving. "
            "Sliding-window attention layers recycle physical blocks automatically once tokens exit "
            "the 4096-token window, keeping VRAM flat on multi-turn chats. Tensor-parallel decode "
            "uses fused FP16 peer reduction over PCIe P2P, lowering median update latency from "
            "28.5 ms to 18.8 ms on dual GPUs while maintaining identical greedy token outputs across "
            "single-GPU and multi-GPU runs.",
            0.10,
            {},
        },
        {
            "math",
            "Prove step by step that the sum of the first n odd positive integers equals n^2, "
            "then solve 3x^2 - 14x + 8 = 0 and verify both roots.",
            0.05,
            {},
        },
        {
            "json",
            "Output a valid JSON object listing four AMD RDNA GPUs with fields name, arch, "
            "vram_gib, bandwidth_gbps, and recommended_quant.",
            0.05,
            {},
        },
    };
}

std::map<std::string, double> builtin_bench_weights(bool legacy) {
    std::map<std::string, double> out;
    for (const auto& p : builtin_bench_prompts(legacy)) {
        out.emplace(std::string(p.category), p.weight);
    }
    return out;
}

std::string resolve_bench_weight_profile(const BenchReport& r) {
    if (!r.weight_profile.empty()) {
        return r.weight_profile;
    }
    auto classify_key = [](std::string_view k) noexcept -> std::string_view {
        if (k == "reasoning") {
            return kWeightProfileLegacyBb6;
        }
        if (k == "chat" || k == "thinking" || k == "math") {
            return kWeightProfileAgenticV1;
        }
        return {};
    };
    for (const auto& [k, _] : r.weights) {
        const auto hit = classify_key(k);
        if (!hit.empty()) {
            return std::string(hit);
        }
    }
    for (const auto& c : r.categories) {
        const auto hit = classify_key(c.category);
        if (!hit.empty()) {
            return std::string(hit);
        }
    }
    return {};
}

core::Result<std::vector<uint32_t>> parse_prefill_lengths_csv(std::string_view csv) {
    std::vector<uint32_t> out;
    size_t start = 0u;
    while (start <= csv.size()) {
        size_t comma = csv.find(',', start);
        if (comma == std::string_view::npos) {
            comma = csv.size();
        }
        std::string_view tok = csv.substr(start, comma - start);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.remove_prefix(1u);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.remove_suffix(1u);
        if (!tok.empty()) {
            std::string tmp(tok);
            char* end = nullptr;
            const unsigned long long v = std::strtoull(tmp.c_str(), &end, 10);
            if (end == tmp.c_str() || *end != '\0' || v == 0ull || v > 4194304ull) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "invalid prefill length token: '" + tmp + "'");
            }
            out.push_back(static_cast<uint32_t>(v));
        }
        if (comma == csv.size()) {
            break;
        }
        start = comma + 1u;
    }
    if (out.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "empty prefill lengths CSV");
    }
    return out;
}

std::vector<uint32_t> resolve_prefill_lengths(const BenchConfig& cfg, uint32_t max_ctx) {
    if (cfg.skip_prefill_sweep || max_ctx < 8u) {
        return {};
    }
    const uint32_t safe_cap = (max_ctx > 32u) ? (max_ctx - 16u) : std::max<uint32_t>(4u, max_ctx - 2u);
    std::vector<uint32_t> requested = cfg.prefill_lengths;
    if (requested.empty()) {
        if (cfg.scale == BenchScale::Toy || safe_cap < 512u) {
            requested = {32u, 64u};
        } else {
            // Realistic non-power-of-two BetterBench depths (catches eviction cliffs & partial ubatch tails).
            requested = {1656u, 6024u, 11984u, 23648u};
        }
    }

    std::vector<uint32_t> resolved;
    for (uint32_t len : requested) {
        if (len == 0u) {
            continue;
        }
        if (len <= safe_cap) {
            if (std::find(resolved.begin(), resolved.end(), len) == resolved.end()) {
                resolved.push_back(len);
            }
        }
    }
    if (resolved.empty()) {
        const uint32_t p1 = std::max<uint32_t>(4u, safe_cap / 2u);
        resolved.push_back(p1);
        if (safe_cap > p1) {
            resolved.push_back(safe_cap);
        }
    }
    std::sort(resolved.begin(), resolved.end());
    return resolved;
}

uint32_t resolve_decode_tokens(const BenchConfig& cfg, uint32_t max_ctx) noexcept {
    uint32_t target = (cfg.decode_tokens_explicit || cfg.decode_tokens_override > 0u)
                          ? cfg.decode_tokens_override
                          : 0u;
    if (target == 0u) {
        if (cfg.scale == BenchScale::Toy) {
            target = 16u;
        } else if (!cfg.legacy_weights) {
            // ADR-0012 Rev 2: agentic_v1 defaults to max_tokens = 2048 (stopping naturally on EOS)
            // so thinking models complete </think> and emit real category output.
            target = (cfg.scale == BenchScale::Quick && max_ctx <= 512u)
                         ? 16u
                         : kDefaultAgenticMaxTokens;
        } else if (cfg.scale == BenchScale::Standard) {
            target = 128u;
        } else {
            target = (max_ctx <= 512u) ? 16u : 64u;
        }
    }
    const uint32_t budget = (max_ctx > 48u) ? (max_ctx - 32u) : std::max<uint32_t>(4u, max_ctx / 2u);
    return std::max<uint32_t>(1u, std::min<uint32_t>(target, budget));
}

uint32_t resolve_default_concurrency(BenchScale scale) noexcept {
    return (scale == BenchScale::Standard) ? 8u : 0u;
}

uint32_t resolve_concurrency_steps(
    const BenchConfig& cfg,
    uint32_t max_ctx,
    uint32_t prompt_len) noexcept {
    const uint32_t target = (cfg.concurrency_steps > 0u) ? cfg.concurrency_steps : 32u;
    if (max_ctx <= prompt_len + 4u) {
        return 1u;
    }
    const uint32_t budget = max_ctx - prompt_len - 4u;
    return std::max<uint32_t>(1u, std::min<uint32_t>(target, budget));
}

std::vector<int32_t> encode_bench_prompt(
    const vocab::Tokenizer* tokenizer,
    std::string_view prompt_text,
    uint32_t vocab_size,
    uint32_t target_min_tokens,
    uint32_t max_prompt_tokens,
    uint32_t seed_offset,
    bool parse_special) {
    std::vector<int32_t> ids;
    const uint32_t safe_vocab = std::max<uint32_t>(4u, vocab_size);
    if (tokenizer != nullptr && tokenizer->vocab_size() >= 256u) {
        auto enc = parse_special
                       ? tokenizer->encode_prompt(prompt_text, true)
                       : tokenizer->encode(prompt_text, vocab::EncodeOptions{true, false, false});
        if (enc.ok() && enc.value().size() >= 4u) {
            ids = std::move(enc.value());
        }
    }
    // Deterministic fallback for tiny synthetic/toy vocabularies where text encodes poorly
    if (ids.size() < 4u) {
        ids.clear();
        const uint32_t len = std::clamp<uint32_t>(target_min_tokens, 4u, std::max<uint32_t>(4u, max_prompt_tokens));
        ids.reserve(len);
        uint32_t state = 0x9E3779B9u ^ (seed_offset * 2654435761u);
        for (uint32_t i = 0u; i < len; ++i) {
            state ^= (state << 13u);
            state ^= (state >> 17u);
            state ^= (state << 5u);
            const int32_t tok = static_cast<int32_t>(2u + (state % std::max<uint32_t>(1u, safe_vocab - 2u)));
            ids.push_back(tok);
        }
    }
    if (ids.size() > max_prompt_tokens && max_prompt_tokens > 0u) {
        ids.resize(max_prompt_tokens);
    }
    // Clamp token IDs strictly inside [0, safe_vocab - 1]
    for (int32_t& t : ids) {
        if (t < 0 || static_cast<uint32_t>(t) >= safe_vocab) {
            t = static_cast<int32_t>(2u + (static_cast<uint32_t>(t) % std::max<uint32_t>(1u, safe_vocab - 2u)));
        }
    }
    return ids;
}

std::vector<int32_t> build_cold_prefill_tokens(uint32_t length, uint32_t vocab_size, uint32_t seed) {
    std::vector<int32_t> out;
    out.reserve(length);
    const uint32_t safe_vocab = std::max<uint32_t>(4u, vocab_size);
    uint32_t state = seed ^ (length * 0x45D9F3Bu);
    for (uint32_t i = 0u; i < length; ++i) {
        state ^= (state << 13u);
        state ^= (state >> 17u);
        state ^= (state << 5u);
        out.push_back(static_cast<int32_t>(2u + (state % std::max<uint32_t>(1u, safe_vocab - 2u))));
    }
    return out;
}

std::string extract_bench_assistant_reply(std::string_view raw_text) {
    constexpr std::string_view kAtemUser = "to=user<|message|>";
    std::string_view body = raw_text;
    if (const size_t atem_pos = body.rfind(kAtemUser); atem_pos != std::string_view::npos) {
        body.remove_prefix(atem_pos + kAtemUser.size());
    } else if (const size_t think_end = body.rfind("</think>"); think_end != std::string_view::npos) {
        body.remove_prefix(think_end + 8u);
    }
    constexpr std::string_view kStopTags[] = {
        "<|eom|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|end_of_text|>", "<|endoftext|>", "</s>",
    };
    size_t cut = body.size();
    for (const auto tag : kStopTags) {
        if (const size_t p = body.find(tag); p != std::string_view::npos && p < cut) {
            cut = p;
        }
    }
    body = body.substr(0u, cut);
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.front()))) {
        body.remove_prefix(1u);
    }
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.back()))) {
        body.remove_suffix(1u);
    }
    if (body.empty()) {
        return "Understood.";
    }
    return std::string(body);
}

std::string format_bench_raw_dialogue(const std::vector<BenchChatMessage>& messages) {
    std::string out;
    for (const auto& m : messages) {
        if (!out.empty()) {
            out.push_back('\n');
        }
        out.append(m.role == "assistant" ? "Assistant: " : "User: ");
        out.append(m.content);
    }
    out.append("\nAssistant: ");
    return out;
}

BenchSummary compute_weighted_bench_summary(
    const std::vector<CategoryBenchResult>& categories,
    uint64_t active_weight_bytes,
    double peak_gddr_gbps) {
    BenchSummary s{};
    if (categories.empty()) {
        return s;
    }

    double weight_sum       = 0.0;
    double weighted_tps_acc = 0.0;
    double ttft_sum         = 0.0;
    std::vector<double> all_latencies;

    for (const auto& c : categories) {
        s.total_generated_tokens += c.generated_tokens;
        s.total_updates          += c.updates;
        s.total_decode_ms        += c.decode_ms;
        ttft_sum                 += c.ttft_ms;
        const double w = (c.weight > 0.0) ? c.weight : 1.0;
        weight_sum       += w;
        weighted_tps_acc += c.decode_tok_s * w;
        if (c.decode_tok_s > s.peak_decode_tok_s) {
            s.peak_decode_tok_s = c.decode_tok_s;
            s.peak_category     = c.category;
        }
        all_latencies.insert(all_latencies.end(), c.update_latencies_ms.begin(), c.update_latencies_ms.end());
    }

    s.weighted_decode_tok_s = (weight_sum > 0.0) ? (weighted_tps_acc / weight_sum) : 0.0;
    s.weighted_tok_per_upd  = (s.total_updates > 0u)
                                  ? (static_cast<double>(s.total_generated_tokens) / static_cast<double>(s.total_updates))
                                  : 1.0;
    s.mean_ttft_ms = ttft_sum / static_cast<double>(categories.size());
    if (!all_latencies.empty()) {
        std::sort(all_latencies.begin(), all_latencies.end());
        s.update_p50_ms = compute_percentile_ms(all_latencies, 50.0);
        s.update_p99_ms = compute_percentile_ms(all_latencies, 99.0);
    }
    const uint64_t total_weight_bytes_read = static_cast<uint64_t>(s.total_updates) * active_weight_bytes;
    s.achieved_gbps = compute_gbps(total_weight_bytes_read, s.total_decode_ms);
    s.roofline_pct  = (peak_gddr_gbps > 0.0) ? (s.achieved_gbps / peak_gddr_gbps) * 100.0 : 0.0;
    return s;
}

void apply_calibrated_bandwidth(
    BenchReport& report,
    double calibrated_read_gbps,
    double calibrated_pcie_h2d_gbps) noexcept {
    if (calibrated_read_gbps > 0.0 && std::isfinite(calibrated_read_gbps)) {
        report.calibrated_read_gbps = calibrated_read_gbps;
        report.peak_gddr_gbps       = calibrated_read_gbps;
        for (auto& c : report.categories) {
            c.roofline_pct = (c.achieved_gbps / calibrated_read_gbps) * 100.0;
        }
        report.summary.roofline_pct = (report.summary.achieved_gbps / calibrated_read_gbps) * 100.0;
        if (report.roofline.has_value()) {
            report.roofline->peak_gddr_gbps = calibrated_read_gbps;
            for (auto& p : report.roofline->phases) {
                p.roofline_pct = (p.achieved_gbps / calibrated_read_gbps) * 100.0;
            }
        }
    }
    if (calibrated_pcie_h2d_gbps > 0.0 && std::isfinite(calibrated_pcie_h2d_gbps)) {
        report.calibrated_pcie_h2d_gbps = calibrated_pcie_h2d_gbps;
    }
}

std::string format_bench_report_text(const BenchReport& r) {
    std::ostringstream oss;
    oss << "=== Valinor Native Built-In Benchmark (" << bench_scale_name(r.scale) << ") ===\n";
    oss << "Model:        " << r.model_name << " (" << r.architecture << ")\n";
    oss << "Hardware:     " << (r.hardware_label.empty() ? ("TP=" + std::to_string(r.world_size)) : r.hardware_label)
        << " | max_ctx=" << r.max_ctx
        << " | spec=" << (r.speculative_active ? (r.drafter_label.empty() ? "active" : r.drafter_label) : "off")
        << "\n";
    oss << std::fixed;
    const std::string wp = resolve_bench_weight_profile(r);
    oss << "Mode:         weight_profile=" << (wp.empty() ? std::string(kWeightProfileAgenticV1) : wp)
        << " | prompts=" << (r.chat_template_applied ? "chat_template" : "raw")
        << " | prefill=" << (r.pure_prefill ? "pure_kernel" : "live_taps")
        << " | temp=" << std::setprecision(2) << r.temperature
        << " | seed=" << r.seed;
    if (r.max_tokens > 0u) {
        oss << " | max_tok=" << r.max_tokens;
    }
    if (r.bench_wall_ms > 0.0) {
        oss << " | wall=" << std::setprecision(2) << (r.bench_wall_ms / 1000.0) << "s";
    }
    oss << "\n";
    oss << "\nDecode Categories:\n";
    oss << "Category         Prompt  GenTok  Updates   tok/s  tok/upd   TTFT(ms)   p50(ms)   p99(ms)     GB/s   Roof%\n";
    oss << "-------------- -------- ------- -------- ------- -------- ---------- --------- --------- -------- -------\n";
    for (const auto& c : r.categories) {
        oss << std::left << std::setw(14) << c.category << ' '
            << std::right << std::setw(8) << c.prompt_tokens << ' '
            << std::setw(7) << c.generated_tokens << ' '
            << std::setw(8) << c.updates << ' '
            << std::setw(7) << std::setprecision(1) << c.decode_tok_s << ' '
            << std::setw(8) << std::setprecision(2) << c.tok_per_update << ' '
            << std::setw(10) << std::setprecision(2) << c.ttft_ms << ' '
            << std::setw(9) << std::setprecision(2) << c.update_p50_ms << ' '
            << std::setw(9) << std::setprecision(2) << c.update_p99_ms << ' '
            << std::setw(8) << std::setprecision(1) << c.achieved_gbps << ' '
            << std::setw(6) << std::setprecision(1) << c.roofline_pct << "%\n";
    }
    oss << "\nWeighted Summary:\n";
    oss << "  Decode:   " << std::setprecision(1) << r.summary.weighted_decode_tok_s
        << " tok/s weighted / " << r.summary.peak_decode_tok_s << " tok/s peak (" << r.summary.peak_category << ")\n";
    oss << "  Step:     " << std::setprecision(2) << r.summary.weighted_tok_per_upd
        << " tok/upd | p50=" << r.summary.update_p50_ms
        << " ms | p99=" << r.summary.update_p99_ms
        << " ms | mean TTFT=" << r.summary.mean_ttft_ms << " ms\n";
    oss << "  Roofline: " << std::setprecision(1) << r.summary.achieved_gbps
        << " GB/s / " << r.peak_gddr_gbps << " GB/s (" << r.summary.roofline_pct << "%)";
    if (r.calibrated_read_gbps > 0.0) {
        oss << " [calibrated]";
    }
    oss << "\n";
    if (r.calibrated_pcie_h2d_gbps > 0.0) {
        oss << "  Calib H2D: " << std::setprecision(2) << r.calibrated_pcie_h2d_gbps
            << " GB/s (224 MiB pinned PCIe ceiling)\n";
    }
    if (r.in_engine_h2d.has_value() && r.in_engine_h2d->transfers > 0u) {
        const auto& h2d = *r.in_engine_h2d;
        oss << "  In-Engine H2D DMA: " << std::setprecision(2) << h2d.in_engine_h2d_transfer_gbps
            << " GB/s (" << h2d.transfers << " transfers, "
            << std::setprecision(1) << (static_cast<double>(h2d.total_bytes) / (1024.0 * 1024.0)) << " MiB in "
            << std::setprecision(2) << h2d.total_ms << " ms";
        if (h2d.ffn_transfers > 0u) {
            oss << "; FFN=" << std::setprecision(2) << h2d.ffn_gbps << " GB/s [" << h2d.ffn_transfers << "x]";
        }
        if (h2d.fc_transfers > 0u) {
            oss << "; FC=" << std::setprecision(2) << h2d.fc_gbps << " GB/s [" << h2d.fc_transfers << "x]";
        }
        oss << ")\n";
    }

    if (!r.prefill.empty()) {
        oss << "\nCold Prefill Sweep (" << (r.pure_prefill ? "pure kernel" : "live taps") << "):\n";
        for (const auto& p : r.prefill) {
            oss << "  " << std::setw(6) << format_ctx_label(p.prompt_tokens) << " (" << p.prompt_tokens << " tok): "
                << std::setprecision(1) << p.prefill_tok_s << " tok/s ("
                << std::setprecision(2) << p.elapsed_ms << " ms)\n";
        }
    }
    if (r.concurrency.has_value() && r.concurrency->n_slots > 0u) {
        const auto& cc = *r.concurrency;
        oss << "\nBatched Concurrency Decode (" << cc.n_slots << " slots x " << cc.steps << " steps):\n";
        oss << "  Aggregate: " << std::setprecision(1) << cc.aggregate_tok_s
            << " tok/s (" << cc.generated_tokens << " tok in "
            << std::setprecision(2) << cc.elapsed_ms << " ms | step p50="
            << cc.step_p50_ms << " ms, p99=" << cc.step_p99_ms << " ms)\n";
    }
    if (r.roofline.has_value()) {
        oss << "\n" << format_roofline_text(*r.roofline);
    }
    return oss.str();
}

std::string format_bench_report_markdown(const BenchReport& r) {
    std::ostringstream oss;
    oss << std::fixed;
    const std::string wp = resolve_bench_weight_profile(r);
    oss << "### Valinor Native Benchmark — " << r.model_name << " (`" << r.architecture
        << "`, weight_profile=`" << (wp.empty() ? std::string(kWeightProfileAgenticV1) : wp) << "`)\n\n";
    oss << "| Hardware Config (GPU(s), RAM, PCIe Gen, CPU) | Quant(s) Tested | Decode (Weighted Avg / Peak) | Prefill (by Prompt Size) | Commit / Date |\n";
    oss << "|---|---|---|---|---|\n";

    const std::string hw_col = r.hardware_label.empty()
                                   ? ("TP=" + std::to_string(r.world_size) + " (Valinor Native)")
                                   : r.hardware_label;
    std::ostringstream quant_col;
    quant_col << "`" << (r.quant_label.empty() ? "Native" : r.quant_label) << "` ("
              << format_ctx_label(r.max_ctx) << " ctx";
    if (r.speculative_active) {
        quant_col << ", " << (r.drafter_label.empty() ? "Speculative" : r.drafter_label);
    } else {
        quant_col << ", no drafter";
    }
    quant_col << ")";

    std::ostringstream dec_col;
    dec_col << std::fixed << "**" << std::setprecision(1) << r.summary.weighted_decode_tok_s
            << " t/s** weighted / **" << r.summary.peak_decode_tok_s << " t/s** peak";
    if (!r.summary.peak_category.empty()) {
        dec_col << " (" << r.summary.peak_category << "; `"
                << std::setprecision(2) << r.summary.update_p50_ms << " ms` p50";
        if (r.speculative_active) {
            dec_col << ", `" << std::setprecision(2) << r.summary.weighted_tok_per_upd << "` tok/upd";
        }
        dec_col << ")";
    }

    std::ostringstream pre_col;
    if (r.prefill.empty()) {
        pre_col << "—";
    } else {
        for (size_t i = 0u; i < r.prefill.size(); ++i) {
            if (i > 0u) pre_col << " · ";
            pre_col << "`" << format_ctx_label(r.prefill[i].prompt_tokens) << "`: **"
                    << format_int_commas(r.prefill[i].prefill_tok_s) << "**";
        }
        pre_col << " t/s";
    }

    const std::string date_col = r.date_label.empty() ? "valinor-native" : r.date_label;
    oss << "| " << hw_col << " | " << quant_col.str() << " | " << dec_col.str()
        << " | " << pre_col.str() << " | " << date_col << " |\n\n";

    oss << "| Category | Decode (t/s) | tok/upd | TTFT (ms) | p50 (ms) | p99 (ms) | Achieved GB/s | Roofline % |\n";
    oss << "|---|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& c : r.categories) {
        oss << "| `" << c.category << "` | "
            << std::setprecision(1) << c.decode_tok_s << " | "
            << std::setprecision(2) << c.tok_per_update << " | "
            << std::setprecision(2) << c.ttft_ms << " | "
            << std::setprecision(2) << c.update_p50_ms << " | "
            << std::setprecision(2) << c.update_p99_ms << " | "
            << std::setprecision(1) << c.achieved_gbps << " | "
            << std::setprecision(1) << c.roofline_pct << "% |\n";
    }
    if (r.concurrency.has_value() && r.concurrency->n_slots > 0u) {
        const auto& cc = *r.concurrency;
        oss << "\n#### Batched Concurrency Decode\n\n";
        oss << "| Slots | Steps | Generated Tokens | Elapsed (ms) | Aggregate (t/s) | Step p50 (ms) | Step p99 (ms) |\n";
        oss << "|---:|---:|---:|---:|---:|---:|---:|\n";
        oss << "| " << cc.n_slots << " | "
            << cc.steps << " | "
            << cc.generated_tokens << " | "
            << std::setprecision(2) << cc.elapsed_ms << " | "
            << std::setprecision(1) << cc.aggregate_tok_s << " | "
            << std::setprecision(2) << cc.step_p50_ms << " | "
            << std::setprecision(2) << cc.step_p99_ms << " |\n";
    }
    if (r.roofline.has_value()) {
        oss << "\n#### Per-Phase Roofline Breakdown\n\n";
        oss << "| Phase | Calls | Total (ms) | Share % | p50 (ms) | p99 (ms) | Achieved GB/s | Roofline % |\n";
        oss << "|---|---:|---:|---:|---:|---:|---:|---:|\n";
        for (const auto& p : r.roofline->phases) {
            if (p.calls == 0u) {
                continue;
            }
            oss << "| " << phase_name(p.phase) << " | "
                << p.calls << " | "
                << std::setprecision(3) << p.total_ms << " | "
                << std::setprecision(1) << p.share_pct << "% | "
                << std::setprecision(3) << p.p50_ms << " | "
                << std::setprecision(3) << p.p99_ms << " | "
                << std::setprecision(1) << p.achieved_gbps << " | "
                << std::setprecision(1) << p.roofline_pct << "% |\n";
        }
    }
    return oss.str();
}

std::string bench_report_to_json(const BenchReport& r) {
    nlohmann::json j;
    j["engine"]                   = r.engine;
    j["model_name"]               = r.model_name;
    j["architecture"]             = r.architecture;
    j["hardware_label"]           = r.hardware_label;
    j["quant_label"]              = r.quant_label;
    j["drafter_label"]            = r.drafter_label;
    const std::string wp          = resolve_bench_weight_profile(r);
    const std::string resolved_wp = wp.empty() ? std::string(kWeightProfileAgenticV1) : wp;
    j["date_label"]               = r.date_label;
    j["weight_profile"]           = resolved_wp;
    nlohmann::json wobj           = nlohmann::json::object();
    if (!r.weights.empty()) {
        for (const auto& [k, v] : r.weights) {
            wobj[k] = v;
        }
    } else if (!r.categories.empty()) {
        for (const auto& c : r.categories) {
            wobj[c.category] = c.weight;
        }
    } else {
        for (const auto& [k, v] : builtin_bench_weights(resolved_wp == kWeightProfileLegacyBb6)) {
            wobj[k] = v;
        }
    }
    j["weights"]                  = std::move(wobj);
    j["scale"]                    = std::string(bench_scale_name(r.scale));
    j["world_size"]               = r.world_size;
    j["max_ctx"]                  = r.max_ctx;
    if (r.max_tokens > 0u) {
        j["max_tokens"]           = r.max_tokens;
    }
    j["speculative_active"]       = r.speculative_active;
    j["chat_template_applied"]    = r.chat_template_applied;
    j["pure_prefill"]             = r.pure_prefill;
    j["temperature"]              = r.temperature;
    j["seed"]                     = r.seed;
    j["active_weight_bytes"]      = r.active_weight_bytes;
    j["peak_gddr_gbps"]           = r.peak_gddr_gbps;
    j["calibrated_read_gbps"]     = r.calibrated_read_gbps;
    j["calibrated_pcie_h2d_gbps"] = r.calibrated_pcie_h2d_gbps;
    j["bench_wall_ms"]            = r.bench_wall_ms;

    nlohmann::json cats = nlohmann::json::array();
    for (const auto& c : r.categories) {
        nlohmann::json cobj = {
            {"category", c.category},
            {"weight", c.weight},
            {"prompt_tokens", c.prompt_tokens},
            {"generated_tokens", c.generated_tokens},
            {"updates", c.updates},
            {"turns", c.turns},
            {"ttft_ms", c.ttft_ms},
            {"decode_ms", c.decode_ms},
            {"decode_tok_s", c.decode_tok_s},
            {"tok_per_update", c.tok_per_update},
            {"update_p50_ms", c.update_p50_ms},
            {"update_p99_ms", c.update_p99_ms},
            {"achieved_gbps", c.achieved_gbps},
            {"roofline_pct", c.roofline_pct},
        };
        if (c.turns > 1u || c.warm_ttft_ms > 0.0) {
            cobj["warm_ttft_ms"] = c.warm_ttft_ms;
        }
        cats.push_back(std::move(cobj));
    }
    j["categories"] = std::move(cats);

    nlohmann::json pre = nlohmann::json::array();
    for (const auto& p : r.prefill) {
        pre.push_back({
            {"prompt_tokens", p.prompt_tokens},
            {"elapsed_ms", p.elapsed_ms},
            {"prefill_tok_s", p.prefill_tok_s},
        });
    }
    j["prefill"] = std::move(pre);

    j["summary"] = {
        {"total_generated_tokens", r.summary.total_generated_tokens},
        {"total_updates", r.summary.total_updates},
        {"total_decode_ms", r.summary.total_decode_ms},
        {"weighted_decode_tok_s", r.summary.weighted_decode_tok_s},
        {"peak_decode_tok_s", r.summary.peak_decode_tok_s},
        {"peak_category", r.summary.peak_category},
        {"weighted_tok_per_upd", r.summary.weighted_tok_per_upd},
        {"update_p50_ms", r.summary.update_p50_ms},
        {"update_p99_ms", r.summary.update_p99_ms},
        {"mean_ttft_ms", r.summary.mean_ttft_ms},
        {"achieved_gbps", r.summary.achieved_gbps},
        {"roofline_pct", r.summary.roofline_pct},
    };

    if (r.concurrency.has_value() && r.concurrency->n_slots > 0u) {
        const auto& cc = *r.concurrency;
        j["concurrency"] = {
            {"n_slots", cc.n_slots},
            {"steps", cc.steps},
            {"generated_tokens", cc.generated_tokens},
            {"elapsed_ms", cc.elapsed_ms},
            {"aggregate_tok_s", cc.aggregate_tok_s},
            {"step_p50_ms", cc.step_p50_ms},
            {"step_p99_ms", cc.step_p99_ms},
        };
    }

    if (r.roofline.has_value()) {
        j["roofline_profile"] = nlohmann::json::parse(format_roofline_json(*r.roofline));
    }
    if (r.in_engine_h2d.has_value() && r.in_engine_h2d->transfers > 0u) {
        const auto& h2d = *r.in_engine_h2d;
        j["in_engine_h2d_transfer_gbps"] = h2d.in_engine_h2d_transfer_gbps;
        j["in_engine_h2d"] = {
            {"transfers", h2d.transfers},
            {"total_bytes", h2d.total_bytes},
            {"total_ms", h2d.total_ms},
            {"in_engine_h2d_transfer_gbps", h2d.in_engine_h2d_transfer_gbps},
            {"ffn_transfers", h2d.ffn_transfers},
            {"ffn_bytes", h2d.ffn_bytes},
            {"ffn_total_ms", h2d.ffn_total_ms},
            {"ffn_gbps", h2d.ffn_gbps},
            {"fc_transfers", h2d.fc_transfers},
            {"fc_bytes", h2d.fc_bytes},
            {"fc_total_ms", h2d.fc_total_ms},
            {"fc_gbps", h2d.fc_gbps},
        };
    }
    j["markdown_table"] = format_bench_report_markdown(r);
    return j.dump(2);
}

core::Result<BenchReport> parse_bench_report_json(std::string_view json_text) {
    auto j = nlohmann::json::parse(json_text, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat, "bench report JSON is invalid or not an object");
    }

    BenchReport r{};
    r.engine                   = json_get_or<std::string>(j, "engine", "valinor-native");
    r.model_name               = json_get_or<std::string>(j, "model_name", "");
    r.architecture             = json_get_or<std::string>(j, "architecture", "");
    r.hardware_label           = json_get_or<std::string>(j, "hardware_label", "");
    r.quant_label              = json_get_or<std::string>(j, "quant_label", "");
    r.drafter_label            = json_get_or<std::string>(j, "drafter_label", "");
    r.date_label               = json_get_or<std::string>(j, "date_label", "");
    r.weight_profile           = json_get_or<std::string>(j, "weight_profile", "");
    if (const auto wit = j.find("weights"); wit != j.end() && wit->is_object()) {
        for (auto it = wit->begin(); it != wit->end(); ++it) {
            if (it.value().is_number()) {
                r.weights[it.key()] = it.value().get<double>();
            }
        }
    }
    r.scale                    = parse_bench_scale(json_get_or<std::string>(j, "scale", "standard"))
                                     .value_or(BenchScale::Standard);
    r.world_size               = json_get_or<uint32_t>(j, "world_size", 1u);
    r.max_ctx                  = json_get_or<uint32_t>(j, "max_ctx", 0u);
    r.max_tokens               = json_get_or<uint32_t>(j, "max_tokens", 0u);
    r.speculative_active       = json_get_or<bool>(j, "speculative_active", false);
    r.chat_template_applied    = json_get_or<bool>(j, "chat_template_applied", false);
    r.pure_prefill             = json_get_or<bool>(j, "pure_prefill", false);
    r.temperature              = json_get_or<float>(j, "temperature", 0.0f);
    r.seed                     = json_get_or<uint64_t>(j, "seed", 42u);
    r.active_weight_bytes      = json_get_or<uint64_t>(j, "active_weight_bytes", 0u);
    r.peak_gddr_gbps           = json_get_or<double>(j, "peak_gddr_gbps", 0.0);
    r.calibrated_read_gbps     = json_get_or<double>(j, "calibrated_read_gbps", 0.0);
    r.calibrated_pcie_h2d_gbps = json_get_or<double>(j, "calibrated_pcie_h2d_gbps", 0.0);
    r.bench_wall_ms            = json_get_or<double>(j, "bench_wall_ms", 0.0);

    if (const auto it = j.find("categories"); it != j.end() && it->is_array()) {
        for (const auto& item : *it) {
            if (!item.is_object()) {
                continue;
            }
            CategoryBenchResult c{};
            c.category         = json_get_or<std::string>(item, "category", "");
            c.weight           = json_get_or<double>(item, "weight", 1.0);
            c.prompt_tokens    = json_get_or<uint32_t>(item, "prompt_tokens", 0u);
            c.generated_tokens = json_get_or<uint32_t>(item, "generated_tokens", 0u);
            c.updates          = json_get_or<uint32_t>(item, "updates", 0u);
            c.turns            = json_get_or<uint32_t>(item, "turns", 1u);
            c.ttft_ms          = json_get_or<double>(item, "ttft_ms", 0.0);
            c.warm_ttft_ms     = json_get_or<double>(item, "warm_ttft_ms", 0.0);
            c.decode_ms        = json_get_or<double>(item, "decode_ms", 0.0);
            c.decode_tok_s     = json_get_or<double>(item, "decode_tok_s", 0.0);
            c.tok_per_update   = json_get_or<double>(item, "tok_per_update", 1.0);
            c.update_p50_ms    = json_get_or<double>(item, "update_p50_ms", 0.0);
            c.update_p99_ms    = json_get_or<double>(item, "update_p99_ms", 0.0);
            c.achieved_gbps    = json_get_or<double>(item, "achieved_gbps", 0.0);
            c.roofline_pct     = json_get_or<double>(item, "roofline_pct", 0.0);
            r.categories.push_back(std::move(c));
        }
    }

    if (const auto it = j.find("prefill"); it != j.end() && it->is_array()) {
        for (const auto& item : *it) {
            if (!item.is_object()) {
                continue;
            }
            PrefillBenchResult p{};
            p.prompt_tokens = json_get_or<uint32_t>(item, "prompt_tokens", 0u);
            p.elapsed_ms    = json_get_or<double>(item, "elapsed_ms", 0.0);
            p.prefill_tok_s = json_get_or<double>(item, "prefill_tok_s", 0.0);
            r.prefill.push_back(p);
        }
    }

    if (const auto it = j.find("summary"); it != j.end() && it->is_object()) {
        const auto& s = *it;
        r.summary.total_generated_tokens = json_get_or<uint32_t>(s, "total_generated_tokens", 0u);
        r.summary.total_updates          = json_get_or<uint32_t>(s, "total_updates", 0u);
        r.summary.total_decode_ms        = json_get_or<double>(s, "total_decode_ms", 0.0);
        r.summary.weighted_decode_tok_s  = json_get_or<double>(s, "weighted_decode_tok_s", 0.0);
        r.summary.peak_decode_tok_s      = json_get_or<double>(s, "peak_decode_tok_s", 0.0);
        r.summary.peak_category          = json_get_or<std::string>(s, "peak_category", "");
        r.summary.weighted_tok_per_upd   = json_get_or<double>(s, "weighted_tok_per_upd", 1.0);
        r.summary.update_p50_ms          = json_get_or<double>(s, "update_p50_ms", 0.0);
        r.summary.update_p99_ms          = json_get_or<double>(s, "update_p99_ms", 0.0);
        r.summary.mean_ttft_ms           = json_get_or<double>(s, "mean_ttft_ms", 0.0);
        r.summary.achieved_gbps          = json_get_or<double>(s, "achieved_gbps", 0.0);
        r.summary.roofline_pct           = json_get_or<double>(s, "roofline_pct", 0.0);
    }

    if (const auto it = j.find("concurrency"); it != j.end() && it->is_object()) {
        const auto& cc = *it;
        ConcurrencyBenchResult cr{};
        cr.n_slots          = json_get_or<uint32_t>(cc, "n_slots", 0u);
        cr.steps            = json_get_or<uint32_t>(cc, "steps", 0u);
        cr.generated_tokens = json_get_or<uint32_t>(cc, "generated_tokens", 0u);
        cr.elapsed_ms       = json_get_or<double>(cc, "elapsed_ms", 0.0);
        cr.aggregate_tok_s  = json_get_or<double>(cc, "aggregate_tok_s", 0.0);
        cr.step_p50_ms      = json_get_or<double>(cc, "step_p50_ms", 0.0);
        cr.step_p99_ms      = json_get_or<double>(cc, "step_p99_ms", 0.0);
        if (cr.n_slots > 0u) {
            r.concurrency = cr;
        }
    }

    if (const auto it = j.find("in_engine_h2d"); it != j.end() && it->is_object()) {
        const auto& h = *it;
        InEngineH2dSummary h2d{};
        h2d.transfers                   = json_get_or<uint64_t>(h, "transfers", 0u);
        h2d.total_bytes                 = json_get_or<uint64_t>(h, "total_bytes", 0u);
        h2d.total_ms                    = json_get_or<double>(h, "total_ms", 0.0);
        h2d.in_engine_h2d_transfer_gbps = json_get_or<double>(h, "in_engine_h2d_transfer_gbps", 0.0);
        h2d.ffn_transfers               = json_get_or<uint64_t>(h, "ffn_transfers", 0u);
        h2d.ffn_bytes                   = json_get_or<uint64_t>(h, "ffn_bytes", 0u);
        h2d.ffn_total_ms                = json_get_or<double>(h, "ffn_total_ms", 0.0);
        h2d.ffn_gbps                    = json_get_or<double>(h, "ffn_gbps", 0.0);
        h2d.fc_transfers                = json_get_or<uint64_t>(h, "fc_transfers", 0u);
        h2d.fc_bytes                    = json_get_or<uint64_t>(h, "fc_bytes", 0u);
        h2d.fc_total_ms                 = json_get_or<double>(h, "fc_total_ms", 0.0);
        h2d.fc_gbps                     = json_get_or<double>(h, "fc_gbps", 0.0);
        if (h2d.transfers > 0u || h2d.in_engine_h2d_transfer_gbps > 0.0) {
            r.in_engine_h2d = h2d;
        }
    } else if (const double top_h2d = json_get_or<double>(j, "in_engine_h2d_transfer_gbps", 0.0); top_h2d > 0.0) {
        InEngineH2dSummary h2d{};
        h2d.transfers                   = 1u;
        h2d.in_engine_h2d_transfer_gbps = top_h2d;
        r.in_engine_h2d                 = h2d;
    }

    if (r.weights.empty() && !r.categories.empty()) {
        for (const auto& c : r.categories) {
            r.weights[c.category] = c.weight;
        }
    }
    if (r.weight_profile.empty()) {
        r.weight_profile = resolve_bench_weight_profile(r);
    }

    return r;
}

core::Status save_bench_report_json(
    const std::filesystem::path& path,
    const BenchReport& report,
    const core::IFileSystem* fs_ptr) {
    core::RealFileSystem real_fs;
    const core::IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;
    if (path.has_parent_path() && !path.parent_path().empty()) {
        if (auto st = fs.create_directories(path.parent_path()); !st.ok()) {
            return st;
        }
    }
    const std::string text = bench_report_to_json(report);
    return fs.write_all(
        path,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()));
}

core::Result<BenchReport> load_bench_report_json(
    const std::filesystem::path& path,
    const core::IFileSystem* fs_ptr) {
    core::RealFileSystem real_fs;
    const core::IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;
    auto raw = fs.read_all(path);
    if (!raw.ok()) {
        return raw.status();
    }
    const std::string_view sv(
        reinterpret_cast<const char*>(raw.value().data()),
        raw.value().size());
    return parse_bench_report_json(sv);
}

BenchComparisonResult compare_bench_reports(
    const BenchReport& baseline,
    const BenchReport& current,
    double max_regress_pct) {
    BenchComparisonResult cmp{};
    cmp.max_regress_pct         = (std::isfinite(max_regress_pct) && max_regress_pct >= 0.0) ? max_regress_pct : 2.0;
    const std::string base_wp   = resolve_bench_weight_profile(baseline);
    const std::string cur_wp    = resolve_bench_weight_profile(current);
    cmp.baseline_weight_profile = base_wp;
    cmp.current_weight_profile  = cur_wp;
    if (!base_wp.empty() && !cur_wp.empty() && base_wp != cur_wp) {
        cmp.profile_mismatch = true;
        cmp.passed           = false;
        cmp.regressions.push_back(
            "weight_profile mismatch: baseline='" + base_wp + "' vs current='" + cur_wp +
            "' (cannot compare weighted decode scores across profiles; pass --legacy for legacy_bb6 or regenerate baseline on " +
            cur_wp + ")");
        return cmp;
    }

    auto add_metric = [&](std::string name, std::string unit, double base_val, double cur_val, bool higher_is_better) {
        if (base_val <= 0.0 || cur_val <= 0.0 || !std::isfinite(base_val) || !std::isfinite(cur_val)) {
            return;
        }
        BenchMetricDelta d{};
        d.metric_name      = std::move(name);
        d.unit             = std::move(unit);
        d.baseline_value   = base_val;
        d.current_value    = cur_val;
        d.higher_is_better = higher_is_better;
        d.delta_pct        = ((cur_val - base_val) / base_val) * 100.0;
        d.regression_pct   = higher_is_better ? (-d.delta_pct) : d.delta_pct;
        d.regressed        = (d.regression_pct > cmp.max_regress_pct);
        if (d.regressed) {
            cmp.passed = false;
            std::ostringstream msg;
            msg << std::fixed << std::setprecision(2)
                << d.metric_name << " regressed by " << d.regression_pct << "% (baseline="
                << base_val << " " << d.unit << ", current=" << cur_val << " " << d.unit
                << ", max_regress=" << cmp.max_regress_pct << "%)";
            cmp.regressions.push_back(msg.str());
        }
        cmp.deltas.push_back(std::move(d));
    };

    add_metric("update_p50_ms", "ms", baseline.summary.update_p50_ms, current.summary.update_p50_ms, false);
    add_metric(
        "weighted_decode_tok_s", "tok/s",
        baseline.summary.weighted_decode_tok_s, current.summary.weighted_decode_tok_s, true);

    for (const auto& bp : baseline.prefill) {
        const auto it = std::find_if(
            current.prefill.begin(), current.prefill.end(),
            [&](const PrefillBenchResult& cp) { return cp.prompt_tokens == bp.prompt_tokens; });
        if (it != current.prefill.end()) {
            add_metric(
                "prefill_" + std::to_string(bp.prompt_tokens), "tok/s",
                bp.prefill_tok_s, it->prefill_tok_s, true);
        }
    }

    if (baseline.concurrency.has_value() && current.concurrency.has_value() &&
        baseline.concurrency->n_slots > 0u &&
        baseline.concurrency->n_slots == current.concurrency->n_slots) {
        add_metric(
            "concurrency_" + std::to_string(baseline.concurrency->n_slots) + "_tok_s", "tok/s",
            baseline.concurrency->aggregate_tok_s, current.concurrency->aggregate_tok_s, true);
    }

    if (baseline.in_engine_h2d.has_value() && current.in_engine_h2d.has_value()) {
        add_metric(
            "in_engine_h2d_transfer_gbps", "GB/s",
            baseline.in_engine_h2d->in_engine_h2d_transfer_gbps,
            current.in_engine_h2d->in_engine_h2d_transfer_gbps,
            true);
    }

    return cmp;
}

std::string format_bench_comparison_table(const BenchComparisonResult& cmp) {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "=== Valinor Native Benchmark A/B Comparison (max_regress="
        << std::setprecision(2) << cmp.max_regress_pct << "%) ===\n";
    if (cmp.profile_mismatch) {
        oss << "VERDICT: FAIL (weight_profile mismatch: baseline='" << cmp.baseline_weight_profile
            << "' vs current='" << cmp.current_weight_profile << "'):\n";
        for (const auto& reg : cmp.regressions) {
            oss << "  - " << reg << "\n";
        }
        return oss.str();
    }
    oss << "Metric                         Baseline       Current     Delta%   Status\n";
    oss << "---------------------------- ------------ ------------ ---------- ---------\n";
    for (const auto& d : cmp.deltas) {
        const char* status = d.regressed ? "REGRESS" : ((d.regression_pct < -0.5) ? "IMPROVED" : "PASS");
        oss << std::left << std::setw(28) << d.metric_name << ' '
            << std::right << std::setw(12) << std::setprecision(2) << d.baseline_value << ' '
            << std::setw(12) << std::setprecision(2) << d.current_value << ' '
            << std::showpos << std::setw(9) << std::setprecision(2) << d.delta_pct << '%'
            << std::noshowpos << ' ' << status << "\n";
    }
    if (cmp.passed) {
        oss << "VERDICT: PASS (" << cmp.deltas.size() << " metric(s) checked, 0 regressions)\n";
    } else {
        oss << "VERDICT: FAIL (" << cmp.regressions.size() << " regression(s) exceeded "
            << std::setprecision(2) << cmp.max_regress_pct << "%):\n";
        for (const auto& reg : cmp.regressions) {
            oss << "  - " << reg << "\n";
        }
    }
    return oss.str();
}

// ---------------------------------------------------------------------------
// WP-H3 All-33-Quant Gate Evaluator & Formatters (Zone 1)
// ---------------------------------------------------------------------------

void evaluate_quant_bench_gates(QuantBenchReport& report) {
    report.gates = QuantBenchGates{};
    double q4k_bpw = 4.5;
    double q4k_sw_t16_ms = 0.0;
    double q4k_sq_t16_ms = 0.0;
    double q4k_sw_tflops = 0.0;
    double q4k_sq_tflops = 0.0;

    for (const auto& row : report.quants) {
        if (row.quant_name == "Q4_K" && row.compiled) {
            q4k_bpw       = row.bpw > 0.0 ? row.bpw : 4.5;
            q4k_sw_t16_ms = row.swiglu.t16_ms;
            q4k_sq_t16_ms = row.square.t16_ms;
            q4k_sw_tflops = row.swiglu.t512_tflops;
            q4k_sq_tflops = row.square.t512_tflops;
            break;
        }
    }

    for (auto& row : report.quants) {
        if (!row.compiled) {
            continue;
        }
        if (q4k_sw_tflops > 0.0) {
            row.swiglu.t512_pct_of_q4k = (row.swiglu.t512_tflops / q4k_sw_tflops) * 100.0;
        }
        if (q4k_sq_tflops > 0.0) {
            row.square.t512_pct_of_q4k = (row.square.t512_tflops / q4k_sq_tflops) * 100.0;
        }

        // Gate A (Monotonicity): lower-BPW block quants must not be > +10% slower than Q4_K at T=16
        if (!row.is_native_float && row.bpw > 0.0 && row.bpw < q4k_bpw && q4k_sw_t16_ms > 0.0) {
            const double limit_ms = q4k_sw_t16_ms * 1.10;
            if (row.swiglu.t16_ms > limit_ms) {
                report.gates.gate_a_passed = false;
                std::ostringstream msg;
                msg << std::fixed
                    << row.quant_name << " (" << std::setprecision(2) << row.bpw
                    << " bpw): SwiGLU T=16 " << std::setprecision(4) << row.swiglu.t16_ms
                    << " ms > 1.10x Q4_K (" << limit_ms << " ms; Q4_K=" << q4k_sw_t16_ms << " ms)";
                report.gates.gate_a_failures.push_back(msg.str());
            }
        }
        if (!row.is_native_float && row.bpw > 0.0 && row.bpw < q4k_bpw && q4k_sq_t16_ms > 0.0) {
            const double sq_limit = q4k_sq_t16_ms * 1.10;
            if (row.square.t16_ms > sq_limit) {
                report.gates.gate_a_passed = false;
                std::ostringstream msg;
                msg << std::fixed
                    << row.quant_name << " (" << std::setprecision(2) << row.bpw
                    << " bpw): Square T=16 " << std::setprecision(4) << row.square.t16_ms
                    << " ms > 1.10x Q4_K (" << sq_limit << " ms; Q4_K=" << q4k_sq_t16_ms << " ms)";
                report.gates.gate_a_failures.push_back(msg.str());
            }
        }

        // Gate C (Prefill Parity): every active block quant + FP8 >= 75% of Q4_K prefill TFLOPS
        if ((!row.is_native_float || row.quant_name == "FP8") && q4k_sw_tflops > 0.0 &&
            row.swiglu.t512_pct_of_q4k < 75.0) {
            report.gates.gate_c_passed = false;
            std::ostringstream msg;
            msg << std::fixed << std::setprecision(1)
                << row.quant_name << ": SwiGLU T=512 " << row.swiglu.t512_tflops
                << " TFLOPS (" << row.swiglu.t512_pct_of_q4k << "% of Q4_K, min 75.0%)";
            report.gates.gate_c_failures.push_back(msg.str());
        }
    }

    // Gate B (Mixed-Quant Overhead): mixed SwiGLU & mixed QKVG within <= +12% of constituent average
    for (auto& mp : report.mixed_pairs) {
        auto check_overhead = [&](const char* label, double actual_ms, double ref_ms, double& out_pct) {
            if (ref_ms <= 0.0 || actual_ms <= 0.0) {
                out_pct = 0.0;
                return;
            }
            out_pct = ((actual_ms - ref_ms) / ref_ms) * 100.0;
            if (out_pct > 12.0) {
                report.gates.gate_b_passed = false;
                std::ostringstream msg;
                msg << std::fixed << std::setprecision(1)
                    << mp.name << " " << label << ": +" << out_pct << "% ("
                    << std::setprecision(3) << actual_ms << " ms vs ref " << ref_ms << " ms, max +12.0%)";
                report.gates.gate_b_failures.push_back(msg.str());
            }
        };
        check_overhead("SwiGLU T=16",  mp.swiglu_t16_ms,  mp.swiglu_ref_t16_ms,  mp.swiglu_t16_overhead_pct);
        check_overhead("SwiGLU T=512", mp.swiglu_t512_ms, mp.swiglu_ref_t512_ms, mp.swiglu_t512_overhead_pct);
        check_overhead("QKVG T=16",    mp.qkvg_t16_ms,    mp.qkvg_ref_t16_ms,    mp.qkvg_t16_overhead_pct);
        check_overhead("QKVG T=512",   mp.qkvg_t512_ms,   mp.qkvg_ref_t512_ms,   mp.qkvg_t512_overhead_pct);
    }

    report.gates.all_passed =
        report.gates.gate_a_passed && report.gates.gate_b_passed && report.gates.gate_c_passed;
}

std::string format_quant_bench_text(const QuantBenchReport& r) {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "=== Valinor WP-H3 All-33-Quant GPU Micro-Roofline Sweep (--bench-quants) ===\n";
    oss << "GPU: " << r.gpu_name << " (" << r.gcn_arch_name << ")"
        << " | Calibrated Read BW: " << std::setprecision(1) << r.calibrated_read_gbps << " GB/s"
        << " | gfx12 FP8 WMMA: " << (r.gfx12_native_wmma ? "on" : "off")
        << " | L2 Flush: " << r.l2_flush_mb << " MiB"
        << " | Wall: " << std::setprecision(2) << (r.wall_ms / 1000.0) << "s\n";
    oss << "Shapes: Square=[" << r.square_n << "x" << r.square_k << "]"
        << ", SwiGLU=2x[" << r.ffn_n << "x" << r.ffn_k << "], Prefill T=" << r.prefill_t << "\n\n";
    oss << "Quant      BPW   SwiGLU T=1(ms)   GB/s   BW%  SwiGLU T=16(ms)   GB/s   BW%  T=512(ms)  TFLOPS  %Q4K   Sq T=16(ms)\n";
    oss << "-------- ----- ---------------- ------ ----- ---------------- ------ ----- ---------- ------- ----- ------------\n";
    for (const auto& q : r.quants) {
        if (!q.compiled) {
            continue;
        }
        oss << std::left << std::setw(8) << q.quant_name << ' '
            << std::right << std::setw(5) << std::setprecision(2) << q.bpw << ' '
            << std::setw(16) << std::setprecision(3) << q.swiglu.t1_ms << ' '
            << std::setw(6) << std::setprecision(1) << q.swiglu.t1_gbps << ' '
            << std::setw(4) << std::setprecision(0) << q.swiglu.t1_bw_pct << "% "
            << std::setw(16) << std::setprecision(3) << q.swiglu.t16_ms << ' '
            << std::setw(6) << std::setprecision(1) << q.swiglu.t16_gbps << ' '
            << std::setw(4) << std::setprecision(0) << q.swiglu.t16_bw_pct << "% "
            << std::setw(10) << std::setprecision(3) << q.swiglu.t512_ms << ' '
            << std::setw(7) << std::setprecision(1) << q.swiglu.t512_tflops << ' '
            << std::setw(4) << std::setprecision(0) << q.swiglu.t512_pct_of_q4k << "% "
            << std::setw(12) << std::setprecision(3) << q.square.t16_ms << "\n";
    }
    if (!r.mixed_pairs.empty()) {
        oss << "\nMixed-Quant Pairs (Gate B: <= +12.0% vs constituent average):\n";
        oss << "Pair              SwiGLU T=16(ms)  Ovh%   SwiGLU T=512(ms)  Ovh%   QKVG T=16(ms)   Ovh%   QKVG T=512(ms)  Ovh%\n";
        oss << "---------------- ---------------- ------ ----------------- ------ -------------- ------ ---------------- ------\n";
        for (const auto& mp : r.mixed_pairs) {
            oss << std::left << std::setw(16) << mp.name << ' '
                << std::right << std::setw(16) << std::setprecision(3) << mp.swiglu_t16_ms << ' '
                << std::showpos << std::setw(5) << std::setprecision(1) << mp.swiglu_t16_overhead_pct << "%" << std::noshowpos << ' '
                << std::setw(17) << std::setprecision(3) << mp.swiglu_t512_ms << ' '
                << std::showpos << std::setw(5) << std::setprecision(1) << mp.swiglu_t512_overhead_pct << "%" << std::noshowpos << ' '
                << std::setw(14) << std::setprecision(3) << mp.qkvg_t16_ms << ' '
                << std::showpos << std::setw(5) << std::setprecision(1) << mp.qkvg_t16_overhead_pct << "%" << std::noshowpos << ' '
                << std::setw(16) << std::setprecision(3) << mp.qkvg_t512_ms << ' '
                << std::showpos << std::setw(5) << std::setprecision(1) << mp.qkvg_t512_overhead_pct << "%" << std::noshowpos << "\n";
        }
    }
    oss << "\nWP-H3 Hard Gates:\n";
    oss << "  Gate A (Lower-BPW Monotonicity <= 1.10x Q4_K T=16): " << (r.gates.gate_a_passed ? "PASS" : "FAIL") << "\n";
    for (const auto& f : r.gates.gate_a_failures) oss << "    - " << f << "\n";
    oss << "  Gate B (Mixed-Quant Overhead <= +12%):              " << (r.gates.gate_b_passed ? "PASS" : "FAIL") << "\n";
    for (const auto& f : r.gates.gate_b_failures) oss << "    - " << f << "\n";
    oss << "  Gate C (Prefill Parity >= 75% Q4_K TFLOPS):         " << (r.gates.gate_c_passed ? "PASS" : "FAIL") << "\n";
    for (const auto& f : r.gates.gate_c_failures) oss << "    - " << f << "\n";
    oss << "  OVERALL: " << (r.gates.all_passed ? "PASS" : "FAIL") << "\n";
    return oss.str();
}

std::string quant_bench_report_to_json(const QuantBenchReport& r) {
    auto shape_json = [](const QuantShapeTiming& s) -> nlohmann::json {
        return {
            {"weight_bytes", s.weight_bytes},
            {"t1_ms", s.t1_ms},
            {"t1_eff_read_gbps", s.t1_gbps},
            {"t1_bw_pct", s.t1_bw_pct},
            {"t16_ms", s.t16_ms},
            {"t16_eff_read_gbps", s.t16_gbps},
            {"t16_bw_pct", s.t16_bw_pct},
            {"t512_ms", s.t512_ms},
            {"t512_eff_tflops", s.t512_tflops},
            {"t512_pct_of_q4k", s.t512_pct_of_q4k},
        };
    };
    nlohmann::json j;
    j["tool"]                 = "valinor_bench_quants";
    j["schema_version"]       = 1;
    j["gpu_name"]             = r.gpu_name;
    j["gcn_arch_name"]        = r.gcn_arch_name;
    j["gfx12_native_wmma"]    = r.gfx12_native_wmma;
    j["calibrated_read_gbps"] = r.calibrated_read_gbps;
    j["l2_flush_mb"]          = r.l2_flush_mb;
    j["shapes"] = {
        {"square_n", r.square_n},
        {"square_k", r.square_k},
        {"ffn_n", r.ffn_n},
        {"ffn_k", r.ffn_k},
        {"prefill_t", r.prefill_t},
    };
    j["wall_ms"] = r.wall_ms;

    nlohmann::json qarr = nlohmann::json::array();
    for (const auto& q : r.quants) {
        qarr.push_back({
            {"quant_name", q.quant_name},
            {"bpw", q.bpw},
            {"is_native_float", q.is_native_float},
            {"compiled", q.compiled},
            {"square", shape_json(q.square)},
            {"swiglu", shape_json(q.swiglu)},
        });
    }
    j["quants"] = std::move(qarr);

    nlohmann::json marr = nlohmann::json::array();
    for (const auto& mp : r.mixed_pairs) {
        marr.push_back({
            {"name", mp.name},
            {"quant_a", mp.quant_a},
            {"quant_b", mp.quant_b},
            {"swiglu_t16_ms", mp.swiglu_t16_ms},
            {"swiglu_ref_t16_ms", mp.swiglu_ref_t16_ms},
            {"swiglu_t16_overhead_pct", mp.swiglu_t16_overhead_pct},
            {"swiglu_t512_ms", mp.swiglu_t512_ms},
            {"swiglu_ref_t512_ms", mp.swiglu_ref_t512_ms},
            {"swiglu_t512_overhead_pct", mp.swiglu_t512_overhead_pct},
            {"qkvg_t16_ms", mp.qkvg_t16_ms},
            {"qkvg_ref_t16_ms", mp.qkvg_ref_t16_ms},
            {"qkvg_t16_overhead_pct", mp.qkvg_t16_overhead_pct},
            {"qkvg_t512_ms", mp.qkvg_t512_ms},
            {"qkvg_ref_t512_ms", mp.qkvg_ref_t512_ms},
            {"qkvg_t512_overhead_pct", mp.qkvg_t512_overhead_pct},
        });
    }
    j["mixed_pairs"] = std::move(marr);

    j["gates"] = {
        {"gate_a_passed", r.gates.gate_a_passed},
        {"gate_b_passed", r.gates.gate_b_passed},
        {"gate_c_passed", r.gates.gate_c_passed},
        {"all_passed", r.gates.all_passed},
        {"gate_a_failures", r.gates.gate_a_failures},
        {"gate_b_failures", r.gates.gate_b_failures},
        {"gate_c_failures", r.gates.gate_c_failures},
    };
    return j.dump(2);
}

// ---------------------------------------------------------------------------
// WP-H4 Tier-1 Long-Context Decode Scaling Helpers (Zone 1)
// ---------------------------------------------------------------------------

uint64_t compute_kv_bytes_read_per_step(
    const ModelSpec& spec,
    kernels::KvDtype k_dtype,
    kernels::KvDtype v_dtype,
    uint32_t kv_len) noexcept {
    if (spec.n_layers == 0u || spec.n_head_kv == 0u || spec.head_dim == 0u || kv_len == 0u) {
        return 0u;
    }
    const uint64_t k_blk = kernels::kv_block_bytes(k_dtype, spec.n_head_kv, spec.head_dim);
    const uint64_t v_blk = kernels::kv_block_bytes(v_dtype, spec.n_head_kv, spec.head_dim);
    const uint64_t kv_blk_bytes = k_blk + v_blk;
    uint64_t total = 0u;
    for (uint32_t l = 0u; l < spec.n_layers; ++l) {
        const bool is_swa = (l < spec.sliding_window_pattern.size()) && spec.sliding_window_pattern[l];
        const uint32_t eff_len = (is_swa && spec.swa_window > 0u) ? std::min(kv_len, spec.swa_window) : kv_len;
        const uint64_t blocks = (static_cast<uint64_t>(eff_len) + kernels::kKvBlockSize - 1u) / kernels::kKvBlockSize;
        total += blocks * kv_blk_bytes;
    }
    return total;
}

uint64_t compute_attn_flops_per_step(
    const ModelSpec& spec,
    uint32_t step_t,
    uint32_t kv_len) noexcept {
    if (spec.n_layers == 0u || spec.n_head_q == 0u || spec.head_dim == 0u || step_t == 0u || kv_len == 0u) {
        return 0u;
    }
    const uint64_t flops_per_layer_tok =
        4ull * static_cast<uint64_t>(step_t) * static_cast<uint64_t>(spec.n_head_q) * static_cast<uint64_t>(spec.head_dim);
    uint64_t total = 0u;
    for (uint32_t l = 0u; l < spec.n_layers; ++l) {
        const bool is_swa = (l < spec.sliding_window_pattern.size()) && spec.sliding_window_pattern[l];
        const uint32_t eff_len = (is_swa && spec.swa_window > 0u) ? std::min(kv_len, spec.swa_window) : kv_len;
        total += static_cast<uint64_t>(eff_len) * flops_per_layer_tok;
    }
    return total;
}

double estimate_fp16_operating_wmma_peak_tflops(
    std::string_view gcn_arch_name,
    uint32_t world_size) noexcept {
    std::string low;
    low.reserve(gcn_arch_name.size());
    for (unsigned char c : gcn_arch_name) {
        low.push_back(static_cast<char>(std::tolower(c)));
    }
    const double ws = static_cast<double>(std::max<uint32_t>(1u, world_size));
    if (low.find("gfx12") != std::string::npos || low.find("rdna4") != std::string::npos) {
        return 195.0 * ws;
    }
    if (low.find("gfx11") != std::string::npos || low.find("rdna3") != std::string::npos) {
        return 87.09 * ws;
    }
    return 0.0;
}

void finalize_long_ctx_report(LongCtxBenchReport& report, double calibrated_read_gbps) noexcept {
    if (calibrated_read_gbps > 0.0 && std::isfinite(calibrated_read_gbps)) {
        report.calibrated_read_gbps = calibrated_read_gbps;
    }
    if (report.gcn_arch_name.empty()) {
        const auto pos = report.hardware_label.find("(gfx");
        if (pos != std::string::npos) {
            const auto end = report.hardware_label.find(')', pos);
            if (end != std::string::npos && end > pos + 1u) {
                report.gcn_arch_name = report.hardware_label.substr(pos + 1u, end - pos - 1u);
            }
        }
    }
    if (report.peak_fp16_wmma_tflops <= 0.0 || !std::isfinite(report.peak_fp16_wmma_tflops)) {
        report.peak_fp16_wmma_tflops = estimate_fp16_operating_wmma_peak_tflops(
            report.gcn_arch_name.empty() ? std::string_view(report.hardware_label) : std::string_view(report.gcn_arch_name),
            report.world_size);
    }
    report.graph_thrash_captures = 0u;
    for (const auto& pt : report.points) {
        report.graph_thrash_captures += pt.graph_captures_delta;
    }
    if (report.points.size() >= 2u) {
        const auto& first = report.points.front();
        const auto& last  = report.points.back();
        report.baseline_kv_tokens = first.kv_tokens;
        report.max_kv_tokens      = last.kv_tokens;
        report.delta_ms           = last.update_p50_ms - first.update_p50_ms;
        report.delta_kv_bytes     = (last.kv_bytes_read > first.kv_bytes_read)
                                        ? (last.kv_bytes_read - first.kv_bytes_read)
                                        : 0u;
        report.physical_kv_read_ms = (report.calibrated_read_gbps > 0.0)
                                         ? (static_cast<double>(report.delta_kv_bytes) / (report.calibrated_read_gbps * 1.0e6))
                                         : 0.0;
        if (last.attn_flops > first.attn_flops) {
            report.delta_attn_flops = last.attn_flops - first.attn_flops;
        } else if ((report.n_full_attn_layers > 0u || report.n_swa_attn_layers > 0u) &&
                   report.n_head_q > 0u && report.head_dim > 0u && last.kv_tokens > first.kv_tokens) {
            const uint64_t step_t = std::max<uint32_t>(1u, last.decode_tokens_step);
            const uint64_t fpt = 4ull * step_t * static_cast<uint64_t>(report.n_head_q) * static_cast<uint64_t>(report.head_dim);
            const uint64_t full_delta = static_cast<uint64_t>(last.kv_tokens - first.kv_tokens) *
                                        static_cast<uint64_t>(report.n_full_attn_layers) * fpt;
            uint64_t swa_delta = 0u;
            if (report.n_swa_attn_layers > 0u && report.swa_window > 0u) {
                const uint32_t s0 = std::min(first.kv_tokens, report.swa_window);
                const uint32_t s1 = std::min(last.kv_tokens, report.swa_window);
                if (s1 > s0) {
                    swa_delta = static_cast<uint64_t>(s1 - s0) *
                                static_cast<uint64_t>(report.n_swa_attn_layers) * fpt;
                }
            }
            report.delta_attn_flops = full_delta + swa_delta;
        } else {
            report.delta_attn_flops = 0u;
        }
        report.physical_attn_compute_ms =
            (report.peak_fp16_wmma_tflops > 0.0 && report.delta_attn_flops > 0u)
                ? (static_cast<double>(report.delta_attn_flops) / (report.peak_fp16_wmma_tflops * 1.0e9))
                : 0.0;
        report.physical_total_ms = report.physical_kv_read_ms + report.physical_attn_compute_ms;
        // Unified physical BW + FP16 WMMA attention compute floor (CAT3-R2-HIGH-2 / CAT5-R2-M1):
        // matches check_roofline_gate.py 1:1 with zero model-hardcoded constants!
        const double bw_lim    = 2.5 * report.physical_kv_read_ms;
        const double total_lim = (report.physical_attn_compute_ms > 0.0) ? (1.75 * report.physical_total_ms) : 0.0;
        report.gate_limit_ms   = std::max({1.5, bw_lim, total_lim});
        report.passed          = (report.delta_ms <= report.gate_limit_ms);
    } else {
        report.passed = !report.points.empty();
    }
}

std::string format_long_ctx_report_text(const LongCtxBenchReport& r) {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "=== Valinor WP-H4 Long-Context Decode Scaling Probe (--bench-long-ctx) ===\n";
    oss << "Model: " << r.model_name << " (" << r.architecture << ") | "
        << r.hardware_label << " | max_ctx=" << r.max_ctx
        << " | spec=" << (r.speculative_active ? "on" : "off")
        << " | cal_bw=" << std::setprecision(1) << r.calibrated_read_gbps << " GB/s\n\n";
    oss << "KV_Tokens  Step_T  Updates  tok/upd   p50(ms)   p99(ms)    tok/s   KV_Read(MiB)  GraphCapDelta\n";
    oss << "--------- ------- -------- -------- --------- --------- -------- ------------- --------------\n";
    for (const auto& pt : r.points) {
        oss << std::right << std::setw(9) << pt.kv_tokens << ' '
            << std::setw(7) << pt.decode_tokens_step << ' '
            << std::setw(8) << pt.updates << ' '
            << std::setw(8) << std::setprecision(2) << pt.tok_per_update << ' '
            << std::setw(9) << std::setprecision(3) << pt.update_p50_ms << ' '
            << std::setw(9) << std::setprecision(3) << pt.update_p99_ms << ' '
            << std::setw(8) << std::setprecision(1) << pt.decode_tok_s << ' '
            << std::setw(13) << std::setprecision(2) << (static_cast<double>(pt.kv_bytes_read) / (1024.0 * 1024.0)) << ' '
            << std::setw(14) << pt.graph_captures_delta << "\n";
    }
    oss << "\nScaling Verdict (" << r.baseline_kv_tokens << " -> " << r.max_kv_tokens << " KV):\n"
        << "  delta_ms            : " << std::setprecision(3) << r.delta_ms << " ms\n"
        << "  physical_kv_read_ms : " << std::setprecision(3) << r.physical_kv_read_ms << " ms"
        << " (" << std::setprecision(2) << (static_cast<double>(r.delta_kv_bytes) / (1024.0 * 1024.0)) << " MiB delta)\n"
        << "  physical_attn_ms    : " << std::setprecision(3) << r.physical_attn_compute_ms << " ms"
        << " (" << std::setprecision(2) << (static_cast<double>(r.delta_attn_flops) * 1.0e-9) << " GFLOPs @ "
        << std::setprecision(1) << r.peak_fp16_wmma_tflops << " TF FP16)\n"
        << "  physical_total_ms   : " << std::setprecision(3) << r.physical_total_ms << " ms\n"
        << "  gate_limit_ms       : " << std::setprecision(3) << r.gate_limit_ms
        << " ms (max(1.5, 2.5x kv, 1.75x (kv+attn)))\n"
        << "  verdict             : " << (r.passed ? "PASS" : "FAIL") << "\n";
    return oss.str();
}

std::string long_ctx_report_to_json(const LongCtxBenchReport& r) {
    nlohmann::json j;
    j["tool"]                     = "valinor_bench_long_ctx";
    j["schema_version"]           = 2;
    j["model_name"]               = r.model_name;
    j["architecture"]             = r.architecture;
    j["hardware_label"]           = r.hardware_label;
    if (!r.gcn_arch_name.empty()) {
        j["gcn_arch_name"]        = r.gcn_arch_name;
    } else {
        const auto pos = r.hardware_label.find("(gfx");
        if (pos != std::string::npos) {
            const auto end = r.hardware_label.find(')', pos);
            if (end != std::string::npos && end > pos + 1u) {
                j["gcn_arch_name"] = r.hardware_label.substr(pos + 1u, end - pos - 1u);
            }
        }
    }
    j["world_size"]               = r.world_size;
    j["max_ctx"]                  = r.max_ctx;
    j["speculative_active"]       = r.speculative_active;
    j["calibrated_read_gbps"]     = r.calibrated_read_gbps;
    j["n_full_attn_layers"]       = r.n_full_attn_layers;
    j["n_swa_attn_layers"]        = r.n_swa_attn_layers;
    j["swa_window"]               = r.swa_window;
    j["n_head_q"]                 = r.n_head_q;
    j["head_dim"]                 = r.head_dim;
    j["baseline_kv_tokens"]       = r.baseline_kv_tokens;
    j["max_kv_tokens"]            = r.max_kv_tokens;
    j["delta_ms"]                 = r.delta_ms;
    j["delta_kv_bytes"]           = r.delta_kv_bytes;
    j["delta_attn_flops"]         = r.delta_attn_flops;
    j["peak_fp16_wmma_tflops"]    = r.peak_fp16_wmma_tflops;
    j["physical_kv_read_ms"]      = r.physical_kv_read_ms;
    j["physical_attn_compute_ms"] = r.physical_attn_compute_ms;
    j["physical_total_ms"]        = r.physical_total_ms;
    j["gate_limit_ms"]            = r.gate_limit_ms;
    j["limit_ms"]                 = r.gate_limit_ms;
    j["graph_thrash_captures"]    = r.graph_thrash_captures;
    j["passed"]                   = r.passed;
    j["wall_ms"]                  = r.wall_ms;
    nlohmann::json pts = nlohmann::json::array();
    for (const auto& pt : r.points) {
        pts.push_back({
            {"kv_tokens", pt.kv_tokens},
            {"decode_tokens_step", pt.decode_tokens_step},
            {"updates", pt.updates},
            {"generated_tokens", pt.generated_tokens},
            {"update_p50_ms", pt.update_p50_ms},
            {"update_p99_ms", pt.update_p99_ms},
            {"tok_per_update", pt.tok_per_update},
            {"decode_tok_s", pt.decode_tok_s},
            {"kv_bytes_read", pt.kv_bytes_read},
            {"attn_flops", pt.attn_flops},
            {"graph_captures_delta", pt.graph_captures_delta},
        });
    }
    j["points"] = std::move(pts);
    return j.dump(2);
}

// ---------------------------------------------------------------------------
// 2-Layer Slice Roofline Helpers (Zone 1)
// ---------------------------------------------------------------------------

void apply_slice_calibrated_bw(SliceBenchReport& report, double calibrated_read_gbps) noexcept {
    if (calibrated_read_gbps <= 0.0 || !std::isfinite(calibrated_read_gbps)) {
        return;
    }
    report.calibrated_read_gbps = calibrated_read_gbps;
    auto update_dec = [&](SliceDecodeMetrics& dm) noexcept {
        dm.bw_pct             = (dm.eff_read_gbps / calibrated_read_gbps) * 100.0;
        dm.mall_artifact_flag = (dm.eff_read_gbps > 1.05 * calibrated_read_gbps);
    };
    update_dec(report.decode_t1);
    update_dec(report.decode_t16);
}

std::string format_slice_bench_text(const SliceBenchReport& r) {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "=== Valinor 2-Layer Quant-Slice Roofline (--bench-slice) ===\n";
    oss << "Model: " << r.model_name << " | quant=" << r.quant_label
        << " | n_layers=" << r.n_layers
        << " | load=" << std::setprecision(1) << r.load_ms << " ms"
        << " | fp8_scales_ok=" << (r.all_fp8_w_scales_finite ? "true" : "false")
        << " | cal_bw=" << r.calibrated_read_gbps << " GB/s\n";
    oss << "Weights: active=" << std::setprecision(2) << (static_cast<double>(r.active_weight_bytes) / 1e6)
        << " MB | layer=" << (static_cast<double>(r.layer_weight_bytes) / 1e6)
        << " MB | layer_params=" << r.layer_params << "\n";
    oss << "  Decode T=1  : step_p50=" << std::setprecision(3) << r.decode_t1.step_p50_ms
        << " ms | layer_gemm=" << r.decode_t1.layer_gemm_ms
        << " ms | eff_bw=" << std::setprecision(1) << r.decode_t1.eff_read_gbps
        << " GB/s (" << r.decode_t1.bw_pct << "%) | proj52L=" << std::setprecision(2) << r.decode_t1.projected_52l_step_ms << " ms"
        << (r.decode_t1.mall_artifact_flag ? " [MALL_ARTIFACT]" : "") << "\n";
    oss << "  Decode T=16 : step_p50=" << std::setprecision(3) << r.decode_t16.step_p50_ms
        << " ms | layer_gemm=" << r.decode_t16.layer_gemm_ms
        << " ms | eff_bw=" << std::setprecision(1) << r.decode_t16.eff_read_gbps
        << " GB/s (" << r.decode_t16.bw_pct << "%) | proj52L=" << std::setprecision(2) << r.decode_t16.projected_52l_step_ms << " ms"
        << (r.decode_t16.mall_artifact_flag ? " [MALL_ARTIFACT]" : "") << "\n";
    oss << "  Prefill T=" << r.prefill_t512.T << ": elapsed_p50=" << std::setprecision(3) << r.prefill_t512.elapsed_p50_ms
        << " ms | layer_gemm=" << r.prefill_t512.layer_gemm_ms
        << " ms | eff_tflops=" << std::setprecision(2) << r.prefill_t512.eff_tflops
        << " TFLOPS | tok/s=" << std::setprecision(1) << r.prefill_t512.prefill_tok_s << "\n";
    return oss.str();
}

std::string slice_bench_report_to_json(const SliceBenchReport& r) {
    auto dec_json = [](const SliceDecodeMetrics& d) -> nlohmann::json {
        return {
            {"T", d.T},
            {"steps", d.steps},
            {"step_p50_ms", d.step_p50_ms},
            {"step_p99_ms", d.step_p99_ms},
            {"layer_gemm_ms", d.layer_gemm_ms},
            {"attention_ms", d.attention_ms},
            {"norm_ms", d.norm_ms},
            {"tp_p2p_ms", d.tp_p2p_ms},
            {"lm_head_ms", d.lm_head_ms},
            {"embed_ms", d.embed_ms},
            {"sample_ms", d.sample_ms},
            {"layer_total_ms", d.layer_total_ms},
            {"outer_ms", d.outer_ms},
            {"eff_read_gbps", d.eff_read_gbps},
            {"bw_pct", d.bw_pct},
            {"projected_52L_step_ms", d.projected_52l_step_ms},
            {"mall_artifact_flag", d.mall_artifact_flag},
        };
    };
    nlohmann::json j;
    j["tool"]                    = "valinor_bench_slice";
    j["schema_version"]          = 1;
    j["model_name"]              = r.model_name;
    j["architecture"]            = r.architecture;
    j["quant_label"]             = r.quant_label;
    j["hardware_label"]          = r.hardware_label;
    j["world_size"]              = r.world_size;
    j["n_layers"]                = r.n_layers;
    j["max_ctx"]                 = r.max_ctx;
    j["load_ms"]                 = r.load_ms;
    j["all_fp8_w_scales_finite"] = r.all_fp8_w_scales_finite;
    j["active_weight_bytes"]     = r.active_weight_bytes;
    j["layer_weight_bytes"]      = r.layer_weight_bytes;
    j["layer_params"]            = r.layer_params;
    j["calibrated_read_gbps"]    = r.calibrated_read_gbps;
    j["l2_flush_mb"]             = r.l2_flush_mb;
    j["decode_t1"]               = dec_json(r.decode_t1);
    j["decode_t16"]              = dec_json(r.decode_t16);
    j["prefill_t512"] = {
        {"T", r.prefill_t512.T},
        {"iters", r.prefill_t512.iters},
        {"elapsed_p50_ms", r.prefill_t512.elapsed_p50_ms},
        {"prefill_tok_s", r.prefill_t512.prefill_tok_s},
        {"layer_gemm_ms", r.prefill_t512.layer_gemm_ms},
        {"attention_ms", r.prefill_t512.attention_ms},
        {"norm_ms", r.prefill_t512.norm_ms},
        {"tp_p2p_ms", r.prefill_t512.tp_p2p_ms},
        {"lm_head_ms", r.prefill_t512.lm_head_ms},
        {"embed_ms", r.prefill_t512.embed_ms},
        {"sample_ms", r.prefill_t512.sample_ms},
        {"layer_total_ms", r.prefill_t512.layer_total_ms},
        {"outer_ms", r.prefill_t512.outer_ms},
        {"eff_tflops", r.prefill_t512.eff_tflops},
    };
    j["wall_ms"] = r.wall_ms;
    return j.dump(2);
}

// ---------------------------------------------------------------------------
// WP 1D.1 RDNA 4 Stride-Aliasing Microbenchmark Helpers (Zone 1)
// ---------------------------------------------------------------------------

std::string_view shape_bench_op_name(ShapeBenchOp op) noexcept {
    switch (op) {
        case ShapeBenchOp::Gemm:   return "gemm";
        case ShapeBenchOp::SwiGlu: return "swiglu";
        case ShapeBenchOp::Qkvg:   return "qkvg";
    }
    return "unknown";
}

std::vector<ShapeBenchSpec> default_shape_aliasing_specs() {
    return {
        // 1. Transformer width sweep (N = 4096, K = 2048..16384)
        {"k2048_4096x2048",    ShapeBenchOp::Gemm,   4096u,  2048u, {0u, 0u, 0u, 0u}},
        {"k4096_4096x4096",    ShapeBenchOp::Gemm,   4096u,  4096u, {0u, 0u, 0u, 0u}},
        {"k5120_4096x5120",    ShapeBenchOp::Gemm,   4096u,  5120u, {0u, 0u, 0u, 0u}},
        {"k6144_4096x6144",    ShapeBenchOp::Gemm,   4096u,  6144u, {0u, 0u, 0u, 0u}},
        {"k8192_4096x8192",    ShapeBenchOp::Gemm,   4096u,  8192u, {0u, 0u, 0u, 0u}},
        {"k14336_4096x14336",  ShapeBenchOp::Gemm,   4096u, 14336u, {0u, 0u, 0u, 0u}},
        {"k16384_4096x16384",  ShapeBenchOp::Gemm,   4096u, 16384u, {0u, 0u, 0u, 0u}},
        // 2. Exact Muse-Glimmer-1.5-30B prefill shapes
        {"muse_w_qkvg",        ShapeBenchOp::Qkvg,   9216u,  6656u, {4096u, 512u, 512u, 4096u}},
        {"muse_w_o",           ShapeBenchOp::Gemm,   6656u,  4096u, {0u, 0u, 0u, 0u}},
        {"muse_swiglu",        ShapeBenchOp::SwiGlu, 19968u, 6656u, {0u, 0u, 0u, 0u}},
        {"muse_w_down",        ShapeBenchOp::Gemm,   6656u, 19968u, {0u, 0u, 0u, 0u}},
        // 3. Upcoming M2 Cascade-3-30B-A3B shapes
        {"cascade3_2688x4096", ShapeBenchOp::Gemm,   2688u,  4096u, {0u, 0u, 0u, 0u}},
        {"cascade3_4096x2816", ShapeBenchOp::Gemm,   4096u,  2816u, {0u, 0u, 0u, 0u}},
    };
}

double compute_wmma_peak_tflops(
    uint32_t wgp_count,
    double clock_mhz,
    bool is_gfx12,
    bool fp8_wmma_active) noexcept {
    if (wgp_count == 0u || clock_mhz <= 0.0 || !std::isfinite(clock_mhz)) {
        return 0.0;
    }
    // On RDNA (gfx10/11/12), hipDeviceProp_t::multiProcessorCount reports WGPs (1 WGP = 2 CUs = 4 SIMD32).
    // Dense WMMA FLOPs / WGP / cycle:
    //   RDNA 4 (gfx12): FP8 = 4096 (2048/CU), FP16 = 2048 (1024/CU)
    //   RDNA 3 (gfx11): FP16 = 1024 (512/CU)
    const double flops_per_wgp_cycle = is_gfx12 ? (fp8_wmma_active ? 4096.0 : 2048.0) : 1024.0;
    return static_cast<double>(wgp_count) * (clock_mhz * 1.0e6) * flops_per_wgp_cycle * 1.0e-12;
}

std::string format_shape_bench_text(const ShapeBenchReport& r) {
    const double fp16_op_peak = (r.fp16_operating_peak_tflops > 0.0)
                                    ? r.fp16_operating_peak_tflops
                                    : estimate_fp16_operating_wmma_peak_tflops(r.gcn_arch_name, 1u);
    std::ostringstream oss;
    oss << std::fixed;
    oss << "=== Valinor RDNA 4 Stride-Aliasing Roofline Sweep (--bench-shapes) ===\n";
    oss << "GPU: " << r.gpu_name << " (" << r.gcn_arch_name
        << ", " << r.cu_count << " CUs / " << r.wgp_count << " WGPs @ " << std::setprecision(1) << r.clock_mhz << " MHz)"
        << " | T=" << r.prefill_t
        << " | fp16_op_peak=" << std::setprecision(1) << fp16_op_peak << " TF"
        << " | wmma_peak=" << std::setprecision(1) << r.wmma_peak_tflops << " TF"
        << " | gfx12_fp8=" << (r.gfx12_native_wmma ? "on" : "off")
        << " | gfx12_tiled_act=" << (r.gfx12_tiled_act ? "on" : "off")
        << " | wall=" << std::setprecision(2) << (r.wall_ms / 1000.0) << " s\n";
    oss << std::left << std::setw(20) << "Shape"
        << std::setw(7) << "Op"
        << std::setw(7) << "Quant"
        << std::right << std::setw(7) << "N"
        << std::setw(7) << "K"
        << std::setw(8) << "TileB"
        << std::setw(9) << "Time(ms)"
        << std::setw(10) << "TFLOPS"
        << std::setw(11) << "FP16Peak%"
        << std::setw(10) << "FP8Peak%"
        << "\n";
    oss << std::string(96, '-') << "\n";
    for (const auto& c : r.cells) {
        const double fp16_pct = (c.fp16_peak_pct > 0.0)
                                    ? c.fp16_peak_pct
                                    : ((fp16_op_peak > 0.0) ? (c.tflops / fp16_op_peak) * 100.0 : 0.0);
        oss << std::left << std::setw(20) << c.shape_name
            << std::setw(7) << c.op_name
            << std::setw(7) << c.quant_name
            << std::right << std::setw(7) << c.n
            << std::setw(7) << c.k
            << std::setw(8) << c.tile_bytes
            << std::setw(9) << std::setprecision(3) << c.elapsed_ms
            << std::setw(10) << std::setprecision(2) << c.tflops
            << std::setw(10) << std::setprecision(1) << fp16_pct << "%"
            << std::setw(9) << std::setprecision(1) << c.peak_pct << "%"
            << "\n";
    }
    return oss.str();
}

std::string shape_bench_report_to_json(const ShapeBenchReport& r) {
    const double fp16_op_peak = (r.fp16_operating_peak_tflops > 0.0)
                                    ? r.fp16_operating_peak_tflops
                                    : estimate_fp16_operating_wmma_peak_tflops(r.gcn_arch_name, 1u);
    nlohmann::json j;
    j["tool"]                       = "valinor_bench_shapes";
    j["schema_version"]             = 1;
    j["gpu_name"]                   = r.gpu_name;
    j["gcn_arch_name"]              = r.gcn_arch_name;
    j["wgp_count"]                  = r.wgp_count;
    j["cu_count"]                   = r.cu_count;
    j["clock_mhz"]                  = r.clock_mhz;
    j["wmma_peak_tflops"]           = r.wmma_peak_tflops;
    j["fp16_operating_peak_tflops"] = fp16_op_peak;
    j["gfx12_native_wmma"]          = r.gfx12_native_wmma;
    j["gfx12_tiled_act"]            = r.gfx12_tiled_act;
    j["prefill_t"]                  = r.prefill_t;
    j["wall_ms"]                    = r.wall_ms;
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& c : r.cells) {
        const double fp16_pct = (c.fp16_peak_pct > 0.0)
                                    ? c.fp16_peak_pct
                                    : ((fp16_op_peak > 0.0) ? (c.tflops / fp16_op_peak) * 100.0 : 0.0);
        arr.push_back({
            {"shape_name", c.shape_name},
            {"op", c.op_name},
            {"quant", c.quant_name},
            {"t", c.t},
            {"n", c.n},
            {"k", c.k},
            {"tile_bytes", c.tile_bytes},
            {"tile_pow2", c.tile_pow2},
            {"k_pow2", c.k_pow2},
            {"weight_bytes", c.weight_bytes},
            {"elapsed_ms", c.elapsed_ms},
            {"tflops", c.tflops},
            {"peak_pct", c.peak_pct},
            {"fp16_peak_pct", fp16_pct},
        });
    }
    j["cells"] = std::move(arr);
    return j.dump(2);
}

} // namespace valinor::engine::bench
