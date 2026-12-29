#include "valinor/engine/bench/bench_runner.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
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

std::vector<BenchPromptSpec> builtin_bench_prompts() {
    return {
        {
            "code",
            "Write a clean C++20 lock-free ring buffer with power-of-two capacity, "
            "acquire/release atomics, try_push, try_pop, and unit tests.",
            1.25,
        },
        {
            "math",
            "Prove step by step that the sum of the first n odd positive integers equals n^2, "
            "then solve 3x^2 - 14x + 8 = 0 and verify both roots.",
            1.0,
        },
        {
            "json",
            "Output a valid JSON object listing four AMD RDNA GPUs with fields name, arch, "
            "vram_gib, bandwidth_gbps, and recommended_quant.",
            1.0,
        },
        {
            "file_edit",
            "Refactor the following function to return early on empty input and avoid copies:\n"
            "std::vector<int> scale_vec(std::vector<int> v, int k) {\n"
            "  std::vector<int> out;\n"
            "  for (size_t i = 0; i < v.size(); ++i) out.push_back(v[i] * k);\n"
            "  return out;\n"
            "}\nProvide the updated C++20 function and a brief diff summary.",
            1.25,
        },
        {
            "chat",
            "Explain in three concise paragraphs how paged key-value caching reduces memory "
            "fragmentation during long-context autoregressive decoding.",
            1.0,
        },
    };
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
            requested = {2048u, 8192u, 16384u, 32768u};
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
    uint32_t target = cfg.decode_tokens_override;
    if (target == 0u) {
        switch (cfg.scale) {
            case BenchScale::Standard: target = 128u; break;
            case BenchScale::Quick:    target = (max_ctx <= 512u) ? 16u : 64u; break;
            case BenchScale::Toy:      target = 16u; break;
        }
    }
    const uint32_t budget = (max_ctx > 48u) ? (max_ctx - 32u) : std::max<uint32_t>(4u, max_ctx / 2u);
    return std::max<uint32_t>(1u, std::min<uint32_t>(target, budget));
}

std::vector<int32_t> encode_bench_prompt(
    const vocab::Tokenizer* tokenizer,
    std::string_view prompt_text,
    uint32_t vocab_size,
    uint32_t target_min_tokens,
    uint32_t max_prompt_tokens,
    uint32_t seed_offset) {
    std::vector<int32_t> ids;
    const uint32_t safe_vocab = std::max<uint32_t>(4u, vocab_size);
    if (tokenizer != nullptr && tokenizer->vocab_size() >= 256u) {
        vocab::EncodeOptions eopts{};
        eopts.add_bos       = true;
        eopts.add_eos       = false;
        eopts.parse_special = false;
        auto enc = tokenizer->encode(prompt_text, eopts);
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

BenchSummary compute_weighted_bench_summary(
    const std::vector<CategoryBenchResult>& categories,
    uint64_t active_weight_bytes,
    double peak_gddr_gbps) {
    BenchSummary s{};
    if (categories.empty()) {
        return s;
    }

    double weight_sum        = 0.0;
    double weighted_tps_acc  = 0.0;
    double ttft_sum          = 0.0;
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

std::string format_bench_report_text(const BenchReport& r) {
    std::ostringstream oss;
    oss << "=== Valinor Native Built-In Benchmark (" << bench_scale_name(r.scale) << ") ===\n";
    oss << "Model:        " << r.model_name << " (" << r.architecture << ")\n";
    oss << "Hardware:     " << (r.hardware_label.empty() ? ("TP=" + std::to_string(r.world_size)) : r.hardware_label)
        << " | max_ctx=" << r.max_ctx
        << " | spec=" << (r.speculative_active ? (r.drafter_label.empty() ? "active" : r.drafter_label) : "off")
        << "\n";
    oss << std::fixed;
    oss << "\nDecode Categories:\n";
    oss << "Category     Prompt  GenTok  Updates   tok/s  tok/upd   TTFT(ms)   p50(ms)   p99(ms)     GB/s   Roof%\n";
    oss << "---------- -------- ------- -------- ------- -------- ---------- --------- --------- -------- -------\n";
    for (const auto& c : r.categories) {
        oss << std::left << std::setw(10) << c.category << ' '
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
        << " GB/s / " << r.peak_gddr_gbps << " GB/s (" << r.summary.roofline_pct << "%)\n";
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
        oss << "\nCold Prefill Sweep:\n";
        for (const auto& p : r.prefill) {
            oss << "  " << std::setw(6) << format_ctx_label(p.prompt_tokens) << " (" << p.prompt_tokens << " tok): "
                << std::setprecision(1) << p.prefill_tok_s << " tok/s ("
                << std::setprecision(2) << p.elapsed_ms << " ms)\n";
        }
    }
    if (r.roofline.has_value()) {
        oss << "\n" << format_roofline_text(*r.roofline);
    }
    return oss.str();
}

std::string format_bench_report_markdown(const BenchReport& r) {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "### Valinor Native Benchmark — " << r.model_name << " (`" << r.architecture << "`)\n\n";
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
    j["engine"]              = r.engine;
    j["model_name"]          = r.model_name;
    j["architecture"]        = r.architecture;
    j["hardware_label"]      = r.hardware_label;
    j["quant_label"]         = r.quant_label;
    j["drafter_label"]       = r.drafter_label;
    j["date_label"]          = r.date_label;
    j["scale"]               = std::string(bench_scale_name(r.scale));
    j["world_size"]          = r.world_size;
    j["max_ctx"]             = r.max_ctx;
    j["speculative_active"]  = r.speculative_active;
    j["active_weight_bytes"] = r.active_weight_bytes;
    j["peak_gddr_gbps"]      = r.peak_gddr_gbps;

    nlohmann::json cats = nlohmann::json::array();
    for (const auto& c : r.categories) {
        cats.push_back({
            {"category", c.category},
            {"weight", c.weight},
            {"prompt_tokens", c.prompt_tokens},
            {"generated_tokens", c.generated_tokens},
            {"updates", c.updates},
            {"ttft_ms", c.ttft_ms},
            {"decode_ms", c.decode_ms},
            {"decode_tok_s", c.decode_tok_s},
            {"tok_per_update", c.tok_per_update},
            {"update_p50_ms", c.update_p50_ms},
            {"update_p99_ms", c.update_p99_ms},
            {"achieved_gbps", c.achieved_gbps},
            {"roofline_pct", c.roofline_pct},
        });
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

} // namespace valinor::engine::bench
