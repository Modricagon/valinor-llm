#include "valinor/server/output_parser.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <string>
#include <string_view>

namespace valinor::server {

namespace {

constexpr std::string_view kTagStart   = "<|start|>";
constexpr std::string_view kTagMessage = "<|message|>";
constexpr std::string_view kTagEom     = "<|eom|>";
constexpr std::string_view kTagEot     = "<|eot|>";
constexpr std::string_view kTagEndText = "<|end_of_text|>";

constexpr std::string_view kTagThinkOpen  = "<think>";
constexpr std::string_view kTagThinkClose = "</think>";
constexpr std::string_view kTagToolOpen   = "<tool_call>";
constexpr std::string_view kTagToolClose  = "</tool_call>";

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1u);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1u);
    }
    return s;
}

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.substr(0u, prefix.size()) == prefix;
}

bool is_prefix_of(std::string_view s, std::string_view target) noexcept {
    return s.size() <= target.size() && target.substr(0u, s.size()) == s;
}

// Returns the length of the longest suffix of `buf` that is a non-empty strict prefix of any tag.
template <size_t N>
size_t trailing_partial_tag_len(
    std::string_view buf,
    const std::array<std::string_view, N>& tags) noexcept {
    size_t max_hold = 0u;
    for (std::string_view tag : tags) {
        const size_t lim = std::min(buf.size(), tag.size() - 1u);
        for (size_t len = lim; len > max_hold; --len) {
            if (buf.substr(buf.size() - len) == tag.substr(0u, len)) {
                max_hold = len;
                break;
            }
        }
    }
    return max_hold;
}

void append_utf8_codepoint(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool is_clean_json_number(std::string_view s) noexcept {
    if (s.empty()) {
        return false;
    }
    size_t i = 0u;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
        if (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false; // Preserve leading-zero strings like "007"
        }
    } else if (std::isdigit(static_cast<unsigned char>(s[i]))) {
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
            ++i;
        }
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
    }
    return i == s.size();
}

nlohmann::ordered_json coerce_atem_parameter_value(std::string_view raw) {
    if (raw == "true") {
        return true;
    }
    if (raw == "false") {
        return false;
    }
    if (raw == "null") {
        return nullptr;
    }
    const std::string_view trimmed = trim_ascii(raw);
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        auto parsed = nlohmann::ordered_json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!parsed.is_discarded()) {
            return parsed;
        }
    }
    // Only coerce exact unpadded JSON numbers (preserving leading/trailing spaces on strings!)
    if (is_clean_json_number(raw)) {
        auto parsed = nlohmann::ordered_json::parse(raw.begin(), raw.end(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_number()) {
            return parsed;
        }
    }
    return std::string(raw);
}

// Extracts `name="..."` or `name='...'` attribute inside an XML tag header.
bool extract_name_attr(std::string_view tag_attrs, std::string& out_name) {
    size_t pos = 0u;
    while (pos < tag_attrs.size()) {
        const size_t np = tag_attrs.find("name", pos);
        if (np == std::string_view::npos) {
            return false;
        }
        if (np > 0u && (std::isalnum(static_cast<unsigned char>(tag_attrs[np - 1u])) || tag_attrs[np - 1u] == '_')) {
            pos = np + 4u;
            continue;
        }
        size_t i = np + 4u;
        while (i < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[i]))) {
            ++i;
        }
        if (i >= tag_attrs.size() || tag_attrs[i] != '=') {
            pos = np + 4u;
            continue;
        }
        ++i;
        while (i < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[i]))) {
            ++i;
        }
        if (i >= tag_attrs.size() || (tag_attrs[i] != '"' && tag_attrs[i] != '\'')) {
            pos = i;
            continue;
        }
        const char quote = tag_attrs[i++];
        const size_t end_q = tag_attrs.find(quote, i);
        if (end_q == std::string_view::npos) {
            return false;
        }
        out_name = unescape_xml_entities(tag_attrs.substr(i, end_q - i));
        return true;
    }
    return false;
}

std::string serialize_arguments_json(const nlohmann::ordered_json& args) {
    if (args.is_string()) {
        return args.get<std::string>();
    }
    if (args.is_object() || args.is_array()) {
        return args.dump();
    }
    return "{}";
}

} // namespace

std::string_view parser_format_name(ParserFormat fmt) noexcept {
    switch (fmt) {
        case ParserFormat::Plain:        return "plain";
        case ParserFormat::MuseAtem:     return "muse_atem";
        case ParserFormat::GenericThink: return "generic_think";
    }
    return "plain";
}

std::string unescape_xml_entities(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    size_t i = 0u;
    while (i < input.size()) {
        if (input[i] != '&') {
            out.push_back(input[i++]);
            continue;
        }
        const size_t semi = input.find(';', i + 1u);
        if (semi == std::string_view::npos || semi - i > 12u) {
            out.push_back(input[i++]);
            continue;
        }
        const std::string_view ent = input.substr(i + 1u, semi - (i + 1u));
        if (ent == "amp") {
            out.push_back('&');
        } else if (ent == "quot") {
            out.push_back('"');
        } else if (ent == "apos" || ent == "#39") {
            out.push_back('\'');
        } else if (ent == "lt") {
            out.push_back('<');
        } else if (ent == "gt") {
            out.push_back('>');
        } else if (ent.size() >= 2u && ent[0] == '#') {
            uint32_t cp = 0u;
            bool ok = false;
            if ((ent[1] == 'x' || ent[1] == 'X') && ent.size() >= 3u) {
                ok = true;
                for (size_t k = 2u; k < ent.size(); ++k) {
                    const char c = ent[k];
                    uint32_t d = 0u;
                    if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
                    else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
                    else { ok = false; break; }
                    cp = (cp << 4u) | d;
                }
            } else {
                ok = true;
                for (size_t k = 1u; k < ent.size(); ++k) {
                    const char c = ent[k];
                    if (c < '0' || c > '9') { ok = false; break; }
                    cp = cp * 10u + static_cast<uint32_t>(c - '0');
                }
            }
            if (ok && cp <= 0x10FFFFu) {
                append_utf8_codepoint(cp, out);
            } else {
                out.append(input.substr(i, semi - i + 1u));
            }
        } else {
            out.append(input.substr(i, semi - i + 1u));
        }
        i = semi + 1u;
    }
    return out;
}

StreamingOutputParser::StreamingOutputParser(OutputParserConfig cfg) noexcept
    : cfg_(cfg),
      reasoning_budget_exceeded_(cfg.reasoning_budget_tokens == 0) {
    if (cfg_.format == ParserFormat::MuseAtem && cfg_.start_in_user_body) {
        atem_state_     = AtemState::InBody;
        atem_recipient_ = AtemRecipient::User;
    }
    if (cfg_.format == ParserFormat::GenericThink && cfg_.start_in_think) {
        think_state_    = ThinkState::InThink;
        think_at_start_ = true;
    }
}

void StreamingOutputParser::reset() noexcept {
    atem_state_                = (cfg_.format == ParserFormat::MuseAtem && cfg_.start_in_user_body)
                                     ? AtemState::InBody
                                     : AtemState::ExpectHeader;
    atem_recipient_            = AtemRecipient::User;
    atem_buf_.clear();
    atem_tool_name_.clear();
    atem_tool_body_.clear();
    think_state_               = (cfg_.format == ParserFormat::GenericThink && cfg_.start_in_think)
                                     ? ThinkState::InThink
                                     : ThinkState::Normal;
    think_at_start_            = (cfg_.format == ParserFormat::GenericThink && cfg_.start_in_think);
    think_buf_.clear();
    think_tool_body_.clear();
    next_tool_call_index_      = 0u;
    reasoning_tokens_used_     = 0u;
    reasoning_budget_exceeded_ = (cfg_.reasoning_budget_tokens == 0);
}

bool StreamingOutputParser::in_reasoning() const noexcept {
    if (cfg_.format == ParserFormat::MuseAtem) {
        if (atem_state_ != AtemState::InBody) {
            return false;
        }
        return atem_recipient_ == AtemRecipient::Self ||
               (atem_recipient_ == AtemRecipient::Commentary && !cfg_.emit_commentary_as_content);
    }
    if (cfg_.format == ParserFormat::GenericThink) {
        return think_state_ == ThinkState::InThink;
    }
    return false;
}

bool StreamingOutputParser::note_token_generated() noexcept {
    if (!in_reasoning()) {
        return false;
    }
    if (cfg_.reasoning_budget_tokens == 0) {
        reasoning_budget_exceeded_ = true;
        return true;
    }
    ++reasoning_tokens_used_;
    if (cfg_.reasoning_budget_tokens > 0 &&
        reasoning_tokens_used_ >= static_cast<uint32_t>(cfg_.reasoning_budget_tokens)) {
        reasoning_budget_exceeded_ = true;
        return true;
    }
    return false;
}

void StreamingOutputParser::emit_text(
    DeltaKind kind,
    std::string_view text,
    std::vector<OutputDelta>& out,
    bool is_commentary) {
    if (text.empty()) {
        return;
    }
    if (kind == DeltaKind::Reasoning && reasoning_budget_exceeded_ && cfg_.suppress_reasoning_on_budget) {
        return;
    }
    if (!out.empty() && out.back().kind == kind && out.back().is_commentary == is_commentary) {
        out.back().text.append(text);
        return;
    }
    OutputDelta d{};
    d.kind          = kind;
    d.is_commentary = is_commentary;
    d.text          = std::string(text);
    out.push_back(std::move(d));
}

std::vector<OutputDelta> StreamingOutputParser::feed(std::string_view chunk) {
    std::vector<OutputDelta> out;
    if (chunk.empty()) {
        return out;
    }
    switch (cfg_.format) {
        case ParserFormat::Plain:
            emit_text(DeltaKind::Content, chunk, out);
            break;
        case ParserFormat::MuseAtem:
            feed_muse_atem(chunk, out);
            break;
        case ParserFormat::GenericThink:
            feed_generic_think(chunk, out);
            break;
    }
    return out;
}

std::vector<OutputDelta> StreamingOutputParser::finish() {
    std::vector<OutputDelta> out;
    switch (cfg_.format) {
        case ParserFormat::Plain:
            break;
        case ParserFormat::MuseAtem:
            finish_muse_atem(out);
            break;
        case ParserFormat::GenericThink:
            finish_generic_think(out);
            break;
    }
    return out;
}

void StreamingOutputParser::flush_atem_tool_buffer(std::vector<OutputDelta>& out) {
    const std::string body = std::move(atem_tool_body_);
    atem_tool_body_.clear();
    const std::string_view sv = trim_ascii(body);
    if (sv.empty()) {
        return;
    }

    // 1. Parse all <atem:invoke name="...">...</atem:invoke> blocks (clean-room linear scan, ZERO regex!)
    constexpr std::string_view kInvokeOpen   = "<atem:invoke";
    constexpr std::string_view kInvokeClose  = "</atem:invoke>";
    constexpr std::string_view kParamOpen    = "<atem:parameter";
    constexpr std::string_view kParamClose   = "</atem:parameter>";

    size_t cursor = 0u;
    bool emitted_any = false;
    while (cursor < sv.size()) {
        const size_t inv_pos = sv.find(kInvokeOpen, cursor);
        if (inv_pos == std::string_view::npos) {
            break;
        }
        const size_t inv_gt = sv.find('>', inv_pos + kInvokeOpen.size());
        if (inv_gt == std::string_view::npos) {
            break;
        }
        std::string fn_name = atem_tool_name_;
        (void)extract_name_attr(sv.substr(inv_pos + kInvokeOpen.size(), inv_gt - (inv_pos + kInvokeOpen.size())), fn_name);

        const size_t inv_end = sv.find(kInvokeClose, inv_gt + 1u);
        const size_t body_end = (inv_end == std::string_view::npos) ? sv.size() : inv_end;
        const std::string_view inv_body = sv.substr(inv_gt + 1u, body_end - (inv_gt + 1u));

        nlohmann::ordered_json args = nlohmann::ordered_json::object();
        size_t pcur = 0u;
        while (pcur < inv_body.size()) {
            const size_t p_pos = inv_body.find(kParamOpen, pcur);
            if (p_pos == std::string_view::npos) {
                break;
            }
            const size_t p_gt = inv_body.find('>', p_pos + kParamOpen.size());
            if (p_gt == std::string_view::npos) {
                break;
            }
            std::string p_name;
            const bool has_name = extract_name_attr(
                inv_body.substr(p_pos + kParamOpen.size(), p_gt - (p_pos + kParamOpen.size())),
                p_name);
            const size_t p_end = inv_body.find(kParamClose, p_gt + 1u);
            if (p_end == std::string_view::npos) {
                break;
            }
            if (has_name) {
                const std::string p_val = unescape_xml_entities(
                    inv_body.substr(p_gt + 1u, p_end - (p_gt + 1u)));
                args[p_name] = coerce_atem_parameter_value(p_val);
            }
            pcur = p_end + kParamClose.size();
        }

        OutputDelta d{};
        d.kind                = DeltaKind::ToolCall;
        d.tool_call.index     = next_tool_call_index_;
        d.tool_call.id        = "call_" + std::to_string(next_tool_call_index_);
        d.tool_call.name      = std::move(fn_name);
        d.tool_call.arguments = args.dump();
        ++next_tool_call_index_;
        out.push_back(std::move(d));
        emitted_any = true;

        if (inv_end == std::string_view::npos) {
            break;
        }
        cursor = inv_end + kInvokeClose.size();
    }

    if (emitted_any) {
        return;
    }

    // 2. Fallback: plain JSON body inside to=<tool_name><|message|>{...}<|eom|>
    auto parsed = nlohmann::ordered_json::parse(sv.begin(), sv.end(), nullptr, false);
    if (!parsed.is_discarded() && parsed.is_object()) {
        std::string fn_name = atem_tool_name_;
        std::string fn_args;
        if (parsed.contains("name") && parsed["name"].is_string() && parsed.contains("arguments")) {
            fn_name = parsed["name"].get<std::string>();
            fn_args = serialize_arguments_json(parsed["arguments"]);
        } else {
            fn_args = parsed.dump();
        }
        OutputDelta d{};
        d.kind                = DeltaKind::ToolCall;
        d.tool_call.index     = next_tool_call_index_;
        d.tool_call.id        = "call_" + std::to_string(next_tool_call_index_);
        d.tool_call.name      = std::move(fn_name);
        d.tool_call.arguments = std::move(fn_args);
        ++next_tool_call_index_;
        out.push_back(std::move(d));
    }
}

void StreamingOutputParser::feed_muse_atem(std::string_view chunk, std::vector<OutputDelta>& out) {
    atem_buf_.append(chunk);

    static constexpr std::array<std::string_view, 4> kBodyTags = {
        kTagEom, kTagEot, kTagEndText, kTagStart,
    };

    while (!atem_buf_.empty()) {
        if (atem_state_ == AtemState::Done) {
            atem_buf_.clear();
            break;
        }

        if (atem_state_ == AtemState::ExpectHeader) {
            size_t lead = 0u;
            while (lead < atem_buf_.size() && std::isspace(static_cast<unsigned char>(atem_buf_[lead]))) {
                ++lead;
            }
            const std::string_view s = std::string_view(atem_buf_).substr(lead);
            if (s.empty()) {
                if (atem_buf_.size() >= 64u) {
                    atem_recipient_ = AtemRecipient::User;
                    atem_state_     = AtemState::InBody;
                    continue;
                }
                break;
            }

            // Skip stray control boundaries before a header
            if (starts_with(s, kTagEom)) {
                atem_buf_.erase(0u, lead + kTagEom.size());
                continue;
            }
            if (starts_with(s, kTagEot)) {
                atem_buf_.erase(0u, lead + kTagEot.size());
                atem_state_ = AtemState::Done;
                break;
            }
            if (starts_with(s, kTagEndText)) {
                atem_buf_.erase(0u, lead + kTagEndText.size());
                atem_state_ = AtemState::Done;
                break;
            }

            const bool header_started = starts_with(s, kTagStart) || starts_with(s, "to=");
            if (header_started) {
                const size_t msg_pos = atem_buf_.find(kTagMessage);
                if (msg_pos != std::string::npos) {
                    const std::string_view hdr = std::string_view(atem_buf_).substr(0u, msg_pos);
                    std::string_view recipient = "user";
                    if (const size_t to_pos = hdr.rfind("to="); to_pos != std::string_view::npos) {
                        recipient = trim_ascii(hdr.substr(to_pos + 3u));
                    }
                    if (recipient == "self") {
                        atem_recipient_ = AtemRecipient::Self;
                        atem_tool_name_.clear();
                    } else if (recipient == "commentary") {
                        atem_recipient_ = AtemRecipient::Commentary;
                        atem_tool_name_.clear();
                    } else if (recipient == "user" || recipient.empty()) {
                        atem_recipient_ = AtemRecipient::User;
                        atem_tool_name_.clear();
                    } else {
                        atem_recipient_ = AtemRecipient::Tool;
                        atem_tool_name_ = std::string(recipient);
                        atem_tool_body_.clear();
                    }
                    atem_buf_.erase(0u, msg_pos + kTagMessage.size());
                    atem_state_ = AtemState::InBody;
                    continue;
                }
                if (atem_buf_.size() < 256u) {
                    break; // Wait for <|message|>
                }
                // Malformed oversized header -> treat as plain user content
                atem_recipient_ = AtemRecipient::User;
                atem_state_     = AtemState::InBody;
                continue;
            }

            // Still a strict prefix of a valid header/control token? Wait for more bytes.
            if (is_prefix_of(s, kTagStart) || is_prefix_of(s, "to=") ||
                is_prefix_of(s, kTagEom) || is_prefix_of(s, kTagEot) || is_prefix_of(s, kTagEndText)) {
                break;
            }

            // Cannot be a Muse ATEM header (e.g. plain text / Toy-Muse output) -> emit as User body!
            atem_recipient_ = AtemRecipient::User;
            atem_state_     = AtemState::InBody;
            continue;
        }

        // AtemState::InBody: find earliest terminating control tag
        size_t earliest_pos = std::string::npos;
        size_t earliest_idx = 0u;
        for (size_t ti = 0u; ti < kBodyTags.size(); ++ti) {
            const size_t p = atem_buf_.find(kBodyTags[ti]);
            if (p != std::string::npos && p < earliest_pos) {
                earliest_pos = p;
                earliest_idx = ti;
            }
        }

        auto emit_body_span = [&](std::string_view span) {
            if (span.empty()) return;
            switch (atem_recipient_) {
                case AtemRecipient::Self:
                    emit_text(DeltaKind::Reasoning, span, out);
                    break;
                case AtemRecipient::Commentary:
                    emit_text(
                        cfg_.emit_commentary_as_content ? DeltaKind::Content : DeltaKind::Reasoning,
                        span,
                        out,
                        /*is_commentary=*/true);
                    break;
                case AtemRecipient::User:
                    emit_text(DeltaKind::Content, span, out);
                    break;
                case AtemRecipient::Tool:
                    atem_tool_body_.append(span);
                    break;
            }
        };

        if (earliest_pos != std::string::npos) {
            emit_body_span(std::string_view(atem_buf_).substr(0u, earliest_pos));
            if (atem_recipient_ == AtemRecipient::Tool) {
                flush_atem_tool_buffer(out);
            }
            const std::string_view matched_tag = kBodyTags[earliest_idx];
            if (matched_tag == kTagStart) {
                // Leave <|start|> in buffer for ExpectHeader to consume
                atem_buf_.erase(0u, earliest_pos);
                atem_state_ = AtemState::ExpectHeader;
            } else if (matched_tag == kTagEom) {
                atem_buf_.erase(0u, earliest_pos + matched_tag.size());
                atem_state_ = AtemState::ExpectHeader;
            } else {
                // <|eot|> or <|end_of_text|>
                atem_buf_.erase(0u, earliest_pos + matched_tag.size());
                atem_state_ = AtemState::Done;
            }
            continue;
        }

        // No complete tag in atem_buf_: emit everything before trailing partial-tag holdback!
        const size_t hold = trailing_partial_tag_len(atem_buf_, kBodyTags);
        const size_t safe = atem_buf_.size() - hold;
        if (safe > 0u) {
            emit_body_span(std::string_view(atem_buf_).substr(0u, safe));
            atem_buf_.erase(0u, safe);
        }
        break;
    }
}

void StreamingOutputParser::finish_muse_atem(std::vector<OutputDelta>& out) {
    if (atem_state_ == AtemState::Done) {
        atem_buf_.clear();
        return;
    }
    if (!atem_buf_.empty()) {
        if (atem_state_ == AtemState::ExpectHeader) {
            const std::string_view t = trim_ascii(atem_buf_);
            if (t != kTagEom && t != kTagEot && t != kTagEndText) {
                emit_text(DeltaKind::Content, atem_buf_, out);
            }
        } else {
            switch (atem_recipient_) {
                case AtemRecipient::Self:
                    emit_text(DeltaKind::Reasoning, atem_buf_, out);
                    break;
                case AtemRecipient::Commentary:
                    emit_text(
                        cfg_.emit_commentary_as_content ? DeltaKind::Content : DeltaKind::Reasoning,
                        atem_buf_,
                        out,
                        /*is_commentary=*/true);
                    break;
                case AtemRecipient::User:
                    emit_text(DeltaKind::Content, atem_buf_, out);
                    break;
                case AtemRecipient::Tool:
                    atem_tool_body_.append(atem_buf_);
                    break;
            }
        }
        atem_buf_.clear();
    }
    if (atem_recipient_ == AtemRecipient::Tool && !atem_tool_body_.empty()) {
        flush_atem_tool_buffer(out);
    }
}

void StreamingOutputParser::emit_generic_tool_json(std::string_view body, std::vector<OutputDelta>& out) {
    const std::string_view sv = trim_ascii(body);
    if (sv.empty()) {
        return;
    }
    auto parsed = nlohmann::ordered_json::parse(sv.begin(), sv.end(), nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        emit_text(DeltaKind::Content, body, out);
        return;
    }
    std::string fn_name;
    std::string fn_args = "{}";
    if (parsed.contains("name") && parsed["name"].is_string()) {
        fn_name = parsed["name"].get<std::string>();
    } else if (parsed.contains("function") && parsed["function"].is_object() &&
               parsed["function"].contains("name") && parsed["function"]["name"].is_string()) {
        fn_name = parsed["function"]["name"].get<std::string>();
        if (parsed["function"].contains("arguments")) {
            fn_args = serialize_arguments_json(parsed["function"]["arguments"]);
        }
    }
    if (parsed.contains("arguments")) {
        fn_args = serialize_arguments_json(parsed["arguments"]);
    }
    if (fn_name.empty()) {
        emit_text(DeltaKind::Content, body, out);
        return;
    }
    OutputDelta d{};
    d.kind                = DeltaKind::ToolCall;
    d.tool_call.index     = next_tool_call_index_;
    d.tool_call.id        = "call_" + std::to_string(next_tool_call_index_);
    d.tool_call.name      = std::move(fn_name);
    d.tool_call.arguments = std::move(fn_args);
    ++next_tool_call_index_;
    out.push_back(std::move(d));
}

void StreamingOutputParser::feed_generic_think(std::string_view chunk, std::vector<OutputDelta>& out) {
    think_buf_.append(chunk);

    static constexpr std::array<std::string_view, 2> kNormalTags = {kTagThinkOpen, kTagToolOpen};
    static constexpr std::array<std::string_view, 1> kThinkTags  = {kTagThinkClose};
    static constexpr std::array<std::string_view, 1> kToolTags   = {kTagToolClose};

    while (!think_buf_.empty()) {
        if (think_state_ == ThinkState::Normal) {
            const size_t p_think = think_buf_.find(kTagThinkOpen);
            const size_t p_tool  = think_buf_.find(kTagToolOpen);
            const size_t p_min   = std::min(p_think, p_tool);
            if (p_min != std::string::npos) {
                if (p_min > 0u) {
                    emit_text(DeltaKind::Content, std::string_view(think_buf_).substr(0u, p_min), out);
                }
                if (p_min == p_think) {
                    think_buf_.erase(0u, p_min + kTagThinkOpen.size());
                    think_state_ = ThinkState::InThink;
                } else {
                    think_buf_.erase(0u, p_min + kTagToolOpen.size());
                    think_tool_body_.clear();
                    think_state_ = ThinkState::InTool;
                }
                continue;
            }
            const size_t hold = trailing_partial_tag_len(think_buf_, kNormalTags);
            const size_t safe = think_buf_.size() - hold;
            if (safe > 0u) {
                emit_text(DeltaKind::Content, std::string_view(think_buf_).substr(0u, safe), out);
                think_buf_.erase(0u, safe);
            }
            break;
        }

        if (think_state_ == ThinkState::InThink) {
            if (think_at_start_) {
                if (starts_with(think_buf_, kTagThinkOpen)) {
                    think_buf_.erase(0u, kTagThinkOpen.size());
                    think_at_start_ = false;
                    continue;
                }
                if (is_prefix_of(think_buf_, kTagThinkOpen)) {
                    break;
                }
                think_at_start_ = false;
            }
            const size_t p_close = think_buf_.find(kTagThinkClose);
            if (p_close != std::string::npos) {
                if (p_close > 0u) {
                    emit_text(DeltaKind::Reasoning, std::string_view(think_buf_).substr(0u, p_close), out);
                }
                think_buf_.erase(0u, p_close + kTagThinkClose.size());
                think_state_ = ThinkState::Normal;
                continue;
            }
            const size_t hold = trailing_partial_tag_len(think_buf_, kThinkTags);
            const size_t safe = think_buf_.size() - hold;
            if (safe > 0u) {
                emit_text(DeltaKind::Reasoning, std::string_view(think_buf_).substr(0u, safe), out);
                think_buf_.erase(0u, safe);
            }
            break;
        }

        // ThinkState::InTool
        const size_t p_close = think_buf_.find(kTagToolClose);
        if (p_close != std::string::npos) {
            think_tool_body_.append(think_buf_.data(), p_close);
            think_buf_.erase(0u, p_close + kTagToolClose.size());
            emit_generic_tool_json(think_tool_body_, out);
            think_tool_body_.clear();
            think_state_ = ThinkState::Normal;
            continue;
        }
        const size_t hold = trailing_partial_tag_len(think_buf_, kToolTags);
        const size_t safe = think_buf_.size() - hold;
        if (safe > 0u) {
            think_tool_body_.append(think_buf_.data(), safe);
            think_buf_.erase(0u, safe);
        }
        break;
    }
}

void StreamingOutputParser::finish_generic_think(std::vector<OutputDelta>& out) {
    if (think_state_ == ThinkState::Normal) {
        emit_text(DeltaKind::Content, think_buf_, out);
    } else if (think_state_ == ThinkState::InThink) {
        emit_text(DeltaKind::Reasoning, think_buf_, out);
    } else {
        think_tool_body_.append(think_buf_);
        emit_generic_tool_json(think_tool_body_, out);
        think_tool_body_.clear();
    }
    think_buf_.clear();
}

} // namespace valinor::server
