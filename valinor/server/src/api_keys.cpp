#include "valinor/server/api_keys.hpp"

#include "valinor/core/diagnostics.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <mutex>

namespace valinor::server {

namespace {

constexpr int64_t kQuotaWindowNs = 60'000'000'000LL;
constexpr int64_t kNsPerSec      = 1'000'000'000LL;

std::string_view trim_ws(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1u);
    }
    return sv;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool parse_u64_strict(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) {
        return false;
    }
    uint64_t acc = 0u;
    for (unsigned char c : sv) {
        if (!std::isdigit(c)) {
            return false;
        }
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (UINT64_MAX - d) / 10u) {
            return false;
        }
        acc = acc * 10u + d;
    }
    out = acc;
    return true;
}

bool constant_time_equals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    unsigned char diff = 0u;
    for (size_t i = 0u; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    }
    return diff == 0u;
}

std::string_view extract_bearer_token(std::string_view auth_header) noexcept {
    const std::string_view h = trim_ws(auth_header);
    if (h.size() < 7u) {
        return {};
    }
    constexpr std::string_view kBearer = "bearer ";
    for (size_t i = 0u; i < kBearer.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(h[i])) != static_cast<unsigned char>(kBearer[i])) {
            return {};
        }
    }
    return trim_ws(h.substr(kBearer.size()));
}

void parse_comment_metadata(std::string_view comment, std::string& label_out, ApiKeyQuota& quota_out) {
    label_out.clear();
    size_t pos = 0u;
    while (pos < comment.size()) {
        while (pos < comment.size() && std::isspace(static_cast<unsigned char>(comment[pos]))) {
            ++pos;
        }
        if (pos >= comment.size()) {
            break;
        }
        size_t end = pos;
        while (end < comment.size() && !std::isspace(static_cast<unsigned char>(comment[end]))) {
            ++end;
        }
        const std::string_view tok = comment.substr(pos, end - pos);
        pos = end;

        bool matched_meta = false;
        if (const size_t eq = tok.find('='); eq != std::string_view::npos && eq > 0u && eq + 1u < tok.size()) {
            const std::string key = to_lower_ascii(tok.substr(0u, eq));
            const std::string_view val = tok.substr(eq + 1u);
            if (key == "priority") {
                if (auto pr = parse_api_key_priority(val); pr.has_value()) {
                    quota_out.priority = *pr;
                    matched_meta       = true;
                }
            } else if (key == "max_concurrent") {
                uint64_t n = 0u;
                if (parse_u64_strict(val, n)) {
                    quota_out.max_concurrent = static_cast<uint32_t>(std::min<uint64_t>(n, UINT32_MAX));
                    matched_meta             = true;
                }
            } else if (key == "rpm") {
                uint64_t n = 0u;
                if (parse_u64_strict(val, n)) {
                    quota_out.rpm = static_cast<uint32_t>(std::min<uint64_t>(n, UINT32_MAX));
                    matched_meta  = true;
                }
            } else if (key == "tpm") {
                uint64_t n = 0u;
                if (parse_u64_strict(val, n)) {
                    quota_out.tpm = n;
                    matched_meta  = true;
                }
            }
        }

        if (!matched_meta) {
            if (!label_out.empty()) {
                label_out.push_back(' ');
            }
            label_out.append(tok.data(), tok.size());
        }
    }
}

uint32_t compute_retry_after_sec(int64_t oldest_ns, int64_t now_ns) noexcept {
    const int64_t expire_ns = oldest_ns + kQuotaWindowNs;
    if (expire_ns <= now_ns) {
        return 1u;
    }
    const int64_t rem_ns = expire_ns - now_ns;
    const int64_t secs   = (rem_ns + kNsPerSec - 1LL) / kNsPerSec;
    return static_cast<uint32_t>(std::max<int64_t>(1LL, secs));
}

} // namespace

std::string_view api_key_priority_name(ApiKeyPriority priority) noexcept {
    switch (priority) {
        case ApiKeyPriority::Low:    return "low";
        case ApiKeyPriority::Normal: return "normal";
        case ApiKeyPriority::High:   return "high";
    }
    return "normal";
}

std::optional<ApiKeyPriority> parse_api_key_priority(std::string_view text) noexcept {
    const std::string low = to_lower_ascii(trim_ws(text));
    if (low == "low" || low == "0") {
        return ApiKeyPriority::Low;
    }
    if (low == "normal" || low == "default" || low == "1") {
        return ApiKeyPriority::Normal;
    }
    if (low == "high" || low == "2") {
        return ApiKeyPriority::High;
    }
    return std::nullopt;
}

std::vector<ApiKeyEntry> parse_api_key_file_text(std::string_view content) {
    std::vector<ApiKeyEntry> entries;
    uint32_t auto_idx = 1u;
    std::string pending_comment_text;

    size_t pos = 0u;
    while (pos < content.size()) {
        size_t nl = content.find('\n', pos);
        if (nl == std::string_view::npos) {
            nl = content.size();
        }
        std::string_view line = content.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1u);
        }
        pos = (nl < content.size()) ? (nl + 1u) : content.size();

        line = trim_ws(line);
        if (line.empty()) {
            pending_comment_text.clear();
            continue;
        }
        if (line.front() == '#') {
            // Preserve `# <name> [priority=...]` comment immediately preceding a bare `<key>` line
            // (as emitted by valinor-launcher), ignoring generic banner comments.
            const std::string_view cname = trim_ws(line.substr(1u));
            if (cname.empty() || cname.starts_with("Valinor Managed API Keys")) {
                pending_comment_text.clear();
            } else {
                pending_comment_text = std::string(cname);
            }
            continue;
        }

        // Check for trailing `# comment` (label and/or optional quota key=value tokens)
        std::string_view inline_comment;
        if (const size_t hash = line.find('#'); hash != std::string_view::npos) {
            inline_comment = trim_ws(line.substr(hash + 1u));
            line           = trim_ws(line.substr(0u, hash));
        }
        if (line.empty()) {
            pending_comment_text.clear();
            continue;
        }

        ApiKeyQuota quota{};
        std::string parsed_label;
        if (!pending_comment_text.empty()) {
            parse_comment_metadata(pending_comment_text, parsed_label, quota);
        }
        if (!inline_comment.empty()) {
            std::string inline_label;
            parse_comment_metadata(inline_comment, inline_label, quota);
            if (!inline_label.empty()) {
                parsed_label = std::move(inline_label);
            }
        }

        std::string name;
        std::string key;
        if (const size_t colon = line.find(':'); colon != std::string_view::npos) {
            const std::string_view lhs = trim_ws(line.substr(0u, colon));
            const std::string_view rhs = trim_ws(line.substr(colon + 1u));
            if (!lhs.empty() && !rhs.empty()) {
                name = std::string(lhs);
                key  = std::string(rhs);
            }
        }
        if (key.empty()) {
            key = std::string(line);
            if (!parsed_label.empty()) {
                name = std::move(parsed_label);
            } else {
                name = "key_" + std::to_string(auto_idx++);
            }
        }
        pending_comment_text.clear();

        entries.push_back(ApiKeyEntry{std::move(name), std::move(key), quota});
    }
    return entries;
}

ApiKeyStore::ApiKeyStore(const core::IFileSystem* fs, const core::IClock* clock)
    : fs_(fs), clock_(clock) {}

void ApiKeyStore::set_inline_key(std::string key, std::string name, ApiKeyQuota quota) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    inline_key_   = std::move(key);
    inline_name_  = name.empty() ? std::string("default") : std::move(name);
    inline_quota_ = quota;
    auth_enabled_ = !inline_key_.empty() || !file_keys_.empty();
}

core::Status ApiKeyStore::configure_key_file(
    std::filesystem::path path,
    int64_t min_poll_interval_ns) {
    {
        std::unique_lock<std::shared_mutex> lk(mu_);
        key_file_path_        = std::move(path);
        min_poll_interval_ns_ = std::max<int64_t>(0, min_poll_interval_ns);
        file_keys_.clear();
        auth_enabled_         = !inline_key_.empty();
        loaded_once_          = false;
    }
    if (key_file_path_.empty()) {
        return core::Status::Ok();
    }
    auto res = reload_if_changed(true);
    return res.ok() ? core::Status::Ok() : res.status();
}

core::Result<bool> ApiKeyStore::reload_if_changed(bool force) {
    std::filesystem::path path_copy;
    int64_t min_poll = 0;
    int64_t last_poll = 0;
    int64_t prev_mtime = 0;
    uint64_t prev_size = 0;
    bool loaded_once = false;

    {
        std::shared_lock<std::shared_mutex> lk(mu_);
        if (key_file_path_.empty()) {
            return false;
        }
        path_copy   = key_file_path_;
        min_poll    = min_poll_interval_ns_;
        last_poll   = last_poll_steady_ns_;
        prev_mtime  = last_mtime_ns_;
        prev_size   = last_file_size_;
        loaded_once = loaded_once_;
    }

    core::RealClock real_clock;
    const core::IClock& clk = clock_ ? *clock_ : real_clock;
    const int64_t now_ns = clk.steady_ns();

    if (!force && loaded_once && min_poll > 0 && (now_ns - last_poll) < min_poll) {
        return false;
    }

    core::RealFileSystem real_fs;
    const core::IFileSystem& io = fs_ ? *fs_ : real_fs;

    auto sz_res = io.file_size(path_copy);
    if (!sz_res.ok()) {
        return sz_res.status();
    }
    auto mt_res = io.mtime_ns(path_copy);
    if (!mt_res.ok()) {
        return mt_res.status();
    }

    const uint64_t cur_size  = sz_res.value();
    const int64_t  cur_mtime = mt_res.value();

    if (!force && loaded_once && cur_size == prev_size && cur_mtime == prev_mtime) {
        std::unique_lock<std::shared_mutex> lk(mu_);
        last_poll_steady_ns_ = now_ns;
        return false;
    }

    auto bytes_res = io.read_all(path_copy);
    if (!bytes_res.ok()) {
        return bytes_res.status();
    }
    const auto& bytes = bytes_res.value();
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    auto parsed = parse_api_key_file_text(text);

    {
        std::unique_lock<std::shared_mutex> lk(mu_);
        file_keys_           = std::move(parsed);
        auth_enabled_        = !inline_key_.empty() || !file_keys_.empty();
        last_mtime_ns_       = cur_mtime;
        last_file_size_      = cur_size;
        last_poll_steady_ns_ = now_ns;
        loaded_once_         = true;
        ++reload_count_;
    }
    return true;
}

AuthResult ApiKeyStore::authorize(
    std::string_view authorization_header,
    std::string_view x_api_key_header) {
    // Always check file hot-reload BEFORE checking auth_enabled() so a comment-only
    // open-access --api-key-file immediately enables auth when a key is added and
    // cleanly reverts to open access when all keys are removed.
    if (auto rel = reload_if_changed(false); !rel.ok()) {
        std::filesystem::path pcopy;
        {
            std::shared_lock<std::shared_mutex> plk(mu_);
            pcopy = key_file_path_;
        }
        (void)core::log_diag_warn(
            "server",
            "auth",
            "API key file hot-reload failed; retaining previous in-memory keys",
            "path=" + pcopy.string() + " error=" + rel.status().to_string(),
            "Verify --api-key-file exists and is readable; fix file permissions or restore the file.");
    }

    std::shared_lock<std::shared_mutex> lk(mu_);
    if (!auth_enabled_) {
        return AuthResult{true, "anonymous", {}, ApiKeyQuota{}};
    }

    std::string_view token = extract_bearer_token(authorization_header);
    if (token.empty()) {
        token = trim_ws(x_api_key_header);
    }
    if (token.empty()) {
        return AuthResult{false, {}, "Missing API key (provide Authorization: Bearer <key> or x-api-key header)", {}};
    }

    if (!inline_key_.empty() && constant_time_equals(token, inline_key_)) {
        return AuthResult{true, inline_name_, {}, inline_quota_};
    }
    for (const auto& entry : file_keys_) {
        if (constant_time_equals(token, entry.key)) {
            return AuthResult{true, entry.name, {}, entry.quota};
        }
    }
    return AuthResult{false, {}, "Invalid API key", {}};
}

QuotaCheckResult ApiKeyStore::try_acquire_request(
    const std::string& key_name,
    const ApiKeyQuota& quota,
    uint64_t estimated_tokens) {
    if (quota.max_concurrent == 0u && quota.rpm == 0u && quota.tpm == 0u) {
        return QuotaCheckResult{true, 0u, {}};
    }

    core::RealClock real_clock;
    const core::IClock& clk = clock_ ? *clock_ : real_clock;
    const int64_t now_ns    = clk.steady_ns();
    const int64_t cutoff_ns = now_ns - kQuotaWindowNs;

    std::lock_guard<std::mutex> lk(quota_mu_);
    auto& st = usage_by_key_[key_name];

    while (!st.req_timestamps_ns.empty() && st.req_timestamps_ns.front() <= cutoff_ns) {
        st.req_timestamps_ns.pop_front();
    }
    while (!st.token_events.empty() && st.token_events.front().first <= cutoff_ns) {
        const uint64_t expired = st.token_events.front().second;
        st.window_tokens = (st.window_tokens >= expired) ? (st.window_tokens - expired) : 0u;
        st.token_events.pop_front();
    }

    if (quota.max_concurrent > 0u && st.active_requests >= quota.max_concurrent) {
        quota_rejections_total_.fetch_add(1u, std::memory_order_relaxed);
        return QuotaCheckResult{
            false,
            1u,
            "API key '" + key_name + "' exceeded max_concurrent limit (" +
                std::to_string(quota.max_concurrent) + ")",
        };
    }
    if (quota.rpm > 0u && st.req_timestamps_ns.size() >= quota.rpm) {
        quota_rejections_total_.fetch_add(1u, std::memory_order_relaxed);
        const uint32_t retry_s = compute_retry_after_sec(st.req_timestamps_ns.front(), now_ns);
        return QuotaCheckResult{
            false,
            retry_s,
            "API key '" + key_name + "' exceeded rpm rate limit (" +
                std::to_string(quota.rpm) + " req/min)",
        };
    }
    if (quota.tpm > 0u) {
        const uint64_t used_now = st.window_tokens + st.in_flight_tokens;
        const bool over_tpm =
            (used_now >= quota.tpm) ||
            (used_now > 0u && (used_now + estimated_tokens) > quota.tpm);
        if (over_tpm) {
            quota_rejections_total_.fetch_add(1u, std::memory_order_relaxed);
            const uint32_t retry_s =
                !st.token_events.empty()
                    ? compute_retry_after_sec(st.token_events.front().first, now_ns)
                    : 1u;
            return QuotaCheckResult{
                false,
                retry_s,
                "API key '" + key_name + "' exceeded tpm token rate limit (" +
                    std::to_string(quota.tpm) + " tok/min)",
            };
        }
    }

    ++st.active_requests;
    st.req_timestamps_ns.push_back(now_ns);
    st.in_flight_tokens += estimated_tokens;
    return QuotaCheckResult{true, 0u, {}};
}

void ApiKeyStore::release_request(
    const std::string& key_name,
    uint64_t actual_tokens,
    uint64_t reserved_tokens) {
    core::RealClock real_clock;
    const core::IClock& clk = clock_ ? *clock_ : real_clock;
    const int64_t now_ns    = clk.steady_ns();

    std::lock_guard<std::mutex> lk(quota_mu_);
    auto it = usage_by_key_.find(key_name);
    if (it == usage_by_key_.end()) {
        return;
    }
    auto& st = it->second;
    if (st.active_requests > 0u) {
        --st.active_requests;
    }
    st.in_flight_tokens = (st.in_flight_tokens >= reserved_tokens)
                              ? (st.in_flight_tokens - reserved_tokens)
                              : 0u;
    if (actual_tokens > 0u) {
        st.token_events.emplace_back(now_ns, actual_tokens);
        st.window_tokens += actual_tokens;
    }
}

bool ApiKeyStore::auth_enabled() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return auth_enabled_;
}

size_t ApiKeyStore::key_count() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return file_keys_.size() + (inline_key_.empty() ? 0u : 1u);
}

uint64_t ApiKeyStore::reload_count() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return reload_count_;
}

} // namespace valinor::server
