#include "valinor/server/api_keys.hpp"

#include <algorithm>
#include <cctype>
#include <mutex>

namespace valinor::server {

namespace {

std::string_view trim_ws(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1u);
    }
    return sv;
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

} // namespace

std::vector<ApiKeyEntry> parse_api_key_file_text(std::string_view content) {
    std::vector<ApiKeyEntry> entries;
    uint32_t auto_idx = 1u;
    std::string pending_comment_name;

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
            pending_comment_name.clear();
            continue;
        }
        if (line.front() == '#') {
            // L3: Preserve `# <name>` comment immediately preceding a bare `<key>` line
            // (as emitted by valinor-launcher), ignoring generic banner comments.
            const std::string_view cname = trim_ws(line.substr(1u));
            if (cname.empty() || cname.starts_with("Valinor Managed API Keys")) {
                pending_comment_name.clear();
            } else {
                pending_comment_name = std::string(cname);
            }
            continue;
        }

        // Check for trailing `# comment` (also used as name in `<key> # <name>`)
        std::string_view comment_name;
        if (const size_t hash = line.find('#'); hash != std::string_view::npos) {
            comment_name = trim_ws(line.substr(hash + 1u));
            line         = trim_ws(line.substr(0u, hash));
        }
        if (line.empty()) {
            pending_comment_name.clear();
            continue;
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
            if (!comment_name.empty()) {
                name = std::string(comment_name);
            } else if (!pending_comment_name.empty()) {
                name = std::move(pending_comment_name);
            } else {
                name = "key_" + std::to_string(auto_idx++);
            }
        }
        pending_comment_name.clear();

        entries.push_back(ApiKeyEntry{std::move(name), std::move(key)});
    }
    return entries;
}

ApiKeyStore::ApiKeyStore(const core::IFileSystem* fs, const core::IClock* clock)
    : fs_(fs), clock_(clock) {}

void ApiKeyStore::set_inline_key(std::string key, std::string name) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    inline_key_   = std::move(key);
    inline_name_  = name.empty() ? std::string("default") : std::move(name);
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
    // B4: Always check file hot-reload BEFORE checking auth_enabled() so a comment-only
    // open-access --api-key-file immediately enables auth when a key is added and
    // cleanly reverts to open access when all keys are removed!
    (void)reload_if_changed(false);

    std::shared_lock<std::shared_mutex> lk(mu_);
    if (!auth_enabled_) {
        return AuthResult{true, "anonymous", {}};
    }

    std::string_view token = extract_bearer_token(authorization_header);
    if (token.empty()) {
        token = trim_ws(x_api_key_header);
    }
    if (token.empty()) {
        return AuthResult{false, {}, "Missing API key (provide Authorization: Bearer <key> or x-api-key header)"};
    }

    if (!inline_key_.empty() && constant_time_equals(token, inline_key_)) {
        return AuthResult{true, inline_name_, {}};
    }
    for (const auto& entry : file_keys_) {
        if (constant_time_equals(token, entry.key)) {
            return AuthResult{true, entry.name, {}};
        }
    }
    return AuthResult{false, {}, "Invalid API key"};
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
