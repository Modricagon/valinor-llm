#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <atomic>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Live Disk-Watched Named API Key Store with Priority Lanes & Quotas
// (ADR-0007, ADR-0009, TSan-Clean, Zone 1 Testable)
//   - 100% backwards-compatible with `<key>`, `<name>:<key>`, `<key> # <name>`
//   - Optional inline metadata tokens after `#`:
//       `sk-agent-1 # hermes priority=high max_concurrent=4 rpm=120 tpm=250000`
//   - Hot-reloads on (mtime, size) change with zero server restart
//   - Validates Authorization: Bearer <key> AND Anthropic x-api-key: <key>
//   - Enforces max_concurrent, sliding-window rpm & tpm via injectable IClock
// ---------------------------------------------------------------------------

enum class ApiKeyPriority : uint8_t {
    Low    = 0,
    Normal = 1,
    High   = 2,
};

[[nodiscard]] std::string_view api_key_priority_name(ApiKeyPriority priority) noexcept;
[[nodiscard]] std::optional<ApiKeyPriority> parse_api_key_priority(std::string_view text) noexcept;

struct ApiKeyQuota {
    ApiKeyPriority priority       = ApiKeyPriority::Normal;
    uint32_t       max_concurrent = 0u; // 0 => unlimited
    uint32_t       rpm            = 0u; // 0 => unlimited (requests / 60s sliding window)
    uint64_t       tpm            = 0u; // 0 => unlimited (tokens / 60s sliding window)
};

struct ApiKeyEntry {
    std::string name;
    std::string key;
    ApiKeyQuota quota{};
};

struct AuthResult {
    bool        allowed = false;
    std::string key_name;
    std::string error_message;
    ApiKeyQuota quota{};
};

struct QuotaCheckResult {
    bool        allowed         = true;
    uint32_t    retry_after_sec = 0u;
    std::string reason;
};

// Pure Zone 1 parser for key-file text (backwards-compatible with M1 lines + inline quota metadata).
[[nodiscard]] std::vector<ApiKeyEntry> parse_api_key_file_text(std::string_view content);

class ApiKeyStore {
public:
    explicit ApiKeyStore(
        const core::IFileSystem* fs = nullptr,
        const core::IClock* clock = nullptr);

    void set_inline_key(std::string key, std::string name = "default", ApiKeyQuota quota = {});

    [[nodiscard]] core::Status configure_key_file(
        std::filesystem::path path,
        int64_t min_poll_interval_ns = 0);

    // Checks (mtime, size) via IFileSystem and atomically swaps key table when changed.
    // Returns true if reloaded.
    [[nodiscard]] core::Result<bool> reload_if_changed(bool force = false);

    // Validates incoming HTTP headers (`Authorization` and/or `x-api-key`).
    // Automatically triggers hot-reload check when a key file is configured.
    [[nodiscard]] AuthResult authorize(
        std::string_view authorization_header,
        std::string_view x_api_key_header);

    // Acquires a concurrency/rate-limit lease for an authenticated key.
    [[nodiscard]] QuotaCheckResult try_acquire_request(
        const std::string& key_name,
        const ApiKeyQuota& quota,
        uint64_t estimated_tokens = 0u);

    // Releases a previously acquired request lease and records actual tokens consumed.
    void release_request(
        const std::string& key_name,
        uint64_t actual_tokens,
        uint64_t reserved_tokens = 0u);

    [[nodiscard]] bool     auth_enabled() const noexcept;
    [[nodiscard]] size_t   key_count() const noexcept;
    [[nodiscard]] uint64_t reload_count() const noexcept;
    [[nodiscard]] uint64_t quota_rejections_total() const noexcept {
        return quota_rejections_total_.load(std::memory_order_acquire);
    }

private:
    struct KeyUsageState {
        uint32_t                                 active_requests  = 0u;
        uint64_t                                 in_flight_tokens = 0u;
        uint64_t                                 window_tokens    = 0u;
        std::deque<int64_t>                      req_timestamps_ns;
        std::deque<std::pair<int64_t, uint64_t>> token_events;
    };

    const core::IFileSystem*  fs_                   = nullptr;
    const core::IClock*       clock_                = nullptr;
    mutable std::shared_mutex mu_;
    bool                      auth_enabled_         = false;
    std::string               inline_key_;
    std::string               inline_name_          = "default";
    ApiKeyQuota               inline_quota_{};
    std::filesystem::path     key_file_path_;
    int64_t                   min_poll_interval_ns_ = 0;
    int64_t                   last_poll_steady_ns_  = 0;
    int64_t                   last_mtime_ns_        = 0;
    uint64_t                  last_file_size_       = 0;
    bool                      loaded_once_          = false;
    uint64_t                  reload_count_         = 0;
    std::vector<ApiKeyEntry>  file_keys_;

    mutable std::mutex                             quota_mu_;
    std::unordered_map<std::string, KeyUsageState> usage_by_key_;
    std::atomic<uint64_t>                          quota_rejections_total_{0u};
};

} // namespace valinor::server
