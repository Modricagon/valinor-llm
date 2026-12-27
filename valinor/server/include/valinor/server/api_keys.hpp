#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <cstdint>
#include <filesystem>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Live Disk-Watched Named API Key Store (ADR-0007, TSan-Clean, Zone 1 Testable)
//   - Supports optional inline --api-key AND live-watched --api-key-file
//   - Parses lines: `<key>`, `<name>:<key>`, `<key> # <name>`, ignoring blank/# lines
//   - Hot-reloads on (mtime, size) change with zero server restart
//   - Validates Authorization: Bearer <key> AND Anthropic x-api-key: <key>
// ---------------------------------------------------------------------------

struct ApiKeyEntry {
    std::string name;
    std::string key;
};

struct AuthResult {
    bool        allowed = false;
    std::string key_name;
    std::string error_message;
};

// Pure Zone 1 parser for key-file text.
[[nodiscard]] std::vector<ApiKeyEntry> parse_api_key_file_text(std::string_view content);

class ApiKeyStore {
public:
    explicit ApiKeyStore(
        const core::IFileSystem* fs = nullptr,
        const core::IClock* clock = nullptr);

    void set_inline_key(std::string key, std::string name = "default");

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

    [[nodiscard]] bool     auth_enabled() const noexcept;
    [[nodiscard]] size_t   key_count() const noexcept;
    [[nodiscard]] uint64_t reload_count() const noexcept;

private:
    const core::IFileSystem* fs_                  = nullptr;
    const core::IClock*      clock_               = nullptr;
    mutable std::shared_mutex mu_;
    bool                     auth_enabled_        = false;
    std::string              inline_key_;
    std::string              inline_name_         = "default";
    std::filesystem::path    key_file_path_;
    int64_t                  min_poll_interval_ns_ = 0;
    int64_t                  last_poll_steady_ns_  = 0;
    int64_t                  last_mtime_ns_        = 0;
    uint64_t                 last_file_size_       = 0;
    bool                     loaded_once_          = false;
    uint64_t                 reload_count_         = 0;
    std::vector<ApiKeyEntry> file_keys_;
};

} // namespace valinor::server
