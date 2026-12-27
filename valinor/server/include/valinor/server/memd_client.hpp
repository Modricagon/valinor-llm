#pragma once

#include "valinor/core/result.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Clean-Room Linux `valinor-memd` UNIX-Domain Socket Client (ADR-0007)
//   - Wire protocol framing & parsers (Zone 1 pure C++20, tested on Win & Linux)
//   - Linux POSIX AF_UNIX + SCM_RIGHTS sealed memfd receipt + mmap(PROT_READ)
//   - Move-only RAII MappedMemdFile handle (munmap + close on destruction)
//   - Clean UnsupportedHardware return on non-Linux hosts (Windows)
// ---------------------------------------------------------------------------

struct MemdOpenReply {
    bool        ok         = false;
    uint64_t    size_bytes = 0u;
    std::string error_reason;
};

struct MemdResidentEntry {
    std::string path;
    uint64_t    size_bytes = 0u;
};

struct MemdStatus {
    uint64_t                       total_resident_bytes = 0u;
    std::vector<MemdResidentEntry> files;
};

// Pure Zone 1 wire protocol helpers
[[nodiscard]] core::Result<std::string>   format_memd_open_request(std::string_view model_path);
[[nodiscard]] std::string                 format_memd_status_request();
[[nodiscard]] core::Result<MemdOpenReply> parse_memd_open_response(std::string_view line);
[[nodiscard]] core::Result<MemdStatus>    parse_memd_status_response(std::string_view payload);

// Move-only RAII read-only memory mapping received via SCM_RIGHTS memfd on Linux
class MappedMemdFile {
public:
    MappedMemdFile() noexcept = default;
    MappedMemdFile(int fd, const void* mapped_ptr, size_t size_bytes, std::string path) noexcept;
    ~MappedMemdFile() noexcept;

    MappedMemdFile(const MappedMemdFile&) = delete;
    MappedMemdFile& operator=(const MappedMemdFile&) = delete;
    MappedMemdFile(MappedMemdFile&& other) noexcept;
    MappedMemdFile& operator=(MappedMemdFile&& other) noexcept;

    void reset() noexcept;

    [[nodiscard]] bool           valid() const noexcept { return mapped_ptr_ != nullptr && size_bytes_ > 0u; }
    [[nodiscard]] const uint8_t* data() const noexcept { return static_cast<const uint8_t*>(mapped_ptr_); }
    [[nodiscard]] size_t         size() const noexcept { return size_bytes_; }
    [[nodiscard]] int            fd() const noexcept { return fd_; }
    [[nodiscard]] const std::string& path() const noexcept { return path_; }

private:
    int         fd_         = -1;
    const void* mapped_ptr_ = nullptr;
    size_t      size_bytes_ = 0u;
    std::string path_;
};

class MemdClient {
public:
    static constexpr std::string_view kDefaultSocketPath = "/run/valinor-memd.sock";

    [[nodiscard]] static bool is_supported_platform() noexcept;

    [[nodiscard]] static core::Result<MappedMemdFile> open_file(
        const std::filesystem::path& socket_path,
        const std::filesystem::path& model_path);

    [[nodiscard]] static core::Result<MemdStatus> query_status(
        const std::filesystem::path& socket_path);
};

} // namespace valinor::server
