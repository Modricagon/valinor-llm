#include "valinor/core/sys_interfaces.hpp"
#include "valinor/core/fault_injector.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <system_error>

namespace valinor::core {

int64_t RealClock::steady_ns() const {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

int64_t RealClock::system_epoch_ns() const {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

bool IEnvProvider::get_bool(std::string_view name, bool default_val) const {
    auto v = get(name);
    if (!v.has_value() || v->empty()) {
        return default_val;
    }
    std::string low;
    low.reserve(v->size());
    for (unsigned char c : *v) {
        low.push_back(static_cast<char>(std::tolower(c)));
    }
    static constexpr std::string_view kFalseVals[] = {"0", "false", "off", "no"};
    static constexpr std::string_view kTrueVals[]  = {"1", "true", "on", "yes"};
    for (auto f : kFalseVals) {
        if (low == f) return false;
    }
    for (auto t : kTrueVals) {
        if (low == t) return true;
    }
    return default_val;
}

int64_t IEnvProvider::get_int(std::string_view name, int64_t default_val) const {
    auto v = get(name);
    if (!v.has_value() || v->empty()) {
        return default_val;
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(v->c_str(), &end, 10);
    if (end == v->c_str()) {
        return default_val;
    }
    return static_cast<int64_t>(parsed);
}

std::optional<std::string> RealEnvProvider::get(std::string_view name) const {
    const std::string key(name);
    const char* val = std::getenv(key.c_str());
    if (!val) {
        return std::nullopt;
    }
    return std::string(val);
}

bool RealFileSystem::exists(const std::filesystem::path& path) const {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

bool RealFileSystem::is_regular_file(const std::filesystem::path& path) const {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

Result<uint64_t> RealFileSystem::file_size(const std::filesystem::path& path) const {
    if (Status f = FaultInjector::instance().check(kFaultIoReadFail); !f.ok()) {
        return f;
    }
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::Error(ErrorCode::NotFound, "file_size failed for " + path.string() + ": " + ec.message());
    }
    return static_cast<uint64_t>(sz);
}

Result<int64_t> RealFileSystem::mtime_ns(const std::filesystem::path& path) const {
    if (Status f = FaultInjector::instance().check(kFaultIoReadFail); !f.ok()) {
        return f;
    }
    std::error_code ec;
    const auto ft = std::filesystem::last_write_time(path, ec);
    if (ec) {
        return Status::Error(ErrorCode::NotFound, "mtime failed for " + path.string() + ": " + ec.message());
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count();
}

Result<std::vector<uint8_t>> RealFileSystem::read_all(const std::filesystem::path& path) const {
    if (Status f = FaultInjector::instance().check(kFaultIoReadFail); !f.ok()) {
        return f;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return Status::Error(ErrorCode::NotFound, "failed to open for read: " + path.string());
    }
    const auto end_pos = in.tellg();
    if (end_pos < 0) {
        return Status::Error(ErrorCode::IoError, "failed to determine file size: " + path.string());
    }
    const auto size = static_cast<size_t>(end_pos);
    std::vector<uint8_t> buf(size);
    in.seekg(0, std::ios::beg);
    if (size > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(size))) {
        return Status::Error(ErrorCode::IoError, "short read on file: " + path.string());
    }
    return buf;
}

Result<std::vector<uint8_t>> RealFileSystem::read_range(
    const std::filesystem::path& path, uint64_t offset, size_t size) const {
    if (Status f = FaultInjector::instance().check(kFaultIoReadFail); !f.ok()) {
        return f;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return Status::Error(ErrorCode::NotFound, "failed to open for range read: " + path.string());
    }
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) {
        return Status::Error(ErrorCode::IoError, "seek failed on file: " + path.string());
    }
    std::vector<uint8_t> buf(size);
    if (size > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(size))) {
        return Status::Error(ErrorCode::IoError, "short range read on file: " + path.string());
    }
    return buf;
}

Status RealFileSystem::write_all(const std::filesystem::path& path, std::span<const uint8_t> data) const {
    if (Status f = FaultInjector::instance().check(kFaultDiskFull); !f.ok()) {
        return f;
    }
    if (Status f = FaultInjector::instance().check(kFaultIoWriteFail); !f.ok()) {
        return f;
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return Status::Error(ErrorCode::IoError, "failed to open for write: " + path.string());
    }
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    out.flush();
    if (!out) {
        return Status::Error(ErrorCode::IoError, "write failed for: " + path.string());
    }
    return Status::Ok();
}

Status RealFileSystem::create_directories(const std::filesystem::path& path) const {
    if (Status f = FaultInjector::instance().check(kFaultDiskFull); !f.ok()) {
        return f;
    }
    std::error_code ec;
    if (path.empty() || std::filesystem::exists(path, ec)) {
        return Status::Ok();
    }
    std::filesystem::create_directories(path, ec);
    if (ec) {
        return Status::Error(ErrorCode::IoError, "create_directories failed for " + path.string() + ": " + ec.message());
    }
    return Status::Ok();
}

bool RealFileSystem::remove_file(const std::filesystem::path& path) const {
    std::error_code ec;
    return std::filesystem::remove(path, ec);
}

uint64_t fnv1a_64(std::span<const uint8_t> data, uint64_t seed) noexcept {
    constexpr uint64_t kPrime = 1099511628211ULL;
    uint64_t h = seed;
    for (uint8_t b : data) {
        h ^= static_cast<uint64_t>(b);
        h *= kPrime;
    }
    return h;
}

uint64_t fnv1a_64(std::string_view text, uint64_t seed) noexcept {
    return fnv1a_64(
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()),
        seed);
}

uint32_t crc32_ieee(std::span<const uint8_t> data, uint32_t seed) noexcept {
    static const auto kTable = []() {
        std::array<uint32_t, 256> tbl{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            tbl[i] = c;
        }
        return tbl;
    }();

    uint32_t crc = ~seed;
    for (uint8_t b : data) {
        crc = kTable[(crc ^ b) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

} // namespace valinor::core
