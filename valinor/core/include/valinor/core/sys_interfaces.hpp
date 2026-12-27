#pragma once

#include "valinor/core/result.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::core {

// Injectable monotonic + wall clock for Zone 1 unit tests (ADR-0010).
class IClock {
public:
    virtual ~IClock() = default;
    [[nodiscard]] virtual int64_t steady_ns() const = 0;
    [[nodiscard]] virtual int64_t system_epoch_ns() const = 0;
};

class RealClock final : public IClock {
public:
    [[nodiscard]] int64_t steady_ns() const override;
    [[nodiscard]] int64_t system_epoch_ns() const override;
};

// Injectable environment variable lookup (eliminates process-global env mutation in unit tests).
class IEnvProvider {
public:
    virtual ~IEnvProvider() = default;
    [[nodiscard]] virtual std::optional<std::string> get(std::string_view name) const = 0;

    [[nodiscard]] bool is_set(std::string_view name) const {
        auto v = get(name);
        return v.has_value() && !v->empty();
    }

    [[nodiscard]] bool get_bool(std::string_view name, bool default_val) const;
    [[nodiscard]] int64_t get_int(std::string_view name, int64_t default_val) const;
};

class RealEnvProvider final : public IEnvProvider {
public:
    [[nodiscard]] std::optional<std::string> get(std::string_view name) const override;
};

// Injectable filesystem abstraction for deterministic Zone 1 & Zone 2 testing.
class IFileSystem {
public:
    virtual ~IFileSystem() = default;

    [[nodiscard]] virtual bool exists(const std::filesystem::path& path) const = 0;
    [[nodiscard]] virtual bool is_regular_file(const std::filesystem::path& path) const = 0;
    [[nodiscard]] virtual Result<uint64_t> file_size(const std::filesystem::path& path) const = 0;
    [[nodiscard]] virtual Result<int64_t> mtime_ns(const std::filesystem::path& path) const = 0;
    [[nodiscard]] virtual Result<std::vector<uint8_t>> read_all(const std::filesystem::path& path) const = 0;
    [[nodiscard]] virtual Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& path, uint64_t offset, size_t size) const = 0;
    [[nodiscard]] virtual Status write_all(
        const std::filesystem::path& path, std::span<const uint8_t> data) const = 0;
    [[nodiscard]] virtual Status create_directories(const std::filesystem::path& path) const = 0;
    [[nodiscard]] virtual bool remove_file(const std::filesystem::path& path) const = 0;
};

class RealFileSystem final : public IFileSystem {
public:
    [[nodiscard]] bool exists(const std::filesystem::path& path) const override;
    [[nodiscard]] bool is_regular_file(const std::filesystem::path& path) const override;
    [[nodiscard]] Result<uint64_t> file_size(const std::filesystem::path& path) const override;
    [[nodiscard]] Result<int64_t> mtime_ns(const std::filesystem::path& path) const override;
    [[nodiscard]] Result<std::vector<uint8_t>> read_all(const std::filesystem::path& path) const override;
    [[nodiscard]] Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& path, uint64_t offset, size_t size) const override;
    [[nodiscard]] Status write_all(
        const std::filesystem::path& path, std::span<const uint8_t> data) const override;
    [[nodiscard]] Status create_directories(const std::filesystem::path& path) const override;
    [[nodiscard]] bool remove_file(const std::filesystem::path& path) const override;
};

// Shared deterministic 64-bit FNV-1a and IEEE CRC-32 helpers.
[[nodiscard]] uint64_t fnv1a_64(std::span<const uint8_t> data, uint64_t seed = 14695981039346656037ULL) noexcept;
[[nodiscard]] uint64_t fnv1a_64(std::string_view text, uint64_t seed = 14695981039346656037ULL) noexcept;
[[nodiscard]] uint32_t crc32_ieee(std::span<const uint8_t> data, uint32_t seed = 0) noexcept;

} // namespace valinor::core
