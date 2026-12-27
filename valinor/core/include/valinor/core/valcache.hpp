#pragma once

#include "valinor/core/gguf.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace valinor::core {

// Decoupled in-memory weight layouts (ADR-0004).
enum class WeightLayout : uint32_t {
    RawGguf              = 0,
    RdnaQ4kTiled         = 1,
    RdnaPlanar64         = 2,
    RdnaMxfp4Tiled       = 3,
    RdnaTile32x256       = 4,
};

[[nodiscard]] std::string_view weight_layout_name(WeightLayout layout) noexcept;

struct SourceGgufFingerprint {
    uint64_t file_size   = 0;
    int64_t  mtime_ns    = 0;
    uint64_t header_hash = 0;

    [[nodiscard]] bool operator==(const SourceGgufFingerprint&) const noexcept = default;
};

struct ValcacheHeader {
    static constexpr std::string_view kMagic          = "VALCACHE";
    static constexpr uint32_t         kFormatVersion  = 1;
    static constexpr uint64_t         kBlockAlignment = 4096;

    uint32_t              version      = kFormatVersion;
    uint32_t              header_bytes = 0; // Multiple of 4096
    SourceGgufFingerprint fingerprint;
    WeightLayout          layout       = WeightLayout::RawGguf;
    GpuArch               gpu_arch     = GpuArch::Unknown;
    uint32_t              flags        = 0;
    uint32_t              tensor_count = 0;
    uint64_t              checksum     = 0; // Combined CRC32 (low 32) | FNV-1a-32 (high 32)
};

struct ValcacheTensorDesc {
    std::string             name;
    GgufQuantType           original_quant = GgufQuantType::Unknown;
    WeightLayout            layout         = WeightLayout::RawGguf;
    uint32_t                n_dims         = 0;
    std::array<uint64_t, 4> dims           = {1, 1, 1, 1};
    uint64_t                file_offset    = 0; // Guaranteed 4 KiB aligned
    uint64_t                byte_size      = 0; // Unpadded logical repacked bytes
    uint64_t                padded_size    = 0; // Rounded up to 4 KiB
};

struct ValcacheTensorWriteInput {
    std::string             name;
    GgufQuantType           original_quant = GgufQuantType::Unknown;
    WeightLayout            layout         = WeightLayout::RawGguf;
    uint32_t                n_dims         = 0;
    std::array<uint64_t, 4> dims           = {1, 1, 1, 1};
    std::span<const uint8_t> payload;
};

// Writes a complete 4 KiB-aligned .valcache sidecar file with streaming tensor payloads.
class ValcacheWriter {
public:
    ValcacheWriter() = default;

    // Stages tensor descriptors and payloads, then writes an atomic 4 KiB-aligned sidecar file.
    [[nodiscard]] Status begin(
        const std::filesystem::path& output_path,
        const SourceGgufFingerprint& fingerprint,
        GpuArch gpu_arch,
        WeightLayout layout);

    [[nodiscard]] Status add_tensor(const ValcacheTensorWriteInput& tensor);

    [[nodiscard]] Status finalize(const IFileSystem* fs = nullptr);

private:
    struct StagedTensor {
        ValcacheTensorDesc   desc;
        std::vector<uint8_t> data;
    };

    bool                      begun_ = false;
    std::filesystem::path     output_path_;
    SourceGgufFingerprint     fingerprint_;
    GpuArch                   gpu_arch_ = GpuArch::Unknown;
    WeightLayout              layout_   = WeightLayout::RawGguf;
    std::vector<StagedTensor> tensors_;
};

// Validates and reads 4 KiB-aligned repacked tensors from a .valcache sidecar file.
class ValcacheReader {
public:
    ValcacheReader() = default;

    [[nodiscard]] static Result<ValcacheReader> open(
        const std::filesystem::path& path,
        const SourceGgufFingerprint& expected_fingerprint,
        GpuArch expected_arch,
        WeightLayout expected_layout,
        const IFileSystem* fs = nullptr);

    [[nodiscard]] const ValcacheHeader& header() const noexcept { return header_; }
    [[nodiscard]] const std::vector<ValcacheTensorDesc>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const ValcacheTensorDesc* find_tensor(std::string_view name) const noexcept;

    [[nodiscard]] Result<std::vector<uint8_t>> read_tensor(
        std::string_view name,
        const IFileSystem* fs = nullptr) const;

    [[nodiscard]] Status read_tensor_into(
        std::string_view name,
        std::span<uint8_t> destination,
        const IFileSystem* fs = nullptr) const;

private:
    std::filesystem::path                   path_;
    ValcacheHeader                          header_;
    std::vector<ValcacheTensorDesc>         tensors_;
    std::unordered_map<std::string, size_t> index_;
};

} // namespace valinor::core
