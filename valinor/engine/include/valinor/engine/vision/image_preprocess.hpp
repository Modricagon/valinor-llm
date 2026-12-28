#pragma once

#include "valinor/core/result.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::engine::vision {

// ---------------------------------------------------------------------------
// Clean-Room Image Decode, Base64/Data-URI Parser & ViT Preprocessor (Zone 1)
//   - Decodes PNG / JPEG / BMP bytes via pinned MIT/PD stb_image (memory-only)
//   - Aspect-preserving smart resize to multiples of patch_size * spatial_merge_size
//   - Separable bicubic resampling + CHW float32 normalization (pixel/255 - mean) / std
// ---------------------------------------------------------------------------

struct DecodedImage {
    uint32_t             width  = 0u;
    uint32_t             height = 0u;
    std::vector<uint8_t> rgb; // Row-major [height, width, 3] RGB8
};

struct VisionPreprocessConfig {
    uint32_t             patch_size         = 14u;
    uint32_t             spatial_merge_size = 2u;
    uint32_t             max_image_size     = 896u;
    uint32_t             max_pixels         = 0u; // 0 => max_image_size * max_image_size
    std::array<float, 3> mean               = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> std_dev            = {0.5f, 0.5f, 0.5f};
};

struct TargetImageGrid {
    uint32_t resized_height = 0u;
    uint32_t resized_width  = 0u;
    uint32_t grid_h         = 0u; // Patch rows = resized_height / patch_size
    uint32_t grid_w         = 0u; // Patch cols = resized_width / patch_size
    uint32_t merged_h       = 0u; // grid_h / spatial_merge_size
    uint32_t merged_w       = 0u; // grid_w / spatial_merge_size
    uint32_t n_vis_tokens   = 0u; // merged_h * merged_w
};

struct PreprocessedImage {
    TargetImageGrid    grid{};
    std::vector<float> chw_f32; // [3, resized_height, resized_width] normalized FP32
};

inline constexpr uint32_t kMaxImageDim    = 16384u;
inline constexpr uint64_t kMaxImagePixels = 100'000'000ull; // 100 MP decompression-bomb cap
inline constexpr size_t   kMaxImageBytes  = 64ull * 1024ull * 1024ull;

struct ProbedImageDims {
    uint32_t width  = 0u;
    uint32_t height = 0u;
};

// Pure RFC 4648 base64 decoder (ignores ASCII whitespace; supports standard and URL-safe alphabet).
[[nodiscard]] core::Result<std::vector<uint8_t>> decode_base64(std::string_view encoded);

// Parses `data:image/<fmt>;base64,<payload>` or raw base64 payload into raw image bytes.
// Rejects remote http(s):// URLs cleanly with UnsupportedFormat.
[[nodiscard]] core::Result<std::vector<uint8_t>> parse_image_data_uri(std::string_view uri_or_b64);

// Probes PNG/JPEG/BMP header dimensions in memory WITHOUT decompressing pixels or allocating pixel buffers.
[[nodiscard]] bool stbi_probe_image_dims_from_memory(
    const uint8_t* data,
    size_t size,
    uint32_t& out_w,
    uint32_t& out_h) noexcept;

// Probes and strictly validates PNG/JPEG/BMP dimensions against kMaxImageDim / kMaxImagePixels / kMaxImageBytes.
[[nodiscard]] core::Result<ProbedImageDims> probe_image_dimensions(std::span<const uint8_t> encoded_bytes);

// Decodes PNG/JPEG/BMP bytes in memory into tightly-packed RGB8 pixels (probes & bounds-checks before allocating).
[[nodiscard]] core::Result<DecodedImage> decode_image_bytes(std::span<const uint8_t> encoded_bytes);

// Computes aspect-preserving target grid dimensions aligned to (patch_size * spatial_merge_size).
[[nodiscard]] core::Result<TargetImageGrid> compute_smart_resize_grid(
    uint32_t src_height,
    uint32_t src_width,
    const VisionPreprocessConfig& cfg = {});

// Resizes decoded RGB8 image using separable bicubic interpolation and normalizes to CHW FP32.
[[nodiscard]] core::Result<PreprocessedImage> preprocess_image(
    const DecodedImage& img,
    const VisionPreprocessConfig& cfg = {});

// Convenience end-to-end helper: raw encoded PNG/JPEG/BMP bytes -> PreprocessedImage.
[[nodiscard]] core::Result<PreprocessedImage> decode_and_preprocess_image(
    std::span<const uint8_t> encoded_bytes,
    const VisionPreprocessConfig& cfg = {});

} // namespace valinor::engine::vision
