#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_NO_LINEAR
#define STBI_NO_HDR

#include <stb_image.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace valinor::engine::vision::detail {

namespace {
constexpr uint32_t kStbiMaxImageDim    = 16384u;
constexpr uint64_t kStbiMaxImagePixels = 100'000'000ull;
} // namespace

bool stbi_probe_image_dims_from_memory(
    const uint8_t* data,
    size_t size,
    uint32_t& out_w,
    uint32_t& out_h,
    const char** out_err) noexcept {
    out_w = 0u;
    out_h = 0u;
    if (data == nullptr || size == 0u || size > static_cast<size_t>(std::numeric_limits<int>::max())) {
        if (out_err != nullptr) {
            *out_err = "invalid image buffer size";
        }
        return false;
    }
    int w = 0;
    int h = 0;
    int ch = 0;
    if (!stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &ch)) {
        if (out_err != nullptr) {
            *out_err = stbi_failure_reason();
        }
        return false;
    }
    if (w <= 0 || h <= 0) {
        if (out_err != nullptr) {
            *out_err = "non-positive image dimensions";
        }
        return false;
    }
    out_w = static_cast<uint32_t>(w);
    out_h = static_cast<uint32_t>(h);
    return true;
}

unsigned char* stbi_decode_rgb8_from_memory(
    const unsigned char* data,
    int len,
    int* out_w,
    int* out_h,
    int* out_channels,
    const char** out_err) noexcept {
    if (data == nullptr || len <= 0) {
        if (out_err != nullptr) {
            *out_err = "invalid image buffer";
        }
        return nullptr;
    }
    int probe_w = 0;
    int probe_h = 0;
    int probe_ch = 0;
    if (!stbi_info_from_memory(data, len, &probe_w, &probe_h, &probe_ch)) {
        if (out_err != nullptr) {
            *out_err = stbi_failure_reason();
        }
        return nullptr;
    }
    if (probe_w <= 0 || probe_h <= 0 ||
        static_cast<uint32_t>(probe_w) > kStbiMaxImageDim ||
        static_cast<uint32_t>(probe_h) > kStbiMaxImageDim ||
        static_cast<uint64_t>(probe_w) * static_cast<uint64_t>(probe_h) > kStbiMaxImagePixels) {
        if (out_err != nullptr) {
            *out_err = "image dimensions exceed safety limit";
        }
        return nullptr;
    }
    unsigned char* px = stbi_load_from_memory(data, len, out_w, out_h, out_channels, 3);
    if (px == nullptr && out_err != nullptr) {
        *out_err = stbi_failure_reason();
    }
    return px;
}

void stbi_free_pixels(void* ptr) noexcept {
    stbi_image_free(ptr);
}

} // namespace valinor::engine::vision::detail
