#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_NO_LINEAR
#define STBI_NO_HDR

#include <stb_image.h>

#include <cstdint>

namespace valinor::engine::vision::detail {

unsigned char* stbi_decode_rgb8_from_memory(
    const unsigned char* data,
    int len,
    int* out_w,
    int* out_h,
    int* out_channels,
    const char** out_err) noexcept {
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
