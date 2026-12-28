#include "valinor/engine/vision/image_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace valinor::engine::vision {

namespace detail {
bool stbi_probe_image_dims_from_memory(
    const uint8_t* data,
    size_t size,
    uint32_t& out_w,
    uint32_t& out_h,
    const char** out_err) noexcept;
unsigned char* stbi_decode_rgb8_from_memory(
    const unsigned char* data,
    int len,
    int* out_w,
    int* out_h,
    int* out_channels,
    const char** out_err) noexcept;
void stbi_free_pixels(void* ptr) noexcept;
} // namespace detail

namespace {

int decode_b64_char(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') return static_cast<int>(c - 'A');
    if (c >= 'a' && c <= 'z') return static_cast<int>(c - 'a' + 26);
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0' + 52);
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool is_ascii_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool starts_with_ci(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) {
        return false;
    }
    for (size_t i = 0u; i < prefix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(s[i]);
        const unsigned char b = static_cast<unsigned char>(prefix[i]);
        const unsigned char la = (a >= 'A' && a <= 'Z') ? static_cast<unsigned char>(a + 32u) : a;
        const unsigned char lb = (b >= 'A' && b <= 'Z') ? static_cast<unsigned char>(b + 32u) : b;
        if (la != lb) {
            return false;
        }
    }
    return true;
}

// Catmull-Rom cubic kernel (a = -0.5) for smooth, ringing-free bicubic resampling.
float bicubic_weight(float x) noexcept {
    const float ax = std::abs(x);
    if (ax < 1.0f) {
        return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
    }
    return 0.0f;
}

struct Tap4 {
    int32_t idx[4]{};
    float   w[4]{};
};

std::vector<Tap4> build_bicubic_taps(uint32_t src_len, uint32_t dst_len) {
    std::vector<Tap4> taps(dst_len);
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const int32_t max_i = static_cast<int32_t>(src_len) - 1;
    for (uint32_t j = 0u; j < dst_len; ++j) {
        const double src_f = (static_cast<double>(j) + 0.5) * scale - 0.5;
        const int32_t base = static_cast<int32_t>(std::floor(src_f));
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int32_t s = base - 1 + k;
            taps[j].idx[k]  = std::clamp<int32_t>(s, 0, max_i);
            taps[j].w[k]    = bicubic_weight(static_cast<float>(src_f - static_cast<double>(s)));
            wsum           += taps[j].w[k];
        }
        const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; ++k) {
            taps[j].w[k] *= inv;
        }
    }
    return taps;
}

} // namespace

core::Result<std::vector<uint8_t>> decode_base64(std::string_view encoded) {
    std::vector<uint8_t> out;
    out.reserve((encoded.size() * 3u) / 4u + 4u);

    int      vals[4]{};
    uint32_t count   = 0u;
    uint32_t padding = 0u;
    bool     ended   = false;

    for (unsigned char c : encoded) {
        if (is_ascii_ws(c)) {
            continue;
        }
        if (ended) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "decode_base64: trailing characters after padding");
        }
        if (c == '=') {
            if (count < 2u) {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "decode_base64: unexpected '=' padding");
            }
            ++padding;
            vals[count++] = 0;
            if (count == 4u) {
                const uint32_t triple = (static_cast<uint32_t>(vals[0]) << 18u) |
                                        (static_cast<uint32_t>(vals[1]) << 12u) |
                                        (static_cast<uint32_t>(vals[2]) << 6u) |
                                        static_cast<uint32_t>(vals[3]);
                out.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
                if (padding == 1u) {
                    out.push_back(static_cast<uint8_t>((triple >> 8u) & 0xFFu));
                }
                count   = 0u;
                padding = 0u;
                ended   = true;
            }
            continue;
        }
        if (padding > 0u) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "decode_base64: non-padding char after '='");
        }
        const int v = decode_b64_char(c);
        if (v < 0) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "decode_base64: invalid base64 character");
        }
        vals[count++] = v;
        if (count == 4u) {
            const uint32_t triple = (static_cast<uint32_t>(vals[0]) << 18u) |
                                    (static_cast<uint32_t>(vals[1]) << 12u) |
                                    (static_cast<uint32_t>(vals[2]) << 6u) |
                                    static_cast<uint32_t>(vals[3]);
            out.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
            out.push_back(static_cast<uint8_t>((triple >> 8u) & 0xFFu));
            out.push_back(static_cast<uint8_t>(triple & 0xFFu));
            count = 0u;
        }
    }

    if (count == 1u || padding > 0u) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "decode_base64: truncated base64 quantum");
    }
    if (count == 2u) {
        const uint32_t triple = (static_cast<uint32_t>(vals[0]) << 18u) |
                                (static_cast<uint32_t>(vals[1]) << 12u);
        out.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
    } else if (count == 3u) {
        const uint32_t triple = (static_cast<uint32_t>(vals[0]) << 18u) |
                                (static_cast<uint32_t>(vals[1]) << 12u) |
                                (static_cast<uint32_t>(vals[2]) << 6u);
        out.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((triple >> 8u) & 0xFFu));
    }
    return out;
}

core::Result<std::vector<uint8_t>> parse_image_data_uri(std::string_view uri_or_b64) {
    while (!uri_or_b64.empty() && is_ascii_ws(static_cast<unsigned char>(uri_or_b64.front()))) {
        uri_or_b64.remove_prefix(1u);
    }
    while (!uri_or_b64.empty() && is_ascii_ws(static_cast<unsigned char>(uri_or_b64.back()))) {
        uri_or_b64.remove_suffix(1u);
    }
    if (uri_or_b64.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "image payload is empty");
    }
    if (starts_with_ci(uri_or_b64, "http://") || starts_with_ci(uri_or_b64, "https://")) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "remote image URLs are disabled for security; pass data:image/...;base64,... or base64 data");
    }

    std::string_view b64_payload = uri_or_b64;
    if (starts_with_ci(uri_or_b64, "data:")) {
        const size_t comma = uri_or_b64.find(',');
        if (comma == std::string_view::npos) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "malformed data: URI missing comma");
        }
        const std::string_view meta = uri_or_b64.substr(5u, comma - 5u);
        if (!starts_with_ci(meta, "image/") || meta.find(";base64") == std::string_view::npos) {
            return core::Status::Error(
                core::ErrorCode::UnsupportedFormat,
                "data: URI must specify image/<type>;base64");
        }
        b64_payload = uri_or_b64.substr(comma + 1u);
    }

    auto decoded = decode_base64(b64_payload);
    if (!decoded.ok()) {
        return decoded.status();
    }
    if (decoded.value().empty()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "decoded image base64 payload is empty");
    }
    return decoded;
}

bool stbi_probe_image_dims_from_memory(
    const uint8_t* data,
    size_t size,
    uint32_t& out_w,
    uint32_t& out_h) noexcept {
    return detail::stbi_probe_image_dims_from_memory(data, size, out_w, out_h, nullptr);
}

core::Result<ProbedImageDims> probe_image_dimensions(std::span<const uint8_t> encoded_bytes) {
    if (encoded_bytes.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "probe_image_dimensions: empty buffer");
    }
    if (encoded_bytes.size() > kMaxImageBytes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "probe_image_dimensions: image exceeds 64 MiB limit");
    }

    uint32_t w = 0u;
    uint32_t h = 0u;
    const char* err_msg = nullptr;
    if (!detail::stbi_probe_image_dims_from_memory(
            encoded_bytes.data(), encoded_bytes.size(), w, h, &err_msg)) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            std::string("failed to probe image header (PNG/JPEG/BMP): ") + (err_msg != nullptr ? err_msg : "unknown error"));
    }
    if (w == 0u || h == 0u || w > kMaxImageDim || h > kMaxImageDim ||
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxImagePixels) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "image dimensions exceed safety limits (" + std::to_string(w) + "x" + std::to_string(h) + ")");
    }
    return ProbedImageDims{w, h};
}

core::Result<DecodedImage> decode_image_bytes(std::span<const uint8_t> encoded_bytes) {
    // Probe header dimensions strictly BEFORE invoking stbi_load_from_memory to block decompression bombs!
    auto probe_res = probe_image_dimensions(encoded_bytes);
    if (!probe_res.ok()) {
        return probe_res.status();
    }

    int w = 0;
    int h = 0;
    int ch = 0;
    const char* err_msg = nullptr;
    unsigned char* raw = detail::stbi_decode_rgb8_from_memory(
        encoded_bytes.data(),
        static_cast<int>(encoded_bytes.size()),
        &w,
        &h,
        &ch,
        &err_msg);
    if (raw == nullptr) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            std::string("failed to decode image (PNG/JPEG/BMP): ") + (err_msg != nullptr ? err_msg : "unknown error"));
    }

    struct StbiDeleter {
        void operator()(unsigned char* p) const noexcept { detail::stbi_free_pixels(p); }
    };
    std::unique_ptr<unsigned char, StbiDeleter> guard(raw);

    DecodedImage out{};
    out.width  = static_cast<uint32_t>(w);
    out.height = static_cast<uint32_t>(h);
    const size_t n_bytes = static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3u;
    out.rgb.assign(raw, raw + n_bytes);
    return out;
}

core::Result<TargetImageGrid> compute_smart_resize_grid(
    uint32_t src_height,
    uint32_t src_width,
    const VisionPreprocessConfig& cfg) {
    if (src_height == 0u || src_width == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "smart_resize: zero image dimension");
    }
    if (cfg.patch_size == 0u || cfg.spatial_merge_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "smart_resize: zero patch or merge size");
    }
    const uint32_t unit = cfg.patch_size * cfg.spatial_merge_size;
    const uint64_t max_pixels =
        (cfg.max_pixels > 0u)
            ? static_cast<uint64_t>(cfg.max_pixels)
            : (static_cast<uint64_t>(cfg.max_image_size) * static_cast<uint64_t>(cfg.max_image_size));
    const uint64_t unit_area  = static_cast<uint64_t>(unit) * static_cast<uint64_t>(unit);
    const uint32_t max_tokens = static_cast<uint32_t>(std::max<uint64_t>(1ull, max_pixels / unit_area));

    const double src_area = static_cast<double>(src_height) * static_cast<double>(src_width);
    const double cap_area = static_cast<double>(max_tokens) * static_cast<double>(unit_area);
    const double beta     = (src_area > cap_area) ? std::sqrt(src_area / cap_area) : 1.0;

    const double fh = static_cast<double>(src_height) / (beta * static_cast<double>(unit));
    const double fw = static_cast<double>(src_width) / (beta * static_cast<double>(unit));
    const double target_aspect = static_cast<double>(src_height) / static_cast<double>(src_width);
    const double target_tokens = std::max(1.0, fh * fw);

    const uint32_t h_cands[2] = {
        std::max<uint32_t>(1u, static_cast<uint32_t>(std::floor(fh))),
        std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(fh))),
    };
    const uint32_t w_cands[2] = {
        std::max<uint32_t>(1u, static_cast<uint32_t>(std::floor(fw))),
        std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(fw))),
    };

    uint32_t best_mh = 0u;
    uint32_t best_mw = 0u;
    double   best_aspect_err = std::numeric_limits<double>::infinity();
    double   best_area_err   = std::numeric_limits<double>::infinity();

    for (uint32_t ch : h_cands) {
        for (uint32_t cw : w_cands) {
            if (static_cast<uint64_t>(ch) * static_cast<uint64_t>(cw) > max_tokens) {
                continue;
            }
            const double aspect_err = std::abs(static_cast<double>(ch) / static_cast<double>(cw) - target_aspect);
            const double area_err   = std::abs(static_cast<double>(ch) * static_cast<double>(cw) - target_tokens);
            if (best_mh == 0u ||
                aspect_err < best_aspect_err - 1e-9 ||
                (std::abs(aspect_err - best_aspect_err) <= 1e-9 && area_err < best_area_err)) {
                best_mh         = ch;
                best_mw         = cw;
                best_aspect_err = aspect_err;
                best_area_err   = area_err;
            }
        }
    }

    if (best_mh == 0u) {
        // Extreme aspect-ratio clamp while preserving max_tokens budget
        best_mh = std::clamp<uint32_t>(static_cast<uint32_t>(std::floor(fh)), 1u, max_tokens);
        best_mw = std::clamp<uint32_t>(static_cast<uint32_t>(std::floor(fw)), 1u, max_tokens / best_mh);
    }

    TargetImageGrid grid{};
    grid.merged_h       = best_mh;
    grid.merged_w       = best_mw;
    grid.grid_h         = best_mh * cfg.spatial_merge_size;
    grid.grid_w         = best_mw * cfg.spatial_merge_size;
    grid.resized_height = grid.grid_h * cfg.patch_size;
    grid.resized_width  = grid.grid_w * cfg.patch_size;
    grid.n_vis_tokens   = best_mh * best_mw;
    return grid;
}

core::Result<PreprocessedImage> preprocess_image(
    const DecodedImage& img,
    const VisionPreprocessConfig& cfg) {
    if (img.width == 0u || img.height == 0u ||
        img.rgb.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "preprocess_image: malformed DecodedImage");
    }
    if (cfg.std_dev[0] <= 0.0f || cfg.std_dev[1] <= 0.0f || cfg.std_dev[2] <= 0.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "preprocess_image: std_dev must be > 0");
    }

    auto grid_res = compute_smart_resize_grid(img.height, img.width, cfg);
    if (!grid_res.ok()) {
        return grid_res.status();
    }
    const TargetImageGrid grid = grid_res.value();

    const uint32_t dst_h = grid.resized_height;
    const uint32_t dst_w = grid.resized_width;
    const size_t   plane = static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w);

    PreprocessedImage out{};
    out.grid = grid;
    out.chw_f32.resize(3u * plane, 0.0f);

    const float inv_255 = 1.0f / 255.0f;
    const float inv_std[3] = {1.0f / cfg.std_dev[0], 1.0f / cfg.std_dev[1], 1.0f / cfg.std_dev[2]};

    if (img.width == dst_w && img.height == dst_h) {
        for (size_t i = 0u; i < plane; ++i) {
            out.chw_f32[0u * plane + i] = (static_cast<float>(img.rgb[i * 3u + 0u]) * inv_255 - cfg.mean[0]) * inv_std[0];
            out.chw_f32[1u * plane + i] = (static_cast<float>(img.rgb[i * 3u + 1u]) * inv_255 - cfg.mean[1]) * inv_std[1];
            out.chw_f32[2u * plane + i] = (static_cast<float>(img.rgb[i * 3u + 2u]) * inv_255 - cfg.mean[2]) * inv_std[2];
        }
        return out;
    }

    // Separable 2-pass Catmull-Rom bicubic resample: horizontal [src_h, dst_w, 3] -> vertical [3, dst_h, dst_w]
    const auto x_taps = build_bicubic_taps(img.width, dst_w);
    const auto y_taps = build_bicubic_taps(img.height, dst_h);

    std::vector<float> tmp(static_cast<size_t>(img.height) * static_cast<size_t>(dst_w) * 3u, 0.0f);
    for (uint32_t y = 0u; y < img.height; ++y) {
        const uint8_t* src_row = img.rgb.data() + static_cast<size_t>(y) * img.width * 3u;
        float*         dst_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3u;
        for (uint32_t x = 0u; x < dst_w; ++x) {
            const Tap4& t = x_taps[x];
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const uint8_t* p = src_row + static_cast<size_t>(t.idx[k]) * 3u;
                r += t.w[k] * static_cast<float>(p[0]);
                g += t.w[k] * static_cast<float>(p[1]);
                b += t.w[k] * static_cast<float>(p[2]);
            }
            dst_row[x * 3u + 0u] = r;
            dst_row[x * 3u + 1u] = g;
            dst_row[x * 3u + 2u] = b;
        }
    }

    for (uint32_t y = 0u; y < dst_h; ++y) {
        const Tap4& ty = y_taps[y];
        const float* r0 = tmp.data() + static_cast<size_t>(ty.idx[0]) * dst_w * 3u;
        const float* r1 = tmp.data() + static_cast<size_t>(ty.idx[1]) * dst_w * 3u;
        const float* r2 = tmp.data() + static_cast<size_t>(ty.idx[2]) * dst_w * 3u;
        const float* r3 = tmp.data() + static_cast<size_t>(ty.idx[3]) * dst_w * 3u;
        const size_t row_off = static_cast<size_t>(y) * dst_w;
        for (uint32_t x = 0u; x < dst_w; ++x) {
            const size_t c0 = static_cast<size_t>(x) * 3u;
            const float pr = std::clamp(ty.w[0] * r0[c0 + 0u] + ty.w[1] * r1[c0 + 0u] + ty.w[2] * r2[c0 + 0u] + ty.w[3] * r3[c0 + 0u], 0.0f, 255.0f);
            const float pg = std::clamp(ty.w[0] * r0[c0 + 1u] + ty.w[1] * r1[c0 + 1u] + ty.w[2] * r2[c0 + 1u] + ty.w[3] * r3[c0 + 1u], 0.0f, 255.0f);
            const float pb = std::clamp(ty.w[0] * r0[c0 + 2u] + ty.w[1] * r1[c0 + 2u] + ty.w[2] * r2[c0 + 2u] + ty.w[3] * r3[c0 + 2u], 0.0f, 255.0f);
            out.chw_f32[0u * plane + row_off + x] = (pr * inv_255 - cfg.mean[0]) * inv_std[0];
            out.chw_f32[1u * plane + row_off + x] = (pg * inv_255 - cfg.mean[1]) * inv_std[1];
            out.chw_f32[2u * plane + row_off + x] = (pb * inv_255 - cfg.mean[2]) * inv_std[2];
        }
    }
    return out;
}

core::Result<PreprocessedImage> decode_and_preprocess_image(
    std::span<const uint8_t> encoded_bytes,
    const VisionPreprocessConfig& cfg) {
    auto img = decode_image_bytes(encoded_bytes);
    if (!img.ok()) {
        return img.status();
    }
    return preprocess_image(img.value(), cfg);
}

} // namespace valinor::engine::vision
