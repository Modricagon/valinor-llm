#include <doctest.h>

#include "valinor/core/gguf.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/standard_dense.hpp"
#include "valinor/engine/vision/image_preprocess.hpp"
#include "valinor/engine/vision/muse_vision.hpp"
#include "valinor/engine/vision/vision_cache.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/monitor/assets.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::vision;
using namespace valinor::engine::models;

class FakeClock final : public IClock {
public:
    int64_t steady = 1'000'000'000LL;
    int64_t epoch  = 1'760'000'000'000'000'000LL;

    int64_t steady_ns() const override { return steady; }
    int64_t system_epoch_ns() const override { return epoch; }
};

class MemFs final : public IFileSystem {
public:
    std::map<std::string, std::vector<uint8_t>> files;

    bool exists(const std::filesystem::path& p) const override {
        return files.find(p.generic_string()) != files.end();
    }
    bool is_regular_file(const std::filesystem::path& p) const override {
        return exists(p);
    }
    Result<uint64_t> file_size(const std::filesystem::path& p) const override {
        auto it = files.find(p.generic_string());
        if (it == files.end()) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        return static_cast<uint64_t>(it->second.size());
    }
    Result<int64_t> mtime_ns(const std::filesystem::path& p) const override {
        if (!exists(p)) return Status::Error(ErrorCode::NotFound, "not found");
        return 123456789LL;
    }
    Result<std::vector<uint8_t>> read_all(const std::filesystem::path& p) const override {
        auto it = files.find(p.generic_string());
        if (it == files.end()) return Status::Error(ErrorCode::NotFound, "not found");
        return it->second;
    }
    Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& p, uint64_t off, size_t sz) const override {
        auto it = files.find(p.generic_string());
        if (it == files.end()) return Status::Error(ErrorCode::NotFound, "not found");
        if (off > it->second.size()) return Status::Error(ErrorCode::IoError, "offset past EOF");
        const size_t avail = std::min<size_t>(sz, it->second.size() - static_cast<size_t>(off));
        return std::vector<uint8_t>(
            it->second.begin() + static_cast<ptrdiff_t>(off),
            it->second.begin() + static_cast<ptrdiff_t>(off + avail));
    }
    Status write_all(const std::filesystem::path& p, std::span<const uint8_t> data) const override {
        (void)p; (void)data;
        return Status::Ok();
    }
    Status create_directories(const std::filesystem::path&) const override {
        return Status::Ok();
    }
    bool remove_file(const std::filesystem::path&) const override {
        return false;
    }
};

// Minimal clean-room 24-bit uncompressed BMP encoder (BGR bottom-up rows, 4-byte padded).
std::vector<uint8_t> make_test_bmp(uint32_t w, uint32_t h, uint8_t r0, uint8_t g0, uint8_t b0) {
    const uint32_t row_stride = ((w * 3u) + 3u) & ~3u;
    const uint32_t img_size   = row_stride * h;
    const uint32_t file_size  = 54u + img_size;
    std::vector<uint8_t> out(file_size, 0u);
    out[0] = 'B';
    out[1] = 'M';
    auto put_u32 = [&](size_t off, uint32_t v) {
        out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        out[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        out[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    auto put_u16 = [&](size_t off, uint16_t v) {
        out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    put_u32(2, file_size);
    put_u32(10, 54u);
    put_u32(14, 40u);
    put_u32(18, w);
    put_u32(22, h);
    put_u16(26, 1u);
    put_u16(28, 24u);
    put_u32(34, img_size);

    for (uint32_t y = 0u; y < h; ++y) {
        const uint32_t bmp_row = h - 1u - y;
        uint8_t* dst = out.data() + 54u + bmp_row * row_stride;
        for (uint32_t x = 0u; x < w; ++x) {
            dst[x * 3u + 0u] = static_cast<uint8_t>((b0 + x * 3u) & 0xFFu);
            dst[x * 3u + 1u] = static_cast<uint8_t>((g0 + y * 5u) & 0xFFu);
            dst[x * 3u + 2u] = static_cast<uint8_t>((r0 + x + y) & 0xFFu);
        }
    }
    return out;
}

// Minimal clean-room uncompressed RGB PNG encoder (stored DEFLATE block + Adler-32 + IEEE CRC-32).
std::vector<uint8_t> make_test_png(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
    auto push_be32 = [](std::vector<uint8_t>& v, uint32_t x) {
        v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
        v.push_back(static_cast<uint8_t>(x & 0xFFu));
    };
    auto push_chunk = [&](std::vector<uint8_t>& out, const char tag[4], const std::vector<uint8_t>& payload) {
        push_be32(out, static_cast<uint32_t>(payload.size()));
        const size_t crc_start = out.size();
        out.insert(out.end(), tag, tag + 4);
        out.insert(out.end(), payload.begin(), payload.end());
        const uint32_t crc = crc32_ieee(std::span<const uint8_t>(out.data() + crc_start, out.size() - crc_start));
        push_be32(out, crc);
    };

    std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    std::vector<uint8_t> ihdr;
    push_be32(ihdr, w);
    push_be32(ihdr, h);
    ihdr.push_back(8u); // bit depth
    ihdr.push_back(2u); // RGB
    ihdr.push_back(0u); // compression
    ihdr.push_back(0u); // filter
    ihdr.push_back(0u); // interlace
    push_chunk(png, "IHDR", ihdr);

    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1u + w * 3u));
    for (uint32_t y = 0u; y < h; ++y) {
        raw.push_back(0u); // filter None
        for (uint32_t x = 0u; x < w; ++x) {
            raw.push_back(r);
            raw.push_back(g);
            raw.push_back(b);
        }
    }
    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t byte : raw) {
        s1 = (s1 + byte) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    const uint32_t adler = (s2 << 16) | s1;

    std::vector<uint8_t> zstream;
    zstream.push_back(0x78u);
    zstream.push_back(0x01u);
    zstream.push_back(0x01u); // final stored block
    const uint16_t len = static_cast<uint16_t>(raw.size());
    const uint16_t nlen = static_cast<uint16_t>(~len);
    zstream.push_back(static_cast<uint8_t>(len & 0xFFu));
    zstream.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
    zstream.push_back(static_cast<uint8_t>(nlen & 0xFFu));
    zstream.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
    zstream.insert(zstream.end(), raw.begin(), raw.end());
    push_be32(zstream, adler);
    push_chunk(png, "IDAT", zstream);
    push_chunk(png, "IEND", {});
    return png;
}

std::string encode_base64_str(std::span<const uint8_t> in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2u) / 3u) * 4u);
    for (size_t i = 0u; i < in.size(); i += 3u) {
        const uint32_t b0 = in[i];
        const uint32_t b1 = (i + 1u < in.size()) ? in[i + 1u] : 0u;
        const uint32_t b2 = (i + 2u < in.size()) ? in[i + 2u] : 0u;
        const uint32_t n  = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(n >> 18) & 63u]);
        out.push_back(kTab[(n >> 12) & 63u]);
        out.push_back((i + 1u < in.size()) ? kTab[(n >> 6) & 63u] : '=');
        out.push_back((i + 2u < in.size()) ? kTab[n & 63u] : '=');
    }
    return out;
}

// Tiny in-memory GGUF v3 writer for Zone 1 MuseVision & StandardDense metadata/CPU tests.
class TinyGgufWriter {
public:
    template <typename T>
    void add_scalar(const std::string& k, GgufValueType t, T v) {
        std::vector<uint8_t> p(sizeof(T));
        std::memcpy(p.data(), &v, sizeof(T));
        kvs_.push_back({k, static_cast<uint32_t>(t), std::move(p)});
    }
    void add_bool(const std::string& k, bool v) {
        kvs_.push_back({k, static_cast<uint32_t>(GgufValueType::Bool), {static_cast<uint8_t>(v ? 1 : 0)}});
    }
    void add_str(const std::string& k, const std::string& s) {
        std::vector<uint8_t> p;
        append_le<uint64_t>(p, s.size());
        p.insert(p.end(), s.begin(), s.end());
        kvs_.push_back({k, static_cast<uint32_t>(GgufValueType::String), std::move(p)});
    }
    void add_f32_arr(const std::string& k, const std::vector<float>& vals) {
        std::vector<uint8_t> p;
        append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::Float32));
        append_le<uint64_t>(p, vals.size());
        for (float v : vals) append_le<float>(p, v);
        kvs_.push_back({k, static_cast<uint32_t>(GgufValueType::Array), std::move(p)});
    }
    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
        tensors_.push_back({name, std::move(dims), static_cast<uint32_t>(GgufQuantType::F32), std::move(raw)});
    }
    void add_q8_0_matrix(const std::string& name, uint32_t cols, uint32_t rows, float val_scale) {
        const uint32_t n_blocks = cols / 32u;
        std::vector<uint8_t> raw(static_cast<size_t>(rows) * n_blocks * 34u, 0u);
        const uint16_t d_h = kernels::f32_to_f16(val_scale / 64.0f);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t b = 0u; b < n_blocks; ++b) {
                uint8_t* dst = raw.data() + (static_cast<size_t>(r) * n_blocks + b) * 34u;
                dst[0] = static_cast<uint8_t>(d_h & 0xFFu);
                dst[1] = static_cast<uint8_t>((d_h >> 8) & 0xFFu);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const int v = static_cast<int>(((r * 13u + b * 7u + i * 5u) % 63u)) - 31;
                    dst[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(v));
                }
            }
        }
        tensors_.push_back({name, {cols, rows}, static_cast<uint32_t>(GgufQuantType::Q8_0), std::move(raw)});
    }

    std::vector<uint8_t> finish() const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        append_le<uint32_t>(out, 3u);
        append_le<uint64_t>(out, tensors_.size());
        append_le<uint64_t>(out, kvs_.size());
        for (const auto& kv : kvs_) {
            append_le<uint64_t>(out, kv.k.size());
            out.insert(out.end(), kv.k.begin(), kv.k.end());
            append_le<uint32_t>(out, kv.t);
            out.insert(out.end(), kv.p.begin(), kv.p.end());
        }
        uint64_t off = 0u;
        for (const auto& t : tensors_) {
            append_le<uint64_t>(out, t.name.size());
            out.insert(out.end(), t.name.begin(), t.name.end());
            append_le<uint32_t>(out, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) append_le<uint64_t>(out, d);
            append_le<uint32_t>(out, t.qtype);
            append_le<uint64_t>(out, off);
            off = ((off + t.data.size() + 31u) & ~31ull);
        }
        while (out.size() % 32u != 0u) out.push_back(0u);
        for (const auto& t : tensors_) {
            out.insert(out.end(), t.data.begin(), t.data.end());
            while (out.size() % 32u != 0u) out.push_back(0u);
        }
        return out;
    }

private:
    struct Kv { std::string k; uint32_t t; std::vector<uint8_t> p; };
    struct Ten { std::string name; std::vector<uint64_t> dims; uint32_t qtype; std::vector<uint8_t> data; };
    std::vector<Kv> kvs_;
    std::vector<Ten> tensors_;

    template <typename T>
    static void append_le(std::vector<uint8_t>& out, T v) {
        const size_t n = out.size();
        out.resize(n + sizeof(T));
        std::memcpy(out.data() + n, &v, sizeof(T));
    }
};

std::vector<uint8_t> build_tiny_mmproj_gguf(bool use_alt_proj_key = false, bool include_patch_w1 = true) {
    TinyGgufWriter w;
    constexpr uint32_t kD     = 32u;
    constexpr uint32_t kFfn   = 64u;
    constexpr uint32_t kHead  = 2u;
    constexpr uint32_t kLayer = 2u;
    constexpr uint32_t kPatch = 4u;
    constexpr uint32_t kImg   = 16u;
    constexpr uint32_t kMerge = 2u;
    constexpr uint32_t kSide  = 2u;
    constexpr uint32_t kProj  = 64u;

    w.add_str("general.architecture", "clip");
    w.add_str("general.type", "mmproj");
    w.add_str(use_alt_proj_key ? "clip.projector_type" : "clip.vision.projector_type", "muse-glimmer-1.5");
    w.add_bool("clip.has_vision_encoder", true);
    w.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, kLayer);
    w.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, kD);
    w.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, kFfn);
    w.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, kHead);
    w.add_scalar<uint32_t>("clip.vision.patch_size", GgufValueType::Uint32, kPatch);
    w.add_scalar<uint32_t>("clip.vision.image_size", GgufValueType::Uint32, kImg);
    w.add_scalar<uint32_t>("clip.vision.spatial_merge_size", GgufValueType::Uint32, kMerge);
    w.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, kProj);
    w.add_scalar<float>("clip.vision.attention.layer_norm_epsilon", GgufValueType::Float32, 1e-5f);
    w.add_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    w.add_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    std::vector<float> pw(kD * 3u * kPatch * kPatch, 0.02f);
    for (size_t i = 0u; i < pw.size(); ++i) pw[i] = 0.01f * static_cast<float>((i % 7u) + 1u);
    w.add_f32_tensor("v.patch_embd.weight", {kPatch, kPatch, 3u, kD}, pw);
    if (include_patch_w1) {
        std::vector<float> pw1(pw.size(), 0.005f);
        w.add_f32_tensor("v.patch_embd.weight.1", {kPatch, kPatch, 3u, kD}, pw1);
    }
    w.add_f32_tensor("v.position_embd.weight", {kD, kSide * kSide}, std::vector<float>(kD * kSide * kSide, 0.01f));
    w.add_f32_tensor("v.pre_ln.weight", {kD}, std::vector<float>(kD, 1.0f));
    w.add_f32_tensor("v.pre_ln.bias", {kD}, std::vector<float>(kD, 0.0f));
    w.add_f32_tensor("v.post_ln.weight", {kD}, std::vector<float>(kD, 1.0f));
    w.add_f32_tensor("v.post_ln.bias", {kD}, std::vector<float>(kD, 0.0f));

    for (uint32_t l = 0u; l < kLayer; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        w.add_f32_tensor(p + "ln1.weight", {kD}, std::vector<float>(kD, 1.0f));
        w.add_f32_tensor(p + "ln1.bias", {kD}, std::vector<float>(kD, 0.0f));
        w.add_f32_tensor(p + "ln2.weight", {kD}, std::vector<float>(kD, 1.0f));
        w.add_f32_tensor(p + "ln2.bias", {kD}, std::vector<float>(kD, 0.0f));
        w.add_q8_0_matrix(p + "attn_q.weight", kD, kD, 0.1f);
        w.add_q8_0_matrix(p + "attn_k.weight", kD, kD, 0.1f);
        w.add_q8_0_matrix(p + "attn_v.weight", kD, kD, 0.1f);
        w.add_q8_0_matrix(p + "attn_out.weight", kD, kD, 0.1f);
        w.add_f32_tensor(p + "attn_q.bias", {kD}, std::vector<float>(kD, 0.01f));
        w.add_f32_tensor(p + "attn_k.bias", {kD}, std::vector<float>(kD, 0.0f));
        w.add_f32_tensor(p + "attn_v.bias", {kD}, std::vector<float>(kD, 0.0f));
        w.add_f32_tensor(p + "attn_out.bias", {kD}, std::vector<float>(kD, 0.0f));
        w.add_q8_0_matrix(p + "ffn_up.weight", kD, kFfn, 0.1f);
        w.add_q8_0_matrix(p + "ffn_down.weight", kFfn, kD, 0.1f);
        w.add_f32_tensor(p + "ffn_up.bias", {kFfn}, std::vector<float>(kFfn, 0.0f));
        w.add_f32_tensor(p + "ffn_down.bias", {kD}, std::vector<float>(kD, 0.0f));
    }

    w.add_q8_0_matrix("mm.0.weight", kD * kMerge * kMerge, 32u, 1.0f);
    w.add_q8_0_matrix("mm.1.weight", 32u, 32u, 1.0f);
    w.add_q8_0_matrix("mm.2.weight", 32u, kProj, 2.0f);
    return w.finish();
}

} // namespace

TEST_CASE("WP1B.6 Zone 1: Base64, Data URI, PNG/BMP decode & aspect-preserving image preprocess") {
    // 1. Base64 decode edge cases
    {
        auto ok1 = decode_base64("SGVsbG8=");
        REQUIRE(ok1.ok());
        CHECK(std::string(ok1.value().begin(), ok1.value().end()) == "Hello");

        auto ok2 = decode_base64("  SGVs\r\nbG8h \n");
        REQUIRE(ok2.ok());
        CHECK(std::string(ok2.value().begin(), ok2.value().end()) == "Hello!");

        auto ok3 = decode_base64("YQ==");
        REQUIRE(ok3.ok());
        CHECK(std::string(ok3.value().begin(), ok3.value().end()) == "a");

        auto ok_urlsafe = decode_base64("-_8=");
        REQUIRE(ok_urlsafe.ok());
        CHECK(ok_urlsafe.value().size() == 2u);

        // Unpadded 2-char and 3-char base64 tails + trailing/mid padding error cases
        auto ok_nopad2 = decode_base64("YQ");
        REQUIRE(ok_nopad2.ok());
        CHECK(std::string(ok_nopad2.value().begin(), ok_nopad2.value().end()) == "a");
        auto ok_nopad3 = decode_base64("YWI");
        REQUIRE(ok_nopad3.ok());
        CHECK(std::string(ok_nopad3.value().begin(), ok_nopad3.value().end()) == "ab");

        auto ok_empty = decode_base64("");
        REQUIRE(ok_empty.ok());
        CHECK(ok_empty.value().empty());
        CHECK_FALSE(decode_base64("A").ok());
        CHECK_FALSE(decode_base64("!!!$").ok());
        CHECK_FALSE(decode_base64("====").ok());
        CHECK_FALSE(decode_base64("YQ==A").ok());
        CHECK_FALSE(decode_base64("YQ=A").ok());
    }

    // 2. Data URI parser (accepts data:image/*;base64,..., rejects remote URLs & bad URIs)
    {
        const auto bmp = make_test_bmp(8u, 8u, 200u, 100u, 50u);
        const std::string uri = "  data:image/bmp;base64," + encode_base64_str(bmp) + " \n";
        auto parsed = parse_image_data_uri(uri);
        REQUIRE(parsed.ok());
        CHECK(parsed.value() == bmp);

        CHECK_FALSE(parse_image_data_uri("").ok());
        CHECK_FALSE(parse_image_data_uri("https://example.com/cat.png").ok());
        CHECK_FALSE(parse_image_data_uri("http://127.0.0.1/img.jpg").ok());
        CHECK_FALSE(parse_image_data_uri("data:text/plain;base64,SGVsbG8=").ok());
        CHECK_FALSE(parse_image_data_uri("data:image/png;base64_no_comma").ok());
        CHECK_FALSE(parse_image_data_uri("data:image/png,raw_not_base64").ok());
        CHECK_FALSE(parse_image_data_uri("data:image/png;base64,").ok());
        CHECK_FALSE(parse_image_data_uri("data:image/png;base64,***bad***").ok());
        CHECK(parse_image_data_uri("SGVsbG8=").ok());
    }

    // 3. Real stb_image decode on clean-room BMP and PNG + corrupt bytes rejection
    {
        const auto bmp = make_test_bmp(28u, 28u, 128u, 64u, 255u);
        auto dec_bmp = decode_image_bytes(bmp);
        REQUIRE(dec_bmp.ok());
        CHECK(dec_bmp.value().width == 28u);
        CHECK(dec_bmp.value().height == 28u);
        CHECK(dec_bmp.value().rgb.size() == 28u * 28u * 3u);

        const auto png = make_test_png(16u, 12u, 255u, 0u, 128u);
        auto dec_png = decode_image_bytes(png);
        REQUIRE(dec_png.ok());
        CHECK(dec_png.value().width == 16u);
        CHECK(dec_png.value().height == 12u);
        CHECK(dec_png.value().rgb[0] == 255u);
        CHECK(dec_png.value().rgb[1] == 0u);
        CHECK(dec_png.value().rgb[2] == 128u);

        CHECK_FALSE(decode_image_bytes({}).ok());
        const std::vector<uint8_t> junk{0xDEu, 0xADu, 0xBEu, 0xEFu, 0x00u, 0x11u};
        CHECK_FALSE(decode_image_bytes(junk).ok());
    }

    // 4. Smart resize grid & bicubic preprocess + normalization
    {
        VisionPreprocessConfig cfg{};
        cfg.patch_size         = 14u;
        cfg.spatial_merge_size = 2u;
        cfg.max_image_size     = 896u;

        // Exact square
        auto g1 = compute_smart_resize_grid(56u, 56u, cfg);
        REQUIRE(g1.ok());
        CHECK(g1.value().resized_width == 56u);
        CHECK(g1.value().resized_height == 56u);
        CHECK(g1.value().grid_w == 4u);
        CHECK(g1.value().grid_h == 4u);
        CHECK(g1.value().n_vis_tokens == 4u);

        // Huge landscape downscale preserving aspect ratio within max_image_size^2 pixel budget
        auto g2 = compute_smart_resize_grid(2160u, 3840u, cfg);
        REQUIRE(g2.ok());
        CHECK(static_cast<uint64_t>(g2.value().resized_width) * g2.value().resized_height <= 896ull * 896ull);
        CHECK(g2.value().resized_width % 28u == 0u);
        CHECK(g2.value().resized_height % 28u == 0u);
        CHECK(g2.value().resized_width > g2.value().resized_height);

        // Tiny image clamped up to minimum factor (28)
        auto g3 = compute_smart_resize_grid(7u, 11u, cfg);
        REQUIRE(g3.ok());
        CHECK(g3.value().resized_width == 28u);
        CHECK(g3.value().resized_height == 28u);

        // Invalid dimensions & invalid config
        CHECK_FALSE(compute_smart_resize_grid(0u, 28u, cfg).ok());
        CHECK_FALSE(compute_smart_resize_grid(28u, 0u, cfg).ok());
        VisionPreprocessConfig bad_cfg = cfg;
        bad_cfg.patch_size = 0u;
        CHECK_FALSE(compute_smart_resize_grid(28u, 28u, bad_cfg).ok());

        // Identity preprocess (exact normalization: RGB=255,0,127 -> +1.0, -1.0, ~0.0)
        const auto png_exact = make_test_png(28u, 28u, 255u, 0u, 128u);
        auto pre1 = decode_and_preprocess_image(png_exact, cfg);
        REQUIRE(pre1.ok());
        CHECK(pre1.value().grid.resized_width == 28u);
        CHECK(pre1.value().grid.resized_height == 28u);
        CHECK(pre1.value().chw_f32.size() == 3u * 28u * 28u);
        CHECK(pre1.value().chw_f32[0] == doctest::Approx(1.0f).epsilon(1e-4));
        CHECK(pre1.value().chw_f32[28u * 28u] == doctest::Approx(-1.0f).epsilon(1e-4));

        // Bicubic resize preprocess (different aspect -> resampled cleanly)
        const auto png_small = make_test_png(20u, 10u, 200u, 50u, 100u);
        auto pre2 = decode_and_preprocess_image(png_small, cfg);
        REQUIRE(pre2.ok());
        CHECK(pre2.value().grid.resized_width == 28u);
        CHECK(pre2.value().grid.resized_height == 28u);
        CHECK(pre2.value().chw_f32.size() == 3u * 28u * 28u);

        // Invalid raw image, zero std_dev, bad config, and corrupt decode_and_preprocess_image
        DecodedImage bad_img{};
        CHECK_FALSE(preprocess_image(bad_img, cfg).ok());
        DecodedImage valid_raw{28u, 28u, std::vector<uint8_t>(28u * 28u * 3u, 128u)};
        VisionPreprocessConfig zero_std = cfg;
        zero_std.std_dev = {0.5f, 0.0f, 0.5f};
        CHECK_FALSE(preprocess_image(valid_raw, zero_std).ok());
        CHECK_FALSE(preprocess_image(valid_raw, bad_cfg).ok());
        CHECK_FALSE(decode_and_preprocess_image(std::vector<uint8_t>{0x01u, 0x02u}, cfg).ok());

        // Extreme aspect-ratio grid clamp (triggers fallback floor clamp cleanly)
        VisionPreprocessConfig tight_cfg = cfg;
        tight_cfg.max_image_size = 56u;
        auto g_ext = compute_smart_resize_grid(1000u, 10u, tight_cfg);
        REQUIRE(g_ext.ok());
        CHECK(g_ext.value().n_vis_tokens <= 4u);
    }
}

TEST_CASE("WP1B.6 Zone 1: SHA-256 VisionEmbeddingCache LRU, budget=0, overwrite & eviction") {
    const std::vector<uint8_t> img_a{1, 2, 3, 4};
    const std::vector<uint8_t> img_b{1, 2, 3, 5};
    const auto k_a1 = compute_vision_cache_key(img_a, "fp1", 4u, 4u);
    const auto k_a2 = compute_vision_cache_key(img_a, "fp1", 4u, 4u);
    const auto k_b  = compute_vision_cache_key(img_b, "fp1", 4u, 4u);
    const auto k_fp = compute_vision_cache_key(img_a, "fp2", 4u, 4u);
    const auto k_g  = compute_vision_cache_key(img_a, "fp1", 4u, 6u);
    CHECK(k_a1 == k_a2);
    CHECK_FALSE(k_a1 == k_b);
    CHECK_FALSE(k_a1 == k_fp);
    CHECK_FALSE(k_a1 == k_g);

    auto make_emb = [](uint32_t n_tok, uint32_t dim, uint16_t fill) {
        auto e = std::make_shared<CachedVisionEmbedding>();
        e->n_vis_tokens   = n_tok;
        e->projection_dim = dim;
        e->grid_h         = 4u;
        e->grid_w         = 4u;
        e->fp16_embeddings.assign(static_cast<size_t>(n_tok) * dim, fill);
        return e;
    };

    // Budget = 2 entries (each 16 * 16 * 2 = 512 bytes => budget 1024 bytes)
    VisionEmbeddingCache cache(1024u);
    CHECK(cache.lookup(k_a1) == nullptr);
    CHECK(cache.stats().misses_total == 1u);

    auto e1 = make_emb(16u, 16u, 0x3C00u);
    auto e2 = make_emb(16u, 16u, 0x4000u);
    auto e3 = make_emb(16u, 16u, 0x4200u);
    CHECK(cache.insert(k_a1, e1));
    CHECK(cache.insert(k_b, e2));
    CHECK(cache.stats().entries == 2u);
    CHECK(cache.stats().used_bytes == 1024u);

    // Touch k_a1 so k_b becomes LRU
    auto hit = cache.lookup(k_a1);
    REQUIRE(hit != nullptr);
    CHECK(hit->fp16_embeddings[0] == 0x3C00u);
    CHECK(cache.stats().hits_total == 1u);

    // Insert k_fp => evicts LRU k_b!
    CHECK(cache.insert(k_fp, e3));
    CHECK(cache.stats().evictions == 1u);
    CHECK(cache.lookup(k_b) == nullptr);
    CHECK(cache.lookup(k_a1) != nullptr);
    CHECK(cache.lookup(k_fp) != nullptr);

    // Overwrite existing entry cleanly
    CHECK(cache.insert(k_a1, e2));
    CHECK(cache.lookup(k_a1)->fp16_embeddings[0] == 0x4000u);

    // Shrink budget via set_budget_bytes
    cache.set_budget_bytes(512u);
    CHECK(cache.stats().entries == 1u);

    // Oversized entry rejected; null entry rejected; budget=0 disables cache
    auto huge = make_emb(32u, 32u, 0x3C00u); // 2048 B > 512 B
    CHECK_FALSE(cache.insert(k_g, huge));
    CHECK_FALSE(cache.insert(k_g, nullptr));
    cache.set_budget_bytes(0u);
    CHECK(cache.stats().entries == 0u);
    CHECK_FALSE(cache.insert(k_a1, e1));
    CHECK(cache.lookup(k_a1) == nullptr);
    cache.clear();
    CHECK(cache.stats().used_bytes == 0u);
}

TEST_CASE("WP1B.6 Zone 1: MuseVisionEncoder metadata, window plan, pos-interp & CPU Turn-1/Turn-2 SHA-256 cache") {
    // 1. Layer attention schedule & window plan
    CHECK(is_muse_vision_full_attn_layer(3u, 50u));
    CHECK(is_muse_vision_full_attn_layer(49u, 50u));
    CHECK_FALSE(is_muse_vision_full_attn_layer(0u, 50u));
    CHECK_FALSE(is_muse_vision_full_attn_layer(1u, 50u));

    const auto plan = build_muse_window_plan(4u, 4u, 2u);
    REQUIRE(plan.n_patches == 16u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        CHECK(plan.inv_window_index[plan.window_index[i]] == i);
        CHECK(plan.tok_win_end[i] - plan.tok_win_start[i] == 4u);
        CHECK(plan.pos_x_win[i] >= 1u);
        CHECK(plan.pos_y_win[i] >= 1u);
    }

    // 2. 2D bilinear pos embedding interpolation (both ij=true and ij=false)
    std::vector<float> pos_tbl(2u * 2u * 4u, 0.0f);
    for (size_t i = 0u; i < pos_tbl.size(); ++i) pos_tbl[i] = static_cast<float>(i + 1u);
    const auto interp_ij = interpolate_muse_pos_embed_f32(pos_tbl, 2u, 4u, 4u, 4u, true);
    const auto interp_xy = interpolate_muse_pos_embed_f32(pos_tbl, 2u, 4u, 4u, 4u, false);
    CHECK(interp_ij.size() == 16u * 4u);
    CHECK(interp_xy.size() == 16u * 4u);

    // 3. Synthetic tiny mmproj via MemoryFs (0 real disk I/O!)
    MemFs mfs;
    const std::filesystem::path mm_path("/mem/tiny-mmproj.gguf");
    mfs.files[mm_path.generic_string()] = build_tiny_mmproj_gguf(false, true);

    const std::filesystem::path alt_path("/mem/alt-mmproj.gguf");
    mfs.files[alt_path.generic_string()] = build_tiny_mmproj_gguf(true, false);

    auto est = MuseVisionEncoder::estimate_required_dynamic_pool_bytes(mm_path, &mfs);
    REQUIRE(est.ok());
    CHECK(est.value() > 65536u);
    CHECK_FALSE(MuseVisionEncoder::estimate_required_dynamic_pool_bytes("/mem/missing.gguf", &mfs).ok());

    FakeClock clk;
    MuseVisionEncoder enc;
    CHECK_FALSE(enc.loaded());
    CHECK_FALSE(enc.tick_ttl(&clk));
    CHECK_FALSE(enc.encode_image_bytes({}, nullptr, nullptr).ok());

    MuseVisionConfig vcfg{};
    vcfg.mmproj_path     = mm_path;
    vcfg.lazy_gpu        = true;
    vcfg.gpu_ttl_sec     = 5u;
    vcfg.offload_to_gpu  = false;
    vcfg.cache_ram_bytes = 4ull * 1024ull * 1024ull;
    vcfg.clock           = &clk;

    REQUIRE(enc.load(vcfg, &mfs).ok());
    CHECK(enc.loaded());
    CHECK(enc.spec().projector_type == "muse-glimmer-1.5");
    CHECK(enc.spec().projection_dim == 64u);
    CHECK(enc.required_vram_bytes() > 0u);
    CHECK(enc.streaming_vram_bytes() > 0u);
    CHECK_FALSE(enc.is_gpu_resident());
    CHECK(enc.telemetry().gpu_resident_bytes == 0u);

    const auto bmp = make_test_bmp(16u, 16u, 180u, 90u, 40u);
    auto r1 = enc.encode_image_bytes(bmp, nullptr, nullptr);
    REQUIRE(r1.ok());
    CHECK(r1.value()->n_vis_tokens == 4u); // 16/4=4 grid -> 2x2 merge -> 4 tokens
    CHECK(r1.value()->projection_dim == 64u);
    CHECK(r1.value()->fp16_embeddings.size() == 4u * 64u);
    for (uint16_t h : r1.value()->fp16_embeddings) {
        CHECK(std::isfinite(kernels::f16_to_f32(h)));
    }
    // Check unit-RMS from perception_emb_norm on token 0
    double sq_sum = 0.0;
    for (uint32_t d = 0u; d < 64u; ++d) {
        const float v = kernels::f16_to_f32(r1.value()->fp16_embeddings[d]);
        sq_sum += static_cast<double>(v) * v;
    }
    const double rms = std::sqrt(sq_sum / 64.0);
    CHECK(rms == doctest::Approx(1.0).epsilon(0.05));

    CHECK(enc.telemetry().encodes_total == 1u);
    CHECK(enc.telemetry().cache_hits_total == 0u);

    // Turn 2: exact same PNG/BMP bytes => SHA-256 cache hit!
    auto r2 = enc.encode_image_bytes(bmp, nullptr, nullptr);
    REQUIRE(r2.ok());
    CHECK(r2.value()->fp16_embeddings == r1.value()->fp16_embeddings);
    CHECK(enc.telemetry().encodes_total == 1u);
    CHECK(enc.telemetry().cache_hits_total == 1u);

    enc.clear_cache();
    CHECK(enc.telemetry().cache_entries == 0u);
    CHECK_FALSE(enc.encode_image_bytes(std::vector<uint8_t>{1, 2, 3}, nullptr, nullptr).ok());

    // Also load alt key variant (clip.projector_type without patch_embd.weight.1)
    vcfg.mmproj_path = alt_path;
    REQUIRE(enc.load(vcfg, &mfs).ok());
    CHECK(enc.spec().projector_type == "muse-glimmer-1.5");

    // Edge cases & error validation paths for parse_muse_vision_spec & interpolate_muse_pos_embed_f32
    CHECK(is_muse_vision_full_attn_layer(0u, 0u));
    const auto zero_pos = interpolate_muse_pos_embed_f32({}, 0u, 4u, 2u, 2u, true);
    CHECK(zero_pos.size() == 16u);
    CHECK(zero_pos[0] == 0.0f);
    {
        TinyGgufWriter bad_proj;
        bad_proj.add_str("general.architecture", "clip");
        bad_proj.add_str("clip.vision.projector_type", "siglip");
        mfs.files["/mem/bad_proj.gguf"] = bad_proj.finish();
        auto g = read_gguf_sharded("/mem/bad_proj.gguf", GgufReadOptions{}, &mfs);
        REQUIRE(g.ok());
        CHECK_FALSE(parse_muse_vision_spec(g.value()).ok());
    }
    {
        TinyGgufWriter bad_dims;
        bad_dims.add_str("general.architecture", "clip");
        bad_dims.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
        mfs.files["/mem/bad_dims.gguf"] = bad_dims.finish();
        auto g = read_gguf_sharded("/mem/bad_dims.gguf", GgufReadOptions{}, &mfs);
        REQUIRE(g.ok());
        CHECK_FALSE(parse_muse_vision_spec(g.value()).ok());
    }
    {
        TinyGgufWriter bad_hd;
        bad_hd.add_str("general.architecture", "clip");
        bad_hd.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
        bad_hd.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, 1u);
        bad_hd.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, 30u);
        bad_hd.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, 64u);
        bad_hd.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, 10u);
        bad_hd.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, 64u);
        mfs.files["/mem/bad_hd.gguf"] = bad_hd.finish();
        auto g = read_gguf_sharded("/mem/bad_hd.gguf", GgufReadOptions{}, &mfs);
        REQUIRE(g.ok());
        CHECK_FALSE(parse_muse_vision_spec(g.value()).ok());
    }
    {
        TinyGgufWriter miss_t;
        miss_t.add_str("general.architecture", "clip");
        miss_t.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
        miss_t.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, 1u);
        miss_t.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, 32u);
        miss_t.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, 64u);
        miss_t.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, 2u);
        miss_t.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, 64u);
        mfs.files["/mem/miss_t.gguf"] = miss_t.finish();
        auto g = read_gguf_sharded("/mem/miss_t.gguf", GgufReadOptions{}, &mfs);
        REQUIRE(g.ok());
        CHECK_FALSE(parse_muse_vision_spec(g.value()).ok());

        // Non-square position_embd rejected cleanly
        miss_t.add_f32_tensor("v.patch_embd.weight", {4u, 4u, 3u, 32u}, std::vector<float>(4u * 4u * 3u * 32u, 0.0f));
        miss_t.add_f32_tensor("v.position_embd.weight", {32u, 5u}, std::vector<float>(32u * 5u, 0.0f));
        miss_t.add_q8_0_matrix("mm.0.weight", 128u, 32u, 0.5f);
        miss_t.add_q8_0_matrix("mm.1.weight", 32u, 32u, 0.5f);
        miss_t.add_q8_0_matrix("mm.2.weight", 32u, 64u, 0.5f);
        mfs.files["/mem/nonsq.gguf"] = miss_t.finish();
        auto g2 = read_gguf_sharded("/mem/nonsq.gguf", GgufReadOptions{}, &mfs);
        REQUIRE(g2.ok());
        CHECK_FALSE(parse_muse_vision_spec(g2.value()).ok());
    }
}

TEST_CASE("WP1B.6 Zone 1: StandardDense metadata, registry, tokenizer qwen2/llama-bpe & Monitor assets") {
    // 1. Standard dense arch helpers & registry
    CHECK(parse_standard_dense_arch("llama") == StandardDenseArch::Llama);
    CHECK(parse_standard_dense_arch("qwen2") == StandardDenseArch::Qwen2);
    CHECK(parse_standard_dense_arch("qwen3") == StandardDenseArch::Qwen3);
    CHECK(parse_standard_dense_arch("mistral") == StandardDenseArch::Mistral);
    CHECK(parse_standard_dense_arch("muse-glimmer") == StandardDenseArch::Unknown);

    CHECK(is_standard_dense_architecture("llama"));
    CHECK(is_standard_dense_architecture("qwen2"));
    CHECK(is_standard_dense_architecture("qwen3"));
    CHECK(is_standard_dense_architecture("mistral"));
    CHECK_FALSE(is_standard_dense_architecture("unknown"));

    CHECK(standard_dense_arch_name(StandardDenseArch::Llama) == "llama");
    CHECK(standard_dense_arch_name(StandardDenseArch::Qwen2) == "qwen2");
    CHECK(standard_dense_arch_name(StandardDenseArch::Qwen3) == "qwen3");
    CHECK(standard_dense_arch_name(StandardDenseArch::Mistral) == "mistral");
    CHECK(standard_dense_arch_name(StandardDenseArch::Unknown) == "unknown");

    CHECK(default_rope_mode_for_architecture("qwen2") == kernels::RopeMode::NeoX);
    CHECK(default_rope_mode_for_architecture("qwen3") == kernels::RopeMode::NeoX);
    CHECK(default_rope_mode_for_architecture("llama") == kernels::RopeMode::Interleaved);
    CHECK(default_rope_mode_for_architecture("mistral") == kernels::RopeMode::Interleaved);
    CHECK(default_rope_mode_for_architecture("muse-glimmer", true) == kernels::RopeMode::Interleaved);
    CHECK(default_rope_mode_for_architecture("muse-glimmer", false) == kernels::RopeMode::None);

    CHECK(ModelRegistry::global().has_architecture("llama"));
    CHECK(ModelRegistry::global().has_architecture("qwen2"));
    CHECK(ModelRegistry::global().has_architecture("qwen3"));
    CHECK(ModelRegistry::global().has_architecture("mistral"));
    CHECK(ModelRegistry::global().create_for_architecture("llama").ok());
    CHECK(ModelRegistry::global().create_for_architecture("qwen2").ok());

    // 2. Parse synthetic Llama (tied embed + rope_freqs) & Qwen2 (QKV bias + 14 Q heads) GGUF metadata
    MemFs mfs;
    {
        TinyGgufWriter w;
        w.add_str("general.architecture", "llama");
        w.add_str("general.name", "Toy-Llama-3.2");
        w.add_scalar<uint32_t>("llama.block_count", GgufValueType::Uint32, 16u);
        w.add_scalar<uint32_t>("llama.embedding_length", GgufValueType::Uint32, 2048u);
        w.add_scalar<uint32_t>("llama.feed_forward_length", GgufValueType::Uint32, 8192u);
        w.add_scalar<uint32_t>("llama.attention.head_count", GgufValueType::Uint32, 32u);
        w.add_scalar<uint32_t>("llama.attention.head_count_kv", GgufValueType::Uint32, 8u);
        w.add_scalar<uint32_t>("llama.context_length", GgufValueType::Uint32, 131072u);
        w.add_scalar<float>("llama.rope.freq_base", GgufValueType::Float32, 500000.0f);
        w.add_scalar<float>("llama.attention.layer_norm_rms_epsilon", GgufValueType::Float32, 1e-5f);
        w.add_f32_tensor("token_embd.weight", {2048u, 64u}, std::vector<float>(2048u * 64u, 0.0f));
        w.add_f32_tensor("output_norm.weight", {2048u}, std::vector<float>(2048u, 1.0f));
        w.add_f32_tensor("rope_freqs.weight", {32u}, std::vector<float>(32u, 1.0f));
        mfs.files["/mem/llama.gguf"] = w.finish();

        GgufReadOptions ro{};
        ro.skip_large_arrays = true;
        auto g = read_gguf_sharded("/mem/llama.gguf", ro, &mfs);
        REQUIRE(g.ok());
        auto meta = parse_standard_dense_meta(g.value());
        REQUIRE(meta.ok());
        CHECK(meta.value().arch == StandardDenseArch::Llama);
        CHECK(meta.value().tied_embeddings);
        CHECK(meta.value().has_rope_freqs);
        CHECK_FALSE(meta.value().has_qkv_bias);
        CHECK(meta.value().head_dim == 64u);
        CHECK(meta.value().vocab_size == 64u);
    }
    {
        TinyGgufWriter w;
        w.add_str("general.architecture", "qwen2");
        w.add_str("general.name", "Toy-Qwen2.5");
        w.add_scalar<uint32_t>("qwen2.block_count", GgufValueType::Uint32, 24u);
        w.add_scalar<uint32_t>("qwen2.embedding_length", GgufValueType::Uint32, 896u);
        w.add_scalar<uint32_t>("qwen2.feed_forward_length", GgufValueType::Uint32, 4864u);
        w.add_scalar<uint32_t>("qwen2.attention.head_count", GgufValueType::Uint32, 14u);
        w.add_scalar<uint32_t>("qwen2.attention.head_count_kv", GgufValueType::Uint32, 2u);
        w.add_scalar<uint32_t>("qwen2.context_length", GgufValueType::Uint32, 32768u);
        w.add_scalar<float>("qwen2.rope.freq_base", GgufValueType::Float32, 1000000.0f);
        w.add_scalar<float>("qwen2.attention.layer_norm_rms_epsilon", GgufValueType::Float32, 1e-6f);
        w.add_f32_tensor("token_embd.weight", {896u, 32u}, std::vector<float>(896u * 32u, 0.0f));
        w.add_f32_tensor("output.weight", {896u, 32u}, std::vector<float>(896u * 32u, 0.0f));
        w.add_f32_tensor("output_norm.weight", {896u}, std::vector<float>(896u, 1.0f));
        w.add_f32_tensor("blk.0.attn_q.bias", {896u}, std::vector<float>(896u, 0.0f));
        mfs.files["/mem/qwen2.gguf"] = w.finish();

        GgufReadOptions ro{};
        ro.skip_large_arrays = true;
        auto g = read_gguf_sharded("/mem/qwen2.gguf", ro, &mfs);
        REQUIRE(g.ok());
        auto meta = parse_standard_dense_meta(g.value());
        REQUIRE(meta.ok());
        CHECK(meta.value().arch == StandardDenseArch::Qwen2);
        CHECK_FALSE(meta.value().tied_embeddings);
        CHECK(meta.value().has_qkv_bias);
        CHECK(meta.value().rope_mode == kernels::RopeMode::NeoX);
        CHECK(meta.value().n_head_q == 14u);
        CHECK(meta.value().n_head_kv == 2u);
        CHECK(meta.value().head_dim == 64u);
    }
    // Unsupported arch & StandardDenseMeta error validation branches
    {
        TinyGgufWriter w;
        w.add_str("general.architecture", "muse-glimmer");
        mfs.files["/mem/other.gguf"] = w.finish();
        auto g = read_gguf_sharded("/mem/other.gguf", GgufReadOptions{}, &mfs);
        REQUIRE(g.ok());
        CHECK_FALSE(parse_standard_dense_meta(g.value()).ok());

        // Missing required dimensions
        TinyGgufWriter w_nodims;
        w_nodims.add_str("general.architecture", "llama");
        mfs.files["/mem/nodims.gguf"] = w_nodims.finish();
        CHECK_FALSE(parse_standard_dense_meta(read_gguf_sharded("/mem/nodims.gguf", GgufReadOptions{}, &mfs).value()).ok());

        // head_count not divisible by head_count_kv
        auto make_bad = [&](const std::string& fname, uint32_t h, uint32_t hq, uint32_t hkv, uint32_t rdim, bool add_emb, bool add_on, uint32_t rf_len) {
            TinyGgufWriter bw;
            bw.add_str("general.architecture", "qwen3");
            bw.add_scalar<uint32_t>("qwen3.block_count", GgufValueType::Uint32, 2u);
            bw.add_scalar<uint32_t>("qwen3.embedding_length", GgufValueType::Uint32, h);
            bw.add_scalar<uint32_t>("qwen3.feed_forward_length", GgufValueType::Uint32, 256u);
            bw.add_scalar<uint32_t>("qwen3.attention.head_count", GgufValueType::Uint32, hq);
            bw.add_scalar<uint32_t>("qwen3.attention.head_count_kv", GgufValueType::Uint32, hkv);
            if (rdim > 0u) bw.add_scalar<uint32_t>("qwen3.rope.dimension_count", GgufValueType::Uint32, rdim);
            if (add_emb) bw.add_f32_tensor("token_embd.weight", {h, 16u}, std::vector<float>(h * 16u, 0.0f));
            if (add_on) bw.add_f32_tensor("output_norm.weight", {h}, std::vector<float>(h, 1.0f));
            if (rf_len > 0u) bw.add_f32_tensor("rope_freqs.weight", {rf_len}, std::vector<float>(rf_len, 1.0f));
            mfs.files[fname] = bw.finish();
            return parse_standard_dense_meta(read_gguf_sharded(fname, GgufReadOptions{}, &mfs).value());
        };
        CHECK_FALSE(make_bad("/mem/b_gqa.gguf", 256u, 5u, 2u, 0u, true, true, 0u).ok());
        CHECK_FALSE(make_bad("/mem/b_hd.gguf", 240u, 10u, 2u, 0u, true, true, 0u).ok());
        CHECK_FALSE(make_bad("/mem/b_rdim.gguf", 256u, 4u, 2u, 128u, true, true, 0u).ok());
        CHECK_FALSE(make_bad("/mem/b_noemb.gguf", 256u, 4u, 2u, 64u, false, true, 0u).ok());
        CHECK_FALSE(make_bad("/mem/b_noon.gguf", 256u, 4u, 2u, 64u, true, false, 0u).ok());
        CHECK_FALSE(make_bad("/mem/b_rf.gguf", 256u, 4u, 2u, 64u, true, true, 16u).ok());
        CHECK(standard_dense_arch_name(static_cast<StandardDenseArch>(99)) == "unknown");
    }

    // 3. DFA pre-tokenizers for llama-bpe & qwen2 + BOS default
    {
        const auto l3_pieces = vocab::pretokenize_dfa("Don't stop! 12345  hello\n", vocab::PreTokenizerKind::Llama3);
        REQUIRE(l3_pieces.size() >= 6u);
        CHECK(l3_pieces[0] == "Don");
        CHECK(l3_pieces[1] == "'t");

        const auto qwen_pieces = vocab::pretokenize_dfa("The capital of France is 123!", vocab::PreTokenizerKind::Qwen2);
        REQUIRE(qwen_pieces.size() >= 7u);
        CHECK(qwen_pieces[0] == "The");
        CHECK(qwen_pieces[1] == " capital");
    }

    // 4. Embedded zero-npm monitor assets
    CHECK(monitor::index_html().find("Valinor Native") != std::string_view::npos);
    CHECK(monitor::style_css().find("--accent") != std::string_view::npos);
    CHECK(monitor::app_js().find("/api/bench/run") != std::string_view::npos);
    CHECK(monitor::app_js().find("/api/autotune/run") != std::string_view::npos);
    CHECK(monitor::app_js().find("/api/snapshot") != std::string_view::npos);
    CHECK(monitor::app_js().find("valinor_vision_gpu_resident_bytes") != std::string_view::npos);
}
