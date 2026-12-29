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
    void add_f16_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
        for (size_t i = 0u; i < vals.size(); ++i) {
            const uint16_t h = kernels::f32_to_f16(vals[i]);
            std::memcpy(raw.data() + i * 2u, &h, 2u);
        }
        tensors_.push_back({name, std::move(dims), static_cast<uint32_t>(GgufQuantType::F16), std::move(raw)});
    }
    void add_bf16_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
        for (size_t i = 0u; i < vals.size(); ++i) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &vals[i], 4u);
            const uint16_t b = static_cast<uint16_t>(bits >> 16u);
            std::memcpy(raw.data() + i * 2u, &b, 2u);
        }
        tensors_.push_back({name, std::move(dims), static_cast<uint32_t>(GgufQuantType::BF16), std::move(raw)});
    }
    void add_raw_tensor(const std::string& name, std::vector<uint64_t> dims, GgufQuantType q, std::vector<uint8_t> raw) {
        tensors_.push_back({name, std::move(dims), static_cast<uint32_t>(q), std::move(raw)});
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& vals) {
        std::vector<uint8_t> p;
        append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::String));
        append_le<uint64_t>(p, vals.size());
        for (const auto& s : vals) {
            append_le<uint64_t>(p, s.size());
            p.insert(p.end(), s.begin(), s.end());
        }
        kvs_.push_back({k, static_cast<uint32_t>(GgufValueType::Array), std::move(p)});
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

    // 4. Embedded zero-npm Classic Valinor Web UI assets (all 8 files)
    CHECK(monitor::index_html().find("Valinor") != std::string_view::npos);
    CHECK(monitor::index_html().find("api/stream") != std::string_view::npos);
    CHECK(monitor::chat_html().find("Direct Chat") != std::string_view::npos);
    CHECK(monitor::stats_html().find("api/stats") != std::string_view::npos);
    CHECK(monitor::settings_html().find("api/settings") != std::string_view::npos);
    CHECK(monitor::style_css().find("--dec-g") != std::string_view::npos);
    CHECK(monitor::common_js().find("api/snapshot") != std::string_view::npos);
    CHECK(monitor::chat_js().find("v1/chat/completions") != std::string_view::npos);
    CHECK(monitor::favicon_svg().find("<svg") != std::string_view::npos);

    // 5. Issue #1: Vision streaming estimate, cache probe & Rank-0 DynamicPool headroom sizing policy
    {
        MemFs fs;
        fs.files["/tiny_mmproj_est.gguf"] = build_tiny_mmproj_gguf(false, true);

        auto full_est   = MuseVisionEncoder::estimate_required_dynamic_pool_bytes("/tiny_mmproj_est.gguf", &fs);
        auto stream_est = MuseVisionEncoder::estimate_streaming_dynamic_pool_bytes("/tiny_mmproj_est.gguf", &fs);
        REQUIRE(full_est.ok());
        REQUIRE(stream_est.ok());
        CHECK(stream_est.value() > 0u);
        CHECK(stream_est.value() <= full_est.value());
        CHECK_FALSE(MuseVisionEncoder::estimate_streaming_dynamic_pool_bytes("/missing.gguf", &fs).ok());

        MuseVisionEncoder enc;
        const auto png = make_test_png(16u, 16u, 100u, 150u, 200u);
        CHECK_FALSE(enc.is_image_cached(png)); // unloaded => false
        MuseVisionConfig vcfg{};
        vcfg.mmproj_path    = "/tiny_mmproj_est.gguf";
        vcfg.offload_to_gpu = false;
        REQUIRE(enc.load(vcfg, &fs).ok());
        CHECK(stream_est.value() == enc.streaming_vram_bytes());
        CHECK(full_est.value() == enc.required_vram_bytes());
        CHECK_FALSE(enc.is_image_cached(png));
        const std::vector<uint8_t> bad_img = {0x01u, 0x02u};
        CHECK_FALSE(enc.is_image_cached(bad_img));
        REQUIRE(enc.encode_image_bytes(png).ok());
        CHECK(enc.is_image_cached(png));

        constexpr uint64_t kMiB = 1024ull * 1024ull;
        VisionPoolSizingInput in{};
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 0u); // full==0 => 0

        in.full_vram_bytes         = 2000ull * kMiB;
        in.streaming_vram_bytes    = 280ull * kMiB;
        in.existing_dyn_pool_bytes = 1535ull * kMiB;
        in.has_rank0_headroom      = false;
        in.lazy_gpu                = true;
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 2000ull * kMiB);

        // 20+ GiB GPU (comfortable headroom >= full) => full VRAM lazy lease
        in.has_rank0_headroom   = true;
        in.rank0_headroom_bytes = 8000ull * kMiB;
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 2000ull * kMiB);

        // 16 GiB RX 9070 XT + 30B + DFlash2 (tight headroom, DFlash2 DynamicPool >= streaming) => 0 extra!
        in.rank0_headroom_bytes = 350ull * kMiB;
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 0u);

        // 16 GiB without drafter (small existing DynamicPool = 64 MiB, streaming = 280 MiB => deficit = 216 MiB)
        in.existing_dyn_pool_bytes = 64ull * kMiB;
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 216ull * kMiB);
        CHECK_FALSE(should_downgrade_vision_to_lazy_gpu(in)); // already lazy
        // When deficit (216 MiB) > headroom (150 MiB), add 0 so ViT cleanly falls back to CPU without OOM!
        in.rank0_headroom_bytes = 150ull * kMiB;
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 0u);

        // Issue #1 regression: Eager mode (--no-mmproj-lazy-gpu) on tight GPU where full_vram > headroom
        // MUST auto-downgrade to lazy streaming GPU mode and NEVER exceed rank0_headroom_bytes!
        in.lazy_gpu                = false;
        in.rank0_headroom_bytes    = 8000ull * kMiB; // Fits full 2000 MiB eagerly -> no downgrade!
        CHECK_FALSE(should_downgrade_vision_to_lazy_gpu(in));
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 2000ull * kMiB);

        // Ora-2.5bpw + DFlash2 + --no-mmproj-lazy-gpu on 16 GiB RX 9070 XT:
        // full (2000 MiB) > headroom (400 MiB), existing DFlash2 pool (1535 MiB) >= streaming (280 MiB) => 0 extra!
        in.rank0_headroom_bytes    = 400ull * kMiB;
        in.existing_dyn_pool_bytes = 1535ull * kMiB;
        CHECK(should_downgrade_vision_to_lazy_gpu(in));
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 0u);

        // No drafter (existing = 64 MiB), tight headroom (400 MiB) >= deficit (216 MiB) => exact deficit 216 MiB!
        in.existing_dyn_pool_bytes = 64ull * kMiB;
        CHECK(should_downgrade_vision_to_lazy_gpu(in));
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 216ull * kMiB);

        // Extreme tight headroom (120 MiB) < deficit (280 MiB with existing = 0) => 0 extra (CPU ViT fallback, 0 OOM!)
        in.rank0_headroom_bytes    = 120ull * kMiB;
        in.existing_dyn_pool_bytes = 0u;
        CHECK(should_downgrade_vision_to_lazy_gpu(in));
        CHECK(compute_vision_dynamic_pool_extra_bytes(in) == 0u);

        // Edge: !has_rank0_headroom or full == 0 never triggers downgrade
        in.has_rank0_headroom = false;
        CHECK_FALSE(should_downgrade_vision_to_lazy_gpu(in));
        in.has_rank0_headroom = true;
        in.full_vram_bytes    = 0u;
        CHECK_FALSE(should_downgrade_vision_to_lazy_gpu(in));
    }
}

TEST_CASE("M1B Audit MEDIUM-2 & LOW-4: Decompression Bomb Guard, Zero-Decode Turn-2 Cache Hit & Vision/Dense Edge Coverage") {
    // Helper: craft tiny 54-byte BMP header declaring arbitrary (w, h) with 0 pixel payload bytes
    auto make_bomb_bmp = [](uint32_t w, uint32_t h) {
        std::vector<uint8_t> out(54u, 0u);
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
        put_u32(2, 54u);
        put_u32(10, 54u);
        put_u32(14, 40u);
        put_u32(18, w);
        put_u32(22, h);
        put_u16(26, 1u);
        put_u16(28, 24u);
        put_u32(34, 0u);
        return out;
    };

    // Helper: craft tiny 33-byte PNG signature + IHDR declaring arbitrary (w, h)
    auto make_bomb_png = [](uint32_t w, uint32_t h) {
        auto push_be32 = [](std::vector<uint8_t>& v, uint32_t x) {
            v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
            v.push_back(static_cast<uint8_t>(x & 0xFFu));
        };
        std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
        std::vector<uint8_t> ihdr;
        push_be32(ihdr, w);
        push_be32(ihdr, h);
        ihdr.push_back(8u);
        ihdr.push_back(2u);
        ihdr.push_back(0u);
        ihdr.push_back(0u);
        ihdr.push_back(0u);
        push_be32(png, static_cast<uint32_t>(ihdr.size()));
        const size_t crc_start = png.size();
        png.insert(png.end(), {'I', 'H', 'D', 'R'});
        png.insert(png.end(), ihdr.begin(), ihdr.end());
        const uint32_t crc = crc32_ieee(std::span<const uint8_t>(png.data() + crc_start, png.size() - crc_start));
        push_be32(png, crc);
        // Append minimal corrupt IDAT chunk so stbi_info_from_memory stops at IDAT and reports (w, h),
        // while stbi_load_from_memory fails cleanly if pixel decompression is attempted!
        push_be32(png, 4u);
        const size_t idat_start = png.size();
        png.insert(png.end(), {'I', 'D', 'A', 'T', 0xFFu, 0xFFu, 0xFFu, 0xFFu});
        const uint32_t idat_crc = crc32_ieee(std::span<const uint8_t>(png.data() + idat_start, png.size() - idat_start));
        push_be32(png, idat_crc);
        return png;
    };

    // 1. MEDIUM-2: Decompression bomb headers MUST be rejected BEFORE stbi_load_from_memory allocates!
    {
        const auto bmp_65k   = make_bomb_bmp(65535u, 65535u);
        const auto bmp_tall  = make_bomb_bmp(16u, 65535u);
        const auto bmp_144mp = make_bomb_bmp(12000u, 12000u); // Each dim <= 16384, but 144M > 100M pixels!
        const auto png_wide  = make_bomb_png(16385u, 16u);
        const auto png_144mp = make_bomb_png(12000u, 12000u);

        uint32_t pw = 0u, ph = 0u;
        CHECK(stbi_probe_image_dims_from_memory(bmp_65k.data(), bmp_65k.size(), pw, ph));
        CHECK(pw == 65535u);
        CHECK(ph == 65535u);
        CHECK_FALSE(stbi_probe_image_dims_from_memory(nullptr, 0u, pw, ph));

        auto r1 = probe_image_dimensions(bmp_65k);
        CHECK_FALSE(r1.ok());
        CHECK(r1.error_code() == ErrorCode::InvalidArgument);

        auto r2 = probe_image_dimensions(bmp_tall);
        CHECK_FALSE(r2.ok());
        CHECK(r2.error_code() == ErrorCode::InvalidArgument);

        auto r3 = probe_image_dimensions(bmp_144mp);
        CHECK_FALSE(r3.ok());
        CHECK(r3.error_code() == ErrorCode::InvalidArgument);

        auto r4 = decode_image_bytes(png_wide);
        CHECK_FALSE(r4.ok());
        CHECK(r4.error_code() == ErrorCode::InvalidArgument);

        auto r5 = decode_image_bytes(png_144mp);
        CHECK_FALSE(r5.ok());
        CHECK(r5.error_code() == ErrorCode::InvalidArgument);

        // Oversized buffer (> kMaxImageBytes = 64 MiB) rejected immediately
        std::vector<uint8_t> too_big(kMaxImageBytes + 1u, 0u);
        auto r_big = probe_image_dimensions(too_big);
        CHECK_FALSE(r_big.ok());
        CHECK(r_big.error_code() == ErrorCode::InvalidArgument);

        // Valid 16x16 PNG IHDR with missing IDAT: header probe succeeds, full decode fails cleanly!
        const auto png_trunc = make_bomb_png(16u, 16u);
        REQUIRE(probe_image_dimensions(png_trunc).ok());
        auto r_trunc = decode_image_bytes(png_trunc);
        CHECK_FALSE(r_trunc.ok());
        CHECK(r_trunc.error_code() == ErrorCode::CorruptFormat);
    }

    // 2. image_preprocess.cpp & vision_cache.cpp edge branches
    {
        // Base64 '+' '/' '\t' incomplete padding & uppercase DATA: URI + short string
        auto b_std = decode_base64("+\t/\r\n+/");
        REQUIRE(b_std.ok());
        CHECK(b_std.value().size() == 3u);
        CHECK_FALSE(decode_base64("YQ=").ok()); // single '=' truncated quantum
        CHECK(parse_image_data_uri("DATA:IMAGE/PNG;base64,SGVsbG8=").ok());
        CHECK(parse_image_data_uri("ab").ok()); // s.size() < prefix.size() in starts_with_ci

        // Smart resize: spatial_merge_size == 0, explicit max_pixels > 0, aspect/area tie-breaks
        VisionPreprocessConfig cfg{};
        cfg.patch_size         = 14u;
        cfg.spatial_merge_size = 0u;
        CHECK_FALSE(compute_smart_resize_grid(56u, 56u, cfg).ok());

        cfg.spatial_merge_size = 2u;
        cfg.max_pixels         = 28u * 28u * 6u;
        auto g_mp = compute_smart_resize_grid(70u, 100u, cfg);
        REQUIRE(g_mp.ok());
        CHECK(g_mp.value().n_vis_tokens <= 6u);
        auto g_mp2 = compute_smart_resize_grid(90u, 140u, cfg);
        REQUIRE(g_mp2.ok());

        // preprocess_image: zero height, mismatched rgb size, std_dev[0/2]<=0, width==dst_w && height!=dst_h
        DecodedImage bad_h{28u, 0u, {}};
        CHECK_FALSE(preprocess_image(bad_h, cfg).ok());
        DecodedImage bad_sz{28u, 28u, std::vector<uint8_t>(10u, 0u)};
        CHECK_FALSE(preprocess_image(bad_sz, cfg).ok());
        DecodedImage ok_w_diff_h{28u, 20u, std::vector<uint8_t>(28u * 20u * 3u, 100u)};
        auto pre_wh = preprocess_image(ok_w_diff_h, cfg);
        REQUIRE(pre_wh.ok());
        CHECK(pre_wh.value().grid.resized_width == 28u);
        CHECK(pre_wh.value().grid.resized_height == 28u);

        VisionPreprocessConfig z0 = cfg; z0.std_dev = {0.0f, 0.5f, 0.5f};
        CHECK_FALSE(preprocess_image(ok_w_diff_h, z0).ok());
        VisionPreprocessConfig z2 = cfg; z2.std_dev = {0.5f, 0.5f, 0.0f};
        CHECK_FALSE(preprocess_image(ok_w_diff_h, z2).ok());

        // vision_cache.cpp: empty raw_image_bytes key computation
        const auto k_empty = compute_vision_cache_key({}, "fp_empty", 2u, 2u);
        const auto k_non   = compute_vision_cache_key(std::vector<uint8_t>{1u}, "fp_empty", 2u, 2u);
        CHECK_FALSE(k_empty == k_non);
    }

    // 3. LOW-4: Turn-2 SHA-256 cache hit skips full pixel decode completely (pixel_decodes_total stays 1!)
    {
        MemFs mfs;
        const std::filesystem::path mm_path("/mem/low4-mmproj.gguf");
        mfs.files[mm_path.generic_string()] = build_tiny_mmproj_gguf(false, true);

        FakeClock clk;
        MuseVisionEncoder enc;
        MuseVisionConfig vcfg{};
        vcfg.mmproj_path     = mm_path;
        vcfg.lazy_gpu        = true;
        vcfg.gpu_ttl_sec     = 5u;
        vcfg.offload_to_gpu  = false;
        vcfg.cache_ram_bytes = 4ull * 1024ull * 1024ull;
        vcfg.clock           = &clk;
        REQUIRE(enc.load(vcfg, &mfs).ok());

        // Bomb rejected before pixel decode
        CHECK_FALSE(enc.encode_image_bytes(make_bomb_bmp(65535u, 65535u)).ok());
        CHECK(enc.pixel_decodes_total() == 0u);

        // Truncated valid-header PNG (no IDAT) passes header probe & cache miss -> fails in decode_image_bytes!
        CHECK_FALSE(enc.encode_image_bytes(make_bomb_png(16u, 16u)).ok());
        CHECK(enc.pixel_decodes_total() == 0u);

        // Turn 1: cache miss -> 1 pixel decode, 1 ViT encode
        const auto valid_bmp = make_test_bmp(16u, 16u, 50u, 120u, 200u);
        auto t1 = enc.encode_image_bytes(valid_bmp);
        REQUIRE(t1.ok());
        CHECK(enc.pixel_decodes_total() == 1u);
        CHECK(enc.telemetry().encodes_total == 1u);
        CHECK(enc.telemetry().cache_hits_total == 0u);

        // Turn 2: exact same bytes -> SHA-256 hit BEFORE decode_image_bytes (pixel_decodes_total STILL 1!)
        auto t2 = enc.encode_image_bytes(valid_bmp);
        REQUIRE(t2.ok());
        CHECK(t2.value()->fp16_embeddings == t1.value()->fp16_embeddings);
        CHECK(enc.pixel_decodes_total() == 1u);
        CHECK(enc.telemetry().encodes_total == 1u);
        CHECK(enc.telemetry().cache_hits_total == 1u);

        // tick_ttl on loaded encoder (both lazy_gpu=true not resident & lazy_gpu=false)
        CHECK_FALSE(enc.tick_ttl(&clk));
        vcfg.lazy_gpu = false;
        REQUIRE(enc.load(vcfg, &mfs).ok());
        CHECK_FALSE(enc.tick_ttl(&clk));
    }

    // 4. MuseVisionEncoder CPU paths: F16/BF16 float tensors, optional biases/LNs, corrupt headers & missing tensors
    {
        MemFs mfs;

        // 4a. Unloaded encode_preprocessed_cpu rejected cleanly
        MuseVisionEncoder unloaded;
        PreprocessedImage dummy_pre{};
        CHECK_FALSE(unloaded.encode_preprocessed_cpu(dummy_pre).ok());

        // 4b. interpolate_muse_pos_embed_f32 edge branches (hidden_size==0, grid_h==0, exact match ws==0)
        CHECK(interpolate_muse_pos_embed_f32({}, 2u, 0u, 2u, 2u, true).empty());
        CHECK(interpolate_muse_pos_embed_f32({}, 2u, 4u, 0u, 2u, true).empty());
        const std::vector<float> pos2x2(2u * 2u * 4u, 1.5f);
        const auto exact_pos = interpolate_muse_pos_embed_f32(pos2x2, 2u, 4u, 2u, 2u, true);
        REQUIRE(exact_pos.size() == 2u * 2u * 4u);
        CHECK(exact_pos[0] == doctest::Approx(1.5f));

        // 4c. F16 + BF16 float tensors + patch_embd.bias + mm.{0,1,2}.bias + absent pre/post_ln
        auto build_custom_mmproj = [](bool with_pre_post_ln, bool with_ln_biases, bool with_patch_and_mm_bias, bool f16_bf16) {
            TinyGgufWriter w;
            constexpr uint32_t kD = 32u, kFfn = 64u, kPatch = 4u, kMerge = 2u, kProj = 64u;
            w.add_str("general.architecture", "clip");
            w.add_str("clip.projector_type", "muse-glimmer-1.5");
            w.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, 1u);
            w.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, kD);
            w.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, kFfn);
            w.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, 2u);
            w.add_scalar<uint32_t>("clip.vision.patch_size", GgufValueType::Uint32, kPatch);
            w.add_scalar<uint32_t>("clip.vision.image_size", GgufValueType::Uint32, 16u);
            w.add_scalar<uint32_t>("clip.vision.spatial_merge_size", GgufValueType::Uint32, kMerge);
            w.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, kProj);
            w.add_scalar<float>("clip.vision.attention.layer_norm_epsilon", GgufValueType::Float32, 1e-5f);
            w.add_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
            w.add_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

            std::vector<float> pw(kD * 3u * kPatch * kPatch, 0.02f);
            if (f16_bf16) {
                w.add_f16_tensor("v.patch_embd.weight", {kPatch, kPatch, 3u, kD}, pw);
                w.add_bf16_tensor("v.position_embd.weight", {kD, 4u}, std::vector<float>(kD * 4u, 0.01f));
            } else {
                w.add_f32_tensor("v.patch_embd.weight", {kPatch, kPatch, 3u, kD}, pw);
                w.add_f32_tensor("v.position_embd.weight", {kD, 4u}, std::vector<float>(kD * 4u, 0.01f));
            }
            if (with_patch_and_mm_bias) {
                w.add_f32_tensor("v.patch_embd.bias", {kD}, std::vector<float>(kD, 0.01f));
            }
            if (with_pre_post_ln) {
                w.add_f32_tensor("v.pre_ln.weight", {kD}, std::vector<float>(kD, 1.0f));
                w.add_f32_tensor("v.post_ln.weight", {kD}, std::vector<float>(kD, 1.0f));
                if (with_ln_biases) {
                    w.add_f32_tensor("v.pre_ln.bias", {kD}, std::vector<float>(kD, 0.0f));
                    w.add_f32_tensor("v.post_ln.bias", {kD}, std::vector<float>(kD, 0.0f));
                }
            }
            w.add_f32_tensor("v.blk.0.ln1.weight", {kD}, std::vector<float>(kD, 1.0f));
            w.add_f32_tensor("v.blk.0.ln1.bias", {kD}, std::vector<float>(kD, 0.0f));
            w.add_f32_tensor("v.blk.0.ln2.weight", {kD}, std::vector<float>(kD, 1.0f));
            w.add_f32_tensor("v.blk.0.ln2.bias", {kD}, std::vector<float>(kD, 0.0f));
            w.add_q8_0_matrix("v.blk.0.attn_q.weight", kD, kD, 0.1f);
            w.add_q8_0_matrix("v.blk.0.attn_k.weight", kD, kD, 0.1f);
            w.add_q8_0_matrix("v.blk.0.attn_v.weight", kD, kD, 0.1f);
            w.add_q8_0_matrix("v.blk.0.attn_out.weight", kD, kD, 0.1f);
            w.add_q8_0_matrix("v.blk.0.ffn_up.weight", kD, kFfn, 0.1f);
            w.add_q8_0_matrix("v.blk.0.ffn_down.weight", kFfn, kD, 0.1f);
            w.add_q8_0_matrix("mm.0.weight", kD * kMerge * kMerge, 32u, 1.0f);
            w.add_q8_0_matrix("mm.1.weight", 32u, 32u, 1.0f);
            w.add_q8_0_matrix("mm.2.weight", 32u, kProj, 1.0f);
            if (with_patch_and_mm_bias) {
                w.add_f32_tensor("mm.0.bias", {32u}, std::vector<float>(32u, 0.02f));
                w.add_f32_tensor("mm.1.bias", {32u}, std::vector<float>(32u, 0.02f));
                w.add_f32_tensor("mm.2.bias", {kProj}, std::vector<float>(kProj, 0.02f));
            }
            return w.finish();
        };

        mfs.files["/mem/f16_bf16_noln.gguf"] = build_custom_mmproj(false, false, true, true);
        mfs.files["/mem/ln_nobias.gguf"]     = build_custom_mmproj(true, false, false, false);

        const auto img16 = make_test_bmp(16u, 16u, 100u, 150u, 200u);
        {
            MuseVisionEncoder e;
            MuseVisionConfig c{};
            c.mmproj_path    = "/mem/f16_bf16_noln.gguf";
            c.offload_to_gpu = false;
            REQUIRE(e.load(c, &mfs).ok());
            auto r = e.encode_image_bytes(img16);
            REQUIRE(r.ok());
            CHECK(r.value()->n_vis_tokens == 4u);
        }
        {
            MuseVisionEncoder e;
            MuseVisionConfig c{};
            c.mmproj_path    = "/mem/ln_nobias.gguf";
            c.offload_to_gpu = false;
            REQUIRE(e.load(c, &mfs).ok());
            auto r = e.encode_image_bytes(img16);
            REQUIRE(r.ok());
            CHECK(r.value()->n_vis_tokens == 4u);
        }

        // 4d. parse_muse_vision_spec & load() comprehensive error validation paths
        auto make_spec_gguf = [&](uint32_t nl, uint32_t d, uint32_t ffn, uint32_t nh, uint32_t ps,
                                  uint32_t sm, uint32_t pd, int drop_tensor_idx, bool bad_kv_types) {
            TinyGgufWriter w;
            w.add_str("general.architecture", "clip");
            if (bad_kv_types) {
                w.add_scalar<uint32_t>("clip.projector_type", GgufValueType::Uint32, 123u);
                w.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
                w.add_str("clip.vision.block_count", "not_a_uint");
                w.add_str("clip.vision.attention.layer_norm_epsilon", "not_a_float");
                w.add_scalar<uint32_t>("clip.vision.image_mean", GgufValueType::Uint32, 1u);
                w.add_f32_arr("clip.vision.image_std", {0.5f, 0.5f}); // len 2 != 3
            } else {
                w.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
                w.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, nl);
            }
            w.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, d);
            w.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, ffn);
            w.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, nh);
            w.add_scalar<uint32_t>("clip.vision.patch_size", GgufValueType::Uint32, ps);
            w.add_scalar<uint32_t>("clip.vision.spatial_merge_size", GgufValueType::Uint32, sm);
            w.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, pd);
            if (drop_tensor_idx != 0) w.add_f32_tensor("v.patch_embd.weight", {4u, 4u, 3u, 32u}, std::vector<float>(4u * 4u * 3u * 32u, 0.0f));
            if (drop_tensor_idx != 1) w.add_f32_tensor("v.position_embd.weight", (drop_tensor_idx == 11 ? std::vector<uint64_t>{32u} : std::vector<uint64_t>{32u, 4u}), std::vector<float>(32u * 4u, 0.0f));
            if (drop_tensor_idx != 2) w.add_q8_0_matrix("mm.0.weight", 128u, 32u, 0.5f);
            if (drop_tensor_idx != 3) w.add_q8_0_matrix("mm.1.weight", 32u, 32u, 0.5f);
            if (drop_tensor_idx != 4) w.add_q8_0_matrix("mm.2.weight", 32u, 64u, 0.5f);
            if (drop_tensor_idx == 12) {
                // 1D mm.0.weight override
                TinyGgufWriter w2;
                w2.add_str("general.architecture", "clip");
                w2.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
                w2.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, 1u);
                w2.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, 32u);
                w2.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, 64u);
                w2.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, 2u);
                w2.add_scalar<uint32_t>("clip.vision.patch_size", GgufValueType::Uint32, 4u);
                w2.add_scalar<uint32_t>("clip.vision.spatial_merge_size", GgufValueType::Uint32, 2u);
                w2.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, 64u);
                w2.add_str_arr("clip.vision.image_mean", {"a", "b", "c"});
                w2.add_f32_tensor("v.patch_embd.weight", {4u, 4u, 3u, 32u}, std::vector<float>(4u * 4u * 3u * 32u, 0.0f));
                w2.add_f32_tensor("v.position_embd.weight", {32u, 4u}, std::vector<float>(32u * 4u, 0.0f));
                w2.add_f32_tensor("mm.0.weight", {32u}, std::vector<float>(32u, 0.0f));
                w2.add_f32_tensor("mm.1.weight", {32u}, std::vector<float>(32u, 0.0f));
                w2.add_f32_tensor("mm.2.weight", {64u}, std::vector<float>(64u, 0.0f));
                return w2.finish();
            }
            return w.finish();
        };

        auto check_bad_spec = [&](const std::string& p, std::vector<uint8_t> bytes) {
            mfs.files[p] = std::move(bytes);
            auto g = read_gguf_sharded(p, GgufReadOptions{}, &mfs);
            REQUIRE(g.ok());
            CHECK_FALSE(parse_muse_vision_spec(g.value()).ok());
        };
        check_bad_spec("/mem/sp_kv.gguf",     make_spec_gguf(1u, 32u, 64u, 2u, 4u, 2u, 64u, -1, true));
        check_bad_spec("/mem/sp_d0.gguf",     make_spec_gguf(1u,  0u, 64u, 2u, 4u, 2u, 64u, -1, false));
        check_bad_spec("/mem/sp_ffn0.gguf",   make_spec_gguf(1u, 32u,  0u, 2u, 4u, 2u, 64u, -1, false));
        check_bad_spec("/mem/sp_nh0.gguf",    make_spec_gguf(1u, 32u, 64u, 0u, 4u, 2u, 64u, -1, false));
        check_bad_spec("/mem/sp_ps0.gguf",    make_spec_gguf(1u, 32u, 64u, 2u, 0u, 2u, 64u, -1, false));
        check_bad_spec("/mem/sp_sm0.gguf",    make_spec_gguf(1u, 32u, 64u, 2u, 4u, 0u, 64u, -1, false));
        check_bad_spec("/mem/sp_pd0.gguf",    make_spec_gguf(1u, 32u, 64u, 2u, 4u, 2u,  0u, -1, false));
        check_bad_spec("/mem/sp_mod.gguf",    make_spec_gguf(1u, 32u, 64u, 3u, 4u, 2u, 64u, -1, false));
        check_bad_spec("/mem/sp_hd260.gguf",  make_spec_gguf(1u, 260u, 64u, 1u, 4u, 2u, 64u, -1, false));
        check_bad_spec("/mem/sp_nopos.gguf",  make_spec_gguf(1u, 32u, 64u, 2u, 4u, 2u, 64u,  1, false));
        check_bad_spec("/mem/sp_1dpos.gguf",  make_spec_gguf(1u, 32u, 64u, 2u, 4u, 2u, 64u, 11, false));
        check_bad_spec("/mem/sp_nomm0.gguf",  make_spec_gguf(1u, 32u, 64u, 2u, 4u, 2u, 64u,  2, false));
        check_bad_spec("/mem/sp_nomm1.gguf",  make_spec_gguf(1u, 32u, 64u, 2u, 4u, 2u, 64u,  3, false));
        check_bad_spec("/mem/sp_nomm2.gguf",  make_spec_gguf(1u, 32u, 64u, 2u, 4u, 2u, 64u,  4, false));
        check_bad_spec("/mem/sp_1dmm.gguf",   make_spec_gguf(1u, 32u, 64u, 2u, 4u, 2u, 64u, 12, false));
        CHECK_FALSE(MuseVisionEncoder::estimate_required_dynamic_pool_bytes("/mem/sp_d0.gguf", &mfs).ok());

        // load() failure paths: missing file, bad spec, wrong tensor sizes/quants/shapes/missing layer weights!
        MuseVisionEncoder bad_enc;
        MuseVisionConfig bc{};
        bc.offload_to_gpu = false;
        bc.mmproj_path = "/mem/nonexistent_mmproj.gguf";
        CHECK_FALSE(bad_enc.load(bc, &mfs).ok());
        bc.mmproj_path = "/mem/sp_d0.gguf";
        CHECK_FALSE(bad_enc.load(bc, &mfs).ok());

        // Parameterized broken mmproj builder to test every single load() validation branch cleanly
        auto make_broken_load = [&](const std::string& break_what) {
            TinyGgufWriter w;
            constexpr uint32_t kD = 32u, kFfn = 64u, kPatch = 4u, kMerge = 2u, kProj = 64u;
            w.add_str("general.architecture", "clip");
            w.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
            w.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, 1u);
            w.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, kD);
            w.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, kFfn);
            w.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, 2u);
            w.add_scalar<uint32_t>("clip.vision.patch_size", GgufValueType::Uint32, kPatch);
            w.add_scalar<uint32_t>("clip.vision.image_size", GgufValueType::Uint32, 16u);
            w.add_scalar<uint32_t>("clip.vision.spatial_merge_size", GgufValueType::Uint32, kMerge);
            w.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, kProj);

            auto add_f = [&](const std::string& n, uint32_t len, std::vector<uint64_t> dims = {}) {
                if (break_what == "drop:" + n) return;
                if (break_what == "size:" + n) {
                    w.add_f32_tensor(n, {len + 1u}, std::vector<float>(len + 1u, 0.0f));
                    return;
                }
                if (break_what == "quant:" + n) {
                    w.add_raw_tensor(n, {len}, GgufQuantType::I32, std::vector<uint8_t>(len * 4u, 0u));
                    return;
                }
                w.add_f32_tensor(n, dims.empty() ? std::vector<uint64_t>{len} : dims, std::vector<float>(len, 1.0f));
            };
            auto add_m = [&](const std::string& n, uint32_t cols, uint32_t rows) {
                if (break_what == "drop:" + n) return;
                if (break_what == "1d:" + n) {
                    w.add_f32_tensor(n, {cols}, std::vector<float>(cols, 0.0f));
                    return;
                }
                if (break_what == "rows:" + n) {
                    w.add_q8_0_matrix(n, cols, rows + 1u, 0.1f);
                    return;
                }
                if (break_what == "cols:" + n) {
                    w.add_q8_0_matrix(n, cols + 32u, rows, 0.1f);
                    return;
                }
                if (break_what == "quant:" + n) {
                    w.add_raw_tensor(n, {cols, rows}, GgufQuantType::I8, std::vector<uint8_t>(cols * rows, 0u));
                    return;
                }
                w.add_q8_0_matrix(n, cols, rows, 0.1f);
            };

            add_f("v.patch_embd.weight", kD * 3u * kPatch * kPatch, {kPatch, kPatch, 3u, kD});
            if (break_what == "size:v.patch_embd.weight.1") {
                w.add_f32_tensor("v.patch_embd.weight.1", {8u}, std::vector<float>(8u, 0.0f));
            }
            if (break_what == "size:v.patch_embd.bias") {
                w.add_f32_tensor("v.patch_embd.bias", {8u}, std::vector<float>(8u, 0.0f));
            }
            add_f("v.position_embd.weight", kD * 4u, (break_what == "size:v.position_embd.weight") ? std::vector<uint64_t>{kD + 1u, 4u} : std::vector<uint64_t>{kD, 4u});
            if (break_what == "size:v.position_embd.weight") {
                // Re-emit with matching dims {kD+1, 4} so parse_muse_vision_spec passes (4 is square) but load fails!
                TinyGgufWriter wpos;
                wpos.add_str("general.architecture", "clip");
                wpos.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
                wpos.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, 1u);
                wpos.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, kD);
                wpos.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, kFfn);
                wpos.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, 2u);
                wpos.add_scalar<uint32_t>("clip.vision.patch_size", GgufValueType::Uint32, kPatch);
                wpos.add_scalar<uint32_t>("clip.vision.image_size", GgufValueType::Uint32, 16u);
                wpos.add_scalar<uint32_t>("clip.vision.spatial_merge_size", GgufValueType::Uint32, kMerge);
                wpos.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, kProj);
                wpos.add_f32_tensor("v.patch_embd.weight", {kPatch, kPatch, 3u, kD}, std::vector<float>(kD * 3u * kPatch * kPatch, 0.0f));
                wpos.add_f32_tensor("v.position_embd.weight", {kD + 1u, 4u}, std::vector<float>((kD + 1u) * 4u, 0.0f));
                wpos.add_q8_0_matrix("mm.0.weight", kD * kMerge * kMerge, 32u, 0.1f);
                wpos.add_q8_0_matrix("mm.1.weight", 32u, 32u, 0.1f);
                wpos.add_q8_0_matrix("mm.2.weight", 32u, kProj, 0.1f);
                return wpos.finish();
            }
            add_f("v.pre_ln.weight", kD);
            add_f("v.pre_ln.bias", kD);
            add_f("v.post_ln.weight", kD);
            add_f("v.post_ln.bias", kD);
            add_f("v.blk.0.ln1.weight", kD);
            add_f("v.blk.0.ln1.bias", kD);
            add_f("v.blk.0.ln2.weight", kD);
            add_f("v.blk.0.ln2.bias", kD);
            add_f("v.blk.0.attn_q.bias", kD);
            add_f("v.blk.0.attn_k.bias", kD);
            add_f("v.blk.0.attn_v.bias", kD);
            add_f("v.blk.0.attn_out.bias", kD);
            add_f("v.blk.0.ffn_up.bias", kFfn);
            add_f("v.blk.0.ffn_down.bias", kD);
            add_m("v.blk.0.attn_q.weight", kD, kD);
            add_m("v.blk.0.attn_k.weight", kD, kD);
            add_m("v.blk.0.attn_v.weight", kD, kD);
            add_m("v.blk.0.attn_out.weight", kD, kD);
            add_m("v.blk.0.ffn_up.weight", kD, kFfn);
            add_m("v.blk.0.ffn_down.weight", kFfn, kD);
            add_m("mm.0.weight", kD * kMerge * kMerge, 32u);
            add_m("mm.1.weight", 32u, 32u);
            add_m("mm.2.weight", 32u, kProj);
            add_f("mm.0.bias", 32u);
            add_f("mm.1.bias", 32u);
            add_f("mm.2.bias", kProj);
            return w.finish();
        };

        const std::vector<std::string> break_cases = {
            "quant:v.patch_embd.weight",
            "size:v.patch_embd.weight",
            "size:v.patch_embd.weight.1",
            "size:v.patch_embd.bias",
            "size:v.position_embd.weight",
            "size:v.pre_ln.weight",
            "size:v.pre_ln.bias",
            "size:v.post_ln.weight",
            "size:v.post_ln.bias",
            "drop:v.blk.0.ln1.weight",
            "size:v.blk.0.ln1.bias",
            "size:v.blk.0.ln2.weight",
            "size:v.blk.0.ln2.bias",
            "size:v.blk.0.attn_q.bias",
            "size:v.blk.0.attn_k.bias",
            "size:v.blk.0.attn_v.bias",
            "size:v.blk.0.attn_out.bias",
            "size:v.blk.0.ffn_up.bias",
            "size:v.blk.0.ffn_down.bias",
            "drop:v.blk.0.attn_q.weight",
            "1d:v.blk.0.attn_k.weight",
            "rows:v.blk.0.attn_v.weight",
            "cols:v.blk.0.attn_out.weight",
            "quant:v.blk.0.ffn_up.weight",
            "drop:v.blk.0.ffn_down.weight",
            "cols:mm.0.weight",
            "cols:mm.1.weight",
            "rows:mm.2.weight",
            "size:mm.0.bias",
            "size:mm.1.bias",
            "size:mm.2.bias",
        };
        for (size_t idx = 0u; idx < break_cases.size(); ++idx) {
            const std::string p = "/mem/brk_" + std::to_string(idx) + ".gguf";
            mfs.files[p] = make_broken_load(break_cases[idx]);
            bc.mmproj_path = p;
            CHECK_MESSAGE(!bad_enc.load(bc, &mfs).ok(), "expected failure for ", break_cases[idx]);
        }

        // 4e. Additional muse_vision.cpp CPU edge branches: 1D mm1/mm2, empty shards, read_range I/O & short-read, real FS estimate!
        {
            auto make_mm_dim_bad = [&](bool bad_mm1, bool bad_mm2, bool zero_pos) {
                TinyGgufWriter w;
                w.add_str("general.architecture", "clip");
                w.add_str("clip.vision.projector_type", "muse-glimmer-1.5");
                w.add_scalar<uint32_t>("clip.vision.block_count", GgufValueType::Uint32, 1u);
                w.add_scalar<uint32_t>("clip.vision.embedding_length", GgufValueType::Uint32, 32u);
                w.add_scalar<uint32_t>("clip.vision.feed_forward_length", GgufValueType::Uint32, 64u);
                w.add_scalar<uint32_t>("clip.vision.attention.head_count", GgufValueType::Uint32, 2u);
                w.add_scalar<uint32_t>("clip.vision.patch_size", GgufValueType::Uint32, 4u);
                w.add_scalar<uint32_t>("clip.vision.spatial_merge_size", GgufValueType::Uint32, 2u);
                w.add_scalar<uint32_t>("clip.vision.projection_dim", GgufValueType::Uint32, 64u);
                w.add_f32_tensor("v.patch_embd.weight", {4u, 4u, 3u, 32u}, std::vector<float>(4u * 4u * 3u * 32u, 0.0f));
                if (zero_pos) {
                    w.add_f32_tensor("v.position_embd.weight", {32u, 0u}, {});
                } else {
                    w.add_f32_tensor("v.position_embd.weight", {32u, 4u}, std::vector<float>(32u * 4u, 0.0f));
                }
                w.add_q8_0_matrix("mm.0.weight", 128u, 32u, 0.5f);
                if (bad_mm1) w.add_f32_tensor("mm.1.weight", {32u}, std::vector<float>(32u, 0.0f));
                else         w.add_q8_0_matrix("mm.1.weight", 32u, 32u, 0.5f);
                if (bad_mm2) w.add_f32_tensor("mm.2.weight", {64u}, std::vector<float>(64u, 0.0f));
                else         w.add_q8_0_matrix("mm.2.weight", 32u, 64u, 0.5f);
                return w.finish();
            };
            check_bad_spec("/mem/sp_1dmm1.gguf", make_mm_dim_bad(true, false, false));
            check_bad_spec("/mem/sp_1dmm2.gguf", make_mm_dim_bad(false, true, false));
            check_bad_spec("/mem/sp_zpos.gguf",  make_mm_dim_bad(false, false, true));

            // Empty gguf.shards fails projector_type lookup cleanly
            auto g_valid = read_gguf_sharded("/mem/f16_bf16_noln.gguf", GgufReadOptions{}, &mfs);
            REQUIRE(g_valid.ok());
            auto g_noshards = g_valid.value();
            g_noshards.shards.clear();
            CHECK_FALSE(parse_muse_vision_spec(g_noshards).ok());

            // Short-read & read_range IoError during tensor read (hits read_gguf_tensor_raw lines 28, 32, 59, 106!)
            struct FaultFs final : public IFileSystem {
                const MemFs& base;
                int          fail_after_reads = 0;
                bool         short_read_mode  = false;
                mutable int  reads            = 0;
                FaultFs(const MemFs& b, int n, bool sr) : base(b), fail_after_reads(n), short_read_mode(sr) {}
                bool exists(const std::filesystem::path& p) const override { return base.exists(p); }
                bool is_regular_file(const std::filesystem::path& p) const override { return base.is_regular_file(p); }
                Result<uint64_t> file_size(const std::filesystem::path& p) const override { return base.file_size(p); }
                Result<int64_t> mtime_ns(const std::filesystem::path& p) const override { return base.mtime_ns(p); }
                Result<std::vector<uint8_t>> read_all(const std::filesystem::path& p) const override { return base.read_all(p); }
                Result<std::vector<uint8_t>> read_range(const std::filesystem::path& p, uint64_t off, size_t sz) const override {
                    if (++reads > fail_after_reads) {
                        if (short_read_mode) return std::vector<uint8_t>(sz > 1u ? sz - 1u : 0u, 0u);
                        return Status::Error(ErrorCode::IoError, "injected read_range failure");
                    }
                    return base.read_range(p, off, sz);
                }
                Status write_all(const std::filesystem::path&, std::span<const uint8_t>) const override { return Status::Ok(); }
                Status create_directories(const std::filesystem::path&) const override { return Status::Ok(); }
                bool remove_file(const std::filesystem::path&) const override { return false; }
            };
            MuseVisionConfig fc{};
            fc.mmproj_path    = "/mem/f16_bf16_noln.gguf";
            fc.offload_to_gpu = false;
            FaultFs ffs_err(mfs, 1, false);   // fails on first tensor read (v.patch_embd.weight)
            CHECK_FALSE(bad_enc.load(fc, &ffs_err).ok());
            FaultFs ffs_short(mfs, 1, true);  // short-read on first tensor read
            CHECK_FALSE(bad_enc.load(fc, &ffs_short).ok());
            FaultFs ffs_mat(mfs, 8, false);   // fails later on 2D matrix read (attn_q.weight -> line 106!)
            CHECK_FALSE(bad_enc.load(fc, &ffs_mat).ok());

            // RealFileSystem default path for estimate_required_dynamic_pool_bytes (fs == nullptr)
            const auto tmp_mm = std::filesystem::temp_directory_path() / "valinor_tmp_est_mmproj.gguf";
            {
                RealFileSystem rfs;
                REQUIRE(rfs.write_all(tmp_mm, mfs.files["/mem/f16_bf16_noln.gguf"]).ok());
                auto real_est = MuseVisionEncoder::estimate_required_dynamic_pool_bytes(tmp_mm, nullptr);
                CHECK(real_est.ok());
                (void)rfs.remove_file(tmp_mm);
            }
        }
    }

    // 5. standard_dense.cpp remaining branch coverage (key_length, head_dim>256, odd rope_dim, k/v bias, qk_norm, zero dims)
    {
        MemFs mfs;
        auto run_dense = [&](const std::string& p, uint32_t nl, uint32_t d, uint32_t ffn, uint32_t hq, uint32_t hkv,
                             uint32_t kl, uint32_t rd, bool kb, bool vb, bool qn, bool kn) {
            TinyGgufWriter w;
            w.add_str("general.architecture", "qwen3");
            w.add_scalar<uint32_t>("qwen3.block_count", GgufValueType::Uint32, nl);
            w.add_scalar<uint32_t>("qwen3.embedding_length", GgufValueType::Uint32, d);
            w.add_scalar<uint32_t>("qwen3.feed_forward_length", GgufValueType::Uint32, ffn);
            w.add_scalar<uint32_t>("qwen3.attention.head_count", GgufValueType::Uint32, hq);
            w.add_scalar<uint32_t>("qwen3.attention.head_count_kv", GgufValueType::Uint32, hkv);
            if (kl > 0u) w.add_scalar<uint32_t>("qwen3.attention.key_length", GgufValueType::Uint32, kl);
            if (rd > 0u) w.add_scalar<uint32_t>("qwen3.rope.dimension_count", GgufValueType::Uint32, rd);
            const uint32_t emb_d = std::max<uint32_t>(d, 32u);
            w.add_f32_tensor("token_embd.weight", {emb_d, 16u}, std::vector<float>(emb_d * 16u, 0.0f));
            w.add_f32_tensor("output_norm.weight", {emb_d}, std::vector<float>(emb_d, 1.0f));
            if (kb) w.add_f32_tensor("blk.0.attn_k.bias", {emb_d}, std::vector<float>(emb_d, 0.0f));
            if (vb) w.add_f32_tensor("blk.0.attn_v.bias", {emb_d}, std::vector<float>(emb_d, 0.0f));
            if (qn) w.add_f32_tensor("blk.0.attn_q_norm.weight", {64u}, std::vector<float>(64u, 1.0f));
            if (kn) w.add_f32_tensor("blk.0.attn_k_norm.weight", {64u}, std::vector<float>(64u, 1.0f));
            mfs.files[p] = w.finish();
            return parse_standard_dense_meta(read_gguf_sharded(p, GgufReadOptions{}, &mfs).value());
        };
        CHECK_FALSE(run_dense("/mem/sd_d0.gguf",   2u,   0u, 256u, 4u, 2u,   0u,  0u, false, false, false, false).ok());
        CHECK_FALSE(run_dense("/mem/sd_f0.gguf",   2u, 256u,   0u, 4u, 2u,   0u,  0u, false, false, false, false).ok());
        CHECK_FALSE(run_dense("/mem/sd_hq0.gguf",  2u, 256u, 256u, 0u, 2u,   0u,  0u, false, false, false, false).ok());
        CHECK_FALSE(run_dense("/mem/sd_kv0.gguf",  2u, 256u, 256u, 4u, 0u,   0u,  0u, false, false, false, false).ok());
        CHECK_FALSE(run_dense("/mem/sd_hd0.gguf",  2u,   2u, 256u, 4u, 2u,   0u,  0u, false, false, false, false).ok());
        CHECK_FALSE(run_dense("/mem/sd_hd320.gguf",2u, 256u, 256u, 4u, 2u, 320u,  0u, false, false, false, false).ok());
        CHECK_FALSE(run_dense("/mem/sd_odd_r.gguf",2u, 256u, 256u, 4u, 2u,  64u, 63u, false, false, false, false).ok());

        auto ok_kb_qn = run_dense("/mem/sd_kb_qn.gguf", 2u, 256u, 256u, 4u, 2u, 64u, 64u, true, false, true, false);
        REQUIRE(ok_kb_qn.ok());
        CHECK(ok_kb_qn.value().has_qkv_bias);
        CHECK(ok_kb_qn.value().has_qk_norm);

        auto ok_vb_kn = run_dense("/mem/sd_vb_kn.gguf", 2u, 256u, 256u, 4u, 2u, 64u, 64u, false, true, false, true);
        REQUIRE(ok_vb_kn.ok());
        CHECK(ok_vb_kn.value().has_qkv_bias);
        CHECK(ok_vb_kn.value().has_qk_norm);
    }
}
