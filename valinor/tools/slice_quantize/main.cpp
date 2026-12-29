#include "valinor/core/gguf.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "kernels/quants/iq_tables.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using valinor::core::GgufQuantType;
using valinor::core::GgufValue;
using valinor::core::GgufValueType;
using valinor::engine::kernels::QuantId;
using valinor::engine::kernels::bf16_to_f32;
using valinor::engine::kernels::dequantize_gguf_row_f32;
using valinor::engine::kernels::f16_to_f32;
using valinor::engine::kernels::f32_to_f16;
using valinor::engine::kernels::quant_id_from_gguf;
using valinor::engine::kernels::ue4m3_to_f32_half;
namespace iq_tables = valinor::engine::kernels::iq_tables;

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF"
constexpr uint32_t kAlignDefault = 32u;

inline uint64_t align_up(uint64_t x, uint64_t a) noexcept {
    return (x + a - 1u) / a * a;
}

inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t read_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_le32(p)) | (static_cast<uint64_t>(read_le32(p + 4)) << 32u);
}

inline void write_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void write_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void write_le64(uint8_t* p, uint64_t v) noexcept {
    write_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    write_le32(p + 4, static_cast<uint32_t>(v >> 32u));
}

inline void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    uint8_t b[4]; write_le32(b, v); buf.insert(buf.end(), b, b + 4);
}
inline void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    uint8_t b[8]; write_le64(b, v); buf.insert(buf.end(), b, b + 8);
}
inline void append_str(std::vector<uint8_t>& buf, std::string_view s) {
    append_u64(buf, s.size());
    buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(s.data()),
               reinterpret_cast<const uint8_t*>(s.data() + s.size()));
}

inline uint16_t safe_f32_to_f16(float x) noexcept {
    if (!std::isfinite(x)) return 0u;
    const float clamped = std::clamp(x, -65504.0f, 65504.0f);
    return f32_to_f16(clamped);
}

// ---------------------------------------------------------------------------
// Precomputed Lookup Tables for Fast Exact Encoding
// ---------------------------------------------------------------------------

struct RawKv {
    std::string key;
    uint32_t vtype = 0;
    std::vector<uint8_t> raw_val;
};

struct RawTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t qtype = 0;
    uint64_t offset = 0; // relative to data_offset
};

struct RawGguf {
    uint32_t version = 3;
    uint32_t alignment = kAlignDefault;
    uint64_t data_offset = 0;
    std::vector<RawKv> kvs;
    std::vector<RawTensor> tensors;
    std::unordered_map<std::string, size_t> tensor_map;
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

void skip_gguf_val(std::ifstream& ifs, uint32_t vt, std::vector<uint8_t>* capture) {
    auto read_into = [&](size_t n) {
        size_t old = 0;
        if (capture) {
            old = capture->size();
            capture->resize(old + n);
            if (!ifs.read(reinterpret_cast<char*>(capture->data() + old), static_cast<std::streamsize>(n))) {
                throw std::runtime_error("EOF reading GGUF value");
            }
        } else {
            ifs.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        }
    };
    const size_t ssz = scalar_size(vt);
    if (ssz > 0) {
        read_into(ssz);
        return;
    }
    if (vt == 8) { // string
        uint8_t lb[8];
        if (!ifs.read(reinterpret_cast<char*>(lb), 8)) throw std::runtime_error("EOF reading string len");
        if (capture) capture->insert(capture->end(), lb, lb + 8);
        const uint64_t n = read_le64(lb);
        read_into(static_cast<size_t>(n));
        return;
    }
    if (vt == 9) { // array
        uint8_t ab[12];
        if (!ifs.read(reinterpret_cast<char*>(ab), 12)) throw std::runtime_error("EOF reading array hdr");
        if (capture) capture->insert(capture->end(), ab, ab + 12);
        const uint32_t et = read_le32(ab);
        const uint64_t cnt = read_le64(ab + 4);
        const size_t esz = scalar_size(et);
        if (esz > 0) {
            read_into(static_cast<size_t>(cnt) * esz);
        } else {
            for (uint64_t i = 0; i < cnt; ++i) {
                skip_gguf_val(ifs, et, capture);
            }
        }
        return;
    }
    throw std::runtime_error("Unknown GGUF value type: " + std::to_string(vt));
}

RawGguf parse_raw_gguf(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + path.string());
    uint8_t hdr[24];
    if (!ifs.read(reinterpret_cast<char*>(hdr), 24)) throw std::runtime_error("Truncated GGUF header");
    if (read_le32(hdr) != kGgufMagic) throw std::runtime_error("Bad GGUF magic");
    RawGguf g;
    g.version = read_le32(hdr + 4);
    const uint64_t nt = read_le64(hdr + 8);
    const uint64_t nkv = read_le64(hdr + 16);

    g.kvs.reserve(static_cast<size_t>(nkv));
    for (uint64_t i = 0; i < nkv; ++i) {
        uint8_t lb[8];
        if (!ifs.read(reinterpret_cast<char*>(lb), 8)) throw std::runtime_error("EOF reading kv key len");
        const uint64_t klen = read_le64(lb);
        RawKv kv;
        kv.key.resize(static_cast<size_t>(klen));
        if (!ifs.read(kv.key.data(), static_cast<std::streamsize>(klen))) throw std::runtime_error("EOF reading kv key");
        uint8_t vtb[4];
        if (!ifs.read(reinterpret_cast<char*>(vtb), 4)) throw std::runtime_error("EOF reading kv vtype");
        kv.vtype = read_le32(vtb);
        skip_gguf_val(ifs, kv.vtype, &kv.raw_val);
        if (kv.key == "general.alignment" && kv.vtype == 4 && kv.raw_val.size() == 4) {
            g.alignment = read_le32(kv.raw_val.data());
        }
        g.kvs.push_back(std::move(kv));
    }

    g.tensors.reserve(static_cast<size_t>(nt));
    for (uint64_t i = 0; i < nt; ++i) {
        uint8_t lb[8];
        if (!ifs.read(reinterpret_cast<char*>(lb), 8)) throw std::runtime_error("EOF reading tensor name len");
        const uint64_t nlen = read_le64(lb);
        RawTensor t;
        t.name.resize(static_cast<size_t>(nlen));
        if (!ifs.read(t.name.data(), static_cast<std::streamsize>(nlen))) throw std::runtime_error("EOF reading tensor name");
        uint8_t ndb[4];
        if (!ifs.read(reinterpret_cast<char*>(ndb), 4)) throw std::runtime_error("EOF reading ndims");
        const uint32_t nd = read_le32(ndb);
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            uint8_t db[8];
            if (!ifs.read(reinterpret_cast<char*>(db), 8)) throw std::runtime_error("EOF reading dim");
            t.dims[d] = read_le64(db);
        }
        uint8_t tqb[12];
        if (!ifs.read(reinterpret_cast<char*>(tqb), 12)) throw std::runtime_error("EOF reading qtype/offset");
        t.qtype = read_le32(tqb);
        t.offset = read_le64(tqb + 4);
        g.tensor_map[t.name] = g.tensors.size();
        g.tensors.push_back(std::move(t));
    }

    const uint64_t pos = static_cast<uint64_t>(ifs.tellg());
    g.data_offset = align_up(pos, g.alignment);
    return g;
}

uint64_t tensor_nbytes(const RawTensor& t) {
    const auto info = valinor::core::get_quant_type_info_raw(t.qtype);
    if (info.block_size == 0 || info.block_bytes == 0) {
        throw std::runtime_error("Unknown quant type id " + std::to_string(t.qtype) + " for " + t.name);
    }
    if (t.dims.empty()) return 0;
    if (t.dims[0] % info.block_size != 0) {
        throw std::runtime_error("dim[0] not divisible by block_size for " + t.name);
    }
    uint64_t bytes = (t.dims[0] / info.block_size) * info.block_bytes;
    for (size_t i = 1; i < t.dims.size(); ++i) bytes *= t.dims[i];
    return bytes;
}

// ---------------------------------------------------------------------------
// Exact OCP FP8 E4M3FN table (codes 0..126 positive non-NaN)
// ---------------------------------------------------------------------------
struct Fp8Tables {
    std::array<float, 127> pos_vals{};
    Fp8Tables() {
        for (uint32_t u = 0; u < 127u; ++u) {
            const uint32_t exp = (u >> 3u) & 0x0Fu;
            const uint32_t man = u & 0x07u;
            if (exp == 0u) {
                pos_vals[u] = static_cast<float>(man) * (1.0f / 512.0f);
            } else {
                const uint32_t f32_bits = ((exp + 120u) << 23u) | (man << 20u);
                pos_vals[u] = std::bit_cast<float>(f32_bits);
            }
        }
    }
    uint8_t encode(float x) const noexcept {
        if (!std::isfinite(x) || x == 0.0f) return 0u;
        const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
        const float ax = std::min(std::fabs(x), 448.0f);
        // Binary search in monotonically increasing pos_vals[0..126]
        auto it = std::lower_bound(pos_vals.begin(), pos_vals.end(), ax);
        size_t idx = static_cast<size_t>(it - pos_vals.begin());
        if (idx >= 127u) {
            idx = 126u;
        } else if (idx > 0u) {
            if (std::fabs(ax - pos_vals[idx - 1u]) <= std::fabs(pos_vals[idx] - ax)) {
                idx = idx - 1u;
            }
        }
        if (idx == 0u) return 0u; // canonical +0
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(idx));
    }
};

const Fp8Tables& fp8_tables() {
    static const Fp8Tables t;
    return t;
}

// ---------------------------------------------------------------------------
// NVFP4 (wire ID 40, block 64/36 B): 4 x UE4M3 scales + 32 B E2M1 nibbles
// ---------------------------------------------------------------------------
inline constexpr int8_t kFp4DoubledPos[8] = {0, 1, 2, 3, 4, 6, 8, 12};

uint8_t encode_fp4_nibble(float x, float d_half) noexcept {
    if (d_half <= 0.0f || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = std::fabs(x);
    uint8_t best = 0u;
    float best_err = ax;
    for (uint8_t q = 1u; q < 8u; ++q) {
        const float val = d_half * static_cast<float>(kFp4DoubledPos[q]);
        const float err = std::fabs(ax - val);
        if (err < best_err) {
            best_err = err;
            best = q;
        }
    }
    return (best == 0u) ? 0u : static_cast<uint8_t>(sign | best);
}

void encode_nvfp4_block(const float* src, uint8_t* dst) noexcept {
    static const std::array<float, 127> half_sc = [] {
        std::array<float, 127> a{};
        for (uint32_t u = 0; u < 127u; ++u) a[u] = ue4m3_to_f32_half(static_cast<uint8_t>(u));
        return a;
    }();

    uint8_t* scales = dst;
    uint8_t* qs = dst + 4u;

    for (uint32_t s = 0; s < 4u; ++s) {
        const float* x = src + s * 16u;
        float amax = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) amax = std::max(amax, std::fabs(x[j]));
        if (amax == 0.0f) {
            scales[s] = 0u;
            std::memset(qs + s * 8u, 0, 8u);
            continue;
        }
        const float target_dh = amax / 12.0f;
        auto it = std::lower_bound(half_sc.begin() + 1, half_sc.end(), target_dh);
        int center = static_cast<int>(it - half_sc.begin());
        center = std::clamp(center, 1, 126);

        uint8_t best_u = static_cast<uint8_t>(center);
        float best_sse = std::numeric_limits<float>::infinity();
        const int lo = std::max(1, center - 4);
        const int hi = std::min(126, center + 4);
        for (int u = lo; u <= hi; ++u) {
            const float dh = half_sc[static_cast<size_t>(u)];
            float sse = 0.0f;
            for (uint32_t j = 0; j < 16u; ++j) {
                const float ax = std::fabs(x[j]);
                float best_e = ax;
                for (uint8_t q = 1u; q < 8u; ++q) {
                    const float e = std::fabs(ax - dh * static_cast<float>(kFp4DoubledPos[q]));
                    if (e < best_e) best_e = e;
                }
                sse += best_e * best_e;
            }
            if (sse < best_sse) {
                best_sse = sse;
                best_u = static_cast<uint8_t>(u);
            }
        }
        scales[s] = best_u;
        const float dh = half_sc[best_u];
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint8_t q0 = encode_fp4_nibble(x[l], dh);
            const uint8_t q1 = encode_fp4_nibble(x[l + 8u], dh);
            qs[s * 8u + l] = static_cast<uint8_t>(q0 | (q1 << 4u));
        }
    }
}

// ---------------------------------------------------------------------------
// Q2_0 (wire ID 42, block 64/18 B): f16 d + 16 B packed 2-bit, y = d * (q - 1)
// ---------------------------------------------------------------------------
void encode_q2_0_block(const float* src, uint8_t* dst) noexcept {
    float vmin = 0.0f, vmax = 0.0f;
    for (uint32_t j = 0; j < 64u; ++j) {
        vmin = std::min(vmin, src[j]);
        vmax = std::max(vmax, src[j]);
    }
    if (vmin == 0.0f && vmax == 0.0f) {
        std::memset(dst, 0, 18u);
        return;
    }

    auto eval_d = [&](float d, uint8_t out_q[64]) -> float {
        if (d == 0.0f) {
            float sse = 0.0f;
            for (uint32_t j = 0; j < 64u; ++j) {
                out_q[j] = 1u;
                sse += src[j] * src[j];
            }
            return sse;
        }
        const float inv = 1.0f / d;
        float sse = 0.0f;
        for (uint32_t j = 0; j < 64u; ++j) {
            int qi = static_cast<int>(std::lrintf(src[j] * inv)) + 1;
            qi = std::clamp(qi, 0, 3);
            out_q[j] = static_cast<uint8_t>(qi);
            const float diff = src[j] - d * static_cast<float>(qi - 1);
            sse += diff * diff;
        }
        return sse;
    };

    // Candidates: both positive and negative scales, plus 2-step Lloyd refinement
    const float d_cands[2] = {
        std::max(-vmin, vmax * 0.5f),
        -std::max(vmax, -vmin * 0.5f),
    };
    float best_d = 0.0f;
    float best_sse = std::numeric_limits<float>::infinity();
    uint8_t tmp_q[64];
    for (float d0 : d_cands) {
        float d = d0;
        for (int it = 0; it < 3; ++it) {
            eval_d(d, tmp_q);
            double num = 0.0, den = 0.0;
            for (uint32_t j = 0; j < 64u; ++j) {
                const double c = static_cast<double>(static_cast<int>(tmp_q[j]) - 1);
                num += static_cast<double>(src[j]) * c;
                den += c * c;
            }
            if (den > 0.0) d = static_cast<float>(num / den);
        }
        const uint16_t df16 = safe_f32_to_f16(d);
        const float dq = f16_to_f32(df16);
        const float sse = eval_d(dq, tmp_q);
        if (sse < best_sse) {
            best_sse = sse;
            best_d = dq;
        }
    }

    const uint16_t df16 = safe_f32_to_f16(best_d);
    write_le16(dst, df16);
    eval_d(f16_to_f32(df16), tmp_q);
    std::memset(dst + 2u, 0, 16u);
    for (uint32_t j = 0; j < 64u; ++j) {
        dst[2u + (j >> 2u)] |= static_cast<uint8_t>(tmp_q[j] << (2u * (j & 3u)));
    }
}

// ---------------------------------------------------------------------------
// Generic Sorted Non-Linear LUT Helpers (IQ3_K/KS/XS, IQ4_K/KS, IQ5_K, IQ6_K)
// ---------------------------------------------------------------------------
template <size_t N>
uint8_t nearest_lut_idx(float target, const int8_t* lut) noexcept {
    uint8_t best = 0u;
    float best_e = std::fabs(target - static_cast<float>(lut[0]));
    for (size_t i = 1; i < N; ++i) {
        const float e = std::fabs(target - static_cast<float>(lut[i]));
        if (e < best_e) {
            best_e = e;
            best = static_cast<uint8_t>(i);
        }
    }
    return best;
}

template <size_t N>
float eval_subblock_lut(
    const float* x,
    size_t len,
    float dl,
    const int8_t* lut,
    uint8_t* out_q) noexcept {
    if (dl == 0.0f) {
        float sse = 0.0f;
        for (size_t j = 0; j < len; ++j) {
            if (out_q) out_q[j] = 0u;
            sse += x[j] * x[j];
        }
        return sse;
    }
    const float inv = 1.0f / dl;
    float sse = 0.0f;
    for (size_t j = 0; j < len; ++j) {
        const uint8_t q = nearest_lut_idx<N>(x[j] * inv, lut);
        if (out_q) out_q[j] = q;
        const float diff = x[j] - dl * static_cast<float>(lut[q]);
        sse += diff * diff;
    }
    return sse;
}

template <size_t N>
void optimize_continuous_dl(
    const float* x,
    size_t len,
    const int8_t* lut_base,
    float& out_dl,
    uint8_t& out_lut_bit) noexcept {
    float vmin = 0.0f, vmax = 0.0f;
    for (size_t j = 0; j < len; ++j) {
        vmin = std::min(vmin, x[j]);
        vmax = std::max(vmax, x[j]);
    }
    if (vmin == 0.0f && vmax == 0.0f) {
        out_dl = 0.0f;
        out_lut_bit = 0u;
        return;
    }
    float best_sse = std::numeric_limits<float>::infinity();
    float best_dl = 0.0f;
    uint8_t best_bit = 0u;
    uint8_t tmp_q[32];

    for (uint8_t bit = 0; bit < 2; ++bit) {
        const int8_t* lut = lut_base + static_cast<size_t>(bit) * N;
        const float lmin = static_cast<float>(lut[0]);
        const float lmax = static_cast<float>(lut[N - 1]);
        const float d_pos = std::max(vmax / lmax, vmin / lmin);
        const float d_neg = -std::max(vmax / (-lmin), vmin / (-lmax));
        for (float d0 : {d_pos, d_neg}) {
            float d = d0;
            if (!std::isfinite(d) || d == 0.0f) continue;
            for (int it = 0; it < 2; ++it) {
                eval_subblock_lut<N>(x, len, d, lut, tmp_q);
                double num = 0.0, den = 0.0;
                for (size_t j = 0; j < len; ++j) {
                    const double lv = static_cast<double>(lut[tmp_q[j]]);
                    num += static_cast<double>(x[j]) * lv;
                    den += lv * lv;
                }
                if (den > 0.0) d = static_cast<float>(num / den);
            }
            const float sse = eval_subblock_lut<N>(x, len, d, lut, nullptr);
            if (sse < best_sse) {
                best_sse = sse;
                best_dl = d;
                best_bit = bit;
            }
        }
    }
    out_dl = best_dl;
    out_lut_bit = best_bit;
}

// ---------------------------------------------------------------------------
// IQ3_K (wire ID 43, 256/110 B)
// ---------------------------------------------------------------------------
void encode_iq3_k_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 110u);
    float ideal_dl[16]{};
    uint8_t ideal_bit[16]{};
    float max_abs_dl = 0.0f;
    for (uint32_t ib = 0; ib < 16u; ++ib) {
        optimize_continuous_dl<8>(src + ib * 16u, 16u, iq_tables::kValuesIq3Nl, ideal_dl[ib], ideal_bit[ib]);
        max_abs_dl = std::max(max_abs_dl, std::fabs(ideal_dl[ib]));
    }
    if (max_abs_dl == 0.0f) return;
    const uint16_t df16 = safe_f32_to_f16(max_abs_dl / 31.0f);
    const float d = f16_to_f32(df16);
    if (d == 0.0f) return;
    write_le16(dst, df16);

    uint16_t extra = 0u, scales_h = 0u;
    uint8_t* scales_l = dst + 6u;
    uint8_t* qs = dst + 14u;
    uint8_t* qh = dst + 78u;

    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        uint8_t* qs_ptr = qs + 32u * (ib32 >> 2u);
        const uint32_t shift_l = 2u * (ib32 & 3u);
        const uint32_t shift_h = ib32;
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t ib = 2u * ib32 + h;
            const float* x = src + ib * 16u;
            uint8_t best_bit = 0u, best_mag = 0u, best_sgn = 0u;
            float best_sse = std::numeric_limits<float>::infinity();
            const int target_ls = static_cast<int>(std::lrintf(ideal_dl[ib] / d));
            for (uint8_t sgn = 0; sgn < 2u; ++sgn) {
                const int s = sgn ? -1 : 1;
                const int est_mag = std::clamp(((target_ls * s) - 1) / 2, 0, 15);
                const int m_lo = std::max(0, est_mag - 2);
                const int m_hi = std::min(15, est_mag + 2);
                for (uint8_t bit = 0; bit < 2u; ++bit) {
                    const int8_t* lut = iq_tables::kValuesIq3Nl + bit * 8u;
                    for (int m = m_lo; m <= m_hi; ++m) {
                        const float dl = d * static_cast<float>((2 * m + 1) * s);
                        const float sse = eval_subblock_lut<8>(x, 16u, dl, lut, nullptr);
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_bit = bit;
                            best_mag = static_cast<uint8_t>(m);
                            best_sgn = sgn;
                        }
                    }
                }
            }
            if (best_bit) extra |= static_cast<uint16_t>(1u << ib);
            if (best_sgn) scales_h |= static_cast<uint16_t>(1u << ib);
            scales_l[ib32] |= static_cast<uint8_t>(best_mag << (4u * h));
            const float dl = d * static_cast<float>((2 * static_cast<int>(best_mag) + 1) * (best_sgn ? -1 : 1));
            uint8_t q[16];
            eval_subblock_lut<8>(x, 16u, dl, iq_tables::kValuesIq3Nl + best_bit * 8u, q);
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t j = 16u * h + k;
                qs_ptr[j] |= static_cast<uint8_t>((q[k] & 3u) << shift_l);
                qh[j] |= static_cast<uint8_t>(((q[k] >> 2u) & 1u) << shift_h);
            }
        }
    }
    write_le16(dst + 2u, extra);
    write_le16(dst + 4u, scales_h);
}

// ---------------------------------------------------------------------------
// IQ3_KS (wire ID 44, 256/104 B) & IQ3_XS (wire ID 51, 256/104 B)
// ---------------------------------------------------------------------------
void encode_iq3_ks_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 104u);
    float ideal_dl[8]{};
    uint8_t ideal_bit[8]{};
    float max_abs_dl = 0.0f;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        optimize_continuous_dl<8>(src + ib * 32u, 32u, iq_tables::kValuesIq3Nl, ideal_dl[ib], ideal_bit[ib]);
        max_abs_dl = std::max(max_abs_dl, std::fabs(ideal_dl[ib]));
    }
    if (max_abs_dl == 0.0f) return;
    const uint16_t df16 = safe_f32_to_f16(max_abs_dl / 15.0f);
    const float d = f16_to_f32(df16);
    if (d == 0.0f) return;
    write_le16(dst, df16);

    uint16_t extra = 0u;
    uint8_t* scales = dst + 4u;
    uint8_t* qs = dst + 8u;
    uint8_t* qh = dst + 72u;

    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const float* x = src + ib32 * 32u;
        uint8_t best_bit = 0u;
        int best_ls = 0;
        float best_sse = std::numeric_limits<float>::infinity();
        const int est_ls = std::clamp(static_cast<int>(std::lrintf(ideal_dl[ib32] / d)), -16, 15);
        const int alt_ls = std::clamp(-est_ls, -16, 15);
        for (uint8_t bit = 0; bit < 2u; ++bit) {
            const int8_t* lut = iq_tables::kValuesIq3Nl + bit * 8u;
            for (int base_ls : {est_ls, alt_ls}) {
                const int lo = std::max(-16, base_ls - 2);
                const int hi = std::min(15, base_ls + 2);
                for (int ls = lo; ls <= hi; ++ls) {
                    const float sse = eval_subblock_lut<8>(x, 32u, d * static_cast<float>(ls), lut, nullptr);
                    if (sse < best_sse) {
                        best_sse = sse;
                        best_bit = bit;
                        best_ls = ls;
                    }
                }
            }
        }
        const uint32_t u5 = static_cast<uint32_t>(best_ls + 16);
        scales[ib32 & 3u] |= static_cast<uint8_t>((u5 & 0x0Fu) << (4u * (ib32 >> 2u)));
        if (u5 & 0x10u) extra |= static_cast<uint16_t>(1u << ib32);
        if (best_bit) extra |= static_cast<uint16_t>(1u << (8u + ib32));

        uint8_t q[32];
        eval_subblock_lut<8>(x, 32u, d * static_cast<float>(best_ls), iq_tables::kValuesIq3Nl + best_bit * 8u, q);
        uint8_t* qs_ptr = qs + 32u * (ib32 >> 2u);
        const uint32_t shift_l = 2u * (ib32 & 3u);
        const uint32_t shift_h = ib32;
        for (uint32_t j = 0; j < 32u; ++j) {
            qs_ptr[j] |= static_cast<uint8_t>((q[j] & 3u) << shift_l);
            qh[j] |= static_cast<uint8_t>(((q[j] >> 2u) & 1u) << shift_h);
        }
    }
    write_le16(dst + 2u, extra);
}

// ---------------------------------------------------------------------------
// IQ4_K (wire ID 45, 256/144 B)
// ---------------------------------------------------------------------------
void encode_iq4_k_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 144u);
    float ideal_dl[16]{};
    uint8_t ideal_bit[16]{};
    float max_abs_dl = 0.0f;
    for (uint32_t ib = 0; ib < 16u; ++ib) {
        optimize_continuous_dl<16>(src + ib * 16u, 16u, iq_tables::kValuesIq4K, ideal_dl[ib], ideal_bit[ib]);
        max_abs_dl = std::max(max_abs_dl, std::fabs(ideal_dl[ib]));
    }
    if (max_abs_dl == 0.0f) return;
    const uint16_t df16 = safe_f32_to_f16(max_abs_dl / 31.0f);
    const float d = f16_to_f32(df16);
    if (d == 0.0f) return;
    write_le16(dst, df16);

    uint16_t extra = 0u;
    uint8_t* scales_h = dst + 4u;
    uint8_t* scales_l = dst + 8u;
    uint8_t* qs = dst + 16u;

    for (uint32_t ib = 0; ib < 8u; ++ib) {
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t sub = 2u * ib + h;
            const float* x = src + sub * 16u;
            uint8_t best_bit = 0u;
            int best_ls = 0;
            float best_sse = std::numeric_limits<float>::infinity();
            const int est_ls = std::clamp(static_cast<int>(std::lrintf(ideal_dl[sub] / d)), -32, 31);
            const int alt_ls = std::clamp(-est_ls, -32, 31);
            for (uint8_t bit = 0; bit < 2u; ++bit) {
                const int8_t* lut = iq_tables::kValuesIq4K + bit * 16u;
                for (int base_ls : {est_ls, alt_ls}) {
                    for (int ls = std::max(-32, base_ls - 2); ls <= std::min(31, base_ls + 2); ++ls) {
                        const float sse = eval_subblock_lut<16>(x, 16u, d * static_cast<float>(ls), lut, nullptr);
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_bit = bit;
                            best_ls = ls;
                        }
                    }
                }
            }
            const uint32_t u6 = static_cast<uint32_t>(best_ls + 32);
            if (h == 0u) {
                scales_l[ib] |= static_cast<uint8_t>(u6 & 0x0Fu);
                scales_h[ib >> 1u] |= static_cast<uint8_t>(((u6 >> 4u) & 3u) << (4u * (ib & 1u)));
            } else {
                scales_l[ib] |= static_cast<uint8_t>((u6 & 0x0Fu) << 4u);
                scales_h[ib >> 1u] |= static_cast<uint8_t>(((u6 >> 4u) & 3u) << (4u * (ib & 1u) + 2u));
            }
            if (best_bit) extra |= static_cast<uint16_t>(1u << sub);

            uint8_t q[16];
            eval_subblock_lut<16>(x, 16u, d * static_cast<float>(best_ls), iq_tables::kValuesIq4K + best_bit * 16u, q);
            for (uint32_t j = 0; j < 16u; ++j) {
                qs[ib * 16u + j] |= static_cast<uint8_t>((h == 0u) ? (q[j] & 0x0Fu) : ((q[j] & 0x0Fu) << 4u));
            }
        }
    }
    write_le16(dst + 2u, extra);
}

// ---------------------------------------------------------------------------
// IQ4_KS (wire ID 48, 256/140 B) — float32 d!
// ---------------------------------------------------------------------------
void encode_iq4_ks_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 140u);
    float ideal_dl[8]{};
    uint8_t ideal_bit[8]{};
    float max_abs_dl = 0.0f;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        optimize_continuous_dl<16>(src + ib * 32u, 32u, iq_tables::kValuesIq4K, ideal_dl[ib], ideal_bit[ib]);
        max_abs_dl = std::max(max_abs_dl, std::fabs(ideal_dl[ib]));
    }
    if (max_abs_dl == 0.0f) return;
    const float d = max_abs_dl / 127.0f;
    write_le32(dst, std::bit_cast<uint32_t>(d));

    uint8_t* scales = dst + 4u;
    uint8_t* qs = dst + 12u;

    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const float* x = src + ib * 32u;
        uint8_t best_bit = 0u;
        int best_ls = 1;
        float best_sse = std::numeric_limits<float>::infinity();
        const int est_raw = static_cast<int>(std::lrintf(ideal_dl[ib] / d));
        auto clamp_odd = [](int v) -> int {
            v = std::clamp(v, -127, 127);
            if ((v & 1) == 0) v = (v >= 0) ? std::max(-127, v - 1) : std::min(127, v + 1);
            return v;
        };
        const int est_ls = clamp_odd(est_raw);
        const int alt_ls = clamp_odd(-est_raw);
        for (uint8_t bit = 0; bit < 2u; ++bit) {
            const int8_t* lut = iq_tables::kValuesIq4K + bit * 16u;
            for (int base_ls : {est_ls, alt_ls}) {
                for (int off = -4; off <= 4; off += 2) {
                    const int ls = std::clamp(base_ls + off, -127, 127);
                    const float sse = eval_subblock_lut<16>(x, 32u, d * static_cast<float>(ls), lut, nullptr);
                    if (sse < best_sse) {
                        best_sse = sse;
                        best_bit = bit;
                        best_ls = ls;
                    }
                }
            }
        }
        // best_ls is odd in [-127, 127] => (best_ls + 127) is even in [0, 254]
        scales[ib] = static_cast<uint8_t>((best_ls + 127) | best_bit);
        uint8_t q[32];
        eval_subblock_lut<16>(x, 32u, d * static_cast<float>(best_ls), iq_tables::kValuesIq4K + best_bit * 16u, q);
        for (uint32_t j = 0; j < 16u; ++j) {
            qs[ib * 16u + j] = static_cast<uint8_t>((q[j] & 0x0Fu) | ((q[j + 16u] & 0x0Fu) << 4u));
        }
    }
}

// ---------------------------------------------------------------------------
// IQ5_K (wire ID 46, 256/176 B)
// ---------------------------------------------------------------------------
void encode_iq5_k_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 176u);
    float ideal_dl[16]{};
    uint8_t ideal_bit[16]{};
    float max_abs_dl = 0.0f;
    for (uint32_t ib = 0; ib < 16u; ++ib) {
        optimize_continuous_dl<32>(src + ib * 16u, 16u, iq_tables::kValuesIq5Nl, ideal_dl[ib], ideal_bit[ib]);
        max_abs_dl = std::max(max_abs_dl, std::fabs(ideal_dl[ib]));
    }
    if (max_abs_dl == 0.0f) return;
    const uint16_t df16 = safe_f32_to_f16(max_abs_dl / 31.0f);
    const float d = f16_to_f32(df16);
    if (d == 0.0f) return;
    write_le16(dst, df16);

    uint16_t extra = 0u;
    uint8_t* scales_h = dst + 4u;
    uint8_t* scales_l = dst + 8u;
    uint8_t* qs = dst + 16u;
    uint8_t* qh = dst + 144u;

    for (uint32_t ib64 = 0; ib64 < 4u; ++ib64) {
        const uint32_t shift = 2u * ib64;
        uint8_t* qs_ptr = qs + 32u * ib64;
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t sub = 4u * ib64 + k;
            const float* x = src + sub * 16u;
            uint8_t best_bit = 0u;
            int best_ls = 0;
            float best_sse = std::numeric_limits<float>::infinity();
            const int est_ls = std::clamp(static_cast<int>(std::lrintf(ideal_dl[sub] / d)), -32, 31);
            const int alt_ls = std::clamp(-est_ls, -32, 31);
            for (uint8_t bit = 0; bit < 2u; ++bit) {
                const int8_t* lut = iq_tables::kValuesIq5Nl + bit * 32u;
                for (int base_ls : {est_ls, alt_ls}) {
                    for (int ls = std::max(-32, base_ls - 2); ls <= std::min(31, base_ls + 2); ++ls) {
                        const float sse = eval_subblock_lut<32>(x, 16u, d * static_cast<float>(ls), lut, nullptr);
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_bit = bit;
                            best_ls = ls;
                        }
                    }
                }
            }
            const uint32_t u6 = static_cast<uint32_t>(best_ls + 32);
            if (k == 0u) {
                scales_l[2u * ib64] |= static_cast<uint8_t>(u6 & 0x0Fu);
                scales_h[ib64] |= static_cast<uint8_t>(((u6 >> 4u) & 3u) << 0u);
            } else if (k == 1u) {
                scales_l[2u * ib64] |= static_cast<uint8_t>((u6 & 0x0Fu) << 4u);
                scales_h[ib64] |= static_cast<uint8_t>(((u6 >> 4u) & 3u) << 2u);
            } else if (k == 2u) {
                scales_l[2u * ib64 + 1u] |= static_cast<uint8_t>(u6 & 0x0Fu);
                scales_h[ib64] |= static_cast<uint8_t>(((u6 >> 4u) & 3u) << 4u);
            } else {
                scales_l[2u * ib64 + 1u] |= static_cast<uint8_t>((u6 & 0x0Fu) << 4u);
                scales_h[ib64] |= static_cast<uint8_t>(((u6 >> 4u) & 3u) << 6u);
            }
            if (best_bit) extra |= static_cast<uint16_t>(1u << sub);

            uint8_t q[16];
            eval_subblock_lut<32>(x, 16u, d * static_cast<float>(best_ls), iq_tables::kValuesIq5Nl + best_bit * 32u, q);
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t qv = q[j] & 0x1Fu;
                const uint32_t col = (k & 1u) ? (j + 16u) : j;
                if (k < 2u) {
                    qs_ptr[col] |= static_cast<uint8_t>(qv & 0x0Fu);
                    if (qv & 0x10u) qh[col] |= static_cast<uint8_t>(1u << shift);
                } else {
                    qs_ptr[col] |= static_cast<uint8_t>((qv & 0x0Fu) << 4u);
                    if (qv & 0x10u) qh[col] |= static_cast<uint8_t>(2u << shift);
                }
            }
        }
    }
    write_le16(dst + 2u, extra);
}

// ---------------------------------------------------------------------------
// IQ6_K (wire ID 47, 256/212 B)
// ---------------------------------------------------------------------------
void encode_iq6_k_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 212u);
    float ideal_dl[16]{};
    uint8_t ideal_bit[16]{};
    float max_abs_dl = 0.0f;
    for (uint32_t ib = 0; ib < 16u; ++ib) {
        optimize_continuous_dl<64>(src + ib * 16u, 16u, iq_tables::kValuesIq6Nl, ideal_dl[ib], ideal_bit[ib]);
        max_abs_dl = std::max(max_abs_dl, std::fabs(ideal_dl[ib]));
    }
    if (max_abs_dl == 0.0f) return;
    const uint16_t df16 = safe_f32_to_f16(max_abs_dl / 127.0f);
    const float d = f16_to_f32(df16);
    if (d == 0.0f) return;
    write_le16(dst, df16);

    uint16_t extra = 0u;
    auto* scales = reinterpret_cast<int8_t*>(dst + 4u);
    uint8_t* qs = dst + 20u;
    uint8_t* qh = dst + 148u;

    for (uint32_t ib64 = 0; ib64 < 4u; ++ib64) {
        uint8_t* qh_ptr = qh + 32u * (ib64 >> 1u);
        const uint32_t shift = 4u * (ib64 & 1u);
        uint8_t* qs_ptr = qs + 32u * ib64;
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t sub = 4u * ib64 + k;
            const float* x = src + sub * 16u;
            uint8_t best_bit = 0u;
            int best_sc = 0;
            float best_sse = std::numeric_limits<float>::infinity();
            const int est_sc = std::clamp(static_cast<int>(std::lrintf(ideal_dl[sub] / d)), -127, 127);
            const int alt_sc = std::clamp(-est_sc, -127, 127);
            for (uint8_t bit = 0; bit < 2u; ++bit) {
                const int8_t* lut = iq_tables::kValuesIq6Nl + bit * 64u;
                for (int base_sc : {est_sc, alt_sc}) {
                    for (int sc = std::max(-127, base_sc - 2); sc <= std::min(127, base_sc + 2); ++sc) {
                        const float sse = eval_subblock_lut<64>(x, 16u, d * static_cast<float>(sc), lut, nullptr);
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_bit = bit;
                            best_sc = sc;
                        }
                    }
                }
            }
            scales[sub] = static_cast<int8_t>(best_sc);
            if (best_bit) extra |= static_cast<uint16_t>(1u << sub);

            uint8_t q[16];
            eval_subblock_lut<64>(x, 16u, d * static_cast<float>(best_sc), iq_tables::kValuesIq6Nl + best_bit * 64u, q);
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t qv = q[j] & 0x3Fu;
                const uint32_t col = (k & 1u) ? (j + 16u) : j;
                if (k < 2u) {
                    qs_ptr[col] |= static_cast<uint8_t>(qv & 0x0Fu);
                    qh_ptr[col] |= static_cast<uint8_t>((qv >> 4u) << shift);
                } else {
                    qs_ptr[col] |= static_cast<uint8_t>((qv & 0x0Fu) << 4u);
                    qh_ptr[col] |= static_cast<uint8_t>((qv >> 4u) << (shift + 2u));
                }
            }
        }
    }
    write_le16(dst + 2u, extra);
}

// ---------------------------------------------------------------------------
// IQ2_M (wire ID 50, 256/86 B): f16 d + qs_lo[32] + signs[32] + qh[8] + sc6[12]
// Uses kGridIq2S[1024] (8 unsigned byte magnitudes per entry).
// Fast pre-normalized cosine table for rapid vector search!
// ---------------------------------------------------------------------------
struct Iq2sFastTable {
    std::array<float, 1024> norm2{};
    std::array<float, 1024> inv_norm{};
    std::array<std::array<float, 8>, 1024> g{};
    Iq2sFastTable() {
        for (uint32_t idx = 0; idx < 1024u; ++idx) {
            const uint64_t w = iq_tables::kGridIq2S[idx];
            float n2 = 0.0f;
            for (uint32_t j = 0; j < 8u; ++j) {
                const float v = static_cast<float>((w >> (8u * j)) & 0xFFu);
                g[idx][j] = v;
                n2 += v * v;
            }
            norm2[idx] = n2;
            inv_norm[idx] = (n2 > 0.0f) ? (1.0f / std::sqrt(n2)) : 0.0f;
        }
    }
};

const Iq2sFastTable& iq2s_fast() {
    static const Iq2sFastTable t;
    return t;
}

inline void pack_u6_16(const uint8_t sc[16], uint8_t out[12]) noexcept {
    // Exact inverse of unpack_u6_16 in quant_repack.cpp:
    //   words[0]: sc[0..3]   -> w0 lo nibbles, w2 bits 0..1
    //   words[1]: sc[4..7]   -> w1 lo nibbles, w2 bits 2..3
    //   words[2]: sc[8..11]  -> w0 hi nibbles, w2 bits 4..5
    //   words[3]: sc[12..15] -> w1 hi nibbles, w2 bits 6..7
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t sh = 8u * i;
        w0 |= (static_cast<uint32_t>(sc[0u + i]) & 0x0Fu) << sh;
        w2 |= ((static_cast<uint32_t>(sc[0u + i]) >> 4u) & 3u) << sh;
        w1 |= (static_cast<uint32_t>(sc[4u + i]) & 0x0Fu) << sh;
        w2 |= ((static_cast<uint32_t>(sc[4u + i]) >> 4u) & 3u) << (sh + 2u);
        w0 |= (static_cast<uint32_t>(sc[8u + i]) & 0x0Fu) << (sh + 4u);
        w2 |= ((static_cast<uint32_t>(sc[8u + i]) >> 4u) & 3u) << (sh + 4u);
        w1 |= (static_cast<uint32_t>(sc[12u + i]) & 0x0Fu) << (sh + 4u);
        w2 |= ((static_cast<uint32_t>(sc[12u + i]) >> 4u) & 3u) << (sh + 6u);
    }
    write_le32(out + 0u, w0);
    write_le32(out + 4u, w1);
    write_le32(out + 8u, w2);
}

void encode_iq2_m_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 86u);
    const auto& tbl = iq2s_fast();

    float abs_w[32][8];
    uint8_t signs[32]{};
    uint32_t best_idx[32]{};
    float best_dot[32]{};
    float best_n2[32]{};

    // Pass 1: find best scale-invariant direction for each 8-element vector
    // max (a·g)/||g|| using stride-1 scan over 1024 entries (auto-vectorizes with -O3)
    float sub_db[16]{};
    float max_db = 0.0f;
    for (uint32_t sb = 0; sb < 16u; ++sb) {
        double sum_dot = 0.0, sum_n2 = 0.0;
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t vi = sb * 2u + h;
            const float* w = src + vi * 8u;
            uint8_t sm = 0u;
            float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
            for (uint32_t j = 0; j < 8u; ++j) {
                if (w[j] < 0.0f) sm |= static_cast<uint8_t>(1u << j);
                abs_w[vi][j] = std::fabs(w[j]);
            }
            signs[vi] = sm;
            a0=abs_w[vi][0]; a1=abs_w[vi][1]; a2=abs_w[vi][2]; a3=abs_w[vi][3];
            a4=abs_w[vi][4]; a5=abs_w[vi][5]; a6=abs_w[vi][6]; a7=abs_w[vi][7];

            float bscore = -1.0f;
            float bdot = 0.0f;
            uint32_t bi = 0u;
            for (uint32_t idx = 0; idx < 1024u; ++idx) {
                const auto& gv = tbl.g[idx];
                const float dot = a0*gv[0] + a1*gv[1] + a2*gv[2] + a3*gv[3] +
                                  a4*gv[4] + a5*gv[5] + a6*gv[6] + a7*gv[7];
                const float score = dot * tbl.inv_norm[idx];
                if (score > bscore) {
                    bscore = score;
                    bdot = dot;
                    bi = idx;
                }
            }
            best_idx[vi] = bi;
            best_dot[vi] = bdot;
            best_n2[vi] = tbl.norm2[bi];
            sum_dot += static_cast<double>(bdot);
            sum_n2 += static_cast<double>(tbl.norm2[bi]);
        }
        sub_db[sb] = (sum_n2 > 0.0) ? static_cast<float>(sum_dot / sum_n2) : 0.0f;
        max_db = std::max(max_db, sub_db[sb]);
    }
    if (max_db == 0.0f) return;

    // db = d * (0.5 + sc6) * 0.125, max sc6 = 63 => max factor = 63.5 * 0.125 = 7.9375
    const uint16_t df16 = safe_f32_to_f16(max_db / (63.5f * 0.125f));
    const float d = f16_to_f32(df16);
    if (d == 0.0f) return;
    write_le16(dst, df16);

    uint8_t sc6[16]{};
    for (uint32_t sb = 0; sb < 16u; ++sb) {
        const float ideal_sc = (sub_db[sb] / (d * 0.125f)) - 0.5f;
        sc6[sb] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrintf(ideal_sc)), 0, 63));
    }

    uint8_t* qs_lo = dst + 2u;
    uint8_t* signs_base = dst + 34u;
    uint8_t* qh = dst + 66u;
    pack_u6_16(sc6, dst + 74u);

    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t vi = ib32 * 4u + l;
            const uint32_t idx = best_idx[vi];
            qs_lo[vi] = static_cast<uint8_t>(idx & 0xFFu);
            signs_base[vi] = signs[vi];
            qh[ib32] |= static_cast<uint8_t>(((idx >> 8u) & 3u) << (2u * l));
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------
bool should_quantize_tensor(const RawTensor& t) {
    return t.dims.size() == 2 && t.name.rfind("blk.", 0) == 0 && t.name.ends_with(".weight");
}

void encode_row(GgufQuantType target, const float* row_f32, uint32_t cols, uint8_t* dst) {
    switch (target) {
        case GgufQuantType::FP8: {
            const auto& ft = fp8_tables();
            for (uint32_t c = 0; c < cols; ++c) dst[c] = ft.encode(row_f32[c]);
            break;
        }
        case GgufQuantType::NVFP4: {
            for (uint32_t b = 0; b < cols / 64u; ++b)
                encode_nvfp4_block(row_f32 + b * 64u, dst + b * 36u);
            break;
        }
        case GgufQuantType::Q2_0: {
            for (uint32_t b = 0; b < cols / 64u; ++b)
                encode_q2_0_block(row_f32 + b * 64u, dst + b * 18u);
            break;
        }
        case GgufQuantType::IQ2_M: {
            for (uint32_t b = 0; b < cols / 256u; ++b)
                encode_iq2_m_block(row_f32 + b * 256u, dst + b * 86u);
            break;
        }
        case GgufQuantType::IQ3_K: {
            for (uint32_t b = 0; b < cols / 256u; ++b)
                encode_iq3_k_block(row_f32 + b * 256u, dst + b * 110u);
            break;
        }
        case GgufQuantType::IQ3_KS:
        case GgufQuantType::IQ3_XS: {
            for (uint32_t b = 0; b < cols / 256u; ++b)
                encode_iq3_ks_block(row_f32 + b * 256u, dst + b * 104u);
            break;
        }
        case GgufQuantType::IQ4_K: {
            for (uint32_t b = 0; b < cols / 256u; ++b)
                encode_iq4_k_block(row_f32 + b * 256u, dst + b * 144u);
            break;
        }
        case GgufQuantType::IQ4_KS: {
            for (uint32_t b = 0; b < cols / 256u; ++b)
                encode_iq4_ks_block(row_f32 + b * 256u, dst + b * 140u);
            break;
        }
        case GgufQuantType::IQ5_K: {
            for (uint32_t b = 0; b < cols / 256u; ++b)
                encode_iq5_k_block(row_f32 + b * 256u, dst + b * 176u);
            break;
        }
        case GgufQuantType::IQ6_K: {
            for (uint32_t b = 0; b < cols / 256u; ++b)
                encode_iq6_k_block(row_f32 + b * 256u, dst + b * 212u);
            break;
        }
        default:
            throw std::runtime_error("Unsupported target quant in valinor-slice-quantize");
    }
}

void write_gguf_header(std::vector<uint8_t>& buf, const RawGguf& g, const std::vector<RawTensor>& dst_tensors) {
    append_u32(buf, kGgufMagic);
    append_u32(buf, g.version);
    append_u64(buf, dst_tensors.size());
    append_u64(buf, g.kvs.size());
    for (const auto& kv : g.kvs) {
        append_str(buf, kv.key);
        append_u32(buf, kv.vtype);
        buf.insert(buf.end(), kv.raw_val.begin(), kv.raw_val.end());
    }
    for (const auto& t : dst_tensors) {
        append_str(buf, t.name);
        append_u32(buf, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) append_u64(buf, d);
        append_u32(buf, t.qtype);
        append_u64(buf, t.offset);
    }
    const size_t padded = static_cast<size_t>(align_up(buf.size(), g.alignment));
    buf.resize(padded, 0u);
}

float min_cosine_floor(GgufQuantType t) {
    switch (t) {
        case GgufQuantType::FP8:    return 0.995f;
        case GgufQuantType::IQ6_K:  return 0.995f;
        case GgufQuantType::IQ5_K:  return 0.990f;
        case GgufQuantType::IQ4_K:  return 0.980f;
        case GgufQuantType::IQ4_KS: return 0.980f;
        case GgufQuantType::NVFP4:  return 0.970f;
        case GgufQuantType::IQ3_K:  return 0.940f;
        case GgufQuantType::IQ3_KS: return 0.940f;
        case GgufQuantType::IQ3_XS: return 0.940f;
        case GgufQuantType::IQ2_M:  return 0.850f;
        case GgufQuantType::Q2_0:   return 0.800f;
        default: return 0.800f;
    }
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  valinor-slice-quantize -i <src_bf16.gguf> -o <dst.gguf> -t <QUANT> "
              << "[--outer-from <q4k_ref.gguf>] [--threads N]\n"
              << "Supported -t quants: FP8, NVFP4, Q2_0, IQ2_M, IQ3_XS, IQ3_K, IQ3_KS, IQ4_K, IQ4_KS, IQ5_K, IQ6_K\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string in_path, out_path, qname, outer_from;
        unsigned nthreads = std::max(1u, std::thread::hardware_concurrency());
        for (int i = 1; i < argc; ++i) {
            const std::string_view a(argv[i]);
            if (a == "-i" && i + 1 < argc) in_path = argv[++i];
            else if (a == "-o" && i + 1 < argc) out_path = argv[++i];
            else if (a == "-t" && i + 1 < argc) qname = argv[++i];
            else if (a == "--outer-from" && i + 1 < argc) outer_from = argv[++i];
            else if (a == "--threads" && i + 1 < argc) nthreads = static_cast<unsigned>(std::max(1, std::atoi(argv[++i])));
            else if (a == "-h" || a == "--help") { print_usage(); return 0; }
            else { std::cerr << "Unknown arg: " << a << "\n"; print_usage(); return 2; }
        }
        if (in_path.empty() || out_path.empty() || qname.empty()) {
            print_usage();
            return 2;
        }

        const GgufQuantType target = valinor::core::parse_quant_type_name(qname);
        const QuantId target_qid = quant_id_from_gguf(target);
        if (target == GgufQuantType::Unknown || target_qid == QuantId::Unknown) {
            std::cerr << "Unknown quant name: " << qname << "\n";
            return 2;
        }
        const auto tinfo = valinor::core::get_quant_type_info(target);
        std::printf("[slice-quantize] target=%s (wire_id=%u, block=%u/%u B) threads=%u\n",
                    std::string(tinfo.name).c_str(),
                    static_cast<unsigned>(target),
                    tinfo.block_size, tinfo.block_bytes, nthreads);
        std::fflush(stdout);

        const auto t0 = std::chrono::steady_clock::now();
        RawGguf src = parse_raw_gguf(in_path);
        RawGguf outer;
        bool has_outer = !outer_from.empty();
        if (has_outer) outer = parse_raw_gguf(outer_from);

        // Build destination tensor table
        std::vector<RawTensor> dst_tensors;
        dst_tensors.reserve(src.tensors.size());
        uint64_t cur_off = 0;
        for (const auto& st : src.tensors) {
            RawTensor dt = st;
            if (should_quantize_tensor(st)) {
                dt.qtype = static_cast<uint32_t>(target);
            } else if (has_outer && (st.name == "token_embd.weight" || st.name == "output.weight")) {
                auto it = outer.tensor_map.find(st.name);
                if (it != outer.tensor_map.end()) {
                    dt.qtype = outer.tensors[it->second].qtype;
                }
            }
            cur_off = align_up(cur_off, src.alignment);
            dt.offset = cur_off;
            cur_off += tensor_nbytes(dt);
            dst_tensors.push_back(std::move(dt));
        }

        // Update general.name KV metadata
        for (auto& kv : src.kvs) {
            if (kv.key == "general.name" && kv.vtype == 8) {
                const std::string new_name = "Muse-Glimmer-1.5-30B-2L-Slice-" + std::string(tinfo.name);
                kv.raw_val.clear();
                append_str(kv.raw_val, new_name);
            }
        }

        std::vector<uint8_t> hdr_bytes;
        write_gguf_header(hdr_bytes, src, dst_tensors);

        fs::path tmp_path = fs::path(out_path).concat(".part");
        std::ifstream ifs(in_path, std::ios::binary);
        std::ifstream ofs_outer;
        if (has_outer) ofs_outer.open(outer_from, std::ios::binary);
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Cannot open output " + tmp_path.string());
        ofs.write(reinterpret_cast<const char*>(hdr_bytes.data()), static_cast<std::streamsize>(hdr_bytes.size()));

        float global_min_cos = 1.0f;
        float global_max_abs_err = 0.0f;
        const float cos_floor = min_cosine_floor(target);

        for (size_t ti = 0; ti < src.tensors.size(); ++ti) {
            const auto& st = src.tensors[ti];
            const auto& dt = dst_tensors[ti];
            ofs.seekp(static_cast<std::streamoff>(hdr_bytes.size() + dt.offset));

            if (should_quantize_tensor(st)) {
                const uint32_t cols = static_cast<uint32_t>(st.dims[0]);
                const uint32_t rows = static_cast<uint32_t>(st.dims[1]);
                const uint64_t src_bytes = tensor_nbytes(st);
                const uint64_t dst_bytes = tensor_nbytes(dt);
                const uint32_t dst_row_bytes = static_cast<uint32_t>(dst_bytes / rows);

                std::vector<uint8_t> src_buf(static_cast<size_t>(src_bytes));
                ifs.seekg(static_cast<std::streamoff>(src.data_offset + st.offset));
                if (!ifs.read(reinterpret_cast<char*>(src_buf.data()), static_cast<std::streamsize>(src_bytes))) {
                    throw std::runtime_error("Short read on " + st.name);
                }
                if (st.qtype != static_cast<uint32_t>(GgufQuantType::BF16) &&
                    st.qtype != static_cast<uint32_t>(GgufQuantType::F32) &&
                    st.qtype != static_cast<uint32_t>(GgufQuantType::F16)) {
                    throw std::runtime_error("Expected BF16/F16/F32 source for " + st.name);
                }

                std::vector<uint8_t> dst_buf(static_cast<size_t>(dst_bytes));
                std::atomic<uint32_t> next_row{0u};
                std::atomic<bool> failed{false};
                std::string fail_msg;

                // Track round-trip cosine similarity across ALL rows
                std::vector<double> t_dot(nthreads, 0.0), t_na(nthreads, 0.0), t_nb(nthreads, 0.0);
                std::vector<float> t_maxerr(nthreads, 0.0f);

                std::vector<std::thread> workers;
                workers.reserve(nthreads);
                for (unsigned wi = 0; wi < nthreads; ++wi) {
                    workers.emplace_back([&, wi] {
                        std::vector<float> row_in(cols);
                        std::vector<float> row_dq(cols);
                        double ldot = 0.0, lna = 0.0, lnb = 0.0;
                        float lmax = 0.0f;
                        while (!failed.load(std::memory_order_relaxed)) {
                            const uint32_t r = next_row.fetch_add(1u, std::memory_order_relaxed);
                            if (r >= rows) break;
                            if (st.qtype == static_cast<uint32_t>(GgufQuantType::BF16)) {
                                const uint8_t* rp = src_buf.data() + static_cast<size_t>(r) * cols * 2u;
                                for (uint32_t c = 0; c < cols; ++c) row_in[c] = bf16_to_f32(read_le16(rp + c * 2u));
                            } else if (st.qtype == static_cast<uint32_t>(GgufQuantType::F16)) {
                                const uint8_t* rp = src_buf.data() + static_cast<size_t>(r) * cols * 2u;
                                for (uint32_t c = 0; c < cols; ++c) row_in[c] = f16_to_f32(read_le16(rp + c * 2u));
                            } else {
                                const uint8_t* rp = src_buf.data() + static_cast<size_t>(r) * cols * 4u;
                                std::memcpy(row_in.data(), rp, static_cast<size_t>(cols) * 4u);
                            }

                            uint8_t* out_p = dst_buf.data() + static_cast<size_t>(r) * dst_row_bytes;
                            encode_row(target, row_in.data(), cols, out_p);

                            // Immediate in-process round-trip verification via canonical engine decoder
                            auto status = dequantize_gguf_row_f32(
                                target_qid,
                                std::span<const uint8_t>(out_p, dst_row_bytes),
                                cols,
                                std::span<float>(row_dq.data(), cols));
                            if (!status.ok()) {
                                fail_msg = status.message;
                                failed.store(true);
                                break;
                            }
                            for (uint32_t c = 0; c < cols; ++c) {
                                const float a = row_in[c];
                                const float b = row_dq[c];
                                if (!std::isfinite(b)) {
                                    fail_msg = "Non-finite round-trip value in " + st.name + " row " + std::to_string(r);
                                    failed.store(true);
                                    break;
                                }
                                ldot += static_cast<double>(a) * static_cast<double>(b);
                                lna += static_cast<double>(a) * static_cast<double>(a);
                                lnb += static_cast<double>(b) * static_cast<double>(b);
                                const float err = std::fabs(a - b);
                                if (err > lmax) lmax = err;
                            }
                        }
                        t_dot[wi] = ldot;
                        t_na[wi] = lna;
                        t_nb[wi] = lnb;
                        t_maxerr[wi] = lmax;
                    });
                }
                for (auto& w : workers) w.join();
                if (failed.load()) throw std::runtime_error(fail_msg);

                double dot = 0.0, na = 0.0, nb = 0.0;
                float maxerr = 0.0f;
                for (unsigned wi = 0; wi < nthreads; ++wi) {
                    dot += t_dot[wi];
                    na += t_na[wi];
                    nb += t_nb[wi];
                    maxerr = std::max(maxerr, t_maxerr[wi]);
                }
                const float cos = (na > 0.0 && nb > 0.0)
                    ? static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)))
                    : 0.0f;
                global_min_cos = std::min(global_min_cos, cos);
                global_max_abs_err = std::max(global_max_abs_err, maxerr);
                std::printf("  %-32s [%5u x %5u] cos=%.6f max_err=%.6f\n",
                            st.name.c_str(), cols, rows, cos, maxerr);
                std::fflush(stdout);
                if (cos < cos_floor) {
                    throw std::runtime_error("Cosine " + std::to_string(cos) + " below floor " +
                                             std::to_string(cos_floor) + " on " + st.name);
                }
                ofs.write(reinterpret_cast<const char*>(dst_buf.data()), static_cast<std::streamsize>(dst_bytes));
            } else if (has_outer && (st.name == "token_embd.weight" || st.name == "output.weight")) {
                const auto& ot = outer.tensors[outer.tensor_map.at(st.name)];
                const uint64_t nb = tensor_nbytes(ot);
                std::vector<uint8_t> buf(16u * 1024u * 1024u);
                ofs_outer.seekg(static_cast<std::streamoff>(outer.data_offset + ot.offset));
                uint64_t rem = nb;
                while (rem > 0) {
                    const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
                    if (!ofs_outer.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(take))) {
                        throw std::runtime_error("Short read on outer " + ot.name);
                    }
                    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(take));
                    rem -= take;
                }
            } else {
                const uint64_t nb = tensor_nbytes(st);
                std::vector<uint8_t> buf(std::min<uint64_t>(nb, 16u * 1024u * 1024u));
                ifs.seekg(static_cast<std::streamoff>(src.data_offset + st.offset));
                uint64_t rem = nb;
                while (rem > 0) {
                    const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
                    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(take))) {
                        throw std::runtime_error("Short read on copy " + st.name);
                    }
                    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(take));
                    rem -= take;
                }
            }
        }
        ofs.close();
        if (!ofs) throw std::runtime_error("Write failure on " + tmp_path.string());
        fs::rename(tmp_path, out_path);

        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[slice-quantize] DONE %s min_cos=%.6f max_err=%.6f elapsed=%.2fs\n",
                    out_path.c_str(), global_min_cos, global_max_abs_err, secs);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[slice-quantize] ERROR: " << e.what() << "\n";
        return 1;
    }
}
