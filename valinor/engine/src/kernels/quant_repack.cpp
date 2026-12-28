#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace valinor::engine::kernels {

namespace {

[[nodiscard]] inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

[[nodiscard]] inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

// Public GGUF Q4_K / Q5_K 6-bit scale & min unpacking (8 sub-blocks of 32 elems).
inline void unpack_k4_scales_mins(
    const uint8_t scales[12],
    uint8_t out_sc[8],
    uint8_t out_m[8]) noexcept {
    for (int j = 0; j < 4; ++j) {
        out_sc[j] = static_cast<uint8_t>(scales[j] & 63u);
        out_m[j]  = static_cast<uint8_t>(scales[j + 4] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        out_sc[j] = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        out_m[j]  = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

void dequant_q4k_block(const uint8_t* blk, float* dst) noexcept {
    const float d    = f16_to_f32(read_le16(blk));
    const float dmin = f16_to_f32(read_le16(blk + 2));
    uint8_t sc[8];
    uint8_t m[8];
    unpack_k4_scales_mins(blk + 4, sc, m);
    const uint8_t* qs = blk + 16;

    for (int g = 0; g < 4; ++g) {
        const float d1 = d * static_cast<float>(sc[2 * g]);
        const float m1 = dmin * static_cast<float>(m[2 * g]);
        const float d2 = d * static_cast<float>(sc[2 * g + 1]);
        const float m2 = dmin * static_cast<float>(m[2 * g + 1]);
        const uint8_t* qg = qs + 32 * g;
        float* out_lo = dst + 64 * g;
        float* out_hi = out_lo + 32;
        for (int l = 0; l < 32; ++l) {
            out_lo[l] = std::fma(d1, static_cast<float>(qg[l] & 0x0Fu), -m1);
            out_hi[l] = std::fma(d2, static_cast<float>(qg[l] >> 4), -m2);
        }
    }
}

void dequant_q5k_block(const uint8_t* blk, float* dst) noexcept {
    const float d    = f16_to_f32(read_le16(blk));
    const float dmin = f16_to_f32(read_le16(blk + 2));
    uint8_t sc[8];
    uint8_t m[8];
    unpack_k4_scales_mins(blk + 4, sc, m);
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;

    for (int g = 0; g < 4; ++g) {
        const float d1 = d * static_cast<float>(sc[2 * g]);
        const float m1 = dmin * static_cast<float>(m[2 * g]);
        const float d2 = d * static_cast<float>(sc[2 * g + 1]);
        const float m2 = dmin * static_cast<float>(m[2 * g + 1]);
        const uint8_t bit_lo = static_cast<uint8_t>(1u << (2 * g));
        const uint8_t bit_hi = static_cast<uint8_t>(1u << (2 * g + 1));
        const uint8_t* qg = qs + 32 * g;
        float* out_lo = dst + 64 * g;
        float* out_hi = out_lo + 32;
        for (int l = 0; l < 32; ++l) {
            const uint32_t q1 = (qg[l] & 0x0Fu) + ((qh[l] & bit_lo) ? 16u : 0u);
            const uint32_t q2 = (qg[l] >> 4) + ((qh[l] & bit_hi) ? 16u : 0u);
            out_lo[l] = std::fma(d1, static_cast<float>(q1), -m1);
            out_hi[l] = std::fma(d2, static_cast<float>(q2), -m2);
        }
    }
}

void dequant_q6k_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* ql     = blk;
    const uint8_t* qh     = blk + 128;
    const auto*    scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float    d      = f16_to_f32(read_le16(blk + 208));

    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql_p = ql + 64 * h;
        const uint8_t* qh_p = qh + 32 * h;
        const int8_t*  sc_p = scales + 8 * h;
        float*         out  = dst + 128 * h;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql_p[l] & 0x0Fu) | (((qh_p[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql_p[l + 32] & 0x0Fu) | (((qh_p[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3u) << 4)) - 32;
            out[l + 0]  = d * static_cast<float>(sc_p[is + 0]) * static_cast<float>(q1);
            out[l + 32] = d * static_cast<float>(sc_p[is + 2]) * static_cast<float>(q2);
            out[l + 64] = d * static_cast<float>(sc_p[is + 4]) * static_cast<float>(q3);
            out[l + 96] = d * static_cast<float>(sc_p[is + 6]) * static_cast<float>(q4);
        }
    }
}

// Doubled OCP E2M1 FP4 LUT shared by MXFP4 and NVFP4.
// Exact E2M1 = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6};
// paired with half-scale (e8m0_to_f32_half / ue4m3_to_f32_half) for exact FP32 reconstruction.
inline constexpr int8_t kFp4E2M1Doubled[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// Public GGUF Q3_K 12-byte packed 6-bit scale unpacking (16 signed scales in [-32, 31]).
inline void unpack_q3k_scales(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
    const uint32_t w0 = read_le32(scales + 0u);
    const uint32_t w1 = read_le32(scales + 4u);
    const uint32_t w2 = read_le32(scales + 8u);
    const uint32_t words[4] = {
        (w0 & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4u),
        (w1 & 0x0F0F0F0Fu) | (((w2 >> 2u) & 0x03030303u) << 4u),
        ((w0 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 4u) & 0x03030303u) << 4u),
        ((w1 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 6u) & 0x03030303u) << 4u),
    };
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t u6 = (words[i >> 2u] >> ((i & 3u) * 8u)) & 0x3Fu;
        out_sc[i] = static_cast<int8_t>(static_cast<int32_t>(u6) - 32);
    }
}

void dequant_q2k_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* scales = blk;
    const uint8_t* qs     = blk + 16u;
    const float    d      = f16_to_f32(read_le16(blk + 80u));
    const float    dmin   = f16_to_f32(read_le16(blk + 82u));

    for (uint32_t h = 0; h < 2u; ++h) {
        const uint8_t* q_half = qs + 32u * h;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t sb    = h * 4u + g;
            const uint32_t shift = g * 2u;
            const float    ds0   = d * static_cast<float>(scales[2u * sb] & 0x0Fu);
            const float    dm0   = dmin * static_cast<float>(scales[2u * sb] >> 4u);
            const float    ds1   = d * static_cast<float>(scales[2u * sb + 1u] & 0x0Fu);
            const float    dm1   = dmin * static_cast<float>(scales[2u * sb + 1u] >> 4u);
            float*         out   = dst + sb * 32u;
            for (uint32_t l = 0; l < 16u; ++l) {
                const uint32_t q0 = (q_half[l] >> shift) & 3u;
                const uint32_t q1 = (q_half[16u + l] >> shift) & 3u;
                out[l]       = std::fma(ds0, static_cast<float>(q0), -dm0);
                out[16u + l] = std::fma(ds1, static_cast<float>(q1), -dm1);
            }
        }
    }
}

void dequant_q3k_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* hmask = blk;
    const uint8_t* qs    = blk + 32u;
    int8_t         sc[16];
    unpack_q3k_scales(blk + 96u, sc);
    const float    d     = f16_to_f32(read_le16(blk + 108u));

    for (uint32_t h = 0; h < 2u; ++h) {
        const uint8_t* q_half = qs + 32u * h;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t sb    = h * 4u + g;
            const uint32_t shift = g * 2u;
            const uint8_t  hbit  = static_cast<uint8_t>(1u << sb);
            const float    ds0   = d * static_cast<float>(sc[2u * sb]);
            const float    ds1   = d * static_cast<float>(sc[2u * sb + 1u]);
            float*         out   = dst + sb * 32u;
            for (uint32_t l = 0; l < 16u; ++l) {
                const uint32_t lo0 = (q_half[l] >> shift) & 3u;
                const uint32_t hi0 = (hmask[l] & hbit) ? 4u : 0u;
                const int32_t  q0  = static_cast<int32_t>(lo0 | hi0) - 4;
                out[l]             = ds0 * static_cast<float>(q0);

                const uint32_t lo1 = (q_half[16u + l] >> shift) & 3u;
                const uint32_t hi1 = (hmask[16u + l] & hbit) ? 4u : 0u;
                const int32_t  q1  = static_cast<int32_t>(lo1 | hi1) - 4;
                out[16u + l]       = ds1 * static_cast<float>(q1);
            }
        }
    }
}

void dequant_q2_0_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk));
    const uint8_t* qs = blk + 2u;
    for (uint32_t j = 0; j < 64u; ++j) {
        const uint32_t q = (qs[j >> 2u] >> (2u * (j & 3u))) & 3u;
        dst[j] = d * static_cast<float>(static_cast<int32_t>(q) - 1);
    }
}

void dequant_q4_0_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk));
    const uint8_t* qs = blk + 2u;
    for (uint32_t l = 0; l < 16u; ++l) {
        const int32_t q0 = static_cast<int32_t>(qs[l] & 0x0Fu) - 8;
        const int32_t q1 = static_cast<int32_t>(qs[l] >> 4u) - 8;
        dst[l]       = d * static_cast<float>(q0);
        dst[16u + l] = d * static_cast<float>(q1);
    }
}

void dequant_q5_0_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk));
    const uint32_t qh = read_le32(blk + 2u);
    const uint8_t* qs = blk + 6u;
    for (uint32_t l = 0; l < 16u; ++l) {
        const uint32_t q0 = (qs[l] & 0x0Fu) | (((qh >> l) & 1u) << 4u);
        const uint32_t q1 = (qs[l] >> 4u) | (((qh >> (16u + l)) & 1u) << 4u);
        dst[l]       = d * static_cast<float>(static_cast<int32_t>(q0) - 16);
        dst[16u + l] = d * static_cast<float>(static_cast<int32_t>(q1) - 16);
    }
}

void dequant_mxfp4_block(const uint8_t* blk, float* dst) noexcept {
    const float    d_half = e8m0_to_f32_half(blk[0]);
    const uint8_t* qs     = blk + 1u;
    for (uint32_t l = 0; l < 16u; ++l) {
        dst[l]       = d_half * static_cast<float>(kFp4E2M1Doubled[qs[l] & 0x0Fu]);
        dst[16u + l] = d_half * static_cast<float>(kFp4E2M1Doubled[qs[l] >> 4u]);
    }
}

void dequant_nvfp4_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* d  = blk;
    const uint8_t* qs = blk + 4u;
    for (uint32_t s = 0; s < 4u; ++s) {
        const float    d_half = ue4m3_to_f32_half(d[s]);
        const uint8_t* qs_s   = qs + s * 8u;
        float*         out    = dst + s * 16u;
        for (uint32_t l = 0; l < 8u; ++l) {
            out[l]      = d_half * static_cast<float>(kFp4E2M1Doubled[qs_s[l] & 0x0Fu]);
            out[8u + l] = d_half * static_cast<float>(kFp4E2M1Doubled[qs_s[l] >> 4u]);
        }
    }
}

// Helper to repack 16 split-half GGUF nibble bytes (low -> 0..15, high -> 16..31)
// into 16 linear-K nibble bytes (dst[i] = q[2*i] | (q[2*i+1] << 4)).
inline void pack_split32_nibbles_linear(const uint8_t* qs_split, uint8_t* dst_linear) noexcept {
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint8_t lo0 = static_cast<uint8_t>(qs_split[2u * i] & 0x0Fu);
        const uint8_t lo1 = static_cast<uint8_t>(qs_split[2u * i + 1u] & 0x0Fu);
        dst_linear[i] = static_cast<uint8_t>(lo0 | (lo1 << 4u));

        const uint8_t hi0 = static_cast<uint8_t>(qs_split[2u * i] >> 4u);
        const uint8_t hi1 = static_cast<uint8_t>(qs_split[2u * i + 1u] >> 4u);
        dst_linear[8u + i] = static_cast<uint8_t>(hi0 | (hi1 << 4u));
    }
}

void repack_row_into_tile_q2k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header slab (640B): 32 x 4B [d_f16, dmin_f16] (128B) + 32 x 16B scales[16] (512B)
    std::memcpy(tile + lane * 4u, blk + 80u, 4u);
    std::memcpy(tile + 128u + lane * 16u, blk, 16u);

    // Payload slab (2048B @ offset 640): 8 sub-blocks of 32 cols x 32 lanes x 8B (uint2: 32 x 2-bit linear-K)
    const uint8_t* qs      = blk + 16u;
    uint8_t*       payload = tile + 640u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t h      = sb >> 2u;
        const uint32_t g      = sb & 3u;
        const uint32_t shift  = g * 2u;
        const uint8_t* q_half = qs + 32u * h;
        uint32_t       w0     = 0u;
        uint32_t       w1     = 0u;
        for (uint32_t l = 0; l < 16u; ++l) {
            w0 |= ((static_cast<uint32_t>(q_half[l] >> shift) & 3u) << (2u * l));
            w1 |= ((static_cast<uint32_t>(q_half[16u + l] >> shift) & 3u) << (2u * l));
        }
        uint8_t* dst = payload + (sb * 32u + lane) * 8u;
        write_le32(dst + 0u, w0);
        write_le32(dst + 4u, w1);
    }
}

void repack_row_into_tile_q3k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header slab (512B): 16B per lane [d_f16 (2B), 0 (2B), scales[12] (12B)]
    uint8_t* hdr = tile + lane * 16u;
    hdr[0] = blk[108u];
    hdr[1] = blk[109u];
    hdr[2] = 0u;
    hdr[3] = 0u;
    std::memcpy(hdr + 4u, blk + 96u, 12u);

    // Payload slab (3072B @ offset 512):
    //   ql_slab[8][32] x 8B (2048B @ offset 512)
    //   qh_slab[8][32] x 4B (1024B @ offset 2560)
    const uint8_t* hmask   = blk;
    const uint8_t* qs      = blk + 32u;
    uint8_t*       ql_slab = tile + 512u;
    uint8_t*       qh_slab = tile + 512u + 2048u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t h      = sb >> 2u;
        const uint32_t g      = sb & 3u;
        const uint32_t shift  = g * 2u;
        const uint8_t* q_half = qs + 32u * h;
        uint32_t       w0     = 0u;
        uint32_t       w1     = 0u;
        uint32_t       hm     = 0u;
        for (uint32_t l = 0; l < 16u; ++l) {
            w0 |= ((static_cast<uint32_t>(q_half[l] >> shift) & 3u) << (2u * l));
            w1 |= ((static_cast<uint32_t>(q_half[16u + l] >> shift) & 3u) << (2u * l));
            hm |= (((static_cast<uint32_t>(hmask[l]) >> sb) & 1u) << l);
            hm |= (((static_cast<uint32_t>(hmask[16u + l]) >> sb) & 1u) << (16u + l));
        }
        uint8_t* dst_ql = ql_slab + (sb * 32u + lane) * 8u;
        write_le32(dst_ql + 0u, w0);
        write_le32(dst_ql + 4u, w1);
        write_le32(qh_slab + (sb * 32u + lane) * 4u, hm);
    }
}

void repack_row_into_tile_q2_0(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (256B): 4 x uint16 d_f16 (8B per lane)
    // Payload slab (2048B @ offset 256): 8 sub-blocks of 32 cols x 32 lanes x 8B (linear-K 2-bit)
    uint8_t* hdr     = tile + lane * 8u;
    uint8_t* payload = tile + 256u;
    for (uint32_t b64 = 0; b64 < 4u; ++b64) {
        const uint32_t k_blk = col_start + b64 * 64u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 64u) * 18u;
            hdr[2u * b64]      = blk[0];
            hdr[2u * b64 + 1u] = blk[1];
            std::memcpy(payload + ((2u * b64) * 32u + lane) * 8u, blk + 2u, 8u);
            std::memcpy(payload + ((2u * b64 + 1u) * 32u + lane) * 8u, blk + 10u, 8u);
        }
    }
}

void repack_row_into_tile_q4_0(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (512B): 8 x uint16 d_f16 (16B per lane)
    // Payload slab (4096B @ offset 512): 8 sub-blocks x 32 lanes x 16B (linear-K nibbles)
    uint8_t* hdr     = tile + lane * 16u;
    uint8_t* payload = tile + 512u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 18u;
            hdr[2u * sb]      = blk[0];
            hdr[2u * sb + 1u] = blk[1];
            pack_split32_nibbles_linear(blk + 2u, payload + (sb * 32u + lane) * 16u);
        }
    }
}

void repack_row_into_tile_q5_0(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (512B): 8 x uint16 d_f16 (16B per lane)
    // Payload slab (5120B @ offset 512): qs[8][32] x 16B (4096B) + qh[8][32] x 4B (1024B)
    uint8_t* hdr     = tile + lane * 16u;
    uint8_t* qs_slab = tile + 512u;
    uint8_t* qh_slab = tile + 512u + 4096u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 22u;
            hdr[2u * sb]      = blk[0];
            hdr[2u * sb + 1u] = blk[1];
            std::memcpy(qh_slab + (sb * 32u + lane) * 4u, blk + 2u, 4u);
            pack_split32_nibbles_linear(blk + 6u, qs_slab + (sb * 32u + lane) * 16u);
        }
    }
}

void repack_row_into_tile_mxfp4(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (256B): 8 x uint8 e8m0 (8B per lane)
    // Payload slab (4096B @ offset 256): 8 sub-blocks x 32 lanes x 16B (linear-K E2M1 nibbles)
    uint8_t* hdr     = tile + lane * 8u;
    uint8_t* payload = tile + 256u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 17u;
            hdr[sb] = blk[0];
            pack_split32_nibbles_linear(blk + 1u, payload + (sb * 32u + lane) * 16u);
        }
    }
}

void repack_row_into_tile_nvfp4(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (512B): 16 x uint8 ue4m3 scales (16B per lane)
    // Payload slab (4096B @ offset 512): 8 pairs of 16-elem sub-blocks x 32 lanes x 16B (linear-K nibbles)
    uint8_t* hdr     = tile + lane * 16u;
    uint8_t* payload = tile + 512u;
    for (uint32_t b64 = 0; b64 < 4u; ++b64) {
        const uint32_t k_blk = col_start + b64 * 64u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 64u) * 36u;
            std::memcpy(hdr + b64 * 4u, blk, 4u);
            for (uint32_t p = 0; p < 2u; ++p) {
                const uint32_t pair = b64 * 2u + p;
                uint8_t* dst = payload + (pair * 32u + lane) * 16u;
                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint8_t* qs_s  = blk + 4u + (p * 2u + half) * 8u;
                    uint8_t*       dst_s = dst + half * 8u;
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const uint8_t lo0 = static_cast<uint8_t>(qs_s[2u * i] & 0x0Fu);
                        const uint8_t lo1 = static_cast<uint8_t>(qs_s[2u * i + 1u] & 0x0Fu);
                        dst_s[i] = static_cast<uint8_t>(lo0 | (lo1 << 4u));

                        const uint8_t hi0 = static_cast<uint8_t>(qs_s[2u * i] >> 4u);
                        const uint8_t hi1 = static_cast<uint8_t>(qs_s[2u * i + 1u] >> 4u);
                        dst_s[4u + i] = static_cast<uint8_t>(hi0 | (hi1 << 4u));
                    }
                }
            }
        }
    }
}

void repack_row_into_tile_fp8(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (0B). Payload slab (8192B): 16 chunks x 32 lanes x 16B (16 x FP8 E4M3FN bytes)
    for (uint32_t c = 0; c < 16u; ++c) {
        uint8_t* dst = tile + (c * 32u + lane) * 16u;
        const uint32_t k0 = col_start + c * 16u;
        if (k0 + 16u <= cols) {
            std::memcpy(dst, row_src + k0, 16u);
        } else if (k0 < cols) {
            std::memcpy(dst, row_src + k0, cols - k0);
        }
    }
}

void dequant_q8_0_block(const uint8_t* blk, float* dst) noexcept {
    const float d = f16_to_f32(read_le16(blk));
    const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
    for (int i = 0; i < 32; ++i) {
        dst[i] = d * static_cast<float>(qs[i]);
    }
}

// Repack one row's 256-col tile contribution into a canonical 32x256 tile buffer.
void repack_row_into_tile_q4k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header slab (512B): 16B per lane [d_f16, dmin_f16, scales[12]]
    std::memcpy(tile + lane * 16u, blk, 16u);

    // Payload slab (4096B @ offset 512): 8 sub-blocks x 32 lanes x 16B (linear-K packed nibbles)
    const uint8_t* qs = blk + 16;
    uint8_t* payload = tile + 512u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t g     = sb >> 1u;
        const bool     is_hi = (sb & 1u) != 0;
        const uint8_t* qg    = qs + 32u * g;
        uint8_t*       dst   = payload + (sb * 32u + lane) * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint8_t q0 = is_hi ? static_cast<uint8_t>(qg[2u * i] >> 4)
                                     : static_cast<uint8_t>(qg[2u * i] & 0x0Fu);
            const uint8_t q1 = is_hi ? static_cast<uint8_t>(qg[2u * i + 1u] >> 4)
                                     : static_cast<uint8_t>(qg[2u * i + 1u] & 0x0Fu);
            dst[i] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

void repack_row_into_tile_q5k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header slab (512B): 16B per lane [d_f16, dmin_f16, scales[12]]
    std::memcpy(tile + lane * 16u, blk, 16u);

    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    uint8_t* qs_slab  = tile + 512u;
    uint8_t* qh_slab  = tile + 512u + 4096u;

    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t g     = sb >> 1u;
        const bool     is_hi = (sb & 1u) != 0;
        const uint8_t* qg    = qs + 32u * g;
        uint8_t*       dst_q = qs_slab + (sb * 32u + lane) * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint8_t q0 = is_hi ? static_cast<uint8_t>(qg[2u * i] >> 4)
                                     : static_cast<uint8_t>(qg[2u * i] & 0x0Fu);
            const uint8_t q1 = is_hi ? static_cast<uint8_t>(qg[2u * i + 1u] >> 4)
                                     : static_cast<uint8_t>(qg[2u * i + 1u] & 0x0Fu);
            dst_q[i] = static_cast<uint8_t>(q0 | (q1 << 4));
        }

        // Pack 32 high-bits for sub-block `sb` into one uint32_t bitmask.
        uint32_t mask = 0;
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t bit = (static_cast<uint32_t>(qh[l]) >> sb) & 1u;
            mask |= (bit << l);
        }
        write_le32(qh_slab + (sb * 32u + lane) * 4u, mask);
    }
}

void repack_row_into_tile_q6k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    const uint8_t* ql     = blk;
    const uint8_t* qh     = blk + 128;
    const uint8_t* scales = blk + 192;
    const float    d      = f16_to_f32(read_le16(blk + 208));

    // Header slab (640B): 32 x float d (128B) + 32 x 16B int8 scales (512B)
    write_le32(tile + lane * 4u, std::bit_cast<uint32_t>(d));
    std::memcpy(tile + 128u + lane * 16u, scales, 16u);

    // Extract all 256 unsigned 6-bit quants in linear-K order
    std::array<uint8_t, 256> u6{};
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint8_t* ql_p = ql + 64u * h;
        const uint8_t* qh_p = qh + 32u * h;
        const uint32_t base = 128u * h;
        for (uint32_t l = 0; l < 32u; ++l) {
            u6[base + l + 0u]  = static_cast<uint8_t>((ql_p[l] & 0x0Fu) | (((qh_p[l] >> 0) & 3u) << 4));
            u6[base + l + 32u] = static_cast<uint8_t>((ql_p[l + 32u] & 0x0Fu) | (((qh_p[l] >> 2) & 3u) << 4));
            u6[base + l + 64u] = static_cast<uint8_t>((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3u) << 4));
            u6[base + l + 96u] = static_cast<uint8_t>((ql_p[l + 32u] >> 4) | (((qh_p[l] >> 6) & 3u) << 4));
        }
    }

    // Payload slab (6144B @ offset 640):
    //   ql_slab[8][32] x 16B (4096B @ offset 640)
    //   qh_slab[8][32] x 8B  (2048B @ offset 4736)
    uint8_t* ql_slab = tile + 640u;
    uint8_t* qh_slab = tile + 640u + 4096u;
    for (uint32_t pair = 0; pair < 8u; ++pair) {
        const uint32_t k0 = pair * 32u;
        uint8_t* dst_ql = ql_slab + (pair * 32u + lane) * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint8_t lo0 = static_cast<uint8_t>(u6[k0 + 2u * i] & 0x0Fu);
            const uint8_t lo1 = static_cast<uint8_t>(u6[k0 + 2u * i + 1u] & 0x0Fu);
            dst_ql[i] = static_cast<uint8_t>(lo0 | (lo1 << 4));
        }
        uint32_t w0 = 0;
        uint32_t w1 = 0;
        for (uint32_t i = 0; i < 16u; ++i) {
            w0 |= (static_cast<uint32_t>((u6[k0 + i] >> 4) & 3u) << (2u * i));
            w1 |= (static_cast<uint32_t>((u6[k0 + 16u + i] >> 4) & 3u) << (2u * i));
        }
        uint8_t* dst_qh = qh_slab + (pair * 32u + lane) * 8u;
        write_le32(dst_qh + 0u, w0);
        write_le32(dst_qh + 4u, w1);
    }
}

void repack_row_into_tile_q8_0(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (512B): 8 x uint16 d_f16 (16B per lane)
    // Payload slab (8192B @ offset 512): 16 chunks x 32 lanes x 16B int8
    uint8_t* hdr_dst = tile + lane * 16u;
    uint8_t* payload = tile + 512u;

    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 34u;
            hdr_dst[2u * sb]      = blk[0];
            hdr_dst[2u * sb + 1u] = blk[1];
            std::memcpy(payload + ((2u * sb) * 32u + lane) * 16u, blk + 2u, 16u);
            std::memcpy(payload + ((2u * sb + 1u) * 32u + lane) * 16u, blk + 18u, 16u);
        } else {
            hdr_dst[2u * sb]      = 0;
            hdr_dst[2u * sb + 1u] = 0;
            std::memset(payload + ((2u * sb) * 32u + lane) * 16u, 0, 16u);
            std::memset(payload + ((2u * sb + 1u) * 32u + lane) * 16u, 0, 16u);
        }
    }
}

void repack_row_into_tile_16bit(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (0B). Payload slab (16384B): 32 chunks x 32 lanes x 16B (8 x 16-bit elems)
    for (uint32_t c = 0; c < 32u; ++c) {
        uint8_t* dst = tile + (c * 32u + lane) * 16u;
        const uint32_t k0 = col_start + c * 8u;
        if (k0 + 8u <= cols) {
            std::memcpy(dst, row_src + k0 * 2u, 16u);
        } else {
            std::memset(dst, 0, 16u);
            if (k0 < cols) {
                const uint32_t rem = cols - k0;
                std::memcpy(dst, row_src + k0 * 2u, rem * 2u);
            }
        }
    }
}

} // namespace

float f16_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp  = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal binary16 -> normalize to binary32
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

uint16_t f32_to_f16(float value) noexcept {
    const uint32_t f    = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const uint32_t exp  = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0) {
            // NaN (preserve quiet payload)
            return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (unbiased < -24) {
        return sign; // Underflow -> signed zero
    }
    if (unbiased < -14) {
        // Subnormal binary16 with round-to-nearest-even
        const uint32_t full_mant = 0x00800000u | mant;
        const uint32_t shift     = static_cast<uint32_t>(-14 - unbiased) + 13u;
        const uint32_t rounded   = full_mant >> shift;
        const uint32_t rem_mask  = (1u << shift) - 1u;
        const uint32_t half_way  = 1u << (shift - 1u);
        const uint32_t rem       = full_mant & rem_mask;
        uint32_t res = rounded;
        if (rem > half_way || (rem == half_way && (rounded & 1u) != 0)) {
            ++res;
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(res));
    }

    // Normal binary16 with round-to-nearest-even
    const uint32_t h_exp  = static_cast<uint32_t>(unbiased + 15);
    const uint32_t h_mant = mant >> 13;
    const uint32_t rem    = mant & 0x1FFFu;
    uint32_t res = (h_exp << 10) | h_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0)) {
        ++res;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(res));
}

float bf16_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

uint16_t f32_to_bf16(float value) noexcept {
    const uint32_t f = std::bit_cast<uint32_t>(value);
    if ((f & 0x7FFFFFFFu) > 0x7F800000u) {
        // Quiet NaN
        return static_cast<uint16_t>((f >> 16) | 0x0040u);
    }
    // Round-to-nearest-even
    const uint32_t rounding_bias = 0x00007FFFu + ((f >> 16) & 1u);
    return static_cast<uint16_t>((f + rounding_bias) >> 16);
}

float e8m0_to_f32_half(uint8_t e) noexcept {
    if (e == 255u) {
        return 0.0f; // OCP MX v1.0 E8M0 0xFF is NaN sentinel -> safe zero
    }
    const uint32_t bits = (e < 2u)
                              ? (0x00200000u << e)
                              : (static_cast<uint32_t>(e - 1u) << 23u);
    return std::bit_cast<float>(bits);
}

float ue4m3_to_f32_half(uint8_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) & 0x7Fu;
    if (u == 0u || u == 0x7Fu) {
        return 0.0f;
    }
    const uint32_t exp = (u >> 3u) & 0x0Fu;
    const uint32_t man = u & 0x07u;
    if (exp == 0u) {
        return static_cast<float>(man) * (1.0f / 1024.0f);
    }
    const uint32_t f32_bits = ((exp + 119u) << 23u) | (man << 20u);
    return std::bit_cast<float>(f32_bits);
}

core::Status dequantize_gguf_row_f32(
    QuantId quant,
    std::span<const uint8_t> src_row_bytes,
    uint32_t cols,
    std::span<float> dst_f32) {
    if (!is_implemented_quant(quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "dequantize_gguf_row_f32: quant is not implemented");
    }
    if (cols == 0) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_gguf_row_f32: cols must be > 0");
    }
    const uint64_t expected_bytes = raw_gguf_row_bytes(quant, cols);
    if (expected_bytes == 0) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_gguf_row_f32: cols is not divisible by quant block size");
    }
    if (src_row_bytes.size() < expected_bytes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_gguf_row_f32: source row buffer too small");
    }
    if (dst_f32.size() < cols) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_gguf_row_f32: destination float buffer too small");
    }

    const uint8_t* src = src_row_bytes.data();
    float*         dst = dst_f32.data();

    switch (quant) {
        case QuantId::Q4_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q4k_block(src + static_cast<size_t>(b) * 144u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q5_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q5k_block(src + static_cast<size_t>(b) * 176u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q6_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q6k_block(src + static_cast<size_t>(b) * 210u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q8_0: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q8_0_block(src + static_cast<size_t>(b) * 34u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::BF16: {
            for (uint32_t c = 0; c < cols; ++c) {
                dst[c] = bf16_to_f32(read_le16(src + static_cast<size_t>(c) * 2u));
            }
            return core::Status::Ok();
        }
        case QuantId::F16: {
            for (uint32_t c = 0; c < cols; ++c) {
                dst[c] = f16_to_f32(read_le16(src + static_cast<size_t>(c) * 2u));
            }
            return core::Status::Ok();
        }
        case QuantId::Q2_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q2k_block(src + static_cast<size_t>(b) * 84u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q3_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q3k_block(src + static_cast<size_t>(b) * 110u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q2_0: {
            const uint32_t n_blocks = cols / 64u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q2_0_block(src + static_cast<size_t>(b) * 18u, dst + static_cast<size_t>(b) * 64u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q4_0: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q4_0_block(src + static_cast<size_t>(b) * 18u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q5_0: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q5_0_block(src + static_cast<size_t>(b) * 22u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::MXFP4: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_mxfp4_block(src + static_cast<size_t>(b) * 17u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::NVFP4: {
            const uint32_t n_blocks = cols / 64u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_nvfp4_block(src + static_cast<size_t>(b) * 36u, dst + static_cast<size_t>(b) * 64u);
            }
            return core::Status::Ok();
        }
        case QuantId::FP8: {
            for (uint32_t c = 0; c < cols; ++c) {
                dst[c] = fp8_e4m3_to_f32(src[c]);
            }
            return core::Status::Ok();
        }
        default:
            return core::Status::Error(
                core::ErrorCode::UnsupportedFormat,
                "dequantize_gguf_row_f32: unsupported quant");
    }
}

core::Status repack_gguf_rows_to_tile32x256(
    QuantId quant,
    std::span<const uint8_t> src_raw_bytes,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    std::span<uint8_t> dst_bytes) {
    if (!is_implemented_quant(quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "repack_gguf_rows_to_tile32x256: quant is not implemented");
    }
    if (row_start > row_end || cols == 0) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_to_tile32x256: invalid row slice or zero cols");
    }
    const uint64_t row_bytes = raw_gguf_row_bytes(quant, cols);
    if (row_bytes == 0) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_to_tile32x256: cols is not divisible by quant block size");
    }
    const uint32_t slice_rows = row_end - row_start;
    if (slice_rows == 0) {
        return core::Status::Ok();
    }
    if (src_raw_bytes.size() < static_cast<uint64_t>(row_end) * row_bytes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_to_tile32x256: source buffer too small for row_end");
    }

    const uint64_t out_bytes = repacked_matrix_bytes(quant, slice_rows, cols);
    if (dst_bytes.size() < out_bytes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_to_tile32x256: destination buffer too small");
    }

    // Zero-initialize output so padded tail rows and tail cols are exact 0.0.
    std::memset(dst_bytes.data(), 0, static_cast<size_t>(out_bytes));

    const uint32_t n_row_tiles = static_cast<uint32_t>(align_up_32(slice_rows) / kTileRows);
    const uint32_t n_col_tiles = static_cast<uint32_t>(align_up_256(cols) / kTileCols);
    const uint32_t tile_bytes  = repacked_tile_bytes(quant);

    auto repack_range = [&](uint32_t rt_begin, uint32_t rt_end) noexcept {
        for (uint32_t rt = rt_begin; rt < rt_end; ++rt) {
            const uint32_t local_row_base = rt * kTileRows;
            const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, slice_rows - local_row_base);

            for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
                uint8_t* tile = dst_bytes.data() +
                                (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                const uint32_t col_start = ct * kTileCols;

                for (uint32_t lane = 0; lane < valid_lanes; ++lane) {
                    const uint32_t src_row = row_start + local_row_base + lane;
                    const uint8_t* row_ptr = src_raw_bytes.data() + static_cast<size_t>(src_row) * row_bytes;

                    switch (quant) {
                        case QuantId::Q4_K:
                            repack_row_into_tile_q4k(row_ptr + static_cast<size_t>(ct) * 144u, tile, lane);
                            break;
                        case QuantId::Q5_K:
                            repack_row_into_tile_q5k(row_ptr + static_cast<size_t>(ct) * 176u, tile, lane);
                            break;
                        case QuantId::Q6_K:
                            repack_row_into_tile_q6k(row_ptr + static_cast<size_t>(ct) * 210u, tile, lane);
                            break;
                        case QuantId::Q8_0:
                            repack_row_into_tile_q8_0(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::BF16:
                        case QuantId::F16:
                            repack_row_into_tile_16bit(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::Q2_K:
                            repack_row_into_tile_q2k(row_ptr + static_cast<size_t>(ct) * 84u, tile, lane);
                            break;
                        case QuantId::Q3_K:
                            repack_row_into_tile_q3k(row_ptr + static_cast<size_t>(ct) * 110u, tile, lane);
                            break;
                        case QuantId::Q2_0:
                            repack_row_into_tile_q2_0(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::Q4_0:
                            repack_row_into_tile_q4_0(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::Q5_0:
                            repack_row_into_tile_q5_0(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::MXFP4:
                            repack_row_into_tile_mxfp4(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::NVFP4:
                            repack_row_into_tile_nvfp4(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::FP8:
                            repack_row_into_tile_fp8(row_ptr, col_start, cols, tile, lane);
                            break;
                        default:
                            break;
                    }
                }
            }
        }
    };

    const uint32_t hw_threads = std::max<uint32_t>(1u, std::min<uint32_t>(16u, std::thread::hardware_concurrency()));
    if (n_row_tiles >= 64u && hw_threads > 1u) {
        const uint32_t n_workers = std::min<uint32_t>(hw_threads, n_row_tiles / 16u);
        std::vector<std::thread> workers;
        workers.reserve(n_workers - 1u);
        for (uint32_t w = 1u; w < n_workers; ++w) {
            const uint32_t b = (w * n_row_tiles) / n_workers;
            const uint32_t e = ((w + 1u) * n_row_tiles) / n_workers;
            workers.emplace_back([&, b, e]() { repack_range(b, e); });
        }
        repack_range(0u, n_row_tiles / n_workers);
        for (auto& th : workers) {
            th.join();
        }
    } else {
        repack_range(0u, n_row_tiles);
    }

    return core::Status::Ok();
}

core::Status dequantize_tile32x256_row_f32(
    QuantId quant,
    std::span<const uint8_t> repacked_bytes,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_index,
    std::span<float> dst_f32) {
    if (!is_implemented_quant(quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "dequantize_tile32x256_row_f32: quant is not implemented");
    }
    if (rows == 0 || cols == 0 || row_index >= rows) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_tile32x256_row_f32: invalid shape or row_index out of bounds");
    }
    const uint64_t expected_bytes = repacked_matrix_bytes(quant, rows, cols);
    if (repacked_bytes.size() < expected_bytes || dst_f32.size() < cols) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_tile32x256_row_f32: buffer too small");
    }

    const uint32_t n_col_tiles = static_cast<uint32_t>(align_up_256(cols) / kTileCols);
    const uint32_t tile_bytes  = repacked_tile_bytes(quant);
    const uint32_t rt          = row_index / kTileRows;
    const uint32_t lane        = row_index % kTileRows;

    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        const uint8_t* tile = repacked_bytes.data() +
                              (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
        const uint32_t col_start = ct * kTileCols;

        switch (quant) {
            case QuantId::Q4_K: {
                const uint8_t* hdr = tile + lane * 16u;
                const float d    = f16_to_f32(read_le16(hdr));
                const float dmin = f16_to_f32(read_le16(hdr + 2));
                uint8_t sc[8];
                uint8_t m[8];
                unpack_k4_scales_mins(hdr + 4, sc, m);
                const uint8_t* payload = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    ds  = d * static_cast<float>(sc[sb]);
                    const float    dm  = dmin * static_cast<float>(m[sb]);
                    const uint8_t* src = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = std::fma(ds, static_cast<float>(src[i] & 0x0Fu), -dm);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = std::fma(ds, static_cast<float>(src[i] >> 4), -dm);
                        }
                    }
                }
                break;
            }
            case QuantId::Q5_K: {
                const uint8_t* hdr = tile + lane * 16u;
                const float d    = f16_to_f32(read_le16(hdr));
                const float dmin = f16_to_f32(read_le16(hdr + 2));
                uint8_t sc[8];
                uint8_t m[8];
                unpack_k4_scales_mins(hdr + 4, sc, m);
                const uint8_t* qs_slab = tile + 512u;
                const uint8_t* qh_slab = tile + 512u + 4096u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    ds      = d * static_cast<float>(sc[sb]);
                    const float    dm      = dmin * static_cast<float>(m[sb]);
                    const uint8_t* src_q   = qs_slab + (sb * 32u + lane) * 16u;
                    const uint32_t qh_mask = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t l0 = 2u * i;
                        const uint32_t l1 = l0 + 1u;
                        const uint32_t q0 = (src_q[i] & 0x0Fu) | (((qh_mask >> l0) & 1u) << 4);
                        const uint32_t q1 = (src_q[i] >> 4) | (((qh_mask >> l1) & 1u) << 4);
                        const uint32_t k0 = col_start + sb * 32u + l0;
                        if (k0 < cols) {
                            dst_f32[k0] = std::fma(ds, static_cast<float>(q0), -dm);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = std::fma(ds, static_cast<float>(q1), -dm);
                        }
                    }
                }
                break;
            }
            case QuantId::Q6_K: {
                const float    d       = std::bit_cast<float>(read_le32(tile + lane * 4u));
                const auto*    scales  = reinterpret_cast<const int8_t*>(tile + 128u + lane * 16u);
                const uint8_t* ql_slab = tile + 640u;
                const uint8_t* qh_slab = tile + 640u + 4096u;
                for (uint32_t pair = 0; pair < 8u; ++pair) {
                    const uint8_t* ql_p = ql_slab + (pair * 32u + lane) * 16u;
                    const uint32_t qh0  = read_le32(qh_slab + (pair * 32u + lane) * 8u);
                    const uint32_t qh1  = read_le32(qh_slab + (pair * 32u + lane) * 8u + 4u);
                    const float    ds0  = d * static_cast<float>(scales[2u * pair]);
                    const float    ds1  = d * static_cast<float>(scales[2u * pair + 1u]);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint8_t ql_b = ql_p[i / 2u];
                        const uint32_t lo0 = ((i & 1u) == 0) ? (ql_b & 0x0Fu) : (ql_b >> 4);
                        const uint32_t hi0 = (qh0 >> (2u * i)) & 3u;
                        const int32_t  q0  = static_cast<int32_t>(lo0 | (hi0 << 4)) - 32;
                        const uint32_t k0  = col_start + pair * 32u + i;
                        if (k0 < cols) {
                            dst_f32[k0] = ds0 * static_cast<float>(q0);
                        }

                        const uint8_t ql_b1 = ql_p[8u + i / 2u];
                        const uint32_t lo1  = ((i & 1u) == 0) ? (ql_b1 & 0x0Fu) : (ql_b1 >> 4);
                        const uint32_t hi1  = (qh1 >> (2u * i)) & 3u;
                        const int32_t  q1   = static_cast<int32_t>(lo1 | (hi1 << 4)) - 32;
                        const uint32_t k1   = col_start + pair * 32u + 16u + i;
                        if (k1 < cols) {
                            dst_f32[k1] = ds1 * static_cast<float>(q1);
                        }
                    }
                }
                break;
            }
            case QuantId::Q8_0: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* payload = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float d = f16_to_f32(read_le16(hdr + 2u * sb));
                    for (uint32_t half = 0; half < 2u; ++half) {
                        const auto* qs = reinterpret_cast<const int8_t*>(
                            payload + ((2u * sb + half) * 32u + lane) * 16u);
                        for (uint32_t i = 0; i < 16u; ++i) {
                            const uint32_t k = col_start + sb * 32u + half * 16u + i;
                            if (k < cols) {
                                dst_f32[k] = d * static_cast<float>(qs[i]);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::BF16:
            case QuantId::F16: {
                for (uint32_t c = 0; c < 32u; ++c) {
                    const uint8_t* src = tile + (c * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t k = col_start + c * 8u + i;
                        if (k < cols) {
                            const uint16_t bits = read_le16(src + 2u * i);
                            dst_f32[k] = (quant == QuantId::BF16) ? bf16_to_f32(bits) : f16_to_f32(bits);
                        }
                    }
                }
                break;
            }
            case QuantId::Q2_K: {
                const float    d       = f16_to_f32(read_le16(tile + lane * 4u));
                const float    dmin    = f16_to_f32(read_le16(tile + lane * 4u + 2u));
                const uint8_t* scales  = tile + 128u + lane * 16u;
                const uint8_t* payload = tile + 640u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    ds0 = d * static_cast<float>(scales[2u * sb] & 0x0Fu);
                    const float    dm0 = dmin * static_cast<float>(scales[2u * sb] >> 4u);
                    const float    ds1 = d * static_cast<float>(scales[2u * sb + 1u] & 0x0Fu);
                    const float    dm1 = dmin * static_cast<float>(scales[2u * sb + 1u] >> 4u);
                    const uint8_t* src = payload + (sb * 32u + lane) * 8u;
                    const uint32_t w0  = read_le32(src + 0u);
                    const uint32_t w1  = read_le32(src + 4u);
                    for (uint32_t l = 0; l < 16u; ++l) {
                        const uint32_t k0 = col_start + sb * 32u + l;
                        if (k0 < cols) {
                            dst_f32[k0] = std::fma(ds0, static_cast<float>((w0 >> (2u * l)) & 3u), -dm0);
                        }
                        const uint32_t k1 = col_start + sb * 32u + 16u + l;
                        if (k1 < cols) {
                            dst_f32[k1] = std::fma(ds1, static_cast<float>((w1 >> (2u * l)) & 3u), -dm1);
                        }
                    }
                }
                break;
            }
            case QuantId::Q3_K: {
                const uint8_t* hdr     = tile + lane * 16u;
                const float    d       = f16_to_f32(read_le16(hdr));
                int8_t         sc[16];
                unpack_q3k_scales(hdr + 4u, sc);
                const uint8_t* ql_slab = tile + 512u;
                const uint8_t* qh_slab = tile + 512u + 2048u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    ds0 = d * static_cast<float>(sc[2u * sb]);
                    const float    ds1 = d * static_cast<float>(sc[2u * sb + 1u]);
                    const uint8_t* src = ql_slab + (sb * 32u + lane) * 8u;
                    const uint32_t w0  = read_le32(src + 0u);
                    const uint32_t w1  = read_le32(src + 4u);
                    const uint32_t hm  = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t l = 0; l < 16u; ++l) {
                        const uint32_t k0 = col_start + sb * 32u + l;
                        if (k0 < cols) {
                            const uint32_t lo = (w0 >> (2u * l)) & 3u;
                            const uint32_t hi = ((hm >> l) & 1u) << 2u;
                            dst_f32[k0] = ds0 * static_cast<float>(static_cast<int32_t>(lo | hi) - 4);
                        }
                        const uint32_t k1 = col_start + sb * 32u + 16u + l;
                        if (k1 < cols) {
                            const uint32_t lo = (w1 >> (2u * l)) & 3u;
                            const uint32_t hi = ((hm >> (16u + l)) & 1u) << 2u;
                            dst_f32[k1] = ds1 * static_cast<float>(static_cast<int32_t>(lo | hi) - 4);
                        }
                    }
                }
                break;
            }
            case QuantId::Q2_0: {
                const uint8_t* hdr     = tile + lane * 8u;
                const uint8_t* payload = tile + 256u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d   = f16_to_f32(read_le16(hdr + 2u * (sb >> 1u)));
                    const uint8_t* src = payload + (sb * 32u + lane) * 8u;
                    const uint32_t w0  = read_le32(src + 0u);
                    const uint32_t w1  = read_le32(src + 4u);
                    for (uint32_t l = 0; l < 16u; ++l) {
                        const uint32_t k0 = col_start + sb * 32u + l;
                        if (k0 < cols) {
                            const int32_t q = static_cast<int32_t>((w0 >> (2u * l)) & 3u) - 1;
                            dst_f32[k0] = d * static_cast<float>(q);
                        }
                        const uint32_t k1 = col_start + sb * 32u + 16u + l;
                        if (k1 < cols) {
                            const int32_t q = static_cast<int32_t>((w1 >> (2u * l)) & 3u) - 1;
                            dst_f32[k1] = d * static_cast<float>(q);
                        }
                    }
                }
                break;
            }
            case QuantId::Q4_0: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* payload = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d   = f16_to_f32(read_le16(hdr + 2u * sb));
                    const uint8_t* src = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = d * static_cast<float>(static_cast<int32_t>(src[i] & 0x0Fu) - 8);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = d * static_cast<float>(static_cast<int32_t>(src[i] >> 4u) - 8);
                        }
                    }
                }
                break;
            }
            case QuantId::Q5_0: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* qs_slab = tile + 512u;
                const uint8_t* qh_slab = tile + 512u + 4096u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d   = f16_to_f32(read_le16(hdr + 2u * sb));
                    const uint8_t* src = qs_slab + (sb * 32u + lane) * 16u;
                    const uint32_t hm  = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t l0 = 2u * i;
                        const uint32_t l1 = l0 + 1u;
                        const uint32_t k0 = col_start + sb * 32u + l0;
                        if (k0 < cols) {
                            const uint32_t q0 = (src[i] & 0x0Fu) | (((hm >> l0) & 1u) << 4u);
                            dst_f32[k0] = d * static_cast<float>(static_cast<int32_t>(q0) - 16);
                        }
                        if (k0 + 1u < cols) {
                            const uint32_t q1 = (src[i] >> 4u) | (((hm >> l1) & 1u) << 4u);
                            dst_f32[k0 + 1u] = d * static_cast<float>(static_cast<int32_t>(q1) - 16);
                        }
                    }
                }
                break;
            }
            case QuantId::MXFP4: {
                const uint8_t* hdr     = tile + lane * 8u;
                const uint8_t* payload = tile + 256u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d_half = e8m0_to_f32_half(hdr[sb]);
                    const uint8_t* src    = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = d_half * static_cast<float>(kFp4E2M1Doubled[src[i] & 0x0Fu]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = d_half * static_cast<float>(kFp4E2M1Doubled[src[i] >> 4u]);
                        }
                    }
                }
                break;
            }
            case QuantId::NVFP4: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* payload = tile + 512u;
                for (uint32_t pair = 0; pair < 8u; ++pair) {
                    const float    d0  = ue4m3_to_f32_half(hdr[2u * pair]);
                    const float    d1  = ue4m3_to_f32_half(hdr[2u * pair + 1u]);
                    const uint8_t* src = payload + (pair * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t k0 = col_start + pair * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = d0 * static_cast<float>(kFp4E2M1Doubled[src[i] & 0x0Fu]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = d0 * static_cast<float>(kFp4E2M1Doubled[src[i] >> 4u]);
                        }
                        const uint32_t k1 = col_start + pair * 32u + 16u + 2u * i;
                        if (k1 < cols) {
                            dst_f32[k1] = d1 * static_cast<float>(kFp4E2M1Doubled[src[8u + i] & 0x0Fu]);
                        }
                        if (k1 + 1u < cols) {
                            dst_f32[k1 + 1u] = d1 * static_cast<float>(kFp4E2M1Doubled[src[8u + i] >> 4u]);
                        }
                    }
                }
                break;
            }
            case QuantId::FP8: {
                for (uint32_t c = 0; c < 16u; ++c) {
                    const uint8_t* src = tile + (c * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k = col_start + c * 16u + i;
                        if (k < cols) {
                            dst_f32[k] = fp8_e4m3_to_f32(src[i]);
                        }
                    }
                }
                break;
            }
            default:
                return core::Status::Error(
                    core::ErrorCode::UnsupportedFormat,
                    "dequantize_tile32x256_row_f32: unsupported quant");
        }
    }

    return core::Status::Ok();
}

} // namespace valinor::engine::kernels
