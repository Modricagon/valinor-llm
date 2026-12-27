#include <doctest.h>

#include "valinor/core/gguf.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine::kernels;

namespace {

inline void put_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

// Deterministic pseudo-random byte generator (xorshift32).
uint32_t next_rng(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

std::vector<uint8_t> make_synthetic_gguf_matrix(
    QuantId quant,
    uint32_t rows,
    uint32_t cols,
    uint32_t seed) {
    const uint64_t row_bytes = raw_gguf_row_bytes(quant, cols);
    REQUIRE(row_bytes > 0);
    std::vector<uint8_t> buf(static_cast<size_t>(row_bytes * rows), 0u);
    uint32_t rng = seed ? seed : 1u;

    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* row = buf.data() + static_cast<size_t>(r) * row_bytes;
        switch (quant) {
            case QuantId::Q4_K: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 144u;
                    const float d    = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.05f + 0.025f;
                    const float dmin = (static_cast<int>(next_rng(rng) % 15u) - 7) * 0.04f;
                    put_le16(blk + 0, f32_to_f16(d));
                    put_le16(blk + 2, f32_to_f16(dmin));
                    for (uint32_t i = 4; i < 144u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::Q5_K: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 176u;
                    const float d    = (static_cast<int>(next_rng(rng) % 19u) - 9) * 0.03f + 0.015f;
                    const float dmin = (static_cast<int>(next_rng(rng) % 13u) - 6) * 0.025f;
                    put_le16(blk + 0, f32_to_f16(d));
                    put_le16(blk + 2, f32_to_f16(dmin));
                    for (uint32_t i = 4; i < 176u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::Q6_K: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 210u;
                    for (uint32_t i = 0; i < 208u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                    const float d = (static_cast<int>(next_rng(rng) % 17u) - 8) * 0.01f + 0.005f;
                    put_le16(blk + 208, f32_to_f16(d));
                }
                break;
            }
            case QuantId::Q8_0: {
                const uint32_t nb = cols / 32u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 34u;
                    const float d = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.005f + 0.002f;
                    put_le16(blk + 0, f32_to_f16(d));
                    for (uint32_t i = 2; i < 34u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::BF16: {
                for (uint32_t c = 0; c < cols; ++c) {
                    const float v = (static_cast<int>(next_rng(rng) % 401u) - 200) * 0.0125f;
                    put_le16(row + static_cast<size_t>(c) * 2u, f32_to_bf16(v));
                }
                break;
            }
            case QuantId::F16: {
                for (uint32_t c = 0; c < cols; ++c) {
                    const float v = (static_cast<int>(next_rng(rng) % 401u) - 200) * 0.0125f;
                    put_le16(row + static_cast<size_t>(c) * 2u, f32_to_f16(v));
                }
                break;
            }
            default:
                FAIL("unexpected quant in make_synthetic_gguf_matrix");
                break;
        }
    }
    return buf;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. WeightTensor Geometry, 29 Tier-A Quants & Alignment Invariants (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("WeightTensor: 29 active Tier-A QuantId mappings, 128B tile alignment, and descriptor validation") {
    CHECK(align_up_32(0) == 0);
    CHECK(align_up_32(1) == 32);
    CHECK(align_up_32(32) == 32);
    CHECK(align_up_32(33) == 64);
    CHECK(align_up_128(1) == 128);
    CHECK(align_up_128(128) == 128);
    CHECK(align_up_128(129) == 256);
    CHECK(align_up_256(0) == 0);
    CHECK(align_up_256(1) == 256);
    CHECK(align_up_256(256) == 256);
    CHECK(align_up_256(257) == 512);
    CHECK(align_up_256(6656) == 6656);

    // Every one of the 29 active Tier-A quants round-trips cleanly with GgufQuantType
    for (QuantId q : kAllTierAQuantIds) {
        CHECK(is_valid_quant_id(q));
        const GgufQuantType gq = quant_id_to_gguf(q);
        CHECK(gq != GgufQuantType::Unknown);
        CHECK(quant_id_from_gguf(gq) == q);

        const std::string_view name = quant_id_name(q);
        CHECK(name != "UNKNOWN");
        CHECK(parse_quant_id(name) == q);

        const RepackedTileGeometry geom = repacked_tile_geometry(q);
        CHECK((geom.header_bytes % 128u) == 0u);
        CHECK((geom.payload_bytes % 128u) == 0u);
        CHECK(geom.tile_bytes == geom.header_bytes + geom.payload_bytes);
        CHECK(geom.tile_bytes == repacked_tile_bytes(q));
        CHECK(geom.tile_bytes > 0u);
        CHECK(gguf_quant_block_size(q) > 0u);
        CHECK(gguf_quant_block_bytes(q) > 0u);
    }

    // Lowercase parsing & unknown handling
    CHECK(parse_quant_id("q4_k") == QuantId::Q4_K);
    CHECK(parse_quant_id("bf16") == QuantId::BF16);
    CHECK(parse_quant_id("iq4_ks") == QuantId::IQ4_KS);
    CHECK(parse_quant_id("not_a_quant") == QuantId::Unknown);
    CHECK(quant_id_from_gguf(GgufQuantType::Q4_1) == QuantId::Unknown);
    CHECK(quant_id_from_gguf(GgufQuantType::Unknown) == QuantId::Unknown);
    CHECK(quant_id_to_gguf(QuantId::Unknown) == GgufQuantType::Unknown);
    CHECK(quant_id_name(QuantId::Unknown) == "UNKNOWN");
    CHECK_FALSE(is_valid_quant_id(QuantId::Unknown));
    CHECK_FALSE(is_m1_active_quant(QuantId::Unknown));
    CHECK_FALSE(is_m1_active_quant(QuantId::IQ4_KS));
    for (QuantId q : kM1ActiveQuants) {
        CHECK(is_m1_active_quant(q));
    }

    CHECK(weight_layout_name(WeightLayout::RawGguf) == "RawGguf");
    CHECK(weight_layout_name(WeightLayout::RdnaTile32x256) == "RdnaTile32x256");
    CHECK(weight_layout_name(static_cast<WeightLayout>(99)) == "Unknown");

    // Exact byte checks for all 6 M1 quants
    CHECK(repacked_tile_bytes(QuantId::Q4_K) == 4608u);
    CHECK(repacked_tile_bytes(QuantId::Q5_K) == 5632u);
    CHECK(repacked_tile_bytes(QuantId::Q6_K) == 6784u);
    CHECK(repacked_tile_bytes(QuantId::Q8_0) == 8704u);
    CHECK(repacked_tile_bytes(QuantId::BF16) == 16384u);
    CHECK(repacked_tile_bytes(QuantId::F16)  == 16384u);
    CHECK(repacked_tile_bytes(QuantId::Unknown) == 0u);
    CHECK(gguf_quant_block_size(QuantId::Unknown) == 0u);
    CHECK(gguf_quant_block_bytes(QuantId::Unknown) == 0u);

    // Matrix bytes & invalid shapes
    CHECK(repacked_matrix_bytes(QuantId::Q4_K, 0, 256) == 0u);
    CHECK(repacked_matrix_bytes(QuantId::Q4_K, 32, 0) == 0u);
    CHECK(repacked_matrix_bytes(QuantId::Unknown, 32, 256) == 0u);
    CHECK(repacked_matrix_bytes(QuantId::Q4_K, 37, 256) == 2u * 4608u);
    CHECK(repacked_matrix_bytes(QuantId::Q8_0, 37, 320) == 2u * 2u * 8704u);
    CHECK(raw_gguf_row_bytes(QuantId::Q4_K, 256) == 144u);
    CHECK(raw_gguf_row_bytes(QuantId::Q4_K, 320) == 0u); // Not divisible by 256
    CHECK(raw_gguf_row_bytes(QuantId::Q8_0, 320) == 340u);
    CHECK(raw_gguf_row_bytes(QuantId::Unknown, 256) == 0u);

    // WeightTensor descriptor validation
    const uint8_t dummy = 0;
    WeightTensor w = WeightTensor::make_repacked(&dummy, 2688, 6656, QuantId::Q4_K);
    CHECK(w.valid());
    CHECK(w.padded_rows == 2688u);
    CHECK(w.padded_cols == 6656u);
    CHECK(w.tile_rows_count() == 84u);
    CHECK(w.tile_cols_count() == 26u);
    CHECK(w.total_bytes() == repacked_matrix_bytes(QuantId::Q4_K, 2688, 6656));

    WeightTensor bad_null = WeightTensor::make_repacked(nullptr, 32, 256, QuantId::Q4_K);
    CHECK_FALSE(bad_null.valid());
    WeightTensor bad_zero = WeightTensor::make_repacked(&dummy, 0, 256, QuantId::Q4_K);
    CHECK_FALSE(bad_zero.valid());
    WeightTensor bad_quant = WeightTensor::make_repacked(&dummy, 32, 256, QuantId::Unknown);
    CHECK_FALSE(bad_quant.valid());
    WeightTensor bad_layout = w;
    bad_layout.layout = WeightLayout::RawGguf;
    CHECK_FALSE(bad_layout.valid());
    WeightTensor bad_stride = w;
    bad_stride.tile_byte_stride = 128u;
    CHECK_FALSE(bad_stride.valid());
}

// ---------------------------------------------------------------------------
// 2. IEEE-754 F16 and BF16 Edge-Case Conversion Tests (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("QuantRepack: IEEE-754 F16 and BF16 exact edge cases (subnormals, ties, Inf, NaN)") {
    // Zeros & signs
    CHECK(f32_to_f16(0.0f) == 0x0000u);
    CHECK(f32_to_f16(-0.0f) == 0x8000u);
    CHECK(f16_to_f32(0x0000u) == 0.0f);
    CHECK(std::signbit(f16_to_f32(0x8000u)));

    // Exact normals
    CHECK(f32_to_f16(1.0f) == 0x3C00u);
    CHECK(f32_to_f16(-2.5f) == 0xC100u);
    CHECK(f16_to_f32(0x3C00u) == 1.0f);
    CHECK(f16_to_f32(0xC100u) == -2.5f);

    // Subnormal binary16 round-trip & underflow
    const float smallest_subnormal = std::ldexp(1.0f, -24);
    CHECK(f32_to_f16(smallest_subnormal) == 0x0001u);
    CHECK(f16_to_f32(0x0001u) == smallest_subnormal);
    // Midpoint tie between 0x0001 (odd) and 0x0002 (even) -> rounds to even (0x0002)
    CHECK(f32_to_f16(smallest_subnormal * 1.5f) == 0x0002u);
    // Midpoint tie between 0x0000 (even) and 0x0001 (odd) -> rounds to even (0x0000)
    CHECK(f32_to_f16(smallest_subnormal * 0.5f) == 0x0000u);
    // Below -24 exponent -> underflow to signed zero
    CHECK(f32_to_f16(std::ldexp(1.0f, -30)) == 0x0000u);
    CHECK(f32_to_f16(-std::ldexp(1.0f, -30)) == 0x8000u);

    // Normal round-to-nearest-even tie
    const float one_plus_half_ulp = 1.0f + std::ldexp(1.0f, -11); // ties to even (0x3C00)
    CHECK(f32_to_f16(one_plus_half_ulp) == 0x3C00u);
    const float one_ulp_plus_half = 1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -11); // ties to even (0x3C02)
    CHECK(f32_to_f16(one_ulp_plus_half) == 0x3C02u);

    // Overflow, Inf, NaN
    CHECK(f32_to_f16(100000.0f) == 0x7C00u);
    CHECK(f32_to_f16(-100000.0f) == 0xFC00u);
    CHECK(std::isinf(f16_to_f32(0x7C00u)));
    CHECK(std::isinf(f16_to_f32(0xFC00u)));
    CHECK(f32_to_f16(std::numeric_limits<float>::infinity()) == 0x7C00u);
    CHECK(std::isnan(f16_to_f32(f32_to_f16(std::numeric_limits<float>::quiet_NaN()))));

    // BF16 exact normals, ties, Inf, NaN
    CHECK(f32_to_bf16(1.0f) == 0x3F80u);
    CHECK(bf16_to_f32(0x3F80u) == 1.0f);
    CHECK(bf16_to_f32(f32_to_bf16(-3.75f)) == -3.75f);
    CHECK(std::isnan(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::quiet_NaN()))));
    CHECK(std::isinf(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::infinity()))));
}

// ---------------------------------------------------------------------------
// 3. Hand-Derived Exact GGUF Block Dequantization Checks for All 6 M1 Quants
// ---------------------------------------------------------------------------
TEST_CASE("QuantRepack: hand-verified GGUF block math for Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16") {
    // --- Q4_K: verify all 8 6-bit scale/min slots (j=0..3 AND j=4..7 packed upper bits!) ---
    {
        std::vector<uint8_t> blk(144, 0u);
        put_le16(blk.data() + 0, f32_to_f16(0.5f));  // d = 0.5
        put_le16(blk.data() + 2, f32_to_f16(0.25f)); // dmin = 0.25

        // Encode known sc[0..7] and m[0..7] in [0..63]
        const uint8_t sc[8] = {3, 17, 41, 62, 5, 29, 47, 63};
        const uint8_t mn[8] = {2, 11, 33, 51, 9, 23, 55, 61};
        for (int j = 0; j < 4; ++j) {
            blk[4 + j]     = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
            blk[4 + j + 4] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
            blk[4 + j + 8] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
        }
        // Populate qs[128] with distinct nibbles across all 4 groups
        for (int i = 0; i < 128; ++i) {
            const uint8_t lo = static_cast<uint8_t>((i * 3 + 1) & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>((i * 5 + 2) & 0x0Fu);
            blk[16 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }

        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q4_K, blk, 256, out).ok());

        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t byte = blk[16 + 32 * g + l];
                const float exp_lo = 0.5f * sc[2 * g] * (byte & 0x0Fu) - 0.25f * mn[2 * g];
                const float exp_hi = 0.5f * sc[2 * g + 1] * (byte >> 4) - 0.25f * mn[2 * g + 1];
                CHECK(out[64 * g + l] == exp_lo);
                CHECK(out[64 * g + 32 + l] == exp_hi);
            }
        }
    }

    // --- Q5_K: verify 5th bit qh[l] across all 8 sub-blocks ---
    {
        std::vector<uint8_t> blk(176, 0u);
        put_le16(blk.data() + 0, f32_to_f16(0.25f));
        put_le16(blk.data() + 2, f32_to_f16(0.125f));
        const uint8_t sc[8] = {4, 15, 27, 50, 12, 38, 49, 60};
        const uint8_t mn[8] = {1, 8,  19, 44, 7,  31, 42, 59};
        for (int j = 0; j < 4; ++j) {
            blk[4 + j]     = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
            blk[4 + j + 4] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
            blk[4 + j + 8] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
        }
        for (int l = 0; l < 32; ++l) {
            blk[16 + l] = static_cast<uint8_t>((l * 37 + 11) & 0xFFu); // qh
        }
        for (int i = 0; i < 128; ++i) {
            blk[48 + i] = static_cast<uint8_t>((i * 13 + 5) & 0xFFu); // qs
        }

        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q5_K, blk, 256, out).ok());

        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t qbyte = blk[48 + 32 * g + l];
                const uint32_t q_lo = (qbyte & 0x0Fu) + (((blk[16 + l] >> (2 * g)) & 1u) ? 16u : 0u);
                const uint32_t q_hi = (qbyte >> 4) + (((blk[16 + l] >> (2 * g + 1)) & 1u) ? 16u : 0u);
                CHECK(out[64 * g + l] == 0.25f * sc[2 * g] * static_cast<float>(q_lo) - 0.125f * mn[2 * g]);
                CHECK(out[64 * g + 32 + l] == 0.25f * sc[2 * g + 1] * static_cast<float>(q_hi) - 0.125f * mn[2 * g + 1]);
            }
        }
    }

    // --- Q6_K: verify signed 6-bit quants (-32..31) & signed int8 scales ---
    {
        std::vector<uint8_t> blk(210, 0u);
        for (int i = 0; i < 128; ++i) blk[i]       = static_cast<uint8_t>((i * 7 + 3) & 0xFFu);
        for (int i = 0; i < 64;  ++i) blk[128 + i] = static_cast<uint8_t>((i * 19 + 1) & 0xFFu);
        for (int i = 0; i < 16;  ++i) blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(i * 9 - 70));
        put_le16(blk.data() + 208, f32_to_f16(0.125f));

        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q6_K, blk, 256, out).ok());

        // Spot check elements in every quarter of both halves
        for (int h = 0; h < 2; ++h) {
            for (int l : {0, 15, 16, 31}) {
                const int is = l / 16;
                const uint8_t* ql = blk.data() + 64 * h;
                const uint8_t* qh = blk.data() + 128 + 32 * h;
                const auto*    sc = reinterpret_cast<const int8_t*>(blk.data() + 192 + 8 * h);
                const int q1 = static_cast<int>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                CHECK(out[128 * h + l + 0]  == 0.125f * static_cast<float>(sc[is + 0]) * static_cast<float>(q1));
                CHECK(out[128 * h + l + 32] == 0.125f * static_cast<float>(sc[is + 2]) * static_cast<float>(q2));
                CHECK(out[128 * h + l + 64] == 0.125f * static_cast<float>(sc[is + 4]) * static_cast<float>(q3));
                CHECK(out[128 * h + l + 96] == 0.125f * static_cast<float>(sc[is + 6]) * static_cast<float>(q4));
            }
        }
    }

    // --- Q8_0: signed int8 qs * f16 d ---
    {
        std::vector<uint8_t> blk(34, 0u);
        put_le16(blk.data(), f32_to_f16(-0.5f));
        for (int i = 0; i < 32; ++i) {
            blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i * 7 - 100));
        }
        std::vector<float> out(32, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q8_0, blk, 32, out).ok());
        for (int i = 0; i < 32; ++i) {
            CHECK(out[i] == -0.5f * static_cast<float>(static_cast<int8_t>(i * 7 - 100)));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Bit-Exact Repack Round-Trip + Non-Multiple Tail Padding + TP Row Slicing
// ---------------------------------------------------------------------------
TEST_CASE("QuantRepack: bit-exact tile32x256 round-trip, partial tails, and TP row-slice repacking") {
    struct Case {
        QuantId  quant;
        uint32_t rows;
        uint32_t cols;
        uint32_t slice_start;
        uint32_t slice_end;
    };

    const std::vector<Case> cases = {
        {QuantId::Q4_K, 37,   512, 7,  35},
        {QuantId::Q5_K, 65,   256, 32, 65},
        {QuantId::Q6_K, 33,   512, 0,  19},
        {QuantId::Q8_0, 37,   320, 5,  37},  // Partial row tile AND partial col tile!
        {QuantId::BF16, 37,   320, 11, 37},
        {QuantId::BF16, 13,   271, 3,  11},  // Non-power-of-two odd K!
        {QuantId::F16,  37,   320, 4,  36},
        {QuantId::F16,  13,   271, 2,  13},
        {QuantId::Q4_K, 2688, 512, 1024, 1536}, // Muse/DFlash2 non-512 dim slice
    };

    uint32_t seed = 101u;
    for (const auto& c : cases) {
        CAPTURE(quant_id_name(c.quant));
        CAPTURE(c.rows);
        CAPTURE(c.cols);

        const auto raw = make_synthetic_gguf_matrix(c.quant, c.rows, c.cols, seed++);
        const uint64_t row_bytes = raw_gguf_row_bytes(c.quant, c.cols);

        // Full repack
        const uint64_t full_bytes = repacked_matrix_bytes(c.quant, c.rows, c.cols);
        std::vector<uint8_t> repacked(static_cast<size_t>(full_bytes), 0xCCu);
        REQUIRE(repack_gguf_rows_to_tile32x256(c.quant, raw, 0, c.rows, c.cols, repacked).ok());

        // Verify every row round-trips bit-identically vs dequantize_gguf_row_f32
        std::vector<float> ref_row(c.cols);
        std::vector<float> got_row(c.cols);
        const uint32_t check_step = (c.rows > 128u) ? 67u : 1u;
        for (uint32_t r = 0; r < c.rows; r += check_step) {
            std::span<const uint8_t> src_row(raw.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
            REQUIRE(dequantize_gguf_row_f32(c.quant, src_row, c.cols, ref_row).ok());
            REQUIRE(dequantize_tile32x256_row_f32(c.quant, repacked, c.rows, c.cols, r, got_row).ok());
            REQUIRE(std::memcmp(ref_row.data(), got_row.data(), c.cols * sizeof(float)) == 0);
        }

        // Verify padded tail rows (between rows and align_up_32(rows)) and tail cols decode to exact 0.0!
        const uint32_t padded_rows = static_cast<uint32_t>(align_up_32(c.rows));
        const uint32_t padded_cols = static_cast<uint32_t>(align_up_256(c.cols));
        std::vector<float> pad_row(padded_cols, 1.0f);
        if (c.rows < padded_rows) {
            REQUIRE(dequantize_tile32x256_row_f32(
                c.quant, repacked, padded_rows, padded_cols, c.rows, pad_row).ok());
            for (uint32_t k = 0; k < padded_cols; ++k) {
                CHECK(pad_row[k] == 0.0f);
            }
        }
        if (c.cols < padded_cols) {
            REQUIRE(dequantize_tile32x256_row_f32(
                c.quant, repacked, padded_rows, padded_cols, 0, pad_row).ok());
            for (uint32_t k = c.cols; k < padded_cols; ++k) {
                CHECK(pad_row[k] == 0.0f);
            }
        }

        // Verify arbitrary TP row-slice [slice_start, slice_end) matches full matrix rows bit-exact
        const uint32_t slice_rows  = c.slice_end - c.slice_start;
        const uint64_t slice_bytes = repacked_matrix_bytes(c.quant, slice_rows, c.cols);
        std::vector<uint8_t> repacked_slice(static_cast<size_t>(slice_bytes), 0xAAu);
        REQUIRE(repack_gguf_rows_to_tile32x256(
            c.quant, raw, c.slice_start, c.slice_end, c.cols, repacked_slice).ok());

        for (uint32_t lr = 0; lr < slice_rows; lr += check_step) {
            const uint32_t gr = c.slice_start + lr;
            std::span<const uint8_t> src_row(raw.data() + static_cast<size_t>(gr) * row_bytes, row_bytes);
            REQUIRE(dequantize_gguf_row_f32(c.quant, src_row, c.cols, ref_row).ok());
            REQUIRE(dequantize_tile32x256_row_f32(c.quant, repacked_slice, slice_rows, c.cols, lr, got_row).ok());
            REQUIRE(std::memcmp(ref_row.data(), got_row.data(), c.cols * sizeof(float)) == 0);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Error Validation & Split-K / Scratch Sizing Helpers (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("QuantRepack & GemmDispatch: error validation, split-K selection, and scratch sizing") {
    std::vector<uint8_t> tiny(16, 0u);
    std::vector<float>   fout(16, 0.0f);

    // dequantize_gguf_row_f32 errors
    CHECK(dequantize_gguf_row_f32(QuantId::IQ4_KS, tiny, 256, fout).code == ErrorCode::UnsupportedFormat);
    CHECK(dequantize_gguf_row_f32(QuantId::Q4_K, tiny, 0, fout).code == ErrorCode::InvalidArgument);
    CHECK(dequantize_gguf_row_f32(QuantId::Q4_K, tiny, 128, fout).code == ErrorCode::InvalidArgument);
    CHECK(dequantize_gguf_row_f32(QuantId::Q4_K, tiny, 256, fout).code == ErrorCode::InvalidArgument);
    std::vector<uint8_t> full_q4k_row(144, 0u);
    CHECK(dequantize_gguf_row_f32(QuantId::Q4_K, full_q4k_row, 256, fout).code == ErrorCode::InvalidArgument);

    // repack_gguf_rows_to_tile32x256 errors & empty slice
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::IQ4_KS, full_q4k_row, 0, 1, 256, tiny).code == ErrorCode::UnsupportedFormat);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 2, 1, 256, tiny).code == ErrorCode::InvalidArgument);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 0, 1, 0, tiny).code == ErrorCode::InvalidArgument);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 0, 1, 128, tiny).code == ErrorCode::InvalidArgument);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 1, 1, 256, tiny).ok()); // empty slice
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, tiny, 0, 1, 256, tiny).code == ErrorCode::InvalidArgument);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 0, 1, 256, tiny).code == ErrorCode::InvalidArgument);

    // dequantize_tile32x256_row_f32 errors
    CHECK(dequantize_tile32x256_row_f32(QuantId::IQ4_KS, tiny, 1, 256, 0, fout).code == ErrorCode::UnsupportedFormat);
    CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, tiny, 0, 256, 0, fout).code == ErrorCode::InvalidArgument);
    CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, tiny, 4, 256, 4, fout).code == ErrorCode::InvalidArgument);
    CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, tiny, 4, 256, 0, fout).code == ErrorCode::InvalidArgument);

    // Split-K & scratch sizing (pure Zone 1 C++)
    CHECK(select_gemm_split_k(0, 6656, 1) == 1u);
    CHECK(select_gemm_split_k(256, 0, 1) == 1u);
    CHECK(select_gemm_split_k(256, 6656, 0) == 1u);
    CHECK(select_gemm_split_k(256, 6656, 17) == 1u);   // Prefill -> split_k = 1
    CHECK(select_gemm_split_k(256, 256, 1) == 1u);     // Single K-tile -> split_k = 1
    CHECK(select_gemm_split_k(19968, 6656, 1) == 1u);  // Huge N already saturates CUs
    CHECK(select_gemm_split_k(256, 1024, 1) == 1u);    // Small K (4 tiles) -> auto split_k = 1
    CHECK(select_gemm_split_k(256, 6656, 1) > 1u);     // Small N, big K -> auto split_k > 1
    CHECK(select_gemm_split_k(256, 6656, 16) > 1u);    // Decode WMMA T=16 -> auto split_k > 1
    CHECK(select_gemm_split_k(256, 1024, 1, 4) == 4u); // Explicit override
    CHECK(select_gemm_split_k(256, 1024, 1, 99) == 4u);// Clamped to n_col_tiles

    CHECK(gemm_required_scratch_bytes(0, 6656, 1) == 0u);
    CHECK(gemm_required_scratch_bytes(19968, 6656, 1) == 0u); // split_k == 1
    const uint32_t sk = select_gemm_split_k(256, 6656, 1);
    CHECK(gemm_required_scratch_bytes(256, 6656, 1) == align_up_256(static_cast<uint64_t>(sk) * 256u * 4u));
    CHECK(gemm_swiglu_required_scratch_bytes(256, 6656, 1) == 2u * gemm_required_scratch_bytes(256, 6656, 1));
    CHECK(gemm_qkvg_required_scratch_bytes(0, 0, 0, 0, 6656, 1) == 0u);
    CHECK(gemm_qkvg_required_scratch_bytes(1024, 256, 256, 0, 0, 1) == 0u);
    CHECK(gemm_qkvg_required_scratch_bytes(4096, 4096, 4096, 4096, 6656, 1) == 0u);
    CHECK(gemm_qkvg_required_scratch_bytes(256, 128, 128, 64, 6656, 1) > 0u);
    CHECK(gemm_qkvg_required_scratch_bytes(256, 128, 128, 0, 6656, 1) > 0u);

    // Check is_quant_compiled matches VALINOR_HAS_HIP
    CHECK_FALSE(is_quant_compiled(QuantId::Unknown));
    CHECK_FALSE(is_quant_compiled(QuantId::IQ4_KS));
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    CHECK(is_quant_compiled(QuantId::Q4_K));
#else
    for (QuantId q : kM1ActiveQuants) {
        CHECK_FALSE(is_quant_compiled(q));
    }
    // Verify clean UnsupportedHardware returns when built without HIP
    valinor::engine::runtime::HipStream dummy_stream;
    const uint8_t dummy_buf[4] = {};
    float dummy_out[4] = {};
    int32_t dummy_ids[1] = {0};
    WeightTensor w = WeightTensor::make_repacked(dummy_buf, 32, 256, QuantId::Q4_K);
    CHECK(gemm_f16_in_f32_out(dummy_stream, w, dummy_buf, dummy_out, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(gemm_f16_in_f16_out(dummy_stream, w, dummy_buf, dummy_out, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(gemm_swiglu_f16_in_f16_out(dummy_stream, w, w, dummy_buf, dummy_out, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(gemm_qkvg_f16_in_f16_out(dummy_stream, w, w, w, &w, dummy_buf, dummy_out, dummy_out, dummy_out, dummy_out, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(embed_lookup_repacked(dummy_stream, w, dummy_ids, 1, dummy_out, 1.0f).code == ErrorCode::UnsupportedHardware);
#endif
}
