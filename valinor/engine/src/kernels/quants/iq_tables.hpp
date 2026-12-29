#pragma once

#include <bit>
#include <cstdint>

namespace valinor::engine::kernels::iq_tables {

// Clean-room immutable GGUF wire-format codebook arrays (derived from GGUF-IQ-WIRE-SPEC.md).
extern const uint64_t kGridIq2Xxs[256];
extern const uint64_t kGridIq2Xs[512];
extern const uint64_t kGridIq2S[1024];
extern const uint32_t kGridIq3Xxs[256];
extern const uint32_t kGridIq3S[512];
// Compact 4 KiB 2-bit-per-lane packed IQ1_S / IQ1_M codebook ({0,1,2} -> {-1,0,+1}).
extern const uint16_t kGridIq1SPacked[2048];
inline constexpr float kIq1SDelta = 0.125f;

inline constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104,  -83,  -65,  -49,  -35,  -22,  -10,    1,   13,   25,   38,   53,   69,   89,  113,
};

inline constexpr int8_t kValuesIq3Nl[16] = {
     -63,  -40,  -23,  -10,    1,   13,   28,   47,  -59,  -36,  -19,   -6,    5,   17,   32,   51,
};

inline constexpr int8_t kValuesIq4K[32] = {
    -127, -104,  -83,  -65,  -49,  -35,  -22,  -10,    1,   13,   25,   38,   53,   69,   89,  113,
    -123, -100,  -79,  -61,  -45,  -31,  -18,   -6,    5,   17,   29,   42,   57,   73,   93,  117,
};

inline constexpr int8_t kValuesIq5Nl[64] = {
    -126, -114, -103,  -92,  -83,  -74,  -65,  -57,  -50,  -43,  -36,  -30,  -24,  -18,  -12,   -6,
      -1,    5,   11,   17,   23,   29,   36,   43,   51,   59,   68,   77,   87,   97,  109,  121,
    -124, -112, -101,  -90,  -81,  -72,  -63,  -55,  -48,  -41,  -34,  -28,  -22,  -16,  -10,   -4,
       1,    7,   13,   19,   25,   31,   38,   45,   53,   61,   70,   79,   89,   99,  111,  123,
};

inline constexpr int8_t kValuesIq6Nl[128] = {
    -127, -121, -115, -109, -104,  -98,  -93,  -88,  -84,  -79,  -74,  -70,  -66,  -62,  -58,  -54,
     -51,  -47,  -44,  -40,  -37,  -34,  -31,  -28,  -25,  -22,  -19,  -16,  -13,  -11,   -8,   -5,
      -2,    0,    3,    6,    9,   12,   14,   17,   20,   23,   27,   30,   33,   36,   40,   44,
      47,   51,   55,   59,   63,   68,   72,   77,   82,   87,   92,   98,  103,  109,  115,  121,
    -126, -120, -114, -108, -103,  -97,  -92,  -87,  -83,  -78,  -73,  -69,  -65,  -61,  -57,  -53,
     -50,  -46,  -43,  -39,  -36,  -33,  -30,  -27,  -24,  -21,  -18,  -15,  -12,  -10,   -7,   -4,
      -1,    1,    4,    7,   10,   13,   15,   18,   21,   24,   28,   31,   34,   37,   41,   45,
      48,   52,   56,   60,   64,   69,   73,   78,   83,   88,   93,   99,  104,  110,  116,  122,
};

// Even-parity 7-bit -> 8-bit sign mask (GGUF IQ2/IQ3 wire-format definition).
[[nodiscard]] constexpr uint8_t ksigns_iq2xs(uint32_t idx7) noexcept {
    const uint32_t low7 = idx7 & 0x7Fu;
    const uint32_t parity = static_cast<uint32_t>(std::popcount(low7)) & 1u;
    return static_cast<uint8_t>(low7 | (parity << 7u));
}

} // namespace valinor::engine::kernels::iq_tables
