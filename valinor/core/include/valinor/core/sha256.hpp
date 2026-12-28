#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace valinor::core {

using Sha256Digest = std::array<uint8_t, 32>;

// ---------------------------------------------------------------------------
// Clean-Room FIPS 180-4 Streaming SHA-256 Hasher (Zone 1 Pure C++20)
//   Used for cryptographic .valkv checksums, model/TP fingerprinting,
//   prefix directory keys, and vision embedding caching.
// ---------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept;

    void update(std::span<const uint8_t> data) noexcept;
    void update(const void* data, size_t size) noexcept;
    void update(std::string_view text) noexcept;
    void update_u8(uint8_t v) noexcept;
    void update_u32_le(uint32_t v) noexcept;
    void update_u64_le(uint64_t v) noexcept;

    // Computes digest without mutating running state (safe to call repeatedly or continue updating).
    [[nodiscard]] Sha256Digest finalize() const noexcept;
    [[nodiscard]] std::string  hex() const;

    [[nodiscard]] static Sha256Digest digest(std::span<const uint8_t> data) noexcept;
    [[nodiscard]] static Sha256Digest digest(std::string_view text) noexcept;
    [[nodiscard]] static std::string  to_hex(const Sha256Digest& digest);
    [[nodiscard]] static std::string  hash_hex(std::span<const uint8_t> data);
    [[nodiscard]] static std::string  hash_hex(std::string_view text);
    [[nodiscard]] static bool         from_hex(std::string_view hex_str, Sha256Digest& out) noexcept;

private:
    static void compress_block(std::array<uint32_t, 8>& state, const uint8_t block[64]) noexcept;

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    size_t                  buf_len_     = 0;
    uint64_t                total_bytes_ = 0;
};

} // namespace valinor::core
