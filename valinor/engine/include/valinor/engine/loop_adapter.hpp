#pragma once

#include "valinor/core/gguf.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace valinor::engine {

// ---------------------------------------------------------------------------
// Clean-Room Native Looping Adapter (ADR-0009, WP 1B.5)
//   Loads a standalone GGUF adapter file (`--loop-adapter <path>`) providing:
//     - Loop schedule metadata (`loop.start`, `loop.end`, `loop.count`,
//       `loop.max_count`, `loop.kv_mode`, `loop.input_mix_alpha`, `loop.halt_threshold`)
//     - Optional per-iteration conditioning tensors:
//         * `loop.iter.<k>.input_mix`   scalar [1] or vector [H]
//         * `loop.iter.<k>.scale`       scalar [1] or vector [H]
//         * `loop.iter.<k>.norm.weight` vector [H]
//         * `loop.iter.<k>.down.weight` matrix [H, rank]
//         * `loop.iter.<k>.up.weight`   matrix [rank, H]
//   Uploaded once at model load into VramArena::StaticWeights (0 mid-loop hipMalloc).
// ---------------------------------------------------------------------------

struct LoopIterWeightsHost {
    bool               present          = false;
    bool               has_input_mix    = false;
    float              input_mix_scalar = 0.0f;
    std::vector<float> input_mix_vec;   // empty or [hidden_size]
    bool               has_scale        = false;
    float              scale_scalar     = 1.0f;
    std::vector<float> scale_vec;       // empty or [hidden_size]
    std::vector<float> norm_weight;     // empty or [hidden_size]
    uint32_t           low_rank         = 0u;
    std::vector<float> down_weight;     // empty or [low_rank * hidden_size] (row r has length H)
    std::vector<float> up_weight;       // empty or [hidden_size * low_rank] (row h has length rank)

    [[nodiscard]] bool has_low_rank() const noexcept {
        return low_rank > 0u && !down_weight.empty() && !up_weight.empty();
    }

    [[nodiscard]] uint64_t required_vram_bytes() const noexcept;
};

struct LoopAdapterSpec {
    std::filesystem::path            path;
    std::string                      name;
    uint64_t                         header_hash     = 0u;
    std::optional<uint32_t>          loop_start;
    std::optional<uint32_t>          loop_end;
    std::optional<uint32_t>          loop_count;
    std::optional<uint32_t>          max_loop_count;
    std::optional<LoopKvMode>        kv_mode;
    float                            input_mix_alpha = 0.0f;
    float                            halt_threshold  = 0.0f;
    uint32_t                         hidden_size     = 0u;
    float                            rms_eps         = 0.0f; // 0 => inherit target model rms_eps
    std::vector<LoopIterWeightsHost> iters;
};

class LoopAdapter {
public:
    LoopAdapter() = default;

    [[nodiscard]] static core::Result<LoopAdapter> load_from_gguf(
        const std::filesystem::path& path,
        uint32_t expected_hidden_size,
        uint32_t model_n_layers,
        const core::IFileSystem* fs = nullptr);

    // Merges model loop metadata + adapter metadata + explicit load overrides cleanly.
    [[nodiscard]] core::Result<LoopConfig> resolve_loop_config(
        const LoopConfig& model_loop_cfg,
        uint32_t model_n_layers,
        std::optional<uint32_t> start_override = std::nullopt,
        std::optional<uint32_t> end_override = std::nullopt,
        std::optional<uint32_t> count_override = std::nullopt,
        std::optional<uint32_t> max_count_override = std::nullopt,
        std::optional<LoopKvMode> kv_mode_override = std::nullopt) const;

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] const LoopAdapterSpec& spec() const noexcept { return spec_; }
    [[nodiscard]] bool has_iter(uint32_t iter) const noexcept {
        return valid_ && iter < spec_.iters.size() && spec_.iters[iter].present;
    }
    [[nodiscard]] bool uses_input_mix() const noexcept;
    [[nodiscard]] uint64_t required_vram_bytes() const noexcept;

    // Exact FP64-accumulated CPU reference conditioning (for Zone 1 & Layer 3 parity verification).
    [[nodiscard]] core::Status apply_iter_cpu_f32(
        uint32_t iter,
        std::span<float> residual_f32,
        std::span<const float> entry_f32,
        uint32_t T,
        float model_rms_eps) const;

private:
    bool            valid_ = false;
    LoopAdapterSpec spec_{};
};

// Pure Zone 1 helper: creates a deterministic synthetic LoopAdapter GGUF v3 file on disk
// (used by unit tests, GPU E2E tests, and real-model live validation scripts).
struct SyntheticLoopAdapterOptions {
    uint32_t   hidden_size     = 256u;
    uint32_t   loop_start      = 1u;
    uint32_t   loop_end        = 3u;
    uint32_t   loop_count      = 2u;
    uint32_t   max_loop_count  = 4u;
    LoopKvMode kv_mode         = LoopKvMode::Shared;
    float      input_mix_alpha = 0.25f;
    float      halt_threshold  = 0.0f;
    uint32_t   num_iters       = 4u;    // Number of per-iteration conditioning sets (k = 1..num_iters-1, optionally k=0)
    bool       include_iter0   = false;
    bool       include_norm    = true;
    bool       include_scale   = true;
    uint32_t   low_rank        = 8u;    // 0 disables down/up low-rank adapter tensors
    bool       vector_mix      = false; // true => [H] input_mix vector; false => [1] scalar
    bool       vector_scale    = true;  // true => [H] scale vector; false => [1] scalar
    uint64_t   seed            = 0x100B2026ULL;
};

[[nodiscard]] core::Status write_synthetic_loop_adapter_gguf(
    const std::filesystem::path& path,
    const SyntheticLoopAdapterOptions& opts = {},
    const core::IFileSystem* fs = nullptr);

} // namespace valinor::engine
