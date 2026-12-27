#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace valinor::test_e2e {

struct ToyMuseConfig {
    uint32_t          n_layers               = 4u;
    uint32_t          hidden_size            = 256u;
    uint32_t          ffn_size               = 512u;
    uint32_t          n_head_q               = 4u;
    uint32_t          n_head_kv              = 2u;
    uint32_t          head_dim               = 64u;
    uint32_t          vocab_size             = 512u;
    uint32_t          context_length         = 2048u;
    uint32_t          swa_window             = 32u;
    std::vector<bool> sliding_window_pattern = {true, true, true, false};
    float             rms_eps                = 1e-5f;
    float             rope_freq_base         = 500000.0f;
    float             rope_freq_base_swa     = 500000.0f;
    float             logit_scale            = 0.5f;
    float             final_logit_softcap    = 20.0f;
    bool              mixed_quants           = false; // false => homogeneous Q4_K; true => Q4_K/Q5_K/Q6_K/Q8_0/BF16/F16 mix
    uint64_t          seed                   = 0x20261227ULL;
    std::optional<engine::LoopConfig> loop_metadata;
};

struct CpuReferenceOutput {
    std::vector<float>   all_logits_f32; // [T, vocab_size]
    std::vector<float>   last_logits_f32; // [vocab_size]
    std::vector<int32_t> argmax_per_pos;  // [T]
};

// Clean-room GGUF v3 binary writer emitting a ~1–2 MiB valid muse-glimmer model file.
[[nodiscard]] core::Status write_toy_muse_gguf(
    const std::filesystem::path& path,
    const ToyMuseConfig& cfg = {});

// Pure C++20 FP64-accumulated CPU reference forward pass reading exact quantized weights
// directly from the GGUF file (verifying end-to-end GPU output against ground truth).
// Optional (kv_k_dtype, kv_v_dtype) simulates exact split-scale KV cache quantization round-trip.
[[nodiscard]] core::Result<CpuReferenceOutput> muse_glimmer_cpu_reference_forward(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> tokens,
    const std::optional<engine::LoopConfig>& loop_override = std::nullopt,
    engine::kernels::KvDtype kv_k_dtype = engine::kernels::KvDtype::Unknown,
    engine::kernels::KvDtype kv_v_dtype = engine::kernels::KvDtype::Unknown);

// Autoregressive greedy decode using the exact FP64 CPU reference.
[[nodiscard]] core::Result<std::vector<int32_t>> muse_glimmer_cpu_reference_greedy(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> prompt_tokens,
    uint32_t n_generate,
    std::vector<float>* out_first_step_logits = nullptr,
    const std::optional<engine::LoopConfig>& loop_override = std::nullopt,
    engine::kernels::KvDtype kv_k_dtype = engine::kernels::KvDtype::Unknown,
    engine::kernels::KvDtype kv_v_dtype = engine::kernels::KvDtype::Unknown);

} // namespace valinor::test_e2e
