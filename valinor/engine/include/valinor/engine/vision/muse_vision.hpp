#pragma once

#include "valinor/core/gguf.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"
#include "valinor/engine/vision/image_preprocess.hpp"
#include "valinor/engine/vision/vision_cache.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::engine::vision {

// ---------------------------------------------------------------------------
// Clean-Room Muse-Glimmer-1.5 Vision Encoder (ADR-0002, ADR-0005, ADR-0009)
//   - Implements IModalityEncoder with VramArena::DynamicPool transient leasing
//   - 3 Execution Modes:
//       1) --mmproj-lazy-gpu (default ON on discrete GPUs): 0 MiB idle VRAM,
//          transient DynamicPool lease on cache miss, auto-release after TTL
//       2) --no-mmproj-lazy-gpu: stays resident in DynamicPool once acquired
//       3) --no-mmproj-offload: clean FP32 CPU execution fallback
//   - Multi-turn SHA-256 RAM VisionEmbeddingCache (Turn 2 => 0 ms ViT, 0 GPU lease)
// ---------------------------------------------------------------------------

struct MuseVisionSpec {
    std::string          projector_type;          // e.g. "muse-glimmer-1.5"
    bool                 use_ij_pos_encoding = true;
    uint32_t             n_layers            = 0u;
    uint32_t             hidden_size         = 0u;
    uint32_t             ffn_size            = 0u;
    uint32_t             n_heads             = 0u;
    uint32_t             head_dim            = 0u;
    uint32_t             patch_size          = 14u;
    uint32_t             image_size          = 896u;
    uint32_t             spatial_merge_size  = 2u;
    uint32_t             projection_dim      = 0u;
    uint32_t             pos_emb_side        = 32u;
    uint32_t             mm0_out             = 0u;
    uint32_t             mm1_out             = 0u;
    float                layer_norm_eps      = 1e-5f;
    std::array<float, 3> mean                = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> std_dev             = {0.5f, 0.5f, 0.5f};
    std::string          mmproj_fingerprint;

    [[nodiscard]] VisionPreprocessConfig preprocess_config() const noexcept {
        VisionPreprocessConfig c{};
        c.patch_size         = patch_size;
        c.spatial_merge_size = spatial_merge_size;
        c.max_image_size     = image_size;
        c.mean               = mean;
        c.std_dev            = std_dev;
        return c;
    }
};

struct VisionWindowPlan {
    uint32_t              n_patches = 0u;
    std::vector<uint32_t> window_index;     // [n_patches]: orig_idx -> win_idx = i
    std::vector<uint32_t> inv_window_index; // [n_patches]: orig_idx = window_index[win_idx]
    std::vector<uint32_t> tok_win_start;    // [n_patches]: per-token window start in windowed order
    std::vector<uint32_t> tok_win_end;      // [n_patches]: per-token window end (exclusive)
    std::vector<uint32_t> pos_x_win;        // [n_patches]: 1-based col index (w + 1) in windowed order
    std::vector<uint32_t> pos_y_win;        // [n_patches]: 1-based row index (h + 1) in windowed order
};

// Pure Zone 1 metadata & geometry helpers
[[nodiscard]] core::Result<MuseVisionSpec> parse_muse_vision_spec(const core::GgufShardedModel& gguf);

[[nodiscard]] bool is_muse_vision_full_attn_layer(uint32_t layer_idx, uint32_t n_layers) noexcept;

[[nodiscard]] VisionWindowPlan build_muse_window_plan(
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t window_patches);

// Exact F.grid_sample(align_corners=False, padding_mode="zeros") 2D bilinear pos embedding interpolation.
[[nodiscard]] std::vector<float> interpolate_muse_pos_embed_f32(
    std::span<const float> pos_table_f32,
    uint32_t pos_side,
    uint32_t hidden_size,
    uint32_t grid_h,
    uint32_t grid_w,
    bool use_ij_pos_encoding);

struct MuseVisionConfig {
    std::filesystem::path mmproj_path;
    bool                  lazy_gpu        = true;  // --mmproj-lazy-gpu (default ON on discrete GPUs)
    uint32_t              gpu_ttl_sec     = 30u;   // --mmproj-gpu-ttl <SEC> (0 => release immediately after encode)
    bool                  offload_to_gpu  = true;  // false when --no-mmproj-offload
    uint64_t              cache_ram_bytes = 512ull * 1024ull * 1024ull; // --vision-cache-ram <MiB>
    const core::IClock*   clock           = nullptr;
};

struct VisionEncoderTelemetry {
    uint64_t encodes_total      = 0u;
    uint64_t cache_hits_total   = 0u;
    uint64_t gpu_resident_bytes = 0u;
    uint64_t gpu_leases_total   = 0u;
    uint64_t cache_entries      = 0u;
    uint64_t cache_used_bytes   = 0u;
    uint64_t cache_budget_bytes = 0u;
    bool     loaded             = false;
    bool     lazy_gpu           = true;
    uint32_t gpu_ttl_sec        = 30u;
};

struct VisionPoolSizingInput {
    uint64_t full_vram_bytes         = 0u;
    uint64_t streaming_vram_bytes    = 0u;
    uint64_t existing_dyn_pool_bytes = 0u;
    uint64_t rank0_headroom_bytes    = 0u;
    bool     has_rank0_headroom      = false;
    bool     lazy_gpu                = true;
};

// Returns true when eager (--no-mmproj-lazy-gpu) exceeds known Rank-0 VRAM headroom
// and must automatically downgrade to lazy streaming GPU mode to avoid local VRAM OOM.
[[nodiscard]] bool should_downgrade_vision_to_lazy_gpu(
    const VisionPoolSizingInput& in) noexcept;

// Pure Zone 1 Rank-0 DynamicPool extra-bytes policy for vision encoders:
//   - Comfortable VRAM headroom => reserve full_vram_bytes for fast full-VRAM lease.
//   - Tight VRAM (full_vram_bytes > rank0_headroom_bytes), regardless of lazy_gpu =>
//     automatically downgrade to lazy streaming GPU sizing:
//       * existing_dyn_pool_bytes >= stream_need => 0 (reuse existing pool via transient lease)
//       * (stream_need - existing_dyn_pool_bytes) <= rank0_headroom_bytes => exact deficit
//       * otherwise => 0 (clean CPU ViT fallback without OOM)
[[nodiscard]] uint64_t compute_vision_dynamic_pool_extra_bytes(
    const VisionPoolSizingInput& in) noexcept;

class MuseVisionEncoder final : public IModalityEncoder {
public:
    MuseVisionEncoder() = default;
    ~MuseVisionEncoder() override;

    MuseVisionEncoder(const MuseVisionEncoder&) = delete;
    MuseVisionEncoder& operator=(const MuseVisionEncoder&) = delete;

    // Loads mmproj GGUF metadata & host-repacked weights (0 bytes VRAM allocated at load time!).
    [[nodiscard]] core::Status load(
        const MuseVisionConfig& cfg,
        const core::IFileSystem* fs = nullptr);

    // Estimates DynamicPool bytes required for full-resident GPU execution (weights + scratch).
    [[nodiscard]] static core::Result<uint64_t> estimate_required_dynamic_pool_bytes(
        const std::filesystem::path& mmproj_path,
        const core::IFileSystem* fs = nullptr);

    // Estimates DynamicPool bytes required for compact 1-layer-streaming GPU execution.
    [[nodiscard]] static core::Result<uint64_t> estimate_streaming_dynamic_pool_bytes(
        const std::filesystem::path& mmproj_path,
        const core::IFileSystem* fs = nullptr);

    // Pure SHA-256 RAM cache probe without pixel decode or GPU lease side effects.
    [[nodiscard]] bool is_image_cached(std::span<const uint8_t> raw_image_bytes) const;

    // IModalityEncoder contract (ADR-0005, ADR-0009)
    [[nodiscard]] core::Status acquire_gpu_lease(runtime::VramArena& arena) override;
    void release_gpu_lease() noexcept override;
    [[nodiscard]] bool is_gpu_resident() const noexcept override;
    [[nodiscard]] uint64_t required_vram_bytes() const noexcept override;
    [[nodiscard]] uint64_t streaming_vram_bytes() const noexcept { return streaming_vram_bytes_; }

    // Evaluates TTL expiration via injectable IClock; returns true if GPU lease was released.
    bool tick_ttl(const core::IClock* clock = nullptr) noexcept;

    // Decodes raw PNG/JPEG/BMP bytes, checks SHA-256 cache, and encodes [n_vis_tokens, projection_dim] FP16.
    // On cache hit: 0 ms ViT compute, 0 GPU leases!
    // On cache miss: runs on GPU via DynamicPool lease if offload_to_gpu && arena && stream, else CPU fallback.
    [[nodiscard]] core::Result<std::shared_ptr<const CachedVisionEmbedding>> encode_image_bytes(
        std::span<const uint8_t> raw_image_bytes,
        runtime::VramArena* arena = nullptr,
        const runtime::HipStream* stream = nullptr);

    // Encodes an already-preprocessed image directly (useful for CPU vs GPU parity tests!).
    [[nodiscard]] core::Result<CachedVisionEmbedding> encode_preprocessed_cpu(
        const PreprocessedImage& pre) const;
    [[nodiscard]] core::Result<CachedVisionEmbedding> encode_preprocessed_gpu(
        const PreprocessedImage& pre,
        runtime::VramArena& arena,
        const runtime::HipStream& stream);

    void clear_cache() noexcept { cache_.clear(); }
    [[nodiscard]] bool                  loaded() const noexcept { return loaded_; }
    [[nodiscard]] const MuseVisionSpec& spec() const noexcept { return spec_; }
    [[nodiscard]] const MuseVisionConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] uint64_t              pixel_decodes_total() const noexcept {
        return pixel_decodes_total_.load(std::memory_order_acquire);
    }
    [[nodiscard]] VisionEncoderTelemetry telemetry() const noexcept;

private:
    struct HostRepackedMatrix {
        uint32_t             rows  = 0u;
        uint32_t             cols  = 0u;
        kernels::QuantId     quant = kernels::QuantId::Unknown;
        std::vector<uint8_t> repacked_bytes; // Tile32x256 layout for direct H2D -> GEMM
        std::vector<uint8_t> raw_gguf_bytes; // Kept for exact CPU fallback dequantization
    };

    struct HostLayerWeights {
        std::vector<float> ln1_w, ln1_b;
        HostRepackedMatrix attn_q_w, attn_k_w, attn_v_w, attn_out_w;
        std::vector<float> attn_q_b, attn_k_b, attn_v_b, attn_out_b;
        std::vector<float> ln2_w, ln2_b;
        HostRepackedMatrix ffn_up_w, ffn_down_w;
        std::vector<float> ffn_up_b, ffn_down_b;
    };

    struct GpuLayerView {
        const float*          ln1_w = nullptr;
        const float*          ln1_b = nullptr;
        kernels::WeightTensor attn_q_w{}, attn_k_w{}, attn_v_w{}, attn_out_w{};
        const float*          attn_q_b = nullptr;
        const float*          attn_k_b = nullptr;
        const float*          attn_v_b = nullptr;
        const float*          attn_out_b = nullptr;
        const float*          ln2_w = nullptr;
        const float*          ln2_b = nullptr;
        kernels::WeightTensor ffn_up_w{}, ffn_down_w{};
        const float*          ffn_up_b = nullptr;
        const float*          ffn_down_b = nullptr;
    };

    struct GpuScratchViews {
        float*    img_chw_f32   = nullptr;
        float*    pos_emb_f32   = nullptr;
        uint32_t* win_idx_u32   = nullptr;
        uint32_t* inv_idx_u32   = nullptr;
        uint32_t* win_start_u32 = nullptr;
        uint32_t* win_end_u32   = nullptr;
        uint32_t* pos_x_u32     = nullptr;
        uint32_t* pos_y_u32     = nullptr;
        float*    hidden_f32    = nullptr; // [N, D]
        float*    hidden2_f32   = nullptr; // [N, D] (post_ln / un-permuted / sublayer delta)
        void*     norm_f16      = nullptr; // [N, D]
        void*     q_f16         = nullptr; // [N, D]
        void*     k_f16         = nullptr; // [N, D]
        void*     v_f16         = nullptr; // [N, D]
        void*     attn_out_f16  = nullptr; // [N, D]
        void*     ffn_up_f16    = nullptr; // [N, FFN]
        void*     merged_f16    = nullptr; // [N_merged, 4*D]
        void*     mm0_f16       = nullptr; // [N_merged, mm0_out]
        void*     mm1_f16       = nullptr; // [N_merged, mm1_out]
        float*    mm2_f32       = nullptr; // [N_merged, proj_dim]
        void*     out_f16       = nullptr; // [N_merged, proj_dim]
        void*     gemm_scratch  = nullptr;
        size_t    gemm_bytes    = 0u;
    };

    [[nodiscard]] core::Status upload_layer_to_slot(
        int device_id,
        const HostLayerWeights& src,
        uint8_t* slot_base_dev,
        GpuLayerView& out_view) const;

    [[nodiscard]] int64_t now_steady_ns(const core::IClock* override_clk = nullptr) const noexcept;

    bool                            loaded_               = false;
    MuseVisionConfig                cfg_{};
    MuseVisionSpec                  spec_{};
    VisionEmbeddingCache            cache_{};

    // Host-resident weights (allocated once at load(); 0 MiB VRAM when idle!)
    std::vector<float>              patch_embd_eff_f32_; // W0 (+ optional W1) [D, 3, P, P]
    std::vector<float>              patch_embd_bias_f32_;
    std::vector<float>              pos_embd_f32_;       // [pos_side*pos_side, D]
    std::vector<float>              pre_ln_w_, pre_ln_b_;
    std::vector<float>              post_ln_w_, post_ln_b_;
    std::vector<HostLayerWeights>   host_layers_;
    HostRepackedMatrix              mm0_w_, mm1_w_, mm2_w_;
    std::vector<float>              mm0_b_, mm1_b_, mm2_b_;

    // Precomputed byte budgets
    uint64_t                        max_layer_gpu_bytes_  = 0u;
    uint64_t                        all_layers_gpu_bytes_ = 0u;
    uint64_t                        common_gpu_bytes_     = 0u; // patch + pre/post_ln + mm0/1/2
    uint64_t                        scratch_gpu_bytes_    = 0u;
    uint64_t                        full_vram_bytes_      = 0u;
    uint64_t                        streaming_vram_bytes_ = 0u;

    // Active transient DynamicPool lease state
    runtime::DynamicLease           gpu_lease_{};
    int                             gpu_device_id_        = -1;
    bool                            gpu_streaming_mode_   = false;
    const float*                    gpu_patch_w_          = nullptr;
    const float*                    gpu_patch_b_          = nullptr;
    const float*                    gpu_pre_ln_w_         = nullptr;
    const float*                    gpu_pre_ln_b_         = nullptr;
    const float*                    gpu_post_ln_w_        = nullptr;
    const float*                    gpu_post_ln_b_        = nullptr;
    kernels::WeightTensor           gpu_mm0_w_{}, gpu_mm1_w_{}, gpu_mm2_w_{};
    const float*                    gpu_mm0_b_            = nullptr;
    const float*                    gpu_mm1_b_            = nullptr;
    const float*                    gpu_mm2_b_            = nullptr;
    std::vector<GpuLayerView>       gpu_layers_;
    uint8_t*                        gpu_stream_slot_dev_  = nullptr;
    GpuScratchViews                 gpu_scratch_{};

    // Telemetry & TTL state (TSan-clean atomics)
    std::atomic<uint64_t>           encodes_total_{0u};
    std::atomic<uint64_t>           cache_hits_total_{0u};
    std::atomic<uint64_t>           pixel_decodes_total_{0u};
    std::atomic<uint64_t>           gpu_resident_bytes_{0u};
    std::atomic<uint64_t>           gpu_leases_total_{0u};
    std::atomic<int64_t>            last_used_steady_ns_{0};
};

} // namespace valinor::engine::vision
