#include "valinor/engine/models/standard_dense.hpp"

#include "valinor/engine/model_runner.hpp"

#include <algorithm>
#include <string>

namespace valinor::engine::models {

StandardDenseArch parse_standard_dense_arch(std::string_view architecture) noexcept {
    if (architecture == "llama") {
        return StandardDenseArch::Llama;
    }
    if (architecture == "qwen2") {
        return StandardDenseArch::Qwen2;
    }
    if (architecture == "qwen3") {
        return StandardDenseArch::Qwen3;
    }
    if (architecture == "mistral") {
        return StandardDenseArch::Mistral;
    }
    return StandardDenseArch::Unknown;
}

bool is_standard_dense_architecture(std::string_view architecture) noexcept {
    return parse_standard_dense_arch(architecture) != StandardDenseArch::Unknown;
}

std::string_view standard_dense_arch_name(StandardDenseArch arch) noexcept {
    switch (arch) {
        case StandardDenseArch::Llama:   return "llama";
        case StandardDenseArch::Qwen2:   return "qwen2";
        case StandardDenseArch::Qwen3:   return "qwen3";
        case StandardDenseArch::Mistral: return "mistral";
        case StandardDenseArch::Unknown: return "unknown";
    }
    return "unknown";
}

kernels::RopeMode default_rope_mode_for_architecture(
    std::string_view architecture,
    bool is_swa) noexcept {
    if (architecture == "muse-glimmer") {
        return is_swa ? kernels::RopeMode::Interleaved : kernels::RopeMode::None;
    }
    if (architecture == "qwen2" || architecture == "qwen3") {
        return kernels::RopeMode::NeoX;
    }
    return kernels::RopeMode::Interleaved;
}

core::Result<StandardDenseMeta> parse_standard_dense_meta(const core::GgufShardedModel& gguf) {
    const auto summary = core::summarize_gguf_model(gguf);
    const StandardDenseArch arch = parse_standard_dense_arch(summary.architecture);
    if (arch == StandardDenseArch::Unknown) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "StandardDenseRunner does not support architecture '" + summary.architecture + "'");
    }
    if (summary.block_count == 0u || summary.embedding_length == 0u ||
        summary.feed_forward_length == 0u || summary.head_count == 0u ||
        summary.head_count_kv == 0u || summary.vocab_size == 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "StandardDenseRunner: GGUF missing required dense transformer dimensions");
    }
    if ((summary.head_count % summary.head_count_kv) != 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "StandardDenseRunner: head_count must be divisible by head_count_kv");
    }

    const uint32_t head_dim = (summary.key_length > 0u)
                                  ? summary.key_length
                                  : (summary.embedding_length / summary.head_count);
    if (head_dim == 0u || (head_dim % kernels::kKvSubBlock) != 0u || head_dim > 256u) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "StandardDenseRunner: head_dim must be a positive multiple of 32 <= 256");
    }

    const uint32_t rope_dim = (summary.rope_dimension_count > 0u) ? summary.rope_dimension_count : head_dim;
    if (rope_dim == 0u || rope_dim > head_dim || (rope_dim & 1u) != 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "StandardDenseRunner: invalid rope_dimension_count");
    }

    const auto* embd = gguf.find_tensor("token_embd.weight");
    if (embd == nullptr) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "StandardDenseRunner: missing token_embd.weight");
    }
    if (gguf.find_tensor("output_norm.weight") == nullptr) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "StandardDenseRunner: missing output_norm.weight");
    }

    StandardDenseMeta meta{};
    meta.arch            = arch;
    meta.architecture    = summary.architecture;
    meta.model_name      = summary.model_name;
    meta.n_layers        = summary.block_count;
    meta.hidden_size     = summary.embedding_length;
    meta.ffn_size        = summary.feed_forward_length;
    meta.n_head_q        = summary.head_count;
    meta.n_head_kv       = summary.head_count_kv;
    meta.head_dim        = head_dim;
    meta.rope_dim        = rope_dim;
    meta.vocab_size      = summary.vocab_size;
    meta.context_length  = (summary.context_length > 0u) ? summary.context_length : 4096u;
    meta.sliding_window  = summary.sliding_window;
    meta.rms_eps         = (summary.rms_norm_eps > 0.0) ? static_cast<float>(summary.rms_norm_eps) : 1e-5f;
    meta.rope_freq_base  = (summary.rope_freq_base > 0.0) ? static_cast<float>(summary.rope_freq_base) : 10000.0f;
    meta.rope_mode       = default_rope_mode_for_architecture(summary.architecture, false);
    meta.tied_embeddings = (gguf.find_tensor("output.weight") == nullptr);
    meta.has_rope_freqs  = (gguf.find_tensor("rope_freqs.weight") != nullptr);
    meta.has_qkv_bias    = (gguf.find_tensor("blk.0.attn_q.bias") != nullptr) ||
                           (gguf.find_tensor("blk.0.attn_k.bias") != nullptr) ||
                           (gguf.find_tensor("blk.0.attn_v.bias") != nullptr);
    meta.has_qk_norm     = (gguf.find_tensor("blk.0.attn_q_norm.weight") != nullptr) ||
                           (gguf.find_tensor("blk.0.attn_k_norm.weight") != nullptr);

    if (meta.has_rope_freqs) {
        const auto* rf = gguf.find_tensor("rope_freqs.weight");
        if (rf->n_dims < 1u || rf->dims[0] != (meta.rope_dim / 2u)) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "StandardDenseRunner: rope_freqs.weight length must equal rope_dim / 2");
        }
    }

    return meta;
}

} // namespace valinor::engine::models

namespace valinor::engine {

std::unique_ptr<IModelRunner> make_standard_dense_runner() {
    return std::make_unique<models::StandardDenseRunner>();
}

} // namespace valinor::engine
