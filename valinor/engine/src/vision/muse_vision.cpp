#include "valinor/engine/vision/muse_vision.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "vision/muse_vision_kernels_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace valinor::engine::vision {

namespace {

uint64_t align_up_256(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

core::Status read_gguf_tensor_raw(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    const core::GgufTensorInfo& info,
    std::vector<uint8_t>& out) {
    const auto& shard = gguf.shards[info.shard_index].path;
    auto res = io.read_range(shard, info.file_offset, static_cast<size_t>(info.byte_size));
    if (!res.ok()) {
        return res.status();
    }
    out = std::move(res.value());
    if (out.size() < info.byte_size) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "short read on vision tensor: " + info.name);
    }
    return core::Status::Ok();
}

core::Result<std::vector<float>> read_gguf_tensor_f32(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    std::string_view name,
    uint64_t expected_elems,
    bool required) {
    const auto* info = gguf.find_tensor(name);
    if (info == nullptr) {
        if (required) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "missing vision tensor: " + std::string(name));
        }
        return std::vector<float>{};
    }
    uint64_t n_elems = 1u;
    for (uint32_t d = 0u; d < info->n_dims; ++d) {
        n_elems *= info->dims[d];
    }
    if (expected_elems > 0u && n_elems != expected_elems) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "vision tensor size mismatch: " + std::string(name));
    }
    std::vector<uint8_t> raw;
    if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw); !st.ok()) {
        return st;
    }

    std::vector<float> out(static_cast<size_t>(n_elems), 0.0f);
    if (info->quant_type == core::GgufQuantType::F32) {
        std::memcpy(out.data(), raw.data(), static_cast<size_t>(n_elems) * sizeof(float));
    } else if (info->quant_type == core::GgufQuantType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0u; i < out.size(); ++i) {
            out[i] = kernels::f16_to_f32(src[i]);
        }
    } else if (info->quant_type == core::GgufQuantType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0u; i < out.size(); ++i) {
            out[i] = kernels::bf16_to_f32(src[i]);
        }
    } else {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "unsupported vision float tensor quant: " + std::string(name));
    }
    return out;
}

core::Status load_host_repacked_matrix(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    std::string_view name,
    uint32_t expected_rows,
    uint32_t expected_cols,
    uint32_t& out_rows,
    uint32_t& out_cols,
    kernels::QuantId& out_quant,
    std::vector<uint8_t>& out_repacked,
    std::vector<uint8_t>& out_raw) {
    const auto* info = gguf.find_tensor(name);
    if (info == nullptr || info->n_dims < 2u) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "missing 2D vision weight: " + std::string(name));
    }
    const uint32_t cols = static_cast<uint32_t>(info->dims[0]);
    const uint32_t rows = static_cast<uint32_t>(info->dims[1]);
    if ((expected_rows > 0u && rows != expected_rows) || (expected_cols > 0u && cols != expected_cols)) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "vision weight shape mismatch: " + std::string(name));
    }
    const kernels::QuantId q = kernels::quant_id_from_gguf(info->quant_type);
    if (!kernels::is_implemented_quant(q)) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "unsupported quant on vision weight: " + std::string(name));
    }
    if (auto st = read_gguf_tensor_raw(gguf, io, *info, out_raw); !st.ok()) {
        return st;
    }

    const uint64_t rep_bytes = kernels::repacked_matrix_bytes(q, rows, cols);
    out_repacked.resize(static_cast<size_t>(rep_bytes));
    if (auto st = kernels::repack_gguf_rows_to_tile32x256(q, out_raw, 0u, rows, cols, out_repacked); !st.ok()) {
        return st;
    }
    out_rows  = rows;
    out_cols  = cols;
    out_quant = q;
    return core::Status::Ok();
}

void cpu_layernorm_rows(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    uint32_t n_tokens,
    uint32_t dim,
    float eps) noexcept {
    const double inv_d = 1.0 / static_cast<double>(dim);
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        const float* xr = x + static_cast<size_t>(t) * dim;
        float*       yr = out + static_cast<size_t>(t) * dim;
        double sum = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) {
            sum += static_cast<double>(xr[d]);
        }
        const double mean = sum * inv_d;
        double var = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) {
            const double diff = static_cast<double>(xr[d]) - mean;
            var += diff * diff;
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var * inv_d) + eps);
        for (uint32_t d = 0u; d < dim; ++d) {
            float v = (xr[d] - static_cast<float>(mean)) * inv_std;
            if (w != nullptr) v *= w[d];
            if (b != nullptr) v += b[d];
            yr[d] = v;
        }
    }
}

core::Status cpu_linear_quant(
    const float* x_f32,
    uint32_t n_tokens,
    uint32_t in_dim,
    uint32_t out_dim,
    kernels::QuantId quant,
    std::span<const uint8_t> raw_w,
    const float* bias_f32,
    float* y_f32) {
    const uint64_t row_bytes = kernels::raw_gguf_row_bytes(quant, in_dim);
    std::vector<float> w_row(in_dim, 0.0f);
    for (uint32_t o = 0u; o < out_dim; ++o) {
        const auto row_span = raw_w.subspan(static_cast<size_t>(o) * row_bytes, static_cast<size_t>(row_bytes));
        if (auto st = kernels::dequantize_gguf_row_f32(quant, row_span, in_dim, w_row); !st.ok()) {
            return st;
        }
        const float b = (bias_f32 != nullptr) ? bias_f32[o] : 0.0f;
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            const float* xr = x_f32 + static_cast<size_t>(t) * in_dim;
            double acc = static_cast<double>(b);
            for (uint32_t k = 0u; k < in_dim; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(w_row[k]);
            }
            y_f32[static_cast<size_t>(t) * out_dim + o] = static_cast<float>(acc);
        }
    }
    return core::Status::Ok();
}

void cpu_apply_rope2d(
    float* qk_f32,
    const std::vector<uint32_t>& pos_x,
    const std::vector<uint32_t>& pos_y,
    uint32_t n_tokens,
    uint32_t n_heads,
    uint32_t head_dim,
    float theta_base) noexcept {
    const uint32_t spatial_dim = head_dim / 2u;
    const uint32_t half_sp     = spatial_dim / 2u;
    const float    log_theta   = std::log(theta_base);
    const float    inv_sp      = -2.0f / static_cast<float>(spatial_dim);
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        const float px = static_cast<float>(pos_x[t]);
        const float py = static_cast<float>(pos_y[t]);
        for (uint32_t h = 0u; h < n_heads; ++h) {
            float* ptr = qk_f32 + (static_cast<size_t>(t) * n_heads + h) * head_dim;
            for (uint32_t j = 0u; j < spatial_dim; ++j) {
                const bool     is_y = (j >= half_sp);
                const uint32_t k    = is_y ? (j - half_sp) : j;
                const float    invf = std::exp(static_cast<float>(k) * inv_sp * log_theta);
                const float    ang  = (is_y ? py : px) * invf;
                const float    c    = std::cos(ang);
                const float    s    = std::sin(ang);
                const uint32_t d0   = j << 1u;
                const float    x0   = ptr[d0];
                const float    x1   = ptr[d0 + 1u];
                ptr[d0]             = x0 * c - x1 * s;
                ptr[d0 + 1u]        = x1 * c + x0 * s;
            }
        }
    }
}

void cpu_vision_attention(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    const VisionWindowPlan& plan,
    bool full_attention,
    uint32_t n_heads,
    uint32_t head_dim) {
    const uint32_t N     = plan.n_patches;
    const float    scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(N, 0.0f);
    for (uint32_t t = 0u; t < N; ++t) {
        const uint32_t j0 = full_attention ? 0u : plan.tok_win_start[t];
        const uint32_t j1 = full_attention ? N : plan.tok_win_end[t];
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float* qh = q + (static_cast<size_t>(t) * n_heads + h) * head_dim;
            float m = -1e30f;
            for (uint32_t j = j0; j < j1; ++j) {
                const float* kh = k + (static_cast<size_t>(j) * n_heads + h) * head_dim;
                double dot = 0.0;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                }
                const float sc = static_cast<float>(dot) * scale;
                scores[j] = sc;
                if (sc > m) m = sc;
            }
            double l_sum = 0.0;
            for (uint32_t j = j0; j < j1; ++j) {
                scores[j] = std::exp(scores[j] - m);
                l_sum += static_cast<double>(scores[j]);
            }
            const float inv_l = (l_sum > 0.0) ? static_cast<float>(1.0 / l_sum) : 0.0f;
            float* oh = out + (static_cast<size_t>(t) * n_heads + h) * head_dim;
            std::fill(oh, oh + head_dim, 0.0f);
            for (uint32_t j = j0; j < j1; ++j) {
                const float p = scores[j] * inv_l;
                const float* vh = v + (static_cast<size_t>(j) * n_heads + h) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    oh[d] += p * vh[d];
                }
            }
        }
    }
}

uint64_t compute_scratch_bytes(const MuseVisionSpec& spec) noexcept {
    const uint32_t max_side   = std::max<uint32_t>(spec.patch_size * spec.spatial_merge_size, spec.image_size);
    const uint32_t max_grid   = max_side / spec.patch_size;
    const uint32_t max_n      = max_grid * max_grid;
    const uint32_t m2         = spec.spatial_merge_size * spec.spatial_merge_size;
    const uint32_t max_merged = std::max<uint32_t>(1u, max_n / m2);
    const uint32_t D          = spec.hidden_size;
    const uint32_t FFN        = spec.ffn_size;
    const uint32_t mm_in      = D * m2;

    uint64_t b = 4096ull;
    b += align_up_256(static_cast<uint64_t>(3u) * max_side * max_side * sizeof(float));   // img_chw
    b += align_up_256(static_cast<uint64_t>(max_n) * D * sizeof(float));                  // pos_emb
    b += 6ull * align_up_256(static_cast<uint64_t>(max_n) * sizeof(uint32_t));            // win/inv/start/end/px/py
    b += 2ull * align_up_256(static_cast<uint64_t>(max_n) * D * sizeof(float));           // hidden + hidden2
    b += 5ull * align_up_256(static_cast<uint64_t>(max_n) * D * sizeof(uint16_t));        // norm, q, k, v, attn_out
    b += align_up_256(static_cast<uint64_t>(max_n) * FFN * sizeof(uint16_t));             // ffn_up
    b += align_up_256(static_cast<uint64_t>(max_merged) * mm_in * sizeof(uint16_t));      // merged
    b += align_up_256(static_cast<uint64_t>(max_merged) * spec.mm0_out * sizeof(uint16_t)); // mm0
    b += align_up_256(static_cast<uint64_t>(max_merged) * spec.mm1_out * sizeof(uint16_t)); // mm1
    b += align_up_256(static_cast<uint64_t>(max_merged) * spec.projection_dim * sizeof(float));    // mm2_f32
    b += align_up_256(static_cast<uint64_t>(max_merged) * spec.projection_dim * sizeof(uint16_t)); // out_f16

    size_t max_gs = 0u;
    for (uint32_t t_probe : {1u, 16u, max_n}) {
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(D, D, t_probe, 0u));
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(FFN, D, t_probe, 0u));
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(D, FFN, t_probe, 0u));
    }
    for (uint32_t t_probe : {1u, 16u, max_merged}) {
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(spec.mm0_out, mm_in, t_probe, 0u));
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(spec.mm1_out, spec.mm0_out, t_probe, 0u));
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(spec.projection_dim, spec.mm1_out, t_probe, 0u));
    }
    b += align_up_256(std::max<uint64_t>(256ull, max_gs));
    return b;
}

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
core::Status h2d_copy(int device_id, void* dst, const void* src, size_t bytes) {
    if (bytes == 0u) return core::Status::Ok();
    auto dg = runtime::HipDeviceGuard::make(device_id);
    if (!dg.ok()) return dg.status();
    const hipError_t err = hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "MuseVisionEncoder: hipMemcpy H2D", device_id);
    }
    return core::Status::Ok();
}

struct SlabCursor {
    uint8_t* base = nullptr;
    uint64_t cap  = 0u;
    uint64_t off  = 0u;

    core::Result<void*> alloc(uint64_t bytes) {
        const uint64_t aligned = align_up_256(std::max<uint64_t>(bytes, 256ull));
        if (off + aligned > cap) {
            return core::Status::Error(core::ErrorCode::OutOfMemory, "MuseVisionEncoder DynamicPool slab exhausted");
        }
        void* p = base + off;
        off += aligned;
        return p;
    }
};
#endif

} // namespace

core::Result<MuseVisionSpec> parse_muse_vision_spec(const core::GgufShardedModel& gguf) {
    auto read_str = [&](std::string_view key, std::string& out) -> bool {
        if (const auto* v = gguf.find_kv(key)) {
            if (auto sv = v->as_string(); sv.has_value()) {
                out = std::string(*sv);
                return true;
            }
        }
        return false;
    };
    auto read_u32 = [&](std::string_view key, uint32_t& out) -> bool {
        if (const auto* v = gguf.find_kv(key)) {
            if (auto u = v->as_uint(); u.has_value()) {
                out = static_cast<uint32_t>(*u);
                return true;
            }
        }
        return false;
    };
    auto read_f32 = [&](std::string_view key, float& out) -> bool {
        if (const auto* v = gguf.find_kv(key)) {
            if (auto d = v->as_double(); d.has_value()) {
                out = static_cast<float>(*d);
                return true;
            }
        }
        return false;
    };
    auto read_f32x3 = [&](std::string_view key, std::array<float, 3>& out) {
        if (const auto* v = gguf.find_kv(key)) {
            if (const auto* arr = v->as_array(); arr != nullptr && arr->elements.size() == 3u) {
                for (size_t i = 0u; i < 3u; ++i) {
                    if (auto d = arr->elements[i].as_double(); d.has_value()) {
                        out[i] = static_cast<float>(*d);
                    }
                }
            }
        }
    };

    MuseVisionSpec spec{};
    if (!read_str("clip.projector_type", spec.projector_type)) {
        (void)read_str("clip.vision.projector_type", spec.projector_type);
    }
    if (spec.projector_type.find("muse-glimmer") == std::string::npos) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "MuseVisionEncoder expects clip.projector_type 'muse-glimmer*', got '" + spec.projector_type + "'");
    }
    spec.use_ij_pos_encoding = (spec.projector_type.find("1.5") != std::string::npos);

    (void)read_u32("clip.vision.projection_dim", spec.projection_dim);
    (void)read_u32("clip.vision.image_size", spec.image_size);
    (void)read_u32("clip.vision.patch_size", spec.patch_size);
    (void)read_u32("clip.vision.embedding_length", spec.hidden_size);
    (void)read_u32("clip.vision.feed_forward_length", spec.ffn_size);
    (void)read_u32("clip.vision.block_count", spec.n_layers);
    (void)read_u32("clip.vision.attention.head_count", spec.n_heads);
    (void)read_u32("clip.vision.spatial_merge_size", spec.spatial_merge_size);
    (void)read_f32("clip.vision.attention.layer_norm_epsilon", spec.layer_norm_eps);
    read_f32x3("clip.vision.image_mean", spec.mean);
    read_f32x3("clip.vision.image_std", spec.std_dev);

    if (spec.n_layers == 0u || spec.hidden_size == 0u || spec.ffn_size == 0u ||
        spec.n_heads == 0u || spec.patch_size == 0u || spec.spatial_merge_size == 0u ||
        spec.projection_dim == 0u || (spec.hidden_size % spec.n_heads) != 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "MuseVisionEncoder: missing or invalid clip.vision.* dimensions");
    }
    spec.head_dim = spec.hidden_size / spec.n_heads;
    if ((spec.head_dim & 3u) != 0u || spec.head_dim > 256u) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "MuseVisionEncoder: head_dim must be a multiple of 4 and <= 256");
    }

    const auto* pos_info = gguf.find_tensor("v.position_embd.weight");
    const auto* mm0_info = gguf.find_tensor("mm.0.weight");
    const auto* mm1_info = gguf.find_tensor("mm.1.weight");
    const auto* mm2_info = gguf.find_tensor("mm.2.weight");
    if (gguf.find_tensor("v.patch_embd.weight") == nullptr ||
        pos_info == nullptr || pos_info->n_dims < 2u ||
        mm0_info == nullptr || mm0_info->n_dims < 2u ||
        mm1_info == nullptr || mm1_info->n_dims < 2u ||
        mm2_info == nullptr || mm2_info->n_dims < 2u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "MuseVisionEncoder: missing required v.patch_embd / v.position_embd / mm.{0,1,2}.weight tensors");
    }

    const uint64_t pos_len  = pos_info->dims[1];
    const uint32_t pos_side = static_cast<uint32_t>(std::llround(std::sqrt(static_cast<double>(pos_len))));
    if (pos_side == 0u || static_cast<uint64_t>(pos_side) * pos_side != pos_len) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "MuseVisionEncoder: v.position_embd.weight length must be a perfect square");
    }
    spec.pos_emb_side = pos_side;
    spec.mm0_out      = static_cast<uint32_t>(mm0_info->dims[1]);
    spec.mm1_out      = static_cast<uint32_t>(mm1_info->dims[1]);

    // Deterministic mmproj fingerprint for SHA-256 vision cache keying
    // (gguf.shards is non-empty whenever read_str("clip.projector_type") succeeded above)
    core::Sha256 sha;
    const uint64_t hhash = gguf.shards[0].header_hash;
    sha.update(&hhash, sizeof(hhash));
    sha.update(spec.projector_type.data(), spec.projector_type.size());
    sha.update(&spec.n_layers, sizeof(spec.n_layers));
    sha.update(&spec.hidden_size, sizeof(spec.hidden_size));
    sha.update(&spec.projection_dim, sizeof(spec.projection_dim));
    spec.mmproj_fingerprint = core::Sha256::to_hex(sha.finalize());
    return spec;
}

bool is_muse_vision_full_attn_layer(uint32_t layer_idx, uint32_t n_layers) noexcept {
    if (n_layers == 0u) {
        return true;
    }
    return (((layer_idx + 1u) % 4u) == 0u) || (layer_idx + 1u == n_layers);
}

VisionWindowPlan build_muse_window_plan(
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t window_patches) {
    VisionWindowPlan plan{};
    const uint32_t n = grid_h * grid_w;
    plan.n_patches = n;
    plan.window_index.reserve(n);
    plan.inv_window_index.resize(n, 0u);
    plan.tok_win_start.resize(n, 0u);
    plan.tok_win_end.resize(n, 0u);
    plan.pos_x_win.reserve(n);
    plan.pos_y_win.reserve(n);

    const uint32_t win_sz = std::max<uint32_t>(1u, window_patches);
    for (uint32_t th = 0u; th < grid_h; th += win_sz) {
        const uint32_t h_end = std::min(grid_h, th + win_sz);
        for (uint32_t tw = 0u; tw < grid_w; tw += win_sz) {
            const uint32_t w_end     = std::min(grid_w, tw + win_sz);
            const uint32_t seg_start = static_cast<uint32_t>(plan.window_index.size());
            for (uint32_t h = th; h < h_end; ++h) {
                for (uint32_t w = tw; w < w_end; ++w) {
                    const uint32_t orig_idx = h * grid_w + w;
                    const uint32_t win_idx  = static_cast<uint32_t>(plan.window_index.size());
                    plan.window_index.push_back(orig_idx);
                    plan.inv_window_index[win_idx] = orig_idx;
                    plan.pos_x_win.push_back(w + 1u);
                    plan.pos_y_win.push_back(h + 1u);
                }
            }
            const uint32_t seg_end = static_cast<uint32_t>(plan.window_index.size());
            for (uint32_t i = seg_start; i < seg_end; ++i) {
                plan.tok_win_start[i] = seg_start;
                plan.tok_win_end[i]   = seg_end;
            }
        }
    }
    return plan;
}

std::vector<float> interpolate_muse_pos_embed_f32(
    std::span<const float> pos_table_f32,
    uint32_t pos_side,
    uint32_t hidden_size,
    uint32_t grid_h,
    uint32_t grid_w,
    bool use_ij_pos_encoding) {
    const uint32_t n_out = grid_h * grid_w;
    std::vector<float> out(static_cast<size_t>(n_out) * hidden_size, 0.0f);
    if (pos_side == 0u || hidden_size == 0u || n_out == 0u) {
        return out;
    }

    const int32_t side_i = static_cast<int32_t>(pos_side);
    const double  side_d = static_cast<double>(pos_side);

    for (uint32_t h = 0u; h < grid_h; ++h) {
        for (uint32_t w = 0u; w < grid_w; ++w) {
            // F.grid_sample(align_corners=False, padding_mode="zeros"):
            //   Muse 1.5 (use_ij=true):  axis0=h/grid_h, axis1=w/grid_w
            //   Muse 1.0 (use_ij=false): axis0=w/grid_w, axis1=h/grid_h
            const double gy = use_ij_pos_encoding
                                  ? ((static_cast<double>(h) + 0.5) * side_d / static_cast<double>(grid_h) - 0.5)
                                  : ((static_cast<double>(w) + 0.5) * side_d / static_cast<double>(grid_w) - 0.5);
            const double gx = use_ij_pos_encoding
                                  ? ((static_cast<double>(w) + 0.5) * side_d / static_cast<double>(grid_w) - 0.5)
                                  : ((static_cast<double>(h) + 0.5) * side_d / static_cast<double>(grid_h) - 0.5);

            const int32_t y0 = static_cast<int32_t>(std::floor(gy));
            const int32_t x0 = static_cast<int32_t>(std::floor(gx));
            const int32_t y1 = y0 + 1;
            const int32_t x1 = x0 + 1;
            const float   wy1 = static_cast<float>(gy - static_cast<double>(y0));
            const float   wx1 = static_cast<float>(gx - static_cast<double>(x0));
            const float   wy0 = 1.0f - wy1;
            const float   wx0 = 1.0f - wx1;

            const int32_t ys[4] = {y0, y0, y1, y1};
            const int32_t xs[4] = {x0, x1, x0, x1};
            const float   ws[4] = {wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1};

            float* dst = out.data() + static_cast<size_t>(h * grid_w + w) * hidden_size;
            for (int k = 0; k < 4; ++k) {
                if (ys[k] < 0 || ys[k] >= side_i || xs[k] < 0 || xs[k] >= side_i || ws[k] == 0.0f) {
                    continue;
                }
                const float* src = pos_table_f32.data() +
                                   static_cast<size_t>(ys[k] * side_i + xs[k]) * hidden_size;
                const float wk = ws[k];
                for (uint32_t d = 0u; d < hidden_size; ++d) {
                    dst[d] += wk * src[d];
                }
            }
        }
    }
    return out;
}

MuseVisionEncoder::~MuseVisionEncoder() {
    release_gpu_lease();
}

int64_t MuseVisionEncoder::now_steady_ns(const core::IClock* override_clk) const noexcept {
    const core::IClock* clk = override_clk ? override_clk : cfg_.clock;
    if (clk != nullptr) {
        return clk->steady_ns();
    }
    core::RealClock rc;
    return rc.steady_ns();
}

struct VisionDynamicPoolEstimate {
    uint64_t full_bytes      = 0u;
    uint64_t streaming_bytes = 0u;
};

core::Result<VisionDynamicPoolEstimate> estimate_vision_dynamic_pool_bytes_impl(
    const std::filesystem::path& mmproj_path,
    const core::IFileSystem* fs) {
    core::RealFileSystem real_fs;
    const core::IFileSystem& io = fs ? *fs : real_fs;

    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.validate_tensor_bounds = true;
    auto gguf_res = core::read_gguf_sharded(mmproj_path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    auto spec_res = parse_muse_vision_spec(gguf_res.value());
    if (!spec_res.ok()) {
        return spec_res.status();
    }
    const auto& spec = spec_res.value();
    const auto& gguf = gguf_res.value();

    const uint32_t D = spec.hidden_size;
    auto mat_bytes = [&](std::string_view name) -> uint64_t {
        if (const auto* ti = gguf.find_tensor(name); ti != nullptr && ti->n_dims >= 2u) {
            const auto q = kernels::quant_id_from_gguf(ti->quant_type);
            return align_up_256(kernels::repacked_matrix_bytes(
                q, static_cast<uint32_t>(ti->dims[1]), static_cast<uint32_t>(ti->dims[0])));
        }
        return 0u;
    };

    uint64_t common_b = 8192ull;
    common_b += align_up_256(static_cast<uint64_t>(D) * 3u * spec.patch_size * spec.patch_size * sizeof(float));
    common_b += 5ull * align_up_256(static_cast<uint64_t>(D) * sizeof(float)); // patch_b + pre/post_ln
    common_b += mat_bytes("mm.0.weight");
    common_b += mat_bytes("mm.1.weight");
    common_b += mat_bytes("mm.2.weight");
    common_b += align_up_256(static_cast<uint64_t>(spec.mm0_out) * sizeof(float));
    common_b += align_up_256(static_cast<uint64_t>(spec.mm1_out) * sizeof(float));
    common_b += align_up_256(static_cast<uint64_t>(spec.projection_dim) * sizeof(float));

    uint64_t max_layer_b = 0u;
    uint64_t all_layer_b = 0u;
    for (uint32_t l = 0u; l < spec.n_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        uint64_t lb = 0u;
        lb += mat_bytes(p + "attn_q.weight");
        lb += mat_bytes(p + "attn_k.weight");
        lb += mat_bytes(p + "attn_v.weight");
        lb += mat_bytes(p + "attn_out.weight");
        lb += mat_bytes(p + "ffn_up.weight");
        lb += mat_bytes(p + "ffn_down.weight");
        lb += 9ull * align_up_256(static_cast<uint64_t>(D) * sizeof(float));
        lb += align_up_256(static_cast<uint64_t>(spec.ffn_size) * sizeof(float));
        lb = align_up_256(lb + 2048ull);
        max_layer_b = std::max(max_layer_b, lb);
        all_layer_b += lb;
    }

    const uint64_t scratch_b = compute_scratch_bytes(spec);
    VisionDynamicPoolEstimate est{};
    est.full_bytes      = align_up_256(common_b + all_layer_b + scratch_b + 65536ull);
    est.streaming_bytes = align_up_256(common_b + max_layer_b + scratch_b + 65536ull);
    return est;
}

bool should_downgrade_vision_to_lazy_gpu(const VisionPoolSizingInput& in) noexcept {
    return !in.lazy_gpu &&
           in.has_rank0_headroom &&
           in.full_vram_bytes > 0u &&
           in.full_vram_bytes > in.rank0_headroom_bytes;
}

uint64_t compute_vision_dynamic_pool_extra_bytes(const VisionPoolSizingInput& in) noexcept {
    if (in.full_vram_bytes == 0u) {
        return 0u;
    }
    const uint64_t stream_need =
        (in.streaming_vram_bytes > 0u)
            ? std::min<uint64_t>(in.streaming_vram_bytes, in.full_vram_bytes)
            : in.full_vram_bytes;
    if (!in.has_rank0_headroom) {
        return in.full_vram_bytes;
    }
    if (in.rank0_headroom_bytes >= in.full_vram_bytes) {
        return in.full_vram_bytes;
    }
    // Tight VRAM (full_vram_bytes > rank0_headroom_bytes): even when lazy_gpu == false
    // (--no-mmproj-lazy-gpu), automatically downgrade to lazy streaming GPU sizing so we
    // never trip the Local VRAM guard.
    if (in.existing_dyn_pool_bytes >= stream_need) {
        return 0u;
    }
    const uint64_t deficit = stream_need - in.existing_dyn_pool_bytes;
    if (deficit <= in.rank0_headroom_bytes) {
        return deficit;
    }
    // Even streaming mode exceeds available local VRAM headroom: add 0 extra bytes so
    // MuseVisionEncoder cleanly falls back to CPU ViT without OOMing.
    return 0u;
}

core::Result<uint64_t> MuseVisionEncoder::estimate_required_dynamic_pool_bytes(
    const std::filesystem::path& mmproj_path,
    const core::IFileSystem* fs) {
    auto est = estimate_vision_dynamic_pool_bytes_impl(mmproj_path, fs);
    if (!est.ok()) {
        return est.status();
    }
    return est.value().full_bytes;
}

core::Result<uint64_t> MuseVisionEncoder::estimate_streaming_dynamic_pool_bytes(
    const std::filesystem::path& mmproj_path,
    const core::IFileSystem* fs) {
    auto est = estimate_vision_dynamic_pool_bytes_impl(mmproj_path, fs);
    if (!est.ok()) {
        return est.status();
    }
    return est.value().streaming_bytes;
}

bool MuseVisionEncoder::is_image_cached(std::span<const uint8_t> raw_image_bytes) const {
    if (!loaded_) {
        return false;
    }
    auto dims_res = probe_image_dimensions(raw_image_bytes);
    if (!dims_res.ok()) {
        return false;
    }
    auto grid_res = compute_smart_resize_grid(
        dims_res.value().height, dims_res.value().width, spec_.preprocess_config());
    if (!grid_res.ok()) {
        return false;
    }
    const auto key = compute_vision_cache_key(
        raw_image_bytes, spec_.mmproj_fingerprint, grid_res.value().grid_h, grid_res.value().grid_w);
    return cache_.contains(key);
}

core::Status MuseVisionEncoder::load(
    const MuseVisionConfig& cfg,
    const core::IFileSystem* fs) {
    release_gpu_lease();
    loaded_ = false;

    core::RealFileSystem real_fs;
    const core::IFileSystem& io = fs ? *fs : real_fs;

    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.validate_tensor_bounds = true;
    auto gguf_res = core::read_gguf_sharded(cfg.mmproj_path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf = gguf_res.value();

    auto spec_res = parse_muse_vision_spec(gguf);
    if (!spec_res.ok()) {
        return spec_res.status();
    }
    const MuseVisionSpec sp = std::move(spec_res.value());
    const uint32_t D        = sp.hidden_size;
    const uint32_t FFN      = sp.ffn_size;
    const uint64_t patch_n  = static_cast<uint64_t>(D) * 3u * sp.patch_size * sp.patch_size;

    // 1. Patch conv W0 (+ optional temporal W1 summed into effective 2D kernel)
    auto pw0 = read_gguf_tensor_f32(gguf, io, "v.patch_embd.weight", patch_n, true);
    if (!pw0.ok()) return pw0.status();
    auto pw1 = read_gguf_tensor_f32(gguf, io, "v.patch_embd.weight.1", patch_n, false);
    if (!pw1.ok()) return pw1.status();
    std::vector<float> patch_eff = std::move(pw0.value());
    if (!pw1.value().empty()) {
        for (size_t i = 0u; i < patch_eff.size(); ++i) {
            patch_eff[i] += pw1.value()[i];
        }
    }
    auto pb = read_gguf_tensor_f32(gguf, io, "v.patch_embd.bias", D, false);
    if (!pb.ok()) return pb.status();

    // 2. Position embedding table + pre_ln + post_ln
    auto pos = read_gguf_tensor_f32(
        gguf, io, "v.position_embd.weight",
        static_cast<uint64_t>(sp.pos_emb_side) * sp.pos_emb_side * D, true);
    if (!pos.ok()) return pos.status();

    auto pre_w  = read_gguf_tensor_f32(gguf, io, "v.pre_ln.weight", D, false);
    auto pre_b  = read_gguf_tensor_f32(gguf, io, "v.pre_ln.bias", D, false);
    auto post_w = read_gguf_tensor_f32(gguf, io, "v.post_ln.weight", D, false);
    auto post_b = read_gguf_tensor_f32(gguf, io, "v.post_ln.bias", D, false);
    if (!pre_w.ok()) return pre_w.status();
    if (!pre_b.ok()) return pre_b.status();
    if (!post_w.ok()) return post_w.status();
    if (!post_b.ok()) return post_b.status();

    // 3. Per-layer ViT weights repacked into host RAM (0 bytes VRAM at idle!)
    std::vector<HostLayerWeights> layers(sp.n_layers);
    uint64_t max_layer_b = 0u;
    uint64_t all_layer_b = 0u;

    for (uint32_t l = 0u; l < sp.n_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        auto& lw = layers[l];

        auto ln1w = read_gguf_tensor_f32(gguf, io, p + "ln1.weight", D, true);
        auto ln1b = read_gguf_tensor_f32(gguf, io, p + "ln1.bias", D, true);
        auto ln2w = read_gguf_tensor_f32(gguf, io, p + "ln2.weight", D, true);
        auto ln2b = read_gguf_tensor_f32(gguf, io, p + "ln2.bias", D, true);
        auto qb   = read_gguf_tensor_f32(gguf, io, p + "attn_q.bias", D, false);
        auto kb   = read_gguf_tensor_f32(gguf, io, p + "attn_k.bias", D, false);
        auto vb   = read_gguf_tensor_f32(gguf, io, p + "attn_v.bias", D, false);
        auto ob   = read_gguf_tensor_f32(gguf, io, p + "attn_out.bias", D, false);
        auto ub   = read_gguf_tensor_f32(gguf, io, p + "ffn_up.bias", FFN, false);
        auto db   = read_gguf_tensor_f32(gguf, io, p + "ffn_down.bias", D, false);
        if (!ln1w.ok()) return ln1w.status();
        if (!ln1b.ok()) return ln1b.status();
        if (!ln2w.ok()) return ln2w.status();
        if (!ln2b.ok()) return ln2b.status();
        if (!qb.ok()) return qb.status();
        if (!kb.ok()) return kb.status();
        if (!vb.ok()) return vb.status();
        if (!ob.ok()) return ob.status();
        if (!ub.ok()) return ub.status();
        if (!db.ok()) return db.status();

        lw.ln1_w      = std::move(ln1w.value());
        lw.ln1_b      = std::move(ln1b.value());
        lw.ln2_w      = std::move(ln2w.value());
        lw.ln2_b      = std::move(ln2b.value());
        lw.attn_q_b   = std::move(qb.value());
        lw.attn_k_b   = std::move(kb.value());
        lw.attn_v_b   = std::move(vb.value());
        lw.attn_out_b = std::move(ob.value());
        lw.ffn_up_b   = std::move(ub.value());
        lw.ffn_down_b = std::move(db.value());

        auto load_m = [&](const std::string& nm, uint32_t r, uint32_t c, HostRepackedMatrix& dst) {
            return load_host_repacked_matrix(
                gguf, io, nm, r, c, dst.rows, dst.cols, dst.quant, dst.repacked_bytes, dst.raw_gguf_bytes);
        };
        if (auto st = load_m(p + "attn_q.weight", D, D, lw.attn_q_w); !st.ok()) return st;
        if (auto st = load_m(p + "attn_k.weight", D, D, lw.attn_k_w); !st.ok()) return st;
        if (auto st = load_m(p + "attn_v.weight", D, D, lw.attn_v_w); !st.ok()) return st;
        if (auto st = load_m(p + "attn_out.weight", D, D, lw.attn_out_w); !st.ok()) return st;
        if (auto st = load_m(p + "ffn_up.weight", FFN, D, lw.ffn_up_w); !st.ok()) return st;
        if (auto st = load_m(p + "ffn_down.weight", D, FFN, lw.ffn_down_w); !st.ok()) return st;

        uint64_t lb = 0u;
        lb += align_up_256(lw.attn_q_w.repacked_bytes.size());
        lb += align_up_256(lw.attn_k_w.repacked_bytes.size());
        lb += align_up_256(lw.attn_v_w.repacked_bytes.size());
        lb += align_up_256(lw.attn_out_w.repacked_bytes.size());
        lb += align_up_256(lw.ffn_up_w.repacked_bytes.size());
        lb += align_up_256(lw.ffn_down_w.repacked_bytes.size());
        lb += 9ull * align_up_256(static_cast<uint64_t>(D) * sizeof(float));
        lb += align_up_256(static_cast<uint64_t>(FFN) * sizeof(float));
        lb = align_up_256(lb + 2048ull);
        max_layer_b = std::max(max_layer_b, lb);
        all_layer_b += lb;
    }

    // 4. Spatial projector mm.0 / mm.1 / mm.2
    const uint32_t mm_in = D * sp.spatial_merge_size * sp.spatial_merge_size;
    HostRepackedMatrix mm0_w{}, mm1_w{}, mm2_w{};
    if (auto st = load_host_repacked_matrix(
            gguf, io, "mm.0.weight", sp.mm0_out, mm_in, mm0_w.rows, mm0_w.cols, mm0_w.quant,
            mm0_w.repacked_bytes, mm0_w.raw_gguf_bytes); !st.ok()) {
        return st;
    }
    if (auto st = load_host_repacked_matrix(
            gguf, io, "mm.1.weight", sp.mm1_out, sp.mm0_out, mm1_w.rows, mm1_w.cols, mm1_w.quant,
            mm1_w.repacked_bytes, mm1_w.raw_gguf_bytes); !st.ok()) {
        return st;
    }
    if (auto st = load_host_repacked_matrix(
            gguf, io, "mm.2.weight", sp.projection_dim, sp.mm1_out, mm2_w.rows, mm2_w.cols, mm2_w.quant,
            mm2_w.repacked_bytes, mm2_w.raw_gguf_bytes); !st.ok()) {
        return st;
    }
    auto mm0b = read_gguf_tensor_f32(gguf, io, "mm.0.bias", sp.mm0_out, false);
    auto mm1b = read_gguf_tensor_f32(gguf, io, "mm.1.bias", sp.mm1_out, false);
    auto mm2b = read_gguf_tensor_f32(gguf, io, "mm.2.bias", sp.projection_dim, false);
    if (!mm0b.ok()) return mm0b.status();
    if (!mm1b.ok()) return mm1b.status();
    if (!mm2b.ok()) return mm2b.status();

    uint64_t common_b = 8192ull;
    common_b += align_up_256(patch_eff.size() * sizeof(float));
    common_b += 5ull * align_up_256(static_cast<uint64_t>(D) * sizeof(float));
    common_b += align_up_256(mm0_w.repacked_bytes.size());
    common_b += align_up_256(mm1_w.repacked_bytes.size());
    common_b += align_up_256(mm2_w.repacked_bytes.size());
    common_b += align_up_256(static_cast<uint64_t>(sp.mm0_out) * sizeof(float));
    common_b += align_up_256(static_cast<uint64_t>(sp.mm1_out) * sizeof(float));
    common_b += align_up_256(static_cast<uint64_t>(sp.projection_dim) * sizeof(float));

    const uint64_t scratch_b = compute_scratch_bytes(sp);

    cfg_                  = cfg;
    spec_                 = sp;
    patch_embd_eff_f32_   = std::move(patch_eff);
    patch_embd_bias_f32_  = std::move(pb.value());
    pos_embd_f32_         = std::move(pos.value());
    pre_ln_w_             = std::move(pre_w.value());
    pre_ln_b_             = std::move(pre_b.value());
    post_ln_w_            = std::move(post_w.value());
    post_ln_b_            = std::move(post_b.value());
    host_layers_          = std::move(layers);
    mm0_w_                = std::move(mm0_w);
    mm1_w_                = std::move(mm1_w);
    mm2_w_                = std::move(mm2_w);
    mm0_b_                = std::move(mm0b.value());
    mm1_b_                = std::move(mm1b.value());
    mm2_b_                = std::move(mm2b.value());
    max_layer_gpu_bytes_  = max_layer_b;
    all_layers_gpu_bytes_ = all_layer_b;
    common_gpu_bytes_     = common_b;
    scratch_gpu_bytes_    = scratch_b;
    full_vram_bytes_      = align_up_256(common_b + all_layer_b + scratch_b + 65536ull);
    streaming_vram_bytes_ = align_up_256(common_b + max_layer_b + scratch_b + 65536ull);

    cache_.clear();
    cache_.set_budget_bytes(cfg.cache_ram_bytes);
    pixel_decodes_total_.store(0u, std::memory_order_release);
    loaded_ = true;
    return core::Status::Ok();
}

bool MuseVisionEncoder::is_gpu_resident() const noexcept {
    return gpu_lease_.active() && gpu_resident_bytes_.load(std::memory_order_acquire) > 0u;
}

uint64_t MuseVisionEncoder::required_vram_bytes() const noexcept {
    return full_vram_bytes_;
}

void MuseVisionEncoder::release_gpu_lease() noexcept {
    gpu_lease_.release();
    gpu_device_id_      = -1;
    gpu_streaming_mode_ = false;
    gpu_patch_w_        = nullptr;
    gpu_patch_b_        = nullptr;
    gpu_pre_ln_w_       = nullptr;
    gpu_pre_ln_b_       = nullptr;
    gpu_post_ln_w_      = nullptr;
    gpu_post_ln_b_      = nullptr;
    gpu_mm0_w_          = kernels::WeightTensor{};
    gpu_mm1_w_          = kernels::WeightTensor{};
    gpu_mm2_w_          = kernels::WeightTensor{};
    gpu_mm0_b_          = nullptr;
    gpu_mm1_b_          = nullptr;
    gpu_mm2_b_          = nullptr;
    gpu_layers_.clear();
    gpu_stream_slot_dev_ = nullptr;
    gpu_scratch_         = GpuScratchViews{};
    gpu_resident_bytes_.store(0u, std::memory_order_release);
}

bool MuseVisionEncoder::tick_ttl(const core::IClock* clock) noexcept {
    if (!loaded_ || !cfg_.lazy_gpu || !is_gpu_resident()) {
        return false;
    }
    const int64_t last_ns = last_used_steady_ns_.load(std::memory_order_acquire);
    const int64_t now_ns  = now_steady_ns(clock);
    const int64_t ttl_ns  = static_cast<int64_t>(cfg_.gpu_ttl_sec) * 1'000'000'000LL;
    if (now_ns - last_ns >= ttl_ns) {
        release_gpu_lease();
        return true;
    }
    return false;
}

core::Status MuseVisionEncoder::upload_layer_to_slot(
    int device_id,
    const HostLayerWeights& src,
    uint8_t* slot_base_dev,
    GpuLayerView& out_view) const {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)device_id; (void)src; (void)slot_base_dev; (void)out_view;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "vision GPU upload requires HIP");
#else
    SlabCursor cur{slot_base_dev, max_layer_gpu_bytes_, 0u};
    auto upload_f32 = [&](const std::vector<float>& v, const float*& dst) -> core::Status {
        if (v.empty()) {
            dst = nullptr;
            return core::Status::Ok();
        }
        const uint64_t bytes = static_cast<uint64_t>(v.size()) * sizeof(float);
        auto sl = cur.alloc(bytes);
        if (!sl.ok()) return sl.status();
        if (auto st = h2d_copy(device_id, sl.value(), v.data(), static_cast<size_t>(bytes)); !st.ok()) {
            return st;
        }
        dst = static_cast<const float*>(sl.value());
        return core::Status::Ok();
    };
    auto upload_mat = [&](const HostRepackedMatrix& m, kernels::WeightTensor& dst) -> core::Status {
        auto sl = cur.alloc(m.repacked_bytes.size());
        if (!sl.ok()) return sl.status();
        if (auto st = h2d_copy(device_id, sl.value(), m.repacked_bytes.data(), m.repacked_bytes.size()); !st.ok()) {
            return st;
        }
        dst = kernels::WeightTensor::make_repacked(sl.value(), m.rows, m.cols, m.quant);
        dst.fp8_w_scale = kernels::compute_tile32x256_fp8_w_scale(m.quant, m.repacked_bytes, m.rows, m.cols);
        return core::Status::Ok();
    };

    out_view = GpuLayerView{};
    if (auto st = upload_f32(src.ln1_w, out_view.ln1_w); !st.ok()) return st;
    if (auto st = upload_f32(src.ln1_b, out_view.ln1_b); !st.ok()) return st;
    if (auto st = upload_f32(src.ln2_w, out_view.ln2_w); !st.ok()) return st;
    if (auto st = upload_f32(src.ln2_b, out_view.ln2_b); !st.ok()) return st;
    if (auto st = upload_f32(src.attn_q_b, out_view.attn_q_b); !st.ok()) return st;
    if (auto st = upload_f32(src.attn_k_b, out_view.attn_k_b); !st.ok()) return st;
    if (auto st = upload_f32(src.attn_v_b, out_view.attn_v_b); !st.ok()) return st;
    if (auto st = upload_f32(src.attn_out_b, out_view.attn_out_b); !st.ok()) return st;
    if (auto st = upload_f32(src.ffn_up_b, out_view.ffn_up_b); !st.ok()) return st;
    if (auto st = upload_f32(src.ffn_down_b, out_view.ffn_down_b); !st.ok()) return st;
    if (auto st = upload_mat(src.attn_q_w, out_view.attn_q_w); !st.ok()) return st;
    if (auto st = upload_mat(src.attn_k_w, out_view.attn_k_w); !st.ok()) return st;
    if (auto st = upload_mat(src.attn_v_w, out_view.attn_v_w); !st.ok()) return st;
    if (auto st = upload_mat(src.attn_out_w, out_view.attn_out_w); !st.ok()) return st;
    if (auto st = upload_mat(src.ffn_up_w, out_view.ffn_up_w); !st.ok()) return st;
    if (auto st = upload_mat(src.ffn_down_w, out_view.ffn_down_w); !st.ok()) return st;
    return core::Status::Ok();
#endif
}

core::Status MuseVisionEncoder::acquire_gpu_lease(runtime::VramArena& arena) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseVisionEncoder not loaded");
    }
    if (is_gpu_resident()) {
        last_used_steady_ns_.store(now_steady_ns(), std::memory_order_release);
        return core::Status::Ok();
    }
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)arena;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "MuseVisionEncoder GPU lease requires HIP");
#else
    runtime::LeaseRequest lreq{};
    lreq.owner_kind = runtime::LeaseOwnerKind::VisionEncoder;
    lreq.bytes      = full_vram_bytes_;
    lreq.priority   = 10;
    lreq.evictable  = true;

    bool streaming = false;
    auto lease_res = arena.try_lease_dynamic(lreq);
    if (!lease_res.ok()) {
        lreq.bytes = streaming_vram_bytes_;
        lease_res  = arena.try_lease_dynamic(lreq);
        if (!lease_res.ok()) {
            return lease_res.status();
        }
        streaming = true;
    }

    gpu_lease_          = std::move(lease_res.value());
    gpu_device_id_      = arena.device_id();
    gpu_streaming_mode_ = streaming;

    SlabCursor cur{static_cast<uint8_t*>(gpu_lease_.data()), gpu_lease_.size_bytes(), 0u};

    auto upload_f32 = [&](const std::vector<float>& v, const float*& dst) -> core::Status {
        if (v.empty()) {
            dst = nullptr;
            return core::Status::Ok();
        }
        const uint64_t bytes = static_cast<uint64_t>(v.size()) * sizeof(float);
        auto sl = cur.alloc(bytes);
        if (!sl.ok()) return sl.status();
        if (auto st = h2d_copy(gpu_device_id_, sl.value(), v.data(), static_cast<size_t>(bytes)); !st.ok()) {
            return st;
        }
        dst = static_cast<const float*>(sl.value());
        return core::Status::Ok();
    };
    auto upload_mat = [&](const HostRepackedMatrix& m, kernels::WeightTensor& dst) -> core::Status {
        auto sl = cur.alloc(m.repacked_bytes.size());
        if (!sl.ok()) return sl.status();
        if (auto st = h2d_copy(gpu_device_id_, sl.value(), m.repacked_bytes.data(), m.repacked_bytes.size()); !st.ok()) {
            return st;
        }
        dst = kernels::WeightTensor::make_repacked(sl.value(), m.rows, m.cols, m.quant);
        dst.fp8_w_scale = kernels::compute_tile32x256_fp8_w_scale(m.quant, m.repacked_bytes, m.rows, m.cols);
        return core::Status::Ok();
    };

    auto fail_cleanup = [&](core::Status st) {
        release_gpu_lease();
        return st;
    };

    if (auto st = upload_f32(patch_embd_eff_f32_, gpu_patch_w_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_f32(patch_embd_bias_f32_, gpu_patch_b_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_f32(pre_ln_w_, gpu_pre_ln_w_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_f32(pre_ln_b_, gpu_pre_ln_b_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_f32(post_ln_w_, gpu_post_ln_w_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_f32(post_ln_b_, gpu_post_ln_b_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_mat(mm0_w_, gpu_mm0_w_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_mat(mm1_w_, gpu_mm1_w_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_mat(mm2_w_, gpu_mm2_w_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_f32(mm0_b_, gpu_mm0_b_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_f32(mm1_b_, gpu_mm1_b_); !st.ok()) return fail_cleanup(st);
    if (auto st = upload_f32(mm2_b_, gpu_mm2_b_); !st.ok()) return fail_cleanup(st);

    if (!streaming) {
        gpu_layers_.resize(spec_.n_layers);
        for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
            auto sl = cur.alloc(max_layer_gpu_bytes_);
            if (!sl.ok()) return fail_cleanup(sl.status());
            if (auto st = upload_layer_to_slot(
                    gpu_device_id_, host_layers_[l], static_cast<uint8_t*>(sl.value()), gpu_layers_[l]); !st.ok()) {
                return fail_cleanup(st);
            }
        }
    } else {
        auto sl = cur.alloc(max_layer_gpu_bytes_);
        if (!sl.ok()) return fail_cleanup(sl.status());
        gpu_stream_slot_dev_ = static_cast<uint8_t*>(sl.value());
    }

    // Sub-allocate activation scratch inside the same DynamicLease (0 extra hipMalloc!)
    const uint32_t max_side   = std::max<uint32_t>(spec_.patch_size * spec_.spatial_merge_size, spec_.image_size);
    const uint32_t max_grid   = max_side / spec_.patch_size;
    const uint32_t max_n      = max_grid * max_grid;
    const uint32_t m2         = spec_.spatial_merge_size * spec_.spatial_merge_size;
    const uint32_t max_merged = std::max<uint32_t>(1u, max_n / m2);
    const uint32_t D          = spec_.hidden_size;
    const uint32_t FFN        = spec_.ffn_size;
    const uint32_t mm_in      = D * m2;

    auto alloc_typed = [&]<typename T>(uint64_t bytes, T*& dst) -> core::Status {
        auto sl = cur.alloc(bytes);
        if (!sl.ok()) return sl.status();
        dst = static_cast<T*>(sl.value());
        return core::Status::Ok();
    };

    if (auto st = alloc_typed(static_cast<uint64_t>(3u) * max_side * max_side * sizeof(float), gpu_scratch_.img_chw_f32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * D * sizeof(float), gpu_scratch_.pos_emb_f32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * sizeof(uint32_t), gpu_scratch_.win_idx_u32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * sizeof(uint32_t), gpu_scratch_.inv_idx_u32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * sizeof(uint32_t), gpu_scratch_.win_start_u32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * sizeof(uint32_t), gpu_scratch_.win_end_u32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * sizeof(uint32_t), gpu_scratch_.pos_x_u32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * sizeof(uint32_t), gpu_scratch_.pos_y_u32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * D * sizeof(float), gpu_scratch_.hidden_f32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * D * sizeof(float), gpu_scratch_.hidden2_f32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * D * sizeof(uint16_t), gpu_scratch_.norm_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * D * sizeof(uint16_t), gpu_scratch_.q_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * D * sizeof(uint16_t), gpu_scratch_.k_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * D * sizeof(uint16_t), gpu_scratch_.v_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * D * sizeof(uint16_t), gpu_scratch_.attn_out_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_n) * FFN * sizeof(uint16_t), gpu_scratch_.ffn_up_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_merged) * mm_in * sizeof(uint16_t), gpu_scratch_.merged_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_merged) * spec_.mm0_out * sizeof(uint16_t), gpu_scratch_.mm0_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_merged) * spec_.mm1_out * sizeof(uint16_t), gpu_scratch_.mm1_f16); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_merged) * spec_.projection_dim * sizeof(float), gpu_scratch_.mm2_f32); !st.ok()) return fail_cleanup(st);
    if (auto st = alloc_typed(static_cast<uint64_t>(max_merged) * spec_.projection_dim * sizeof(uint16_t), gpu_scratch_.out_f16); !st.ok()) return fail_cleanup(st);

    size_t max_gs = 256u;
    for (uint32_t t_probe : {1u, 16u, max_n}) {
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(D, D, t_probe, 0u));
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(FFN, D, t_probe, 0u));
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(D, FFN, t_probe, 0u));
    }
    for (uint32_t t_probe : {1u, 16u, max_merged}) {
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(spec_.mm0_out, mm_in, t_probe, 0u));
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(spec_.mm1_out, spec_.mm0_out, t_probe, 0u));
        max_gs = std::max(max_gs, kernels::gemm_required_scratch_bytes(spec_.projection_dim, spec_.mm1_out, t_probe, 0u));
    }
    gpu_scratch_.gemm_bytes = align_up_256(max_gs);
    if (auto st = alloc_typed(gpu_scratch_.gemm_bytes, gpu_scratch_.gemm_scratch); !st.ok()) return fail_cleanup(st);

    gpu_resident_bytes_.store(gpu_lease_.size_bytes(), std::memory_order_release);
    gpu_leases_total_.fetch_add(1u, std::memory_order_acq_rel);
    last_used_steady_ns_.store(now_steady_ns(), std::memory_order_release);
    return core::Status::Ok();
#endif
}

core::Result<CachedVisionEmbedding> MuseVisionEncoder::encode_preprocessed_cpu(
    const PreprocessedImage& pre) const {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseVisionEncoder not loaded");
    }
    const uint32_t gh = pre.grid.grid_h;
    const uint32_t gw = pre.grid.grid_w;
    const uint32_t N  = gh * gw;
    const uint32_t D  = spec_.hidden_size;
    const uint32_t P  = spec_.patch_size;
    const uint32_t FFN = spec_.ffn_size;
    const uint32_t H_img = pre.grid.resized_height;
    const uint32_t W_img = pre.grid.resized_width;
    const size_t   plane = static_cast<size_t>(H_img) * W_img;

    const auto pos_emb = interpolate_muse_pos_embed_f32(
        pos_embd_f32_, spec_.pos_emb_side, D, gh, gw, spec_.use_ij_pos_encoding);
    const auto plan = build_muse_window_plan(gh, gw, spec_.pos_emb_side);

    // 1. Patch conv + pos embed + window permutation
    std::vector<float> hidden(static_cast<size_t>(N) * D, 0.0f);
    const size_t k_stride = static_cast<size_t>(3u) * P * P;
    for (uint32_t wi = 0u; wi < N; ++wi) {
        const uint32_t oi = plan.window_index[wi];
        const uint32_t ph = oi / gw;
        const uint32_t pw = oi % gw;
        const uint32_t y0 = ph * P;
        const uint32_t x0 = pw * P;
        float* dst = hidden.data() + static_cast<size_t>(wi) * D;
        for (uint32_t d = 0u; d < D; ++d) {
            const float* wd = patch_embd_eff_f32_.data() + static_cast<size_t>(d) * k_stride;
            double acc = patch_embd_bias_f32_.empty() ? 0.0 : static_cast<double>(patch_embd_bias_f32_[d]);
            for (uint32_t c = 0u; c < 3u; ++c) {
                const float* img_c = pre.chw_f32.data() + static_cast<size_t>(c) * plane;
                const float* wc    = wd + static_cast<size_t>(c) * P * P;
                for (uint32_t ky = 0u; ky < P; ++ky) {
                    const float* irow = img_c + static_cast<size_t>(y0 + ky) * W_img + x0;
                    const float* wrow = wc + static_cast<size_t>(ky) * P;
                    for (uint32_t kx = 0u; kx < P; ++kx) {
                        acc += static_cast<double>(irow[kx]) * static_cast<double>(wrow[kx]);
                    }
                }
            }
            dst[d] = static_cast<float>(acc) + pos_emb[static_cast<size_t>(oi) * D + d];
        }
    }

    // 2. Optional v.pre_ln
    if (!pre_ln_w_.empty()) {
        std::vector<float> normed(hidden.size(), 0.0f);
        cpu_layernorm_rows(hidden.data(), pre_ln_w_.data(), pre_ln_b_.empty() ? nullptr : pre_ln_b_.data(),
                           normed.data(), N, D, spec_.layer_norm_eps);
        hidden.swap(normed);
    }

    // 3. ViT transformer blocks
    std::vector<float> norm_buf(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> q_buf(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> k_buf(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> v_buf(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> attn_out(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> delta(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> ffn_up(static_cast<size_t>(N) * FFN, 0.0f);

    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const auto& lw = host_layers_[l];
        cpu_layernorm_rows(hidden.data(), lw.ln1_w.data(), lw.ln1_b.data(), norm_buf.data(), N, D, spec_.layer_norm_eps);

        auto run_lin = [](const float* x, uint32_t nt, const HostRepackedMatrix& m, const std::vector<float>& b, float* y) {
            return cpu_linear_quant(x, nt, m.cols, m.rows, m.quant, m.raw_gguf_bytes, b.empty() ? nullptr : b.data(), y);
        };
        if (auto st = run_lin(norm_buf.data(), N, lw.attn_q_w, lw.attn_q_b, q_buf.data()); !st.ok()) return st;
        if (auto st = run_lin(norm_buf.data(), N, lw.attn_k_w, lw.attn_k_b, k_buf.data()); !st.ok()) return st;
        if (auto st = run_lin(norm_buf.data(), N, lw.attn_v_w, lw.attn_v_b, v_buf.data()); !st.ok()) return st;

        cpu_apply_rope2d(q_buf.data(), plan.pos_x_win, plan.pos_y_win, N, spec_.n_heads, spec_.head_dim, 10000.0f);
        cpu_apply_rope2d(k_buf.data(), plan.pos_x_win, plan.pos_y_win, N, spec_.n_heads, spec_.head_dim, 10000.0f);

        const bool is_full = is_muse_vision_full_attn_layer(l, spec_.n_layers);
        cpu_vision_attention(q_buf.data(), k_buf.data(), v_buf.data(), attn_out.data(), plan, is_full, spec_.n_heads, spec_.head_dim);

        if (auto st = run_lin(attn_out.data(), N, lw.attn_out_w, lw.attn_out_b, delta.data()); !st.ok()) return st;
        for (size_t i = 0u; i < hidden.size(); ++i) hidden[i] += delta[i];

        cpu_layernorm_rows(hidden.data(), lw.ln2_w.data(), lw.ln2_b.data(), norm_buf.data(), N, D, spec_.layer_norm_eps);
        if (auto st = run_lin(norm_buf.data(), N, lw.ffn_up_w, lw.ffn_up_b, ffn_up.data()); !st.ok()) return st;
        for (float& x : ffn_up) {
            x = 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
        }
        if (auto st = run_lin(ffn_up.data(), N, lw.ffn_down_w, lw.ffn_down_b, delta.data()); !st.ok()) return st;
        for (size_t i = 0u; i < hidden.size(); ++i) hidden[i] += delta[i];
    }

    // 4. Un-permute window order & apply v.post_ln
    std::vector<float> unperm(static_cast<size_t>(N) * D, 0.0f);
    for (uint32_t wi = 0u; wi < N; ++wi) {
        const uint32_t oi = plan.inv_window_index[wi];
        std::memcpy(unperm.data() + static_cast<size_t>(oi) * D,
                    hidden.data() + static_cast<size_t>(wi) * D,
                    static_cast<size_t>(D) * sizeof(float));
    }
    if (!post_ln_w_.empty()) {
        std::vector<float> post(unperm.size(), 0.0f);
        cpu_layernorm_rows(unperm.data(), post_ln_w_.data(), post_ln_b_.empty() ? nullptr : post_ln_b_.data(),
                           post.data(), N, D, spec_.layer_norm_eps);
        unperm.swap(post);
    }

    // 5. 2x2 Pixel Shuffle with (m^2, D) -> (D, m^2) channel-major transpose
    const uint32_t ms    = spec_.spatial_merge_size;
    const uint32_t m2    = ms * ms;
    const uint32_t mh    = pre.grid.merged_h;
    const uint32_t mw    = pre.grid.merged_w;
    const uint32_t n_vis = mh * mw;
    const uint32_t mm_in = D * m2;
    std::vector<float> merged(static_cast<size_t>(n_vis) * mm_in, 0.0f);
    for (uint32_t bh = 0u; bh < mh; ++bh) {
        for (uint32_t bw = 0u; bw < mw; ++bw) {
            float* dst = merged.data() + static_cast<size_t>(bh * mw + bw) * mm_in;
            for (uint32_t c = 0u; c < D; ++c) {
                for (uint32_t s = 0u; s < m2; ++s) {
                    const uint32_t ph = bh * ms + (s / ms);
                    const uint32_t pw = bw * ms + (s % ms);
                    dst[c * m2 + s] = unperm[static_cast<size_t>(ph * gw + pw) * D + c];
                }
            }
        }
    }

    // 6. 3-layer GELU projector mm.0 -> mm.1 -> mm.2 + perception_emb_norm (weightless RMSNorm)
    std::vector<float> h0(static_cast<size_t>(n_vis) * spec_.mm0_out, 0.0f);
    std::vector<float> h1(static_cast<size_t>(n_vis) * spec_.mm1_out, 0.0f);
    std::vector<float> h2(static_cast<size_t>(n_vis) * spec_.projection_dim, 0.0f);
    if (auto st = cpu_linear_quant(merged.data(), n_vis, mm0_w_.cols, mm0_w_.rows, mm0_w_.quant,
                                   mm0_w_.raw_gguf_bytes, mm0_b_.empty() ? nullptr : mm0_b_.data(), h0.data()); !st.ok()) {
        return st;
    }
    for (float& x : h0) x = 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
    if (auto st = cpu_linear_quant(h0.data(), n_vis, mm1_w_.cols, mm1_w_.rows, mm1_w_.quant,
                                   mm1_w_.raw_gguf_bytes, mm1_b_.empty() ? nullptr : mm1_b_.data(), h1.data()); !st.ok()) {
        return st;
    }
    for (float& x : h1) x = 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
    if (auto st = cpu_linear_quant(h1.data(), n_vis, mm2_w_.cols, mm2_w_.rows, mm2_w_.quant,
                                   mm2_w_.raw_gguf_bytes, mm2_b_.empty() ? nullptr : mm2_b_.data(), h2.data()); !st.ok()) {
        return st;
    }

    CachedVisionEmbedding out{};
    out.n_vis_tokens   = n_vis;
    out.projection_dim = spec_.projection_dim;
    out.grid_h         = gh;
    out.grid_w         = gw;
    out.fp16_embeddings.resize(static_cast<size_t>(n_vis) * spec_.projection_dim);

    const uint32_t PD = spec_.projection_dim;
    const double inv_pd = 1.0 / static_cast<double>(PD);
    for (uint32_t t = 0u; t < n_vis; ++t) {
        const float* row = h2.data() + static_cast<size_t>(t) * PD;
        double ss = 0.0;
        for (uint32_t d = 0u; d < PD; ++d) {
            ss += static_cast<double>(row[d]) * static_cast<double>(row[d]);
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss * inv_pd) + spec_.layer_norm_eps);
        uint16_t* dst = out.fp16_embeddings.data() + static_cast<size_t>(t) * PD;
        for (uint32_t d = 0u; d < PD; ++d) {
            dst[d] = kernels::f32_to_f16(row[d] * inv_rms);
        }
    }
    return out;
}

core::Result<CachedVisionEmbedding> MuseVisionEncoder::encode_preprocessed_gpu(
    const PreprocessedImage& pre,
    runtime::VramArena& arena,
    const runtime::HipStream& stream) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)pre; (void)arena; (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "encode_preprocessed_gpu requires HIP");
#else
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseVisionEncoder not loaded");
    }
    if (!is_gpu_resident()) {
        if (auto st = acquire_gpu_lease(arena); !st.ok()) {
            return st;
        }
    }

    const uint32_t gh = pre.grid.grid_h;
    const uint32_t gw = pre.grid.grid_w;
    const uint32_t N  = gh * gw;
    const uint32_t D  = spec_.hidden_size;
    const uint32_t FFN = spec_.ffn_size;
    const uint32_t n_vis = pre.grid.n_vis_tokens;

    const auto pos_emb = interpolate_muse_pos_embed_f32(
        pos_embd_f32_, spec_.pos_emb_side, D, gh, gw, spec_.use_ij_pos_encoding);
    const auto plan = build_muse_window_plan(gh, gw, spec_.pos_emb_side);

    // Upload image pixels, interpolated pos embeddings & window metadata into leased scratch
    if (auto st = h2d_copy(gpu_device_id_, gpu_scratch_.img_chw_f32, pre.chw_f32.data(), pre.chw_f32.size() * sizeof(float)); !st.ok()) return st;
    if (auto st = h2d_copy(gpu_device_id_, gpu_scratch_.pos_emb_f32, pos_emb.data(), pos_emb.size() * sizeof(float)); !st.ok()) return st;
    if (auto st = h2d_copy(gpu_device_id_, gpu_scratch_.win_idx_u32, plan.window_index.data(), N * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = h2d_copy(gpu_device_id_, gpu_scratch_.inv_idx_u32, plan.inv_window_index.data(), N * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = h2d_copy(gpu_device_id_, gpu_scratch_.win_start_u32, plan.tok_win_start.data(), N * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = h2d_copy(gpu_device_id_, gpu_scratch_.win_end_u32, plan.tok_win_end.data(), N * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = h2d_copy(gpu_device_id_, gpu_scratch_.pos_x_u32, plan.pos_x_win.data(), N * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = h2d_copy(gpu_device_id_, gpu_scratch_.pos_y_u32, plan.pos_y_win.data(), N * sizeof(uint32_t)); !st.ok()) return st;

    // 1. Patch conv + pos embed + window permute -> hidden_f32
    if (auto st = detail::hip_vision_patch_embed_f32(
            stream, gpu_scratch_.img_chw_f32, gpu_patch_w_, gpu_patch_b_,
            gpu_scratch_.pos_emb_f32, gpu_scratch_.win_idx_u32, gpu_scratch_.hidden_f32,
            gh, gw, spec_.patch_size, D); !st.ok()) {
        return st;
    }

    // 2. Optional v.pre_ln -> hidden2_f32 (then swap logical pointers)
    float* cur_hidden = gpu_scratch_.hidden_f32;
    float* tmp_hidden = gpu_scratch_.hidden2_f32;
    if (gpu_pre_ln_w_ != nullptr) {
        if (auto st = detail::hip_vision_layernorm_f32(
                stream, cur_hidden, gpu_pre_ln_w_, gpu_pre_ln_b_,
                tmp_hidden, nullptr, nullptr, N, D, spec_.layer_norm_eps); !st.ok()) {
            return st;
        }
        std::swap(cur_hidden, tmp_hidden);
    }

    // 3. ViT transformer blocks (reusing Tier-A Tile32x256 GEMM + zero-spill Wave32 kernels!)
    GpuLayerView stream_view{};
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const GpuLayerView* lv = nullptr;
        if (!gpu_streaming_mode_) {
            lv = &gpu_layers_[l];
        } else {
            if (auto st = stream.synchronize(); !st.ok()) return st;
            if (auto st = upload_layer_to_slot(gpu_device_id_, host_layers_[l], gpu_stream_slot_dev_, stream_view); !st.ok()) {
                return st;
            }
            lv = &stream_view;
        }

        // LN1 -> FP16
        if (auto st = detail::hip_vision_layernorm_f32(
                stream, cur_hidden, lv->ln1_w, lv->ln1_b,
                nullptr, gpu_scratch_.norm_f16, nullptr, N, D, spec_.layer_norm_eps); !st.ok()) {
            return st;
        }
        // Q, K, V GEMMs + biases
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream, lv->attn_q_w, gpu_scratch_.norm_f16, gpu_scratch_.q_f16,
                N, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream, lv->attn_k_w, gpu_scratch_.norm_f16, gpu_scratch_.k_f16,
                N, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream, lv->attn_v_w, gpu_scratch_.norm_f16, gpu_scratch_.v_f16,
                N, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
        if (auto st = detail::hip_vision_add_bias_f16(stream, gpu_scratch_.q_f16, lv->attn_q_b, N, D); !st.ok()) return st;
        if (auto st = detail::hip_vision_add_bias_f16(stream, gpu_scratch_.k_f16, lv->attn_k_b, N, D); !st.ok()) return st;
        if (auto st = detail::hip_vision_add_bias_f16(stream, gpu_scratch_.v_f16, lv->attn_v_b, N, D); !st.ok()) return st;

        // 2D Axial NeoX RoPE on Q & K
        if (auto st = detail::hip_vision_rope2d_f16(
                stream, gpu_scratch_.q_f16, gpu_scratch_.pos_x_u32, gpu_scratch_.pos_y_u32,
                N, spec_.n_heads, spec_.head_dim, 10000.0f); !st.ok()) return st;
        if (auto st = detail::hip_vision_rope2d_f16(
                stream, gpu_scratch_.k_f16, gpu_scratch_.pos_x_u32, gpu_scratch_.pos_y_u32,
                N, spec_.n_heads, spec_.head_dim, 10000.0f); !st.ok()) return st;

        // Non-causal Windowed / Full ViT Attention
        const bool is_full = is_muse_vision_full_attn_layer(l, spec_.n_layers);
        if (auto st = detail::hip_vision_attn_f16(
                stream, gpu_scratch_.q_f16, gpu_scratch_.k_f16, gpu_scratch_.v_f16,
                gpu_scratch_.attn_out_f16, gpu_scratch_.win_start_u32, gpu_scratch_.win_end_u32,
                is_full, N, spec_.n_heads, spec_.head_dim); !st.ok()) return st;

        // Out proj + residual add
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream, lv->attn_out_w, gpu_scratch_.attn_out_f16, tmp_hidden,
                N, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
        if (auto st = detail::hip_vision_residual_add_f32(stream, cur_hidden, tmp_hidden, lv->attn_out_b, N, D); !st.ok()) return st;

        // LN2 -> FFN Up -> Bias+GELU -> FFN Down + residual add
        if (auto st = detail::hip_vision_layernorm_f32(
                stream, cur_hidden, lv->ln2_w, lv->ln2_b,
                nullptr, gpu_scratch_.norm_f16, nullptr, N, D, spec_.layer_norm_eps); !st.ok()) return st;
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream, lv->ffn_up_w, gpu_scratch_.norm_f16, gpu_scratch_.ffn_up_f16,
                N, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
        if (auto st = detail::hip_vision_bias_gelu_f16(stream, gpu_scratch_.ffn_up_f16, lv->ffn_up_b, N, FFN); !st.ok()) return st;
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream, lv->ffn_down_w, gpu_scratch_.ffn_up_f16, tmp_hidden,
                N, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
        if (auto st = detail::hip_vision_residual_add_f32(stream, cur_hidden, tmp_hidden, lv->ffn_down_b, N, D); !st.ok()) return st;
    }

    // 4. Un-permute window order & apply v.post_ln -> tmp_hidden
    if (auto st = detail::hip_vision_layernorm_f32(
            stream, cur_hidden, gpu_post_ln_w_, gpu_post_ln_b_,
            tmp_hidden, nullptr, gpu_scratch_.inv_idx_u32, N, D, spec_.layer_norm_eps); !st.ok()) {
        return st;
    }

    // 5. 2x2 Spatial Pixel Shuffle -> merged_f16
    if (auto st = detail::hip_vision_pixel_shuffle_f32_to_f16(
            stream, tmp_hidden, gpu_scratch_.merged_f16, gh, gw, spec_.spatial_merge_size, D); !st.ok()) {
        return st;
    }

    // 6. 3-layer GELU projector mm.0 -> mm.1 -> mm.2 + perception_emb_norm -> out_f16
    if (auto st = kernels::gemm_f16_in_f16_out(
            stream, gpu_mm0_w_, gpu_scratch_.merged_f16, gpu_scratch_.mm0_f16,
            n_vis, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
    if (auto st = detail::hip_vision_bias_gelu_f16(stream, gpu_scratch_.mm0_f16, gpu_mm0_b_, n_vis, spec_.mm0_out); !st.ok()) return st;

    if (auto st = kernels::gemm_f16_in_f16_out(
            stream, gpu_mm1_w_, gpu_scratch_.mm0_f16, gpu_scratch_.mm1_f16,
            n_vis, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
    if (auto st = detail::hip_vision_bias_gelu_f16(stream, gpu_scratch_.mm1_f16, gpu_mm1_b_, n_vis, spec_.mm1_out); !st.ok()) return st;

    if (auto st = kernels::gemm_f16_in_f32_out(
            stream, gpu_mm2_w_, gpu_scratch_.mm1_f16, gpu_scratch_.mm2_f32,
            n_vis, gpu_scratch_.gemm_scratch, gpu_scratch_.gemm_bytes, false, 0u); !st.ok()) return st;
    if (auto st = detail::hip_vision_rms_norm_noscale_f32_to_f16(
            stream, gpu_scratch_.mm2_f32, gpu_mm2_b_, gpu_scratch_.out_f16,
            n_vis, spec_.projection_dim, spec_.layer_norm_eps); !st.ok()) return st;

    if (auto st = stream.synchronize(); !st.ok()) {
        return st;
    }

    CachedVisionEmbedding out{};
    out.n_vis_tokens   = n_vis;
    out.projection_dim = spec_.projection_dim;
    out.grid_h         = gh;
    out.grid_w         = gw;
    out.fp16_embeddings.resize(static_cast<size_t>(n_vis) * spec_.projection_dim);

    auto dg = runtime::HipDeviceGuard::make(gpu_device_id_);
    if (!dg.ok()) return dg.status();
    const hipError_t cerr = hipMemcpy(
        out.fp16_embeddings.data(),
        gpu_scratch_.out_f16,
        out.fp16_embeddings.size() * sizeof(uint16_t),
        hipMemcpyDeviceToHost);
    if (cerr != hipSuccess) {
        return runtime::hip_error_status(cerr, "MuseVisionEncoder::encode_preprocessed_gpu: hipMemcpy D2H", stream.device_id());
    }

    last_used_steady_ns_.store(now_steady_ns(), std::memory_order_release);
    if (cfg_.lazy_gpu && cfg_.gpu_ttl_sec == 0u) {
        release_gpu_lease();
    }
    return out;
#endif
}

core::Result<std::shared_ptr<const CachedVisionEmbedding>> MuseVisionEncoder::encode_image_bytes(
    std::span<const uint8_t> raw_image_bytes,
    runtime::VramArena* arena,
    const runtime::HipStream* stream) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseVisionEncoder not loaded");
    }

    // 0. Zero-decode header probe: derive target (grid_h, grid_w) and block decompression bombs BEFORE decoding pixels!
    auto dims_res = probe_image_dimensions(raw_image_bytes);
    if (!dims_res.ok()) {
        return dims_res.status();
    }
    const auto prep_cfg = spec_.preprocess_config();
    auto grid_res = compute_smart_resize_grid(dims_res.value().height, dims_res.value().width, prep_cfg);
    if (!grid_res.ok()) {
        return grid_res.status();
    }

    const auto key = compute_vision_cache_key(
        raw_image_bytes, spec_.mmproj_fingerprint, grid_res.value().grid_h, grid_res.value().grid_w);

    // 1. Multi-turn SHA-256 RAM cache lookup (0 ms pixel decode, 0 ms ViT, 0 GPU lease on Turn 2 hit!)
    if (auto hit = cache_.lookup(key)) {
        cache_hits_total_.fetch_add(1u, std::memory_order_acq_rel);
        return hit;
    }

    // 2. Cache miss -> full pixel decode, preprocess & run ViT (GPU DynamicPool lease or clean CPU fallback)
    auto img_res = decode_image_bytes(raw_image_bytes);
    if (!img_res.ok()) {
        return img_res.status();
    }
    pixel_decodes_total_.fetch_add(1u, std::memory_order_acq_rel);
    auto pre_res = preprocess_image(img_res.value(), prep_cfg);
    if (!pre_res.ok()) {
        return pre_res.status();
    }

    core::Result<CachedVisionEmbedding> enc_res =
        core::Status::Error(core::ErrorCode::InternalError, "uninitialized vision encode");
    bool ran_gpu = false;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (cfg_.offload_to_gpu && arena != nullptr && stream != nullptr && stream->valid()) {
        auto gpu_r = encode_preprocessed_gpu(pre_res.value(), *arena, *stream);
        if (gpu_r.ok()) {
            enc_res = std::move(gpu_r);
            ran_gpu = true;
        } else {
            (void)core::log_diag_warn(
                "engine",
                "vision",
                "GPU ViT encode failed; falling back to CPU encoder",
                "reason=" + gpu_r.status().to_string() +
                    " grid=" + std::to_string(grid_res.value().grid_h) + "x" +
                    std::to_string(grid_res.value().grid_w) +
                    " device=" + std::to_string(stream->device_id()),
                "Check GPU VRAM headroom / ROCm driver health or pass --mmproj-lazy-gpu.");
        }
    }
#else
    (void)arena;
    (void)stream;
#endif
    if (!ran_gpu) {
        enc_res = encode_preprocessed_cpu(pre_res.value());
    }
    if (!enc_res.ok()) {
        return enc_res.status();
    }

    auto shared = std::make_shared<CachedVisionEmbedding>(std::move(enc_res.value()));
    (void)cache_.insert(key, shared);
    encodes_total_.fetch_add(1u, std::memory_order_acq_rel);
    return std::shared_ptr<const CachedVisionEmbedding>(std::move(shared));
}

VisionEncoderTelemetry MuseVisionEncoder::telemetry() const noexcept {
    const auto cs = cache_.stats();
    VisionEncoderTelemetry t{};
    t.encodes_total      = encodes_total_.load(std::memory_order_acquire);
    t.cache_hits_total   = cache_hits_total_.load(std::memory_order_acquire);
    t.gpu_resident_bytes = gpu_resident_bytes_.load(std::memory_order_acquire);
    t.gpu_leases_total   = gpu_leases_total_.load(std::memory_order_acquire);
    t.cache_entries      = cs.entries;
    t.cache_used_bytes   = cs.used_bytes;
    t.cache_budget_bytes = cs.budget_bytes;
    t.loaded             = loaded_;
    t.lazy_gpu           = cfg_.lazy_gpu;
    t.gpu_ttl_sec        = cfg_.gpu_ttl_sec;
    return t;
}

} // namespace valinor::engine::vision
