#include "valinor/engine/loop_adapter.hpp"

#include "valinor/engine/kernels/quant_repack.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <unordered_set>

namespace valinor::engine {

namespace {

constexpr uint32_t kMaxLoopAdapterIters = 64u;
constexpr uint64_t kAlign256            = 256ull;

uint64_t align_up_256(uint64_t bytes) noexcept {
    return (bytes + (kAlign256 - 1ull)) & ~(kAlign256 - 1ull);
}

core::Result<std::vector<float>> decode_float_tensor(
    const core::GgufFile& file,
    const core::IFileSystem& io,
    const core::GgufTensorInfo& info,
    uint64_t expected_elems) {
    uint64_t actual_elems = 1u;
    for (uint32_t d = 0u; d < info.n_dims; ++d) {
        actual_elems *= info.dims[d];
    }
    if (actual_elems != expected_elems) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "loop adapter tensor '" + info.name + "' element count mismatch");
    }

    auto raw_res = io.read_range(file.path, info.file_offset, static_cast<size_t>(info.byte_size));
    if (!raw_res.ok()) {
        return raw_res.status();
    }
    const auto& raw = raw_res.value();
    if (raw.size() < info.byte_size) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "loop adapter short read for tensor '" + info.name + "'");
    }

    std::vector<float> out(static_cast<size_t>(expected_elems), 0.0f);
    if (info.quant_type == core::GgufQuantType::F32) {
        std::memcpy(out.data(), raw.data(), static_cast<size_t>(expected_elems) * sizeof(float));
        return out;
    }
    if (info.quant_type == core::GgufQuantType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (uint64_t i = 0u; i < expected_elems; ++i) {
            out[static_cast<size_t>(i)] = kernels::f16_to_f32(src[i]);
        }
        return out;
    }
    if (info.quant_type == core::GgufQuantType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (uint64_t i = 0u; i < expected_elems; ++i) {
            out[static_cast<size_t>(i)] = kernels::bf16_to_f32(src[i]);
        }
        return out;
    }
    return core::Status::Error(
        core::ErrorCode::UnsupportedFormat,
        "loop adapter tensor '" + info.name + "' must be F32, F16, or BF16");
}

struct ParsedIterTensorName {
    bool             matched = false;
    uint32_t         iter    = 0u;
    std::string_view suffix;
};

ParsedIterTensorName parse_iter_tensor_name(std::string_view name) noexcept {
    constexpr std::string_view kPrefix = "loop.iter.";
    if (name.size() <= kPrefix.size() || name.compare(0u, kPrefix.size(), kPrefix) != 0) {
        return {};
    }
    const std::string_view rest = name.substr(kPrefix.size());
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0u || dot > 6u || dot + 1u >= rest.size()) {
        return {};
    }
    uint32_t idx = 0u;
    for (size_t i = 0u; i < dot; ++i) {
        const unsigned char c = static_cast<unsigned char>(rest[i]);
        if (!std::isdigit(c)) {
            return {};
        }
        idx = idx * 10u + static_cast<uint32_t>(c - '0');
    }
    return ParsedIterTensorName{true, idx, rest.substr(dot + 1u)};
}

uint64_t splitmix64_step(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float det_rand_signed(uint64_t& rng, float scale) noexcept {
    const uint32_t u = static_cast<uint32_t>(splitmix64_step(rng) >> 40);
    return (static_cast<float>(u) * (2.0f / 16777216.0f) - 1.0f) * scale;
}

class AdapterGgufWriter {
public:
    template <typename T>
    void write_le(T v) {
        const size_t pos = buf_.size();
        buf_.resize(pos + sizeof(T));
        std::memcpy(buf_.data() + pos, &v, sizeof(T));
    }

    void write_string(std::string_view s) {
        write_le<uint64_t>(s.size());
        buf_.insert(buf_.end(), s.begin(), s.end());
    }

    void write_kv_string(std::string_view k, std::string_view v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(core::GgufValueType::String));
        write_string(v);
        ++kv_count_;
    }

    void write_kv_u32(std::string_view k, uint32_t v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(core::GgufValueType::Uint32));
        write_le<uint32_t>(v);
        ++kv_count_;
    }

    void write_kv_f32(std::string_view k, float v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(core::GgufValueType::Float32));
        write_le<float>(v);
        ++kv_count_;
    }

    void align(size_t alignment) {
        const size_t rem = buf_.size() % alignment;
        if (rem != 0u) {
            buf_.resize(buf_.size() + (alignment - rem), 0u);
        }
    }

    [[nodiscard]] const std::vector<uint8_t>& bytes() const noexcept { return buf_; }
    [[nodiscard]] uint64_t kv_count() const noexcept { return kv_count_; }

private:
    std::vector<uint8_t> buf_;
    uint64_t             kv_count_ = 0u;
};

} // namespace

uint64_t LoopIterWeightsHost::required_vram_bytes() const noexcept {
    uint64_t total = 0u;
    if (!input_mix_vec.empty()) {
        total += align_up_256(static_cast<uint64_t>(input_mix_vec.size()) * sizeof(float));
    }
    if (!scale_vec.empty()) {
        total += align_up_256(static_cast<uint64_t>(scale_vec.size()) * sizeof(float));
    }
    if (!norm_weight.empty()) {
        total += align_up_256(static_cast<uint64_t>(norm_weight.size()) * sizeof(float));
    }
    if (has_low_rank()) {
        total += align_up_256(static_cast<uint64_t>(down_weight.size()) * sizeof(float));
        total += align_up_256(static_cast<uint64_t>(up_weight.size()) * sizeof(float));
    }
    return total;
}

core::Result<LoopAdapter> LoopAdapter::load_from_gguf(
    const std::filesystem::path& path,
    uint32_t expected_hidden_size,
    uint32_t model_n_layers,
    const core::IFileSystem* fs) {
    if (expected_hidden_size == 0u || model_n_layers == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoopAdapter::load_from_gguf requires expected_hidden_size > 0 and model_n_layers > 0");
    }

    core::RealFileSystem real_fs;
    const core::IFileSystem& io = (fs != nullptr) ? *fs : real_fs;

    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.validate_tensor_bounds = true;

    auto file_res = core::read_gguf_file(path, opts, &io);
    if (!file_res.ok()) {
        return file_res.status();
    }
    const auto& file = file_res.value();

    bool is_adapter_type = false;
    if (const auto* gt = file.find_kv("general.type")) {
        if (auto sv = gt->as_string(); sv.has_value() && *sv == "adapter") {
            is_adapter_type = true;
        }
    }
    bool has_any_loop_key = false;
    for (const auto& [k, v] : file.kv) {
        (void)v;
        if (k.rfind("loop.", 0u) == 0u) {
            has_any_loop_key = true;
            break;
        }
    }
    if (!is_adapter_type && !has_any_loop_key) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "GGUF file is neither general.type='adapter' nor contains loop.* metadata: " + path.string());
    }

    LoopAdapter out{};
    out.spec_.path        = path;
    out.spec_.header_hash = file.header_hash;
    out.spec_.hidden_size = expected_hidden_size;
    if (const auto* nm = file.find_kv("general.name")) {
        if (auto sv = nm->as_string(); sv.has_value()) {
            out.spec_.name = std::string(*sv);
        }
    }
    if (out.spec_.name.empty()) {
        out.spec_.name = path.filename().string();
    }

    auto read_opt_u32 = [&](std::string_view key) -> std::optional<uint32_t> {
        if (const auto* v = file.find_kv(key)) {
            if (auto u = v->as_uint(); u.has_value()) {
                return static_cast<uint32_t>(std::min<uint64_t>(*u, std::numeric_limits<uint32_t>::max()));
            }
        }
        return std::nullopt;
    };

    // Validate optional adapter hidden_size metadata against target model
    std::optional<uint32_t> meta_hidden = read_opt_u32("loop.hidden_size");
    if (!meta_hidden.has_value()) {
        if (const auto* arch_kv = file.find_kv("general.architecture")) {
            if (auto asv = arch_kv->as_string(); asv.has_value() && !asv->empty()) {
                meta_hidden = read_opt_u32(std::string(*asv) + ".embedding_length");
            }
        }
    }
    if (meta_hidden.has_value() && *meta_hidden != expected_hidden_size) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "loop adapter hidden_size (" + std::to_string(*meta_hidden) +
                ") does not match target model hidden_size (" + std::to_string(expected_hidden_size) + ")");
    }

    out.spec_.loop_start     = read_opt_u32("loop.start");
    out.spec_.loop_end       = read_opt_u32("loop.end");
    out.spec_.loop_count     = read_opt_u32("loop.count");
    out.spec_.max_loop_count = read_opt_u32("loop.max_count");

    if (out.spec_.loop_count.has_value() && *out.spec_.loop_count == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "loop adapter loop.count must be >= 1");
    }
    if (out.spec_.loop_start.has_value() && out.spec_.loop_end.has_value()) {
        if (*out.spec_.loop_start >= *out.spec_.loop_end || *out.spec_.loop_end > model_n_layers) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "loop adapter [loop.start, loop.end) out of target model layer bounds");
        }
    } else if (out.spec_.loop_end.has_value() && (*out.spec_.loop_end == 0u || *out.spec_.loop_end > model_n_layers)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "loop adapter loop.end out of target model layer bounds");
    } else if (out.spec_.loop_start.has_value() && *out.spec_.loop_start >= model_n_layers) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "loop adapter loop.start out of target model layer bounds");
    }

    if (const auto* kvm = file.find_kv("loop.kv_mode")) {
        auto sv = kvm->as_string();
        if (!sv.has_value()) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "loop adapter loop.kv_mode must be string");
        }
        auto parsed = parse_loop_kv_mode(*sv);
        if (!parsed.has_value()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "loop adapter invalid loop.kv_mode: " + std::string(*sv));
        }
        out.spec_.kv_mode = *parsed;
    }

    if (const auto* mix = file.find_kv("loop.input_mix_alpha"); mix != nullptr) {
        auto d = mix->as_double();
        if (!d.has_value() || !std::isfinite(*d) || *d < 0.0 || *d > 1.0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop.input_mix_alpha must be in [0, 1]");
        }
        out.spec_.input_mix_alpha = static_cast<float>(*d);
    } else if (const auto* mix2 = file.find_kv("loop.input_mixing"); mix2 != nullptr) {
        if (auto b = mix2->as_bool(); b.has_value()) {
            out.spec_.input_mix_alpha = *b ? 1.0f : 0.0f;
        } else if (auto d = mix2->as_double(); d.has_value() && std::isfinite(*d) && *d >= 0.0 && *d <= 1.0) {
            out.spec_.input_mix_alpha = static_cast<float>(*d);
        } else {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop.input_mixing must be bool or in [0, 1]");
        }
    }

    if (const auto* halt = file.find_kv("loop.halt_threshold")) {
        auto d = halt->as_double();
        if (!d.has_value() || !std::isfinite(*d) || *d < 0.0 || *d > 1.0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop.halt_threshold must be in [0, 1]");
        }
        out.spec_.halt_threshold = static_cast<float>(*d);
    }

    if (const auto* eps = file.find_kv("loop.rms_eps")) {
        auto d = eps->as_double();
        if (!d.has_value() || !std::isfinite(*d) || *d <= 0.0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop.rms_eps must be > 0");
        }
        out.spec_.rms_eps = static_cast<float>(*d);
    }

    // Parse optional per-iteration conditioning tensors `loop.iter.<k>.*`
    struct PendingLowRank {
        uint32_t down_rank = 0u;
        uint32_t up_rank   = 0u;
    };
    std::vector<PendingLowRank> lr_check;

    for (const auto& t : file.tensors) {
        const auto parsed = parse_iter_tensor_name(t.name);
        if (!parsed.matched) {
            continue;
        }
        if (parsed.iter >= kMaxLoopAdapterIters) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "loop adapter iteration index exceeds safety limit (" + std::to_string(parsed.iter) + ")");
        }
        if (out.spec_.iters.size() <= parsed.iter) {
            out.spec_.iters.resize(static_cast<size_t>(parsed.iter) + 1u);
            lr_check.resize(static_cast<size_t>(parsed.iter) + 1u);
        }
        auto& iw = out.spec_.iters[parsed.iter];

        if (parsed.suffix == "input_mix") {
            if (t.n_dims != 1u || (t.dims[0] != 1u && t.dims[0] != expected_hidden_size)) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "loop adapter '" + t.name + "' must have shape [1] or [hidden_size]");
            }
            auto vec = decode_float_tensor(file, io, t, t.dims[0]);
            if (!vec.ok()) return vec.status();
            iw.present       = true;
            iw.has_input_mix = true;
            if (t.dims[0] == 1u) {
                iw.input_mix_scalar = vec.value()[0];
            } else {
                iw.input_mix_vec = std::move(vec.value());
            }
        } else if (parsed.suffix == "scale") {
            if (t.n_dims != 1u || (t.dims[0] != 1u && t.dims[0] != expected_hidden_size)) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "loop adapter '" + t.name + "' must have shape [1] or [hidden_size]");
            }
            auto vec = decode_float_tensor(file, io, t, t.dims[0]);
            if (!vec.ok()) return vec.status();
            iw.present   = true;
            iw.has_scale = true;
            if (t.dims[0] == 1u) {
                iw.scale_scalar = vec.value()[0];
            } else {
                iw.scale_vec = std::move(vec.value());
            }
        } else if (parsed.suffix == "norm.weight") {
            if (t.n_dims != 1u || t.dims[0] != expected_hidden_size) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "loop adapter '" + t.name + "' must have shape [hidden_size]");
            }
            auto vec = decode_float_tensor(file, io, t, expected_hidden_size);
            if (!vec.ok()) return vec.status();
            iw.present     = true;
            iw.norm_weight = std::move(vec.value());
        } else if (parsed.suffix == "down.weight") {
            if (t.n_dims != 2u || t.dims[0] != expected_hidden_size || t.dims[1] == 0u) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "loop adapter '" + t.name + "' must have shape [hidden_size, rank]");
            }
            const uint32_t r = static_cast<uint32_t>(t.dims[1]);
            auto vec = decode_float_tensor(file, io, t, static_cast<uint64_t>(expected_hidden_size) * r);
            if (!vec.ok()) return vec.status();
            iw.present               = true;
            iw.down_weight           = std::move(vec.value());
            lr_check[parsed.iter].down_rank = r;
        } else if (parsed.suffix == "up.weight") {
            if (t.n_dims != 2u || t.dims[0] == 0u || t.dims[1] != expected_hidden_size) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "loop adapter '" + t.name + "' must have shape [rank, hidden_size]");
            }
            const uint32_t r = static_cast<uint32_t>(t.dims[0]);
            auto vec = decode_float_tensor(file, io, t, static_cast<uint64_t>(r) * expected_hidden_size);
            if (!vec.ok()) return vec.status();
            iw.present             = true;
            iw.up_weight           = std::move(vec.value());
            lr_check[parsed.iter].up_rank = r;
        }
    }

    for (size_t k = 0u; k < lr_check.size(); ++k) {
        const auto& lr = lr_check[k];
        if ((lr.down_rank == 0u) != (lr.up_rank == 0u)) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "loop adapter iter " + std::to_string(k) + " missing paired down.weight or up.weight");
        }
        if (lr.down_rank != lr.up_rank) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "loop adapter iter " + std::to_string(k) + " down.weight rank (" +
                    std::to_string(lr.down_rank) + ") != up.weight rank (" + std::to_string(lr.up_rank) + ")");
        }
        out.spec_.iters[k].low_rank = lr.down_rank;
    }

    out.valid_ = true;
    return out;
}

core::Result<LoopConfig> LoopAdapter::resolve_loop_config(
    const LoopConfig& model_loop_cfg,
    uint32_t model_n_layers,
    std::optional<uint32_t> start_override,
    std::optional<uint32_t> end_override,
    std::optional<uint32_t> count_override,
    std::optional<uint32_t> max_count_override,
    std::optional<LoopKvMode> kv_mode_override) const {
    LoopConfig cfg = model_loop_cfg;
    if (valid_) {
        if (spec_.loop_start.has_value())     cfg.loop_start      = *spec_.loop_start;
        if (spec_.loop_end.has_value())       cfg.loop_end        = *spec_.loop_end;
        if (spec_.loop_count.has_value())     cfg.loop_count      = *spec_.loop_count;
        if (spec_.max_loop_count.has_value()) cfg.max_loop_count  = *spec_.max_loop_count;
        if (spec_.kv_mode.has_value())        cfg.kv_mode         = *spec_.kv_mode;
        if (spec_.input_mix_alpha > 0.0f)     cfg.input_mix_alpha = spec_.input_mix_alpha;
        if (spec_.halt_threshold > 0.0f)      cfg.halt_threshold  = spec_.halt_threshold;
    }
    if (start_override.has_value())     cfg.loop_start     = *start_override;
    if (end_override.has_value())       cfg.loop_end       = *end_override;
    if (count_override.has_value())     cfg.loop_count     = *count_override;
    if (max_count_override.has_value()) cfg.max_loop_count = *max_count_override;
    if (kv_mode_override.has_value())   cfg.kv_mode        = *kv_mode_override;

    if (cfg.loop_end == 0u && (cfg.loop_count > 1u || valid_) && model_n_layers > cfg.loop_start) {
        cfg.loop_end = model_n_layers;
    }
    if (cfg.max_loop_count == 0u) {
        cfg.max_loop_count = cfg.effective_max_loop_count();
    } else if (cfg.loop_count > cfg.max_loop_count && !max_count_override.has_value()) {
        // Explicit --loop-count above adapter's default max_count in Shared mode is allowed only if raised;
        // in PerIter mode or explicit max_count_override, validate() enforces loop_count <= max_loop_count!
        if (cfg.kv_mode == LoopKvMode::Shared && count_override.has_value()) {
            cfg.max_loop_count = cfg.loop_count;
        }
    }

    if (auto st = cfg.validate(model_n_layers); !st.ok()) {
        return st;
    }
    return cfg;
}

bool LoopAdapter::uses_input_mix() const noexcept {
    if (!valid_) {
        return false;
    }
    if (spec_.input_mix_alpha != 0.0f) {
        return true;
    }
    for (const auto& iw : spec_.iters) {
        if (iw.present && iw.has_input_mix) {
            return true;
        }
    }
    return false;
}

uint64_t LoopAdapter::required_vram_bytes() const noexcept {
    if (!valid_) {
        return 0u;
    }
    uint64_t total = 0u;
    for (const auto& iw : spec_.iters) {
        total += iw.required_vram_bytes();
    }
    return total;
}

core::Status LoopAdapter::apply_iter_cpu_f32(
    uint32_t iter,
    std::span<float> residual_f32,
    std::span<const float> entry_f32,
    uint32_t T,
    float model_rms_eps) const {
    if (!valid_) {
        return core::Status::Ok();
    }
    const uint32_t H = spec_.hidden_size;
    if (residual_f32.size() < static_cast<size_t>(T) * H) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoopAdapter::apply_iter_cpu_f32: residual too small");
    }

    const bool has_iw = has_iter(iter);
    if (!has_iw && (iter == 0u || spec_.input_mix_alpha == 0.0f)) {
        return core::Status::Ok();
    }

    const LoopIterWeightsHost empty_iw{};
    const LoopIterWeightsHost& iw = has_iw ? spec_.iters[iter] : empty_iw;

    const bool do_mix = (iw.has_input_mix || (iter >= 1u && spec_.input_mix_alpha != 0.0f));
    if (do_mix && entry_f32.size() < static_cast<size_t>(T) * H) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoopAdapter::apply_iter_cpu_f32: entry_f32 missing");
    }

    const double eps = static_cast<double>(spec_.rms_eps > 0.0f ? spec_.rms_eps : model_rms_eps);
    std::vector<double> z_buf;
    std::vector<float>  x_snap;

    for (uint32_t t = 0u; t < T; ++t) {
        float* row = residual_f32.data() + static_cast<size_t>(t) * H;
        const float* ent = do_mix ? (entry_f32.data() + static_cast<size_t>(t) * H) : nullptr;

        if (do_mix) {
            const float scalar_a = iw.has_input_mix ? iw.input_mix_scalar : spec_.input_mix_alpha;
            for (uint32_t h = 0u; h < H; ++h) {
                const float a = iw.input_mix_vec.empty() ? scalar_a : iw.input_mix_vec[h];
                row[h]        = static_cast<float>((1.0 - static_cast<double>(a)) * row[h] +
                                                   static_cast<double>(a) * ent[h]);
            }
        }

        if (!iw.norm_weight.empty()) {
            double ss = 0.0;
            for (uint32_t h = 0u; h < H; ++h) {
                ss += static_cast<double>(row[h]) * static_cast<double>(row[h]);
            }
            const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(H) + eps);
            for (uint32_t h = 0u; h < H; ++h) {
                row[h] = static_cast<float>((static_cast<double>(row[h]) * inv_rms) * iw.norm_weight[h]);
            }
        }

        if (iw.has_scale) {
            for (uint32_t h = 0u; h < H; ++h) {
                const float sc = iw.scale_vec.empty() ? iw.scale_scalar : iw.scale_vec[h];
                row[h]        *= sc;
            }
        }

        if (iw.has_low_rank()) {
            const uint32_t R = iw.low_rank;
            x_snap.assign(row, row + H);
            z_buf.assign(R, 0.0);
            for (uint32_t r = 0u; r < R; ++r) {
                double acc = 0.0;
                const float* drow = iw.down_weight.data() + static_cast<size_t>(r) * H;
                for (uint32_t h = 0u; h < H; ++h) {
                    acc += static_cast<double>(drow[h]) * static_cast<double>(x_snap[h]);
                }
                z_buf[r] = acc;
            }
            for (uint32_t h = 0u; h < H; ++h) {
                double acc = 0.0;
                const float* urow = iw.up_weight.data() + static_cast<size_t>(h) * R;
                for (uint32_t r = 0u; r < R; ++r) {
                    acc += static_cast<double>(urow[r]) * z_buf[r];
                }
                row[h] = static_cast<float>(static_cast<double>(x_snap[h]) + acc);
            }
        }
    }

    return core::Status::Ok();
}

core::Status write_synthetic_loop_adapter_gguf(
    const std::filesystem::path& path,
    const SyntheticLoopAdapterOptions& opts,
    const core::IFileSystem* fs) {
    if (opts.hidden_size == 0u || opts.loop_count == 0u || opts.loop_start >= opts.loop_end) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "write_synthetic_loop_adapter_gguf: invalid hidden_size or loop range");
    }

    struct TensorEntry {
        std::string           name;
        std::vector<uint64_t> dims;
        std::vector<uint8_t>  bytes;
        uint64_t              offset = 0u;
    };

    uint64_t rng = opts.seed;
    std::vector<TensorEntry> tensors;
    auto push_f32 = [&](std::string name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        tensors.push_back(TensorEntry{std::move(name), std::move(dims), std::move(raw), 0u});
    };

    const uint32_t k_begin = opts.include_iter0 ? 0u : 1u;
    for (uint32_t k = k_begin; k < opts.num_iters; ++k) {
        const std::string p = "loop.iter." + std::to_string(k) + ".";
        if (opts.input_mix_alpha > 0.0f) {
            if (opts.vector_mix) {
                std::vector<float> mv(opts.hidden_size);
                for (uint32_t h = 0u; h < opts.hidden_size; ++h) {
                    mv[h] = std::clamp(opts.input_mix_alpha + det_rand_signed(rng, 0.05f), 0.0f, 0.9f);
                }
                push_f32(p + "input_mix", {opts.hidden_size}, mv);
            } else {
                const float a = std::clamp(opts.input_mix_alpha * (1.0f - 0.1f * static_cast<float>(k)), 0.05f, 0.9f);
                push_f32(p + "input_mix", {1u}, {a});
            }
        }
        if (opts.include_norm) {
            std::vector<float> nw(opts.hidden_size);
            for (uint32_t h = 0u; h < opts.hidden_size; ++h) {
                nw[h] = 1.0f + det_rand_signed(rng, 0.08f);
            }
            push_f32(p + "norm.weight", {opts.hidden_size}, nw);
        }
        if (opts.include_scale) {
            if (opts.vector_scale) {
                std::vector<float> sv(opts.hidden_size);
                for (uint32_t h = 0u; h < opts.hidden_size; ++h) {
                    sv[h] = 0.95f + det_rand_signed(rng, 0.08f);
                }
                push_f32(p + "scale", {opts.hidden_size}, sv);
            } else {
                push_f32(p + "scale", {1u}, {0.95f + 0.03f * static_cast<float>(k)});
            }
        }
        if (opts.low_rank > 0u) {
            const float inv_h = 1.0f / std::sqrt(static_cast<float>(opts.hidden_size));
            const float inv_r = 1.0f / std::sqrt(static_cast<float>(opts.low_rank));
            std::vector<float> down(static_cast<size_t>(opts.low_rank) * opts.hidden_size);
            for (float& v : down) v = det_rand_signed(rng, 0.25f * inv_h);
            push_f32(p + "down.weight", {opts.hidden_size, opts.low_rank}, down);

            std::vector<float> up(static_cast<size_t>(opts.hidden_size) * opts.low_rank);
            for (float& v : up) v = det_rand_signed(rng, 0.25f * inv_r);
            push_f32(p + "up.weight", {opts.low_rank, opts.hidden_size}, up);
        }
    }

    constexpr uint32_t kGgufMagicLE = 0x46554747u;
    constexpr uint32_t kAlign       = 32u;

    AdapterGgufWriter kv_w;
    kv_w.write_kv_string("general.type", "adapter");
    kv_w.write_kv_string("general.name", "valinor-synthetic-loop-adapter");
    kv_w.write_kv_u32("general.alignment", kAlign);
    kv_w.write_kv_u32("loop.hidden_size", opts.hidden_size);
    kv_w.write_kv_u32("loop.start", opts.loop_start);
    kv_w.write_kv_u32("loop.end", opts.loop_end);
    kv_w.write_kv_u32("loop.count", opts.loop_count);
    kv_w.write_kv_u32("loop.max_count", std::max(opts.max_loop_count, opts.loop_count));
    kv_w.write_kv_string("loop.kv_mode", loop_kv_mode_name(opts.kv_mode));
    kv_w.write_kv_f32("loop.input_mix_alpha", opts.input_mix_alpha);
    if (opts.halt_threshold > 0.0f) {
        kv_w.write_kv_f32("loop.halt_threshold", opts.halt_threshold);
    }

    uint64_t data_off = 0u;
    for (auto& t : tensors) {
        t.offset = data_off;
        data_off += t.bytes.size();
        const uint64_t rem = data_off % kAlign;
        if (rem != 0u) {
            data_off += (kAlign - rem);
        }
    }

    AdapterGgufWriter out;
    out.write_le<uint32_t>(kGgufMagicLE);
    out.write_le<uint32_t>(3u);
    out.write_le<uint64_t>(tensors.size());
    out.write_le<uint64_t>(kv_w.kv_count());

    // Append KV bytes
    const auto& kv_bytes = kv_w.bytes();
    for (uint8_t b : kv_bytes) {
        out.write_le<uint8_t>(b);
    }

    // Tensor directory
    for (const auto& t : tensors) {
        out.write_string(t.name);
        out.write_le<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) {
            out.write_le<uint64_t>(d);
        }
        out.write_le<uint32_t>(static_cast<uint32_t>(core::GgufQuantType::F32));
        out.write_le<uint64_t>(t.offset);
    }
    out.align(kAlign);

    std::vector<uint8_t> final_bytes = out.bytes();
    const size_t data_base = final_bytes.size();
    final_bytes.resize(data_base + static_cast<size_t>(data_off), 0u);
    for (const auto& t : tensors) {
        std::memcpy(final_bytes.data() + data_base + static_cast<size_t>(t.offset), t.bytes.data(), t.bytes.size());
    }

    core::RealFileSystem real_fs;
    const core::IFileSystem& io = (fs != nullptr) ? *fs : real_fs;
    if (!path.parent_path().empty()) {
        if (auto st = io.create_directories(path.parent_path()); !st.ok()) {
            return st;
        }
    }
    return io.write_all(path, final_bytes);
}

} // namespace valinor::engine
