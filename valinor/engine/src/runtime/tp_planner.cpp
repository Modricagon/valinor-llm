#include "valinor/engine/runtime/tp_world.hpp"

#include "valinor/engine/runtime/step_params.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <limits>
#include <numeric>

namespace valinor::engine::runtime {

namespace {

constexpr uint64_t kBytesPerMib = 1024ULL * 1024ULL;

// Largest-Remainder (Hamilton) integer apportionment summing strictly to `total_units`.
// Precondition: total_units > 0, norm_weights non-empty, sum(norm_weights) == 1.0.
std::vector<uint64_t> hamilton_apportion(
    uint64_t total_units,
    const std::vector<double>& norm_weights) {
    const size_t n = norm_weights.size();
    std::vector<uint64_t> counts(n, 0);

    struct Remainder {
        size_t idx;
        double frac;
        double weight;
    };
    std::vector<Remainder> rems;
    rems.reserve(n);

    uint64_t assigned = 0;
    for (size_t i = 0; i < n; ++i) {
        if (norm_weights[i] <= 0.0) {
            continue;
        }
        const double exact = norm_weights[i] * static_cast<double>(total_units);
        const auto   base  = std::min<uint64_t>(
            total_units - assigned,
            static_cast<uint64_t>(std::floor(exact)));
        counts[i] = base;
        assigned += base;
        rems.push_back(Remainder{i, exact - static_cast<double>(base), norm_weights[i]});
    }

    if (assigned < total_units) {
        std::sort(rems.begin(), rems.end(), [](const Remainder& a, const Remainder& b) {
            if (a.frac != b.frac) {
                return a.frac > b.frac;
            }
            if (a.weight != b.weight) {
                return a.weight > b.weight;
            }
            return a.idx < b.idx;
        });

        const uint64_t leftover = total_units - assigned;
        for (uint64_t k = 0; k < leftover; ++k) {
            counts[rems[static_cast<size_t>(k) % rems.size()].idx] += 1;
        }
    }

    return counts;
}

} // namespace

// ---------------------------------------------------------------------------
// WorldConfig
// ---------------------------------------------------------------------------
bool WorldConfig::is_cross_gen() const noexcept {
    core::GpuArch first = core::GpuArch::Unknown;
    for (const auto& r : ranks) {
        if (r.arch == core::GpuArch::Unknown) {
            continue;
        }
        if (first == core::GpuArch::Unknown) {
            first = r.arch;
        } else if (r.arch != first) {
            return true;
        }
    }
    return false;
}

core::Status WorldConfig::validate() const {
    if (world_size == 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "WorldConfig world_size must be >= 1");
    }
    if (rank >= world_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "WorldConfig rank must be < world_size");
    }
    if (ranks.size() != world_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "WorldConfig ranks.size() must equal world_size");
    }

    double weight_sum = 0.0;
    for (uint32_t i = 0; i < world_size; ++i) {
        const auto& r = ranks[i];
        if (r.rank != i) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "WorldConfig ranks[i].rank must equal i");
        }
        if (r.device_id < 0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "WorldConfig device_id must be >= 0");
        }
        if (!std::isfinite(r.shard_weight) || r.shard_weight < 0.0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "WorldConfig shard_weight must be finite and >= 0");
        }
        weight_sum += r.shard_weight;
    }
    if (weight_sum <= 0.0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "WorldConfig shard_weight sum must be > 0");
    }
    return core::Status::Ok();
}

std::vector<double> WorldConfig::shard_weights() const {
    std::vector<double> w;
    w.reserve(ranks.size());
    for (const auto& r : ranks) {
        w.push_back(r.shard_weight);
    }
    return w;
}

WorldConfig WorldConfig::single_gpu(int device_id, core::GpuArch arch) {
    WorldConfig cfg{};
    cfg.rank             = 0;
    cfg.world_size       = 1;
    cfg.same_gpu_virtual = false;
    RankDeviceInfo r{};
    r.rank         = 0;
    r.device_id    = device_id;
    r.arch         = arch;
    r.shard_weight = 1.0;
    cfg.ranks.push_back(std::move(r));
    return cfg;
}

WorldConfig WorldConfig::same_gpu_virtual_world(
    int device_id,
    uint32_t n_ranks,
    core::GpuArch arch,
    std::span<const double> weights) {
    const uint32_t count = (n_ranks == 0) ? 1u : n_ranks;
    WorldConfig cfg{};
    cfg.rank             = 0;
    cfg.world_size       = count;
    cfg.same_gpu_virtual = (count > 1);
    cfg.ranks.reserve(count);

    const bool use_custom = (weights.size() == count);
    for (uint32_t i = 0; i < count; ++i) {
        RankDeviceInfo r{};
        r.rank         = i;
        r.device_id    = device_id;
        r.arch         = arch;
        r.shard_weight = use_custom ? weights[i] : (1.0 / static_cast<double>(count));
        cfg.ranks.push_back(std::move(r));
    }
    return cfg;
}

core::Result<WorldConfig> WorldConfig::from_autopilot_plan(const core::AutopilotPlan& plan) {
    if (plan.world_size <= 0 || plan.ranks.size() != static_cast<size_t>(plan.world_size)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "AutopilotPlan has invalid world_size or rank list");
    }

    WorldConfig cfg{};
    cfg.rank             = 0;
    cfg.world_size       = static_cast<uint32_t>(plan.world_size);
    cfg.same_gpu_virtual = plan.is_same_gpu_tp;
    cfg.ranks.reserve(cfg.world_size);

    for (uint32_t i = 0; i < cfg.world_size; ++i) {
        const auto& src = plan.ranks[i];
        RankDeviceInfo dst{};
        dst.rank               = i;
        dst.device_id          = src.rocm_ordinal;
        dst.arch               = src.arch;
        dst.gfx_target_version = src.gfx_target_version;
        dst.vram_total_bytes   = src.vram_total_mib * kBytesPerMib;
        dst.vram_free_bytes    = src.vram_free_mib * kBytesPerMib;
        dst.vram_budget_bytes  = src.vram_budget_mib * kBytesPerMib;
        dst.bandwidth_gbps     = src.bandwidth_gbps;
        dst.shard_weight       = src.shard_weight;
        dst.is_unified         = plan.is_unified_apu;
        cfg.ranks.push_back(std::move(dst));
    }

    auto st = cfg.validate();
    if (!st.ok()) {
        return st;
    }
    return cfg;
}

namespace {

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool is_discrete_hip_device(const HipDeviceInfo& d) noexcept {
    return d.wave32_valid &&
           core::is_m1_supported_gpu_arch(d.arch) &&
           !d.is_integrated &&
           !d.is_unified;
}

} // namespace

std::vector<HipDeviceInfo> filter_tp_hip_devices(
    std::span<const HipDeviceInfo> hip_devices,
    bool preserve_order) {
    std::vector<HipDeviceInfo> discrete;
    std::vector<HipDeviceInfo> unified;
    for (const auto& d : hip_devices) {
        if (d.device_id < 0 || !d.wave32_valid || !core::is_m1_supported_gpu_arch(d.arch)) {
            continue;
        }
        if (!d.is_integrated && !d.is_unified) {
            discrete.push_back(d);
        } else if (d.is_unified) {
            unified.push_back(d);
        }
    }

    std::vector<HipDeviceInfo> out = !discrete.empty() ? std::move(discrete) : std::move(unified);
    if (!preserve_order && out.size() > 1u) {
        std::stable_sort(out.begin(), out.end(), [](const HipDeviceInfo& a, const HipDeviceInfo& b) {
            if (a.vram_free_bytes != b.vram_free_bytes) {
                return a.vram_free_bytes > b.vram_free_bytes;
            }
            if (a.vram_total_bytes != b.vram_total_bytes) {
                return a.vram_total_bytes > b.vram_total_bytes;
            }
            const double bw_a = core::estimate_gpu_bandwidth_gbps(
                a.gfx_target_version, a.vram_total_bytes / kBytesPerMib, a.is_unified);
            const double bw_b = core::estimate_gpu_bandwidth_gbps(
                b.gfx_target_version, b.vram_total_bytes / kBytesPerMib, b.is_unified);
            if (std::abs(bw_a - bw_b) > 1.0) {
                return bw_a > bw_b;
            }
            return a.gfx_target_version > b.gfx_target_version;
        });
    }
    return out;
}

core::Result<WorldConfig> build_world_config_from_plan_and_hip_devices(
    const core::AutopilotPlan& plan,
    std::span<const core::GpuDeviceInfo> probed_gpus,
    std::span<const HipDeviceInfo> hip_devices) {
    if (plan.world_size <= 0 || plan.ranks.size() != static_cast<size_t>(plan.world_size)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "AutopilotPlan has invalid world_size or rank list");
    }

    // Collect eligible HIP devices (exclude non-unified iGPUs whenever discrete GPUs exist).
    std::vector<const HipDeviceInfo*> candidates;
    bool has_discrete = false;
    for (const auto& d : hip_devices) {
        if (is_discrete_hip_device(d)) {
            has_discrete = true;
            break;
        }
    }
    for (const auto& d : hip_devices) {
        if (d.device_id < 0 || !d.wave32_valid || !core::is_m1_supported_gpu_arch(d.arch)) {
            continue;
        }
        if (has_discrete && !plan.is_unified_apu && (d.is_integrated || d.is_unified)) {
            continue;
        }
        if (!plan.is_unified_apu && d.is_integrated && !d.is_unified) {
            continue;
        }
        candidates.push_back(&d);
    }

    if (candidates.empty()) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedHardware,
            "no compatible Wave32 HIP device matches AutopilotPlan");
    }

    WorldConfig cfg{};
    cfg.rank             = 0u;
    cfg.world_size       = static_cast<uint32_t>(plan.world_size);
    cfg.same_gpu_virtual = plan.is_same_gpu_tp;
    cfg.ranks.reserve(cfg.world_size);

    std::vector<bool> used(candidates.size(), false);

    for (uint32_t r = 0u; r < cfg.world_size; ++r) {
        const auto& rp = plan.ranks[r];

        // Look up probed PCI BDF for rp.rocm_ordinal (exact physical identity across DXGI/KFD/HIP).
        std::string_view probed_bdf;
        for (const auto& pg : probed_gpus) {
            if (pg.rocm_ordinal == rp.rocm_ordinal) {
                probed_bdf = pg.pci_bus_id;
                break;
            }
        }

        auto is_usable = [&](size_t idx) -> bool {
            return plan.is_same_gpu_tp || !used[idx];
        };

        size_t match_idx = candidates.size();

        // Priority 1: Exact PCI Bus-Device-Function match.
        if (!probed_bdf.empty()) {
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (is_usable(i) && !candidates[i]->pci_bus_id.empty() &&
                    ascii_iequals(candidates[i]->pci_bus_id, probed_bdf)) {
                    match_idx = i;
                    break;
                }
            }
        }

        // Priority 2: Direct HIP device_id == plan.ranks[r].rocm_ordinal with matching arch.
        if (match_idx == candidates.size()) {
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (is_usable(i) && candidates[i]->device_id == rp.rocm_ordinal &&
                    (rp.arch == core::GpuArch::Unknown || candidates[i]->arch == rp.arch)) {
                    match_idx = i;
                    break;
                }
            }
        }

        // Priority 3: Closest unused compatible device matching arch & total VRAM.
        if (match_idx == candidates.size()) {
            const uint64_t target_bytes = rp.vram_total_mib * kBytesPerMib;
            uint64_t best_diff = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (!is_usable(i)) {
                    continue;
                }
                if (rp.arch != core::GpuArch::Unknown && candidates[i]->arch != rp.arch) {
                    continue;
                }
                const uint64_t dv = candidates[i]->vram_total_bytes;
                const uint64_t diff = (dv > target_bytes) ? (dv - target_bytes) : (target_bytes - dv);
                if (diff < best_diff) {
                    best_diff = diff;
                    match_idx = i;
                }
            }
        }

        if (match_idx == candidates.size()) {
            return core::Status::Error(
                core::ErrorCode::NotFound,
                "could not map Autopilot rank " + std::to_string(r) +
                " (rocm_ordinal=" + std::to_string(rp.rocm_ordinal) + ") to a compatible HIP device");
        }
        used[match_idx] = true;
        const HipDeviceInfo& hd = *candidates[match_idx];

        RankDeviceInfo dst{};
        dst.rank               = r;
        dst.device_id          = hd.device_id;
        dst.arch               = hd.arch;
        dst.gfx_target_version = hd.gfx_target_version != 0u ? hd.gfx_target_version : rp.gfx_target_version;
        dst.vram_total_bytes   = hd.vram_total_bytes > 0u ? hd.vram_total_bytes : (rp.vram_total_mib * kBytesPerMib);
        dst.vram_free_bytes    = hd.vram_free_bytes > 0u ? hd.vram_free_bytes : (rp.vram_free_mib * kBytesPerMib);
        dst.vram_budget_bytes  = rp.vram_budget_mib * kBytesPerMib;
        dst.bandwidth_gbps     = rp.bandwidth_gbps > 0.0
                                     ? rp.bandwidth_gbps
                                     : core::estimate_gpu_bandwidth_gbps(
                                           dst.gfx_target_version,
                                           dst.vram_total_bytes / kBytesPerMib,
                                           hd.is_unified);
        dst.shard_weight       = rp.shard_weight;
        dst.is_unified         = hd.is_unified || plan.is_unified_apu;
        dst.name               = hd.name;
        dst.pci_bus_id         = hd.pci_bus_id;
        cfg.ranks.push_back(std::move(dst));
    }

    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// compute_calibrated_shards
// ---------------------------------------------------------------------------
core::Result<std::vector<ShardRange>> compute_calibrated_shards(
    uint64_t total_rows,
    uint64_t tile_align,
    std::span<const double> rank_weights) {
    if (rank_weights.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "rank_weights must not be empty");
    }
    if (tile_align == 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "tile_align must be > 0");
    }

    const size_t n = rank_weights.size();
    double sum = 0.0;
    size_t last_positive = n;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(rank_weights[i]) || rank_weights[i] < 0.0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "rank_weights must be finite and >= 0");
        }
        sum += rank_weights[i];
        if (rank_weights[i] > 0.0) {
            last_positive = i;
        }
    }
    if (sum <= 0.0 || last_positive == n) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "rank_weights sum must be > 0");
    }

    std::vector<ShardRange> ranges(n, ShardRange{0, 0});
    if (total_rows == 0) {
        return ranges;
    }

    std::vector<double> norm_w(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        norm_w[i] = rank_weights[i] / sum;
    }

    std::vector<uint64_t> row_counts(n, 0);
    const uint64_t full_tiles = total_rows / tile_align;
    const uint64_t remainder  = total_rows % tile_align;

    if (full_tiles == 0) {
        // Total rows smaller than one tile: apportion individual rows cleanly.
        row_counts = hamilton_apportion(total_rows, norm_w);
    } else {
        const auto tile_counts = hamilton_apportion(full_tiles, norm_w);
        for (size_t i = 0; i < n; ++i) {
            row_counts[i] = tile_counts[i] * tile_align;
        }
        row_counts[last_positive] += remainder;
    }

    uint64_t cursor = 0;
    for (size_t i = 0; i < n; ++i) {
        ranges[i] = ShardRange{cursor, cursor + row_counts[i]};
        cursor += row_counts[i];
    }
    return ranges;
}

// ---------------------------------------------------------------------------
// compute_kv_head_mapping
// ---------------------------------------------------------------------------
core::Result<KvHeadMap> compute_kv_head_mapping(
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t world_size) {
    if (world_size == 0 || n_head_q == 0 || n_head_kv == 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "head counts and world_size must be > 0");
    }
    if (n_head_q < n_head_kv || (n_head_q % n_head_kv) != 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "n_head_q must be a multiple of n_head_kv");
    }

    const uint32_t gqa_ratio = n_head_q / n_head_kv;
    KvHeadMap out{};
    out.n_head_q   = n_head_q;
    out.n_head_kv  = n_head_kv;
    out.world_size = world_size;
    out.gqa_ratio  = gqa_ratio;
    out.ranks.resize(world_size);

    if (n_head_kv >= world_size) {
        // Exact disjoint sharding of KV heads (zero replication)
        const uint32_t base  = n_head_kv / world_size;
        const uint32_t extra = n_head_kv % world_size;
        uint32_t kv_cursor = 0;
        for (uint32_t r = 0; r < world_size; ++r) {
            const uint32_t kv_cnt = base + (r < extra ? 1u : 0u);
            auto& entry = out.ranks[r];
            entry.rank               = r;
            entry.kv_head_start      = kv_cursor;
            entry.kv_head_count      = kv_cnt;
            entry.q_head_start       = kv_cursor * gqa_ratio;
            entry.q_head_count       = kv_cnt * gqa_ratio;
            entry.replication_factor = 1;
            entry.replicated         = false;
            kv_cursor += kv_cnt;
        }
        out.any_replicated = false;
        return out;
    }

    // n_head_kv < world_size: shard Q heads and replicate required KV heads cleanly
    const uint32_t q_base  = n_head_q / world_size;
    const uint32_t q_extra = n_head_q % world_size;
    uint32_t q_cursor = 0;
    std::vector<uint32_t> kv_ref_counts(n_head_kv, 0);

    for (uint32_t r = 0; r < world_size; ++r) {
        const uint32_t q_cnt = q_base + (r < q_extra ? 1u : 0u);
        auto& entry = out.ranks[r];
        entry.rank         = r;
        entry.q_head_start = q_cursor;
        entry.q_head_count = q_cnt;
        if (q_cnt > 0) {
            const uint32_t kv_start = q_cursor / gqa_ratio;
            const uint32_t kv_end   = ((q_cursor + q_cnt - 1u) / gqa_ratio) + 1u;
            entry.kv_head_start     = kv_start;
            entry.kv_head_count     = kv_end - kv_start;
            for (uint32_t kh = kv_start; kh < kv_end; ++kh) {
                kv_ref_counts[kh] += 1u;
            }
        }
        q_cursor += q_cnt;
    }

    for (uint32_t r = 0; r < world_size; ++r) {
        auto& entry = out.ranks[r];
        uint32_t max_ref = 1;
        for (uint32_t kh = entry.kv_head_start; kh < entry.kv_head_start + entry.kv_head_count; ++kh) {
            max_ref = std::max(max_ref, kv_ref_counts[kh]);
        }
        entry.replication_factor = (entry.kv_head_count > 0) ? max_ref : 0u;
        entry.replicated         = (max_ref > 1u);
        if (entry.replicated) {
            out.any_replicated = true;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// AllReduceStrategy selection
// ---------------------------------------------------------------------------
std::string_view allreduce_strategy_name(AllReduceStrategy s) noexcept {
    switch (s) {
        case AllReduceStrategy::None:                     return "None";
        case AllReduceStrategy::Bar1P2pDirect:            return "Bar1P2pDirect";
        case AllReduceStrategy::P2pMeshOrRing:            return "P2pMeshOrRing";
        case AllReduceStrategy::CoherentHostGatherReduce: return "CoherentHostGatherReduce";
        case AllReduceStrategy::CoherentHostTwoStage:     return "CoherentHostTwoStage";
    }
    return "Unknown";
}

AllReduceStrategy select_allreduce_strategy(
    const WorldConfig& cfg,
    bool p2p_available,
    uint32_t n_tokens,
    bool allow_cross_gen_p2p) noexcept {
    if (cfg.world_size <= 1) {
        return AllReduceStrategy::None;
    }

    const bool use_p2p = p2p_available && (!cfg.is_cross_gen() || allow_cross_gen_p2p);
    if (use_p2p) {
        return (cfg.world_size == 2) ? AllReduceStrategy::Bar1P2pDirect
                                     : AllReduceStrategy::P2pMeshOrRing;
    }

    return (n_tokens <= 16u) ? AllReduceStrategy::CoherentHostGatherReduce
                             : AllReduceStrategy::CoherentHostTwoStage;
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 RNE FP16 <-> FP32 & Deterministic Fixed-Order CPU Reductions
// ---------------------------------------------------------------------------
float fp16_bits_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t       exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x3FFu;

    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            uint32_t shift = 0;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                ++shift;
            }
            mant &= 0x3FFu;
            const uint32_t f_exp = (127u - 14u) - shift;
            f_bits = sign | (f_exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant != 0 ? (0x400000u | (mant << 13)) : 0u);
    } else {
        const uint32_t f_exp = exp + (127u - 15u);
        f_bits = sign | (f_exp << 23) | (mant << 13);
    }
    return std::bit_cast<float>(f_bits);
}

uint16_t fp32_to_fp16_bits(float f) noexcept {
    const uint32_t u    = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (exp > 142u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (exp < 113u) {
        if (exp < 102u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t full_mant = mant | 0x800000u;
        const uint32_t shift     = 126u - exp; // [14, 24]
        const uint32_t half_bit  = 1u << (shift - 1u);
        const uint32_t rem_mask  = (1u << shift) - 1u;
        const uint32_t rem       = full_mant & rem_mask;
        uint32_t       q         = full_mant >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }

    uint32_t h_exp  = exp - 112u;
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0;
            ++h_exp;
        }
    }
    if (h_exp >= 31u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

void cpu_allreduce_sum_fp32(
    std::span<const float* const> inputs,
    float* out,
    size_t count) noexcept {
    const size_t n_ranks = inputs.size();
    for (size_t i = 0; i < count; ++i) {
        float acc = 0.0f;
        for (size_t r = 0; r < n_ranks; ++r) {
            acc += inputs[r][i];
        }
        out[i] = acc;
    }
}

void cpu_allreduce_sum_fp16(
    std::span<const uint16_t* const> inputs,
    uint16_t* out,
    size_t count) noexcept {
    const size_t n_ranks = inputs.size();
    for (size_t i = 0; i < count; ++i) {
        float acc = 0.0f;
        for (size_t r = 0; r < n_ranks; ++r) {
            acc += fp16_bits_to_fp32(inputs[r][i]);
        }
        out[i] = fp32_to_fp16_bits(acc);
    }
}

TpQ8SlabLayout compute_tp_q8_slab_layout(uint64_t count) noexcept {
    TpQ8SlabLayout layout{};
    layout.count = count;
    if (count == 0u) {
        return layout;
    }
    auto align16 = [](uint64_t v) noexcept -> uint64_t {
        return (v + 15ull) & ~15ull;
    };
    layout.n_blocks      = (count + static_cast<uint64_t>(kTpQ8BlockSize) - 1ull) /
                           static_cast<uint64_t>(kTpQ8BlockSize);
    layout.quants_offset = 0u;
    layout.scales_offset = align16(count);
    layout.total_bytes   = align16(layout.scales_offset + layout.n_blocks * sizeof(uint16_t));
    return layout;
}

bool should_use_tp_q8_allreduce(
    uint32_t world_size,
    uint32_t n_tokens,
    uint32_t threshold) noexcept {
    return (world_size >= 2u) && (threshold > 0u) && (n_tokens >= threshold);
}

void cpu_quantize_q8_slab(
    const float* src,
    int8_t* dst_q,
    uint16_t* dst_scales,
    size_t count) noexcept {
    if (count == 0u || src == nullptr || dst_q == nullptr || dst_scales == nullptr) {
        return;
    }
    const size_t n_blocks = (count + kTpQ8BlockSize - 1u) / kTpQ8BlockSize;
    for (size_t b = 0u; b < n_blocks; ++b) {
        const size_t base = b * kTpQ8BlockSize;
        const size_t end  = std::min(base + static_cast<size_t>(kTpQ8BlockSize), count);
        float absmax = 0.0f;
        for (size_t i = base; i < end; ++i) {
            const float ax = std::fabs(src[i]);
            if (std::isfinite(ax) && ax > absmax) {
                absmax = ax;
            }
        }
        const float    raw_scale = std::min(absmax * (1.0f / 127.0f), 65504.0f);
        const uint16_t s_u16     = fp32_to_fp16_bits(raw_scale);
        const float    s_f32     = fp16_bits_to_fp32(s_u16);
        const float    inv_s     = (s_f32 > 0.0f) ? (1.0f / s_f32) : 0.0f;
        dst_scales[b] = s_u16;
        for (size_t i = base; i < end; ++i) {
            const float x = std::isfinite(src[i]) ? src[i] : 0.0f;
            const float q = std::nearbyint(x * inv_s);
            const float c = std::clamp(q, -127.0f, 127.0f);
            dst_q[i] = static_cast<int8_t>(static_cast<int32_t>(c));
        }
    }
}

void cpu_dequantize_q8_slab(
    const int8_t* src_q,
    const uint16_t* src_scales,
    float* dst,
    size_t count) noexcept {
    if (count == 0u || src_q == nullptr || src_scales == nullptr || dst == nullptr) {
        return;
    }
    for (size_t i = 0u; i < count; ++i) {
        const float s = fp16_bits_to_fp32(src_scales[i >> 5u]);
        dst[i] = static_cast<float>(src_q[i]) * s;
    }
}

void cpu_allreduce_sum_q8_slabs(
    std::span<const int8_t* const> q_inputs,
    std::span<const uint16_t* const> scale_inputs,
    float* out,
    size_t count) noexcept {
    const size_t n_ranks = std::min(q_inputs.size(), scale_inputs.size());
    if (count == 0u || out == nullptr || n_ranks == 0u) {
        return;
    }
    for (size_t i = 0u; i < count; ++i) {
        const size_t blk = i >> 5u;
        float acc = 0.0f;
        for (size_t r = 0u; r < n_ranks; ++r) {
            const float s = fp16_bits_to_fp32(scale_inputs[r][blk]);
            acc += static_cast<float>(q_inputs[r][i]) * s;
        }
        out[i] = acc;
    }
}

// ---------------------------------------------------------------------------
// TpBarrier — Generation-counted atomic barrier (TSan-clean)
// ---------------------------------------------------------------------------
TpBarrier::TpBarrier(uint32_t participant_count) noexcept
    : count_(participant_count == 0 ? 1u : participant_count) {}

void TpBarrier::arrive_and_wait() noexcept {
    if (count_ <= 1) {
        generation_.fetch_add(1, std::memory_order_acq_rel);
        return;
    }
    const uint64_t gen = generation_.load(std::memory_order_relaxed);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1u == count_) {
        arrived_.store(0, std::memory_order_relaxed);
        generation_.store(gen + 1u, std::memory_order_release);
        return;
    }
    uint32_t spin = 0;
    while (generation_.load(std::memory_order_acquire) == gen) {
        if (++spin < 1024u) {
            cpu_relax_pause();
        } else {
            std::this_thread::yield();
        }
    }
}

// ---------------------------------------------------------------------------
// TpWorkerPool — Zero-thread inline N=1, persistent N-1 workers for N>=2
// ---------------------------------------------------------------------------
TpWorkerPool::TpWorkerPool(uint32_t world_size)
    : world_size_(world_size == 0 ? 1u : world_size),
      rank_statuses_(world_size_, core::Status::Ok()),
      complete_barrier_(world_size_) {
    if (world_size_ >= 2) {
        workers_.reserve(world_size_ - 1u);
        for (uint32_t r = 1; r < world_size_; ++r) {
            workers_.emplace_back([this, r]() { worker_loop(r); });
        }
    }
}

TpWorkerPool::~TpWorkerPool() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lock(dispatch_mu_);
            stop_.store(true, std::memory_order_seq_cst);
        }
        dispatch_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
}

void TpWorkerPool::worker_loop(uint32_t rank) {
    constexpr uint32_t kFastSpinIters = 4096u;
    uint64_t seen_epoch = 0;
    for (;;) {
        uint64_t cur_epoch = dispatch_epoch_.load(std::memory_order_acquire);
        bool     stopping  = stop_.load(std::memory_order_acquire);
        if (!stopping && cur_epoch == seen_epoch) {
            for (uint32_t spin = 0u; spin < kFastSpinIters; ++spin) {
                cpu_relax_pause();
                cur_epoch = dispatch_epoch_.load(std::memory_order_acquire);
                stopping  = stop_.load(std::memory_order_acquire);
                if (stopping || cur_epoch != seen_epoch) {
                    break;
                }
            }
        }
        if (!stopping && cur_epoch == seen_epoch) {
            std::unique_lock<std::mutex> lock(dispatch_mu_);
            sleeping_workers_.fetch_add(1u, std::memory_order_seq_cst);
            dispatch_cv_.wait(lock, [&]() {
                return stop_.load(std::memory_order_seq_cst) ||
                       dispatch_epoch_.load(std::memory_order_seq_cst) != seen_epoch;
            });
            sleeping_workers_.fetch_sub(1u, std::memory_order_relaxed);
            cur_epoch = dispatch_epoch_.load(std::memory_order_acquire);
            stopping  = stop_.load(std::memory_order_acquire);
        }
        if (stopping) {
            return;
        }
        seen_epoch = cur_epoch;
        const RankTask* task = active_task_.load(std::memory_order_relaxed);
        rank_statuses_[rank] = (*task)(rank);
        complete_barrier_.arrive_and_wait();
    }
}

core::Status TpWorkerPool::parallel_for_ranks(const RankTask& fn) {
    if (!fn) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "parallel_for_ranks task is empty");
    }
    if (world_size_ <= 1) {
        return fn(0);
    }

    for (auto& st : rank_statuses_) {
        st = core::Status::Ok();
    }
    active_task_.store(&fn, std::memory_order_relaxed);
    const uint64_t next_epoch = dispatch_epoch_.load(std::memory_order_relaxed) + 1u;
    dispatch_epoch_.store(next_epoch, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard<std::mutex> lock(dispatch_mu_);
        dispatch_cv_.notify_all();
    }

    rank_statuses_[0] = fn(0);
    complete_barrier_.arrive_and_wait();

    for (uint32_t r = 0; r < world_size_; ++r) {
        if (!rank_statuses_[r].ok()) {
            return rank_statuses_[r];
        }
    }
    return core::Status::Ok();
}

} // namespace valinor::engine::runtime
