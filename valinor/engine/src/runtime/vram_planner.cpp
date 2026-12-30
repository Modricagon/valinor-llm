#include "valinor/engine/runtime/vram_allocator.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace valinor::engine::runtime {

std::string_view vram_zone_name(VramZoneId zone) noexcept {
    switch (zone) {
        case VramZoneId::StaticWeights:     return "StaticWeights";
        case VramZoneId::StateAndKv:        return "StateAndKv";
        case VramZoneId::ActivationScratch: return "ActivationScratch";
        case VramZoneId::DynamicPool:       return "DynamicPool";
    }
    return "Unknown";
}

std::string_view kv_backing_mode_name(KvBackingMode mode) noexcept {
    switch (mode) {
        case KvBackingMode::Vram:             return "Vram";
        case KvBackingMode::HostMappedSparse: return "HostMappedSparse";
    }
    return "Unknown";
}

std::string_view lease_owner_kind_name(LeaseOwnerKind kind) noexcept {
    switch (kind) {
        case LeaseOwnerKind::MoeCache:       return "MoeCache";
        case LeaseOwnerKind::DrafterWeights: return "DrafterWeights";
        case LeaseOwnerKind::VisionEncoder:  return "VisionEncoder";
        case LeaseOwnerKind::PrefillStaging: return "PrefillStaging";
    }
    return "Unknown";
}

bool is_power_of_two(uint64_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

std::optional<uint64_t> align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    if (!is_power_of_two(alignment)) {
        return std::nullopt;
    }
    const uint64_t mask = alignment - 1;
    if (value > std::numeric_limits<uint64_t>::max() - mask) {
        return std::nullopt;
    }
    return (value + mask) & ~mask;
}

// ---------------------------------------------------------------------------
// BumpLedger
// ---------------------------------------------------------------------------
core::Result<uint64_t> BumpLedger::allocate(uint64_t bytes, uint64_t align) {
    if (bytes == 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "BumpLedger allocation size must be > 0");
    }
    const auto aligned = align_up_u64(offset_, align);
    if (!aligned.has_value()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "BumpLedger alignment must be power of two without overflow");
    }
    const uint64_t start = *aligned;
    if (start > capacity_bytes_ || bytes > capacity_bytes_ - start) {
        return core::Status::Error(core::ErrorCode::OutOfMemory, "BumpLedger capacity exceeded");
    }
    offset_ = start + bytes;
    if (offset_ > peak_) {
        peak_ = offset_;
    }
    ++alloc_count_;
    return start;
}

core::Status BumpLedger::reset(uint64_t to_offset) {
    if (to_offset > capacity_bytes_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "BumpLedger reset offset exceeds capacity");
    }
    offset_ = to_offset;
    return core::Status::Ok();
}

// ---------------------------------------------------------------------------
// n_kv-Bucketed Prefill Scratch Planner (--ubatch-fit-nkv)
// ---------------------------------------------------------------------------
uint32_t select_nkv_bucket(uint32_t n_kv) noexcept {
    static constexpr uint32_t kBuckets[] = {
        512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 491520, 524288, 1048576
    };
    for (uint32_t b : kBuckets) {
        if (n_kv <= b) {
            return b;
        }
    }
    return n_kv;
}

core::Result<PrefillBucketSelection> fit_prefill_ubatch_for_nkv(
    const PrefillScratchConfig& cfg,
    uint32_t n_kv) {
    if (cfg.min_ubatch == 0 || cfg.max_ubatch < cfg.min_ubatch || cfg.ubatch_step == 0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid PrefillScratchConfig bounds");
    }
    const uint32_t bucket = select_nkv_bucket(n_kv);

    if (cfg.bytes_per_token_nkv > 0 &&
        static_cast<uint64_t>(bucket) > std::numeric_limits<uint64_t>::max() / cfg.bytes_per_token_nkv) {
        return core::Status::Error(core::ErrorCode::Overflow, "prefill scratch per-token calculation overflow");
    }
    const uint64_t attn_per_tok = static_cast<uint64_t>(bucket) * cfg.bytes_per_token_nkv;
    if (cfg.bytes_per_token_base > std::numeric_limits<uint64_t>::max() - attn_per_tok) {
        return core::Status::Error(core::ErrorCode::Overflow, "prefill scratch per-token sum overflow");
    }
    const uint64_t bytes_per_tok = cfg.bytes_per_token_base + attn_per_tok;

    if (bytes_per_tok == 0) {
        return PrefillBucketSelection{bucket, cfg.max_ubatch, 0};
    }

    const uint64_t raw_max = cfg.available_prefill_bytes / bytes_per_tok;
    if (raw_max < cfg.min_ubatch) {
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "ActivationScratch prefill region cannot fit min_ubatch for n_kv bucket");
    }

    uint64_t clamped = std::min<uint64_t>(raw_max, cfg.max_ubatch);
    if (clamped > cfg.min_ubatch) {
        const uint64_t delta = clamped - cfg.min_ubatch;
        clamped = cfg.min_ubatch + (delta / cfg.ubatch_step) * cfg.ubatch_step;
    }

    return PrefillBucketSelection{
        bucket,
        static_cast<uint32_t>(clamped),
        clamped * bytes_per_tok,
    };
}

std::vector<bool> select_overflow_ffn_layers(uint32_t n_layers, uint32_t overflow_count) {
    std::vector<bool> mask(n_layers, false);
    if (n_layers == 0u || overflow_count == 0u) {
        return mask;
    }
    if (overflow_count >= n_layers) {
        std::fill(mask.begin(), mask.end(), true);
        return mask;
    }
    // Keep layer 0 in VRAM (prefill prologue overlap + extra cushion after drafter propose_tree).
    // When n_layers >= K + 3, reserve the final 2 VRAM layers + LM head so host-pinned drafter
    // fc.weight H2D (~2.6 ms) overlaps tail compute, while spreading ov[0..K-1] across [1, last]
    // maximizes minimum inter-overflow VRAM spacing (for 52 layers, K=6 -> {1, 11, 20, 30, 39, 49},
    // giving 8-9 VRAM layers between every overflow FFN to hide 1-slot PCIe H2D!).
    if (overflow_count == 1u) {
        mask[1u] = true;
        return mask;
    }
    const uint64_t first = 1u;
    const uint64_t last  = (n_layers >= overflow_count + 3u)
                               ? static_cast<uint64_t>(n_layers - 3u)
                               : static_cast<uint64_t>(n_layers - 1u);
    const uint64_t span  = last - first;
    const uint64_t denom = static_cast<uint64_t>(overflow_count - 1u);
    for (uint64_t idx = 0u; idx < static_cast<uint64_t>(overflow_count); ++idx) {
        const uint64_t layer = first + (idx * span + denom / 2u) / denom;
        mask[static_cast<size_t>(layer)] = true;
    }
    return mask;
}

PrefillScratchConfig build_dense_prefill_scratch_config(
    uint32_t hidden_size,
    uint32_t q_dim_local,
    uint32_t kv_dim_local,
    uint32_t ffn_local,
    uint32_t n_head_q_local,
    uint32_t max_ubatch,
    uint64_t available_scratch_bytes) noexcept {
    PrefillScratchConfig cfg{};
    const uint32_t safe_max = std::max<uint32_t>(1u, max_ubatch);
    cfg.max_ubatch          = safe_max;
    cfg.min_ubatch          = std::min<uint32_t>(32u, safe_max);
    cfg.ubatch_step         = std::min<uint32_t>(32u, safe_max);

    // Exact per-token activation footprint (residual + h_norm + q/gate/attn_out + k/v + sublayer + ffn_hidden)
    const uint64_t base_per_tok =
        static_cast<uint64_t>(hidden_size) * (sizeof(float) * 2u + sizeof(uint16_t)) +
        static_cast<uint64_t>(q_dim_local) * (sizeof(uint16_t) * 3u) +
        static_cast<uint64_t>(kv_dim_local) * (sizeof(uint16_t) * 2u) +
        static_cast<uint64_t>(ffn_local) * sizeof(uint16_t);
    // Attention score/working-set pressure per (token * bucket_n_kv): scales cleanly across 16K..1M buckets
    // so short/medium prompts (<= 32K) keep full max_ubatch while 64K..1M smoothly shrink micro-batches.
    const uint64_t attn_per_tok_nkv = std::max<uint64_t>(1u, (static_cast<uint64_t>(n_head_q_local) + 7u) / 8u);

    cfg.bytes_per_token_base = base_per_tok;
    cfg.bytes_per_token_nkv  = attn_per_tok_nkv;

    // Default budget guarantees full max_ubatch through the 32K n_kv bucket while scaling smoothly
    // across 64K, 128K, 256K, 480K, 512K, and 1M. If caller passes an explicit tighter scratch cap, honor it.
    const uint64_t full_32k_budget =
        static_cast<uint64_t>(safe_max) * (base_per_tok + 32768ull * attn_per_tok_nkv);
    if (available_scratch_bytes > 0u) {
        cfg.available_prefill_bytes = std::min<uint64_t>(available_scratch_bytes, full_32k_budget);
    } else {
        cfg.available_prefill_bytes = full_32k_budget;
    }
    return cfg;
}

DensePrefillSlabLayout compute_dense_prefill_slab_layout(
    uint32_t max_batch_tokens,
    uint32_t hidden_size,
    uint32_t q_dim_local,
    uint32_t kv_dim_local,
    uint32_t ffn_local,
    bool needs_loop_entry_save) noexcept {
    auto up256 = [](uint64_t b) noexcept -> uint64_t {
        return (std::max<uint64_t>(b, 256ull) + 255ull) & ~255ull;
    };

    const uint64_t T   = std::max<uint64_t>(1u, max_batch_tokens);
    const uint64_t H   = std::max<uint64_t>(1u, hidden_size);
    const uint64_t Q   = std::max<uint64_t>(1u, q_dim_local);
    const uint64_t KV  = std::max<uint64_t>(1u, kv_dim_local);
    const uint64_t FFN = std::max<uint64_t>(1u, ffn_local);

    const uint64_t res_b  = up256(T * H * sizeof(float));
    const uint64_t hn_b   = up256(T * H * sizeof(uint16_t));
    const uint64_t q_b    = up256(T * Q * sizeof(uint16_t));
    const uint64_t kv_b   = up256(T * KV * sizeof(uint16_t));
    const uint64_t ffn_b  = up256(T * FFN * sizeof(uint16_t));
    const uint64_t sub_b  = up256(T * H * sizeof(float));

    // WP 1D.2: Contiguous-tiled gfx12 x_fp8 uses T_pad = align_up_128(T) for T >= 128
    // (0 extra bytes whenever max_batch_tokens is a multiple of 128 such as 512 / 2048!).
    const uint64_t T_fp8         = (T >= 128ull) ? ((T + 127ull) & ~127ull) : T;
    const uint64_t scale_b       = up256(T * sizeof(float));
    const uint64_t wdown_fp8_b   = up256(T_fp8 * FFN) + scale_b;
    const uint64_t swiglu_fp8_b  = up256(T_fp8 * H) + scale_b;
    const uint64_t attn_fp8_b    = up256(T_fp8 * std::max<uint64_t>(H, Q)) + scale_b;

    DensePrefillSlabLayout lo{};
    uint64_t cur = 0ull;

    // Region 0: residual_f32 (+ optional loop_entry_f32) — live across entire layer
    lo.residual_off = cur;
    cur += res_b;
    if (needs_loop_entry_save) {
        lo.loop_entry_off = cur;
        cur += res_b;
    }

    // Region 1: h_norm_f16 aliased with W_down FP8 activation scratch (h_norm is dead after SwiGLU!)
    lo.h_norm_off            = cur;
    lo.wdown_fp8_scratch_off = cur;
    const uint64_t reg1_b    = std::max<uint64_t>(hn_b, wdown_fp8_b);
    lo.wdown_fp8_scratch_b   = reg1_b;
    cur += reg1_b;

    // Region 2: ffn_hidden_f16 aliased with [q, k, v, gate, attn_out] + Attention FP8 scratch
    const uint64_t reg2_base = cur;
    lo.ffn_hidden_off        = reg2_base;
    lo.q_off                 = reg2_base;
    lo.k_off                 = lo.q_off + q_b;
    lo.v_off                 = lo.k_off + kv_b;
    lo.gate_off              = lo.v_off + kv_b;
    lo.attn_out_off          = lo.gate_off + q_b;
    lo.attn_fp8_scratch_off  = lo.attn_out_off + q_b;
    const uint64_t qkvgao_b  = (lo.attn_fp8_scratch_off - reg2_base);
    const uint64_t reg2_b    = std::max<uint64_t>(ffn_b, qkvgao_b + attn_fp8_b);
    lo.attn_fp8_scratch_b    = reg2_b - qkvgao_b;
    cur += reg2_b;

    // Region 3: sublayer_f32 aliased with SwiGLU FP8 activation scratch (sublayer is dead during SwiGLU!)
    lo.sublayer_off           = cur;
    lo.swiglu_fp8_scratch_off = cur;
    const uint64_t reg3_b     = std::max<uint64_t>(sub_b, swiglu_fp8_b);
    lo.swiglu_fp8_scratch_b   = reg3_b;
    cur += reg3_b;

    lo.total_bytes = cur;
    return lo;
}

std::string_view prefill_tail_stage_mode_name(PrefillTailStageMode mode) noexcept {
    switch (mode) {
        case PrefillTailStageMode::None:           return "None";
        case PrefillTailStageMode::DownOnly:       return "DownOnly";
        case PrefillTailStageMode::GateUpThenDown: return "GateUpThenDown";
        case PrefillTailStageMode::FullLayer:      return "FullLayer";
    }
    return "Unknown";
}

PrefillSlabTailStagePlan plan_prefill_slab_tail_staging(
    uint64_t slab_total_bytes,
    uint32_t T,
    uint32_t hidden_size,
    uint32_t q_dim_local,
    uint32_t kv_dim_local,
    uint32_t ffn_local,
    bool     needs_loop_entry_save,
    uint64_t gate_up_bytes,
    uint64_t down_bytes,
    uint64_t full_layer_bytes) noexcept {
    PrefillSlabTailStagePlan plan{};
    plan.active_layout = compute_dense_prefill_slab_layout(
        T, hidden_size, q_dim_local, kv_dim_local, ffn_local, needs_loop_entry_save);
    plan.stage_offset = plan.active_layout.total_bytes;

    if (slab_total_bytes <= plan.stage_offset || full_layer_bytes == 0u) {
        plan.mode           = PrefillTailStageMode::None;
        plan.stage_capacity = 0u;
        return plan;
    }

    plan.stage_capacity = slab_total_bytes - plan.stage_offset;
    if (plan.stage_capacity >= full_layer_bytes) {
        plan.mode = PrefillTailStageMode::FullLayer;
    } else if (gate_up_bytes > 0u && down_bytes > 0u &&
               plan.stage_capacity >= std::max<uint64_t>(gate_up_bytes, down_bytes)) {
        plan.mode = PrefillTailStageMode::GateUpThenDown;
    } else if (down_bytes > 0u && plan.stage_capacity >= down_bytes) {
        plan.mode = PrefillTailStageMode::DownOnly;
    } else {
        plan.mode = PrefillTailStageMode::None;
    }
    return plan;
}

// ---------------------------------------------------------------------------
// DynamicPoolLedger
// ---------------------------------------------------------------------------
DynamicPoolLedger::DynamicPoolLedger(uint64_t capacity_bytes)
    : capacity_bytes_(capacity_bytes) {
    if (capacity_bytes_ > 0) {
        free_spans_.push_back(FreeSpan{0, capacity_bytes_});
    }
}

std::optional<uint64_t> DynamicPoolLedger::try_allocate_from_free_list(
    uint64_t bytes,
    uint64_t align) {
    size_t   best_idx     = free_spans_.size();
    uint64_t best_waste   = std::numeric_limits<uint64_t>::max();
    uint64_t best_aligned = 0;

    for (size_t i = 0; i < free_spans_.size(); ++i) {
        const FreeSpan& span = free_spans_[i];
        const auto aligned_opt = align_up_u64(span.offset, align);
        if (!aligned_opt.has_value()) {
            continue;
        }
        const uint64_t aligned = *aligned_opt;
        const uint64_t span_end = span.offset + span.size;
        if (aligned > span_end || bytes > span_end - aligned) {
            continue;
        }
        const uint64_t waste = span.size - bytes;
        if (waste < best_waste) {
            best_waste   = waste;
            best_idx     = i;
            best_aligned = aligned;
        }
    }

    if (best_idx == free_spans_.size()) {
        return std::nullopt;
    }

    const FreeSpan chosen = free_spans_[best_idx];
    const uint64_t prefix_size = best_aligned - chosen.offset;
    const uint64_t alloc_end   = best_aligned + bytes;
    const uint64_t suffix_size = (chosen.offset + chosen.size) - alloc_end;

    if (prefix_size > 0 && suffix_size > 0) {
        free_spans_[best_idx] = FreeSpan{chosen.offset, prefix_size};
        free_spans_.insert(
            free_spans_.begin() + static_cast<std::ptrdiff_t>(best_idx + 1),
            FreeSpan{alloc_end, suffix_size});
    } else if (prefix_size > 0) {
        free_spans_[best_idx] = FreeSpan{chosen.offset, prefix_size};
    } else if (suffix_size > 0) {
        free_spans_[best_idx] = FreeSpan{alloc_end, suffix_size};
    } else {
        free_spans_.erase(free_spans_.begin() + static_cast<std::ptrdiff_t>(best_idx));
    }

    return best_aligned;
}

void DynamicPoolLedger::return_span_and_coalesce(uint64_t offset, uint64_t size) {
    if (size == 0) {
        return;
    }
    auto it = std::lower_bound(
        free_spans_.begin(),
        free_spans_.end(),
        offset,
        [](const FreeSpan& s, uint64_t off) { return s.offset < off; });

    it = free_spans_.insert(it, FreeSpan{offset, size});

    // Coalesce with predecessor
    if (it != free_spans_.begin()) {
        auto prev = std::prev(it);
        if (prev->offset + prev->size == it->offset) {
            prev->size += it->size;
            it = free_spans_.erase(it);
            it = prev;
        }
    }

    // Coalesce with successor
    auto next = std::next(it);
    if (next != free_spans_.end() && it->offset + it->size == next->offset) {
        it->size += next->size;
        free_spans_.erase(next);
    }
}

void DynamicPoolLedger::evict_record_unlocked(LeaseId id) {
    auto it = leases_.find(id);
    if (it == leases_.end()) {
        return;
    }
    LeaseRecord rec = std::move(it->second);
    leases_.erase(it);

    used_bytes_ -= rec.size;
    ++eviction_count_;
    evicted_bytes_ += rec.size;
    return_span_and_coalesce(rec.offset, rec.size);

    if (rec.on_evict) {
        rec.on_evict(rec.id);
    }
}

core::Result<LeaseAllocation> DynamicPoolLedger::try_lease(const LeaseRequest& request) {
    if (request.bytes == 0 || !is_power_of_two(request.align)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "DynamicPoolLedger lease requires bytes > 0 and power-of-two alignment");
    }
    if (request.bytes > capacity_bytes_) {
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "DynamicPoolLedger request exceeds total pool capacity");
    }

    auto offset_opt = try_allocate_from_free_list(request.bytes, request.align);

    if (!offset_opt.has_value()) {
        struct Victim {
            LeaseId  id;
            int32_t  priority;
            uint64_t lru_seq;
            uint64_t offset;
            uint64_t size;
        };
        std::vector<Victim> victims;
        victims.reserve(leases_.size());
        for (const auto& [id, rec] : leases_) {
            if (!rec.evictable) {
                continue;
            }
            const bool eligible = request.allow_same_priority_evict
                                      ? (rec.priority <= request.priority)
                                      : (rec.priority < request.priority);
            if (eligible) {
                victims.push_back(Victim{id, rec.priority, rec.lru_seq, rec.offset, rec.size});
            }
        }

        std::sort(victims.begin(), victims.end(), [](const Victim& a, const Victim& b) {
            if (a.priority != b.priority) {
                return a.priority < b.priority;
            }
            return a.lru_seq < b.lru_seq;
        });

        // Transactional dry-run: determine the minimal prefix of victims that actually yields
        // a contiguous aligned span >= request.bytes BEFORE invoking any eviction callbacks.
        std::vector<FreeSpan> sim_spans = free_spans_;
        size_t victims_needed = 0;
        bool   will_fit       = false;

        auto sim_insert_coalesce = [&](uint64_t off, uint64_t sz) {
            auto it = std::lower_bound(
                sim_spans.begin(),
                sim_spans.end(),
                off,
                [](const FreeSpan& s, uint64_t o) { return s.offset < o; });
            it = sim_spans.insert(it, FreeSpan{off, sz});
            if (it != sim_spans.begin()) {
                auto prev = std::prev(it);
                if (prev->offset + prev->size == it->offset) {
                    prev->size += it->size;
                    it = sim_spans.erase(it);
                    it = prev;
                }
            }
            auto next = std::next(it);
            if (next != sim_spans.end() && it->offset + it->size == next->offset) {
                it->size += next->size;
                sim_spans.erase(next);
            }
        };

        auto sim_can_fit = [&]() -> bool {
            for (const auto& sp : sim_spans) {
                const auto al = align_up_u64(sp.offset, request.align);
                if (!al.has_value()) {
                    continue;
                }
                const uint64_t end = sp.offset + sp.size;
                if (*al <= end && request.bytes <= end - *al) {
                    return true;
                }
            }
            return false;
        };

        for (size_t i = 0; i < victims.size(); ++i) {
            sim_insert_coalesce(victims[i].offset, victims[i].size);
            if (sim_can_fit()) {
                victims_needed = i + 1;
                will_fit       = true;
                break;
            }
        }

        if (will_fit) {
            for (size_t i = 0; i < victims_needed; ++i) {
                if (is_active(victims[i].id)) {
                    evict_record_unlocked(victims[i].id);
                }
            }
            offset_opt = try_allocate_from_free_list(request.bytes, request.align);
        }
    }

    if (!offset_opt.has_value()) {
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "DynamicPoolLedger exhausted (strict budget cap enforced)");
    }

    const LeaseId id = next_lease_id_++;
    LeaseRecord rec{};
    rec.id        = id;
    rec.kind      = request.owner_kind;
    rec.offset    = *offset_opt;
    rec.size      = request.bytes;
    rec.priority  = request.priority;
    rec.lru_seq   = next_lru_seq_++;
    rec.evictable = request.evictable;
    rec.on_evict  = request.on_evict;

    leases_.emplace(id, std::move(rec));
    used_bytes_ += request.bytes;
    if (used_bytes_ > peak_bytes_) {
        peak_bytes_ = used_bytes_;
    }

    return LeaseAllocation{id, request.owner_kind, *offset_opt, request.bytes};
}

bool DynamicPoolLedger::release(LeaseId id) {
    auto it = leases_.find(id);
    if (it == leases_.end()) {
        return false;
    }
    const uint64_t off = it->second.offset;
    const uint64_t sz  = it->second.size;
    leases_.erase(it);
    used_bytes_ -= sz;
    return_span_and_coalesce(off, sz);
    return true;
}

size_t DynamicPoolLedger::evict_kind(LeaseOwnerKind kind) {
    std::vector<LeaseId> ids;
    for (const auto& [id, rec] : leases_) {
        if (rec.kind == kind) {
            ids.push_back(id);
        }
    }
    std::sort(ids.begin(), ids.end());
    size_t evicted = 0;
    for (LeaseId id : ids) {
        if (is_active(id)) {
            evict_record_unlocked(id);
            ++evicted;
        }
    }
    return evicted;
}

size_t DynamicPoolLedger::evict_all_evictable() {
    std::vector<LeaseId> ids;
    for (const auto& [id, rec] : leases_) {
        if (rec.evictable) {
            ids.push_back(id);
        }
    }
    std::sort(ids.begin(), ids.end());
    size_t evicted = 0;
    for (LeaseId id : ids) {
        if (is_active(id)) {
            evict_record_unlocked(id);
            ++evicted;
        }
    }
    return evicted;
}

bool DynamicPoolLedger::touch(LeaseId id) {
    auto it = leases_.find(id);
    if (it == leases_.end()) {
        return false;
    }
    it->second.lru_seq = next_lru_seq_++;
    return true;
}

bool DynamicPoolLedger::is_active(LeaseId id) const noexcept {
    return id != kInvalidLeaseId && leases_.find(id) != leases_.end();
}

DynamicPoolStats DynamicPoolLedger::stats() const noexcept {
    DynamicPoolStats s{};
    s.capacity_bytes     = capacity_bytes_;
    s.used_bytes         = used_bytes_;
    s.peak_bytes         = peak_bytes_;
    s.free_bytes         = capacity_bytes_ - used_bytes_;
    s.free_block_count   = free_spans_.size();
    s.active_lease_count = leases_.size();
    s.eviction_count     = eviction_count_;
    s.evicted_bytes      = evicted_bytes_;
    for (const auto& span : free_spans_) {
        if (span.size > s.largest_free_block) {
            s.largest_free_block = span.size;
        }
    }
    return s;
}

bool DynamicPoolLedger::check_invariants() const noexcept {
    uint64_t free_sum = 0;
    bool ok = true;
    for (size_t i = 0; i < free_spans_.size(); ++i) {
        const auto& span = free_spans_[i];
        ok = ok && (span.size > 0) && (span.offset <= capacity_bytes_) &&
             (span.size <= capacity_bytes_ - span.offset);
        if (i > 0) {
            ok = ok && (free_spans_[i - 1].offset + free_spans_[i - 1].size < span.offset);
        }
        free_sum += span.size;
    }

    uint64_t lease_sum = 0;
    std::vector<FreeSpan> all_spans = free_spans_;
    all_spans.reserve(free_spans_.size() + leases_.size());
    for (const auto& [id, rec] : leases_) {
        ok = ok && (rec.id == id) && (rec.size > 0) && (rec.offset <= capacity_bytes_) &&
             (rec.size <= capacity_bytes_ - rec.offset);
        lease_sum += rec.size;
        all_spans.push_back(FreeSpan{rec.offset, rec.size});
    }

    ok = ok && (lease_sum == used_bytes_) && (lease_sum + free_sum == capacity_bytes_);

    std::sort(all_spans.begin(), all_spans.end(), [](const FreeSpan& a, const FreeSpan& b) {
        return a.offset < b.offset;
    });
    uint64_t cursor = 0;
    for (const auto& s : all_spans) {
        ok = ok && (s.offset == cursor);
        cursor += s.size;
    }
    return ok && (cursor == capacity_bytes_);
}

// ---------------------------------------------------------------------------
// DynamicLease
// ---------------------------------------------------------------------------
DynamicLease::~DynamicLease() noexcept {
    release();
}

DynamicLease::DynamicLease(DynamicLease&& other) noexcept
    : ledger_(std::exchange(other.ledger_, nullptr)),
      id_(std::exchange(other.id_, kInvalidLeaseId)),
      kind_(other.kind_),
      ptr_(std::exchange(other.ptr_, nullptr)),
      offset_(std::exchange(other.offset_, 0)),
      size_(std::exchange(other.size_, 0)) {}

DynamicLease& DynamicLease::operator=(DynamicLease&& other) noexcept {
    if (this != &other) {
        release();
        ledger_ = std::exchange(other.ledger_, nullptr);
        id_     = std::exchange(other.id_, kInvalidLeaseId);
        kind_   = other.kind_;
        ptr_    = std::exchange(other.ptr_, nullptr);
        offset_ = std::exchange(other.offset_, 0);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void DynamicLease::release() noexcept {
    if (ledger_ != nullptr && id_ != kInvalidLeaseId) {
        (void)ledger_->release(id_);
    }
    ledger_ = nullptr;
    id_     = kInvalidLeaseId;
    ptr_    = nullptr;
    offset_ = 0;
    size_   = 0;
}

bool DynamicLease::touch() noexcept {
    if (ledger_ == nullptr || id_ == kInvalidLeaseId) {
        return false;
    }
    return ledger_->touch(id_);
}

bool DynamicLease::active() const noexcept {
    return ledger_ != nullptr && id_ != kInvalidLeaseId && ledger_->is_active(id_);
}

// ---------------------------------------------------------------------------
// VramZonePlanner
// ---------------------------------------------------------------------------
core::Result<VramZoneBudget> VramZonePlanner::plan(const VramBudgetRequest& req) {
    if (!is_power_of_two(req.alignment)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "VramZonePlanner alignment must be power of two");
    }
    if (req.total_vram_bytes <= req.vram_reserve_bytes) {
        return core::Status::Error(core::ErrorCode::OutOfMemory, "VRAM reserve exceeds total VRAM budget");
    }

    const uint64_t usable_vram = req.total_vram_bytes - req.vram_reserve_bytes;
    auto sw  = align_up_u64(req.static_weights_bytes, req.alignment);
    auto skv = align_up_u64(req.state_and_kv_bytes, req.alignment);
    auto scr = align_up_u64(req.activation_scratch_bytes, req.alignment);
    auto hkv = align_up_u64(req.host_sparse_kv_bytes, req.alignment);
    if (!sw.has_value() || !skv.has_value() || !scr.has_value() || !hkv.has_value()) {
        return core::Status::Error(core::ErrorCode::Overflow, "VramZonePlanner zone size alignment overflow");
    }

    uint64_t fixed_sum = *sw;
    if (*skv > std::numeric_limits<uint64_t>::max() - fixed_sum) {
        return core::Status::Error(core::ErrorCode::Overflow, "VramZonePlanner fixed zones overflow");
    }
    fixed_sum += *skv;
    if (*scr > std::numeric_limits<uint64_t>::max() - fixed_sum) {
        return core::Status::Error(core::ErrorCode::Overflow, "VramZonePlanner fixed zones overflow");
    }
    fixed_sum += *scr;

    if (fixed_sum > usable_vram) {
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "StaticWeights + StateAndKv + ActivationScratch exceed usable VRAM budget");
    }

    const uint64_t remaining = usable_vram - fixed_sum;
    const uint64_t dyn_bytes = remaining & ~(req.alignment - 1);
    if (dyn_bytes < req.min_dynamic_pool_bytes) {
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "remaining VRAM below min_dynamic_pool_bytes");
    }

    VramZoneBudget budget{};
    budget.static_weights_bytes     = *sw;
    budget.state_and_kv_bytes       = *skv;
    budget.activation_scratch_bytes = *scr;
    budget.dynamic_pool_bytes       = dyn_bytes;
    budget.kv_backing_mode          = req.kv_backing_mode;
    budget.host_sparse_kv_bytes     = (req.kv_backing_mode == KvBackingMode::HostMappedSparse) ? *hkv : 0;
    budget.alignment                = req.alignment;
    return budget;
}

} // namespace valinor::engine::runtime
