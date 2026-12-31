#include <doctest.h>

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/hooks/lora_hook.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using valinor::core::ErrorCode;
using valinor::core::FaultInjector;
using valinor::core::GgufQuantType;
using valinor::core::IClock;
using valinor::core::IFileSystem;
using valinor::core::Result;
using valinor::core::ScopedFault;
using valinor::core::Status;
using namespace valinor::engine;
using namespace valinor::engine::hooks;
using namespace valinor::engine::kernels;
using namespace valinor::engine::kv;
using namespace valinor::server;

class InMemFs final : public IFileSystem {
public:
    bool exists(const std::filesystem::path& path) const override {
        return files_.find(path.generic_string()) != files_.end();
    }
    bool is_regular_file(const std::filesystem::path& path) const override {
        return exists(path);
    }
    Result<uint64_t> file_size(const std::filesystem::path& path) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        return static_cast<uint64_t>(it->second.size());
    }
    Result<int64_t> mtime_ns(const std::filesystem::path& path) const override {
        if (!exists(path)) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        return int64_t{1000};
    }
    Result<std::vector<uint8_t>> read_all(const std::filesystem::path& path) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        return it->second;
    }
    Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& path,
        uint64_t offset,
        size_t size) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        if (offset >= it->second.size()) {
            return std::vector<uint8_t>{};
        }
        const size_t take = std::min<size_t>(size, it->second.size() - static_cast<size_t>(offset));
        return std::vector<uint8_t>(
            it->second.begin() + static_cast<std::ptrdiff_t>(offset),
            it->second.begin() + static_cast<std::ptrdiff_t>(offset + take));
    }
    Status write_all(const std::filesystem::path& path, std::span<const uint8_t> data) const override {
        files_[path.generic_string()].assign(data.begin(), data.end());
        return Status::Ok();
    }
    Status create_directories(const std::filesystem::path&) const override {
        return Status::Ok();
    }
    bool remove_file(const std::filesystem::path& path) const override {
        return files_.erase(path.generic_string()) > 0u;
    }

    std::vector<uint8_t>& mutable_bytes(const std::filesystem::path& path) {
        return files_[path.generic_string()];
    }

private:
    mutable std::unordered_map<std::string, std::vector<uint8_t>> files_;
};

class UnitFakeClock final : public IClock {
public:
    int64_t steady = 1'000'000'000LL;
    int64_t epoch  = 1'772'000'000'000'000'000LL;
    int64_t steady_ns() const override { return steady; }
    int64_t system_epoch_ns() const override { return epoch; }
};

PagedKvConfig make_elastic_kv_mgr_cfg(
    uint32_t near_blocks = 10u,
    uint32_t far_blocks = 16u,
    KvDtype near_k = KvDtype::F16,
    KvDtype near_v = KvDtype::F16,
    KvDtype far_k = KvDtype::Q6,
    KvDtype far_v = KvDtype::Q4) {
    PagedKvConfig cfg{};
    cfg.n_layers               = 4u;
    cfg.n_head_kv              = 2u;
    cfg.head_dim               = 64u;
    cfg.total_full_blocks      = near_blocks;
    cfg.total_swa_blocks       = 8u;
    cfg.total_far_full_blocks  = far_blocks;
    cfg.swa_window             = 64u;
    cfg.k_dtype                = near_k;
    cfg.v_dtype                = near_v;
    cfg.far_k_dtype            = far_k;
    cfg.far_v_dtype            = far_v;
    cfg.layer_is_swa           = {false, true, false, true};
    return cfg;
}

valinor::engine::vocab::Tokenizer make_minimal_tokenizer() {
    valinor::engine::vocab::TokenizerSpec spec{};
    spec.model         = valinor::engine::vocab::TokenizerModel::ByteBpe;
    spec.pre_tokenizer = valinor::engine::vocab::PreTokenizerKind::Inkling2;
    for (int b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        spec.tokens.push_back(valinor::engine::vocab::gpt2_bytes_to_unicode(std::string_view(&ch, 1u)));
        spec.token_types.push_back(static_cast<int32_t>(valinor::engine::vocab::TokenType::Normal));
    }
    spec.bos_token_id = static_cast<int32_t>(spec.tokens.size());
    spec.tokens.push_back("<|bos|>");
    spec.token_types.push_back(static_cast<int32_t>(valinor::engine::vocab::TokenType::Control));
    spec.eos_token_id = static_cast<int32_t>(spec.tokens.size());
    spec.tokens.push_back("<|eos|>");
    spec.token_types.push_back(static_cast<int32_t>(valinor::engine::vocab::TokenType::Control));
    spec.add_bos_token = true;
    auto res = valinor::engine::vocab::Tokenizer::from_spec(std::move(spec));
    REQUIRE(res.ok());
    return std::move(res.value());
}

class LoraRecordingRunner final : public IModelRunner {
public:
    LoraRecordingRunner(std::shared_ptr<LoraHook> hook, int32_t eos_tok)
        : hook_(std::move(hook)), eos_tok_(eos_tok) {
        spec_.architecture = "muse-glimmer";
        spec_.model_name   = "mock-lora-muse";
        spec_.vocab_size   = 258u;
        spec_.max_ctx      = 512u;
        spec_.n_layers     = 2u;
    }

    Status load(const EngineLoadConfig&) override { return Status::Ok(); }

    Result<StepOutput> prefill(const ForwardRequest& req) override {
        record_active("prefill");
        StepOutput out{};
        out.prefilled_tokens = static_cast<uint32_t>(req.tokens.size());
        out.seq_len_after    = static_cast<uint32_t>(req.tokens.size());
        out.next_token       = static_cast<int32_t>('A');
        return out;
    }

    Result<StepOutput> decode_step(const ForwardRequest&) override {
        record_active("decode");
        StepOutput out{};
        out.next_token    = eos_tok_;
        out.seq_len_after = 10u;
        return out;
    }

    Result<BatchDecodeOutput> decode_batch(const BatchDecodeRequest& req) override {
        record_active("decode_batch");
        BatchDecodeOutput out{};
        for (size_t i = 0u; i < req.items.size(); ++i) {
            out.next_tokens.push_back(eos_tok_);
            out.seq_lens_after.push_back(12u);
        }
        return out;
    }

    Result<StepOutput> verify_tree(
        uint32_t, const DraftTree&, const SamplingConfig&, bool) override {
        return StepOutput{};
    }

    Result<std::vector<float>> get_last_logits_f32() const override {
        return std::vector<float>(spec_.vocab_size, 0.0f);
    }

    void reset_graphs() noexcept override { reset_graphs_calls.fetch_add(1u, std::memory_order_relaxed); }
    void clear_kv() noexcept override {}
    void clear_prefix_cache() noexcept override {}
    void free_seq(uint32_t) noexcept override {}
    void set_graphs_enabled(bool) noexcept override {}
    Status set_loop_count(uint32_t) override { return Status::Ok(); }
    const ModelSpec& spec() const noexcept override { return spec_; }
    RunnerTelemetry  telemetry() const noexcept override {
        RunnerTelemetry t{};
        t.kv_blocks_used  = 1u;
        t.kv_blocks_total = 32u;
        return t;
    }

    struct ObservedCall {
        std::string                op;
        std::vector<ActiveLoraRef> adapters;
    };

    std::vector<ObservedCall> snapshot_calls() const {
        std::lock_guard<std::mutex> lk(mu_);
        return calls_;
    }

    std::atomic<uint32_t> reset_graphs_calls{0u};

private:
    void record_active(const char* op) {
        std::lock_guard<std::mutex> lk(mu_);
        ObservedCall c{};
        c.op = op;
        if (hook_) {
            const auto span = hook_->active_adapters();
            c.adapters.assign(span.begin(), span.end());
        }
        calls_.push_back(std::move(c));
    }

    std::shared_ptr<LoraHook>  hook_;
    int32_t                    eos_tok_ = 257;
    ModelSpec                  spec_{};
    mutable std::mutex         mu_;
    std::vector<ObservedCall>  calls_;
};

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

} // namespace

// ===========================================================================
// 1. Elastic KV Config Validation, Mode/Tier Names & Block Encoding
// ===========================================================================
TEST_CASE("WP2.3: ElasticKvConfig validation and block tier encoding helpers") {
    CHECK(kv_block_tier_name(KvBlockTier::Near) == "near");
    CHECK(kv_block_tier_name(KvBlockTier::Far) == "far");
    CHECK(kv_block_tier_name(static_cast<KvBlockTier>(99)) == "unknown");

    CHECK(elastic_kv_mode_name(ElasticKvMode::DualTierPool) == "dual_tier_pool");
    CHECK(elastic_kv_mode_name(ElasticKvMode::InPlace) == "in_place");
    CHECK(elastic_kv_mode_name(static_cast<ElasticKvMode>(99)) == "unknown");

    // Block encoding bit-30 roundtrip
    CHECK_FALSE(is_encoded_far_block(-1));
    CHECK_FALSE(is_encoded_far_block(0));
    CHECK_FALSE(is_encoded_far_block(42));
    CHECK(decode_physical_block_id(42) == 42);
    CHECK(decode_physical_block_id(-1) == -1);
    const int32_t enc = encode_far_block_id(17);
    CHECK(enc > 0);
    CHECK(is_encoded_far_block(enc));
    CHECK(decode_physical_block_id(enc) == 17);
    CHECK(encode_far_block_id(-1) == -1);

    // Disabled config is valid immediately
    ElasticKvConfig cfg{};
    CHECK(cfg.validate().ok());

    // Valid enabled DualTierPool config
    cfg.enabled = true;
    CHECK(cfg.validate().ok());

    // Valid enabled InPlace config with Q8/Q5
    ElasticKvConfig ip = cfg;
    ip.mode        = ElasticKvMode::InPlace;
    ip.far_k_dtype = KvDtype::Q8;
    ip.far_v_dtype = KvDtype::Q5;
    CHECK(ip.validate().ok());

    // Invalid mode
    {
        ElasticKvConfig bad = cfg;
        bad.mode = static_cast<ElasticKvMode>(77);
        CHECK_FALSE(bad.validate().ok());
    }
    // Invalid near/far dtypes
    {
        ElasticKvConfig bad = cfg;
        bad.near_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.far_k_dtype = KvDtype::F16; // Not a split-scale lower-precision target
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.far_v_dtype = KvDtype::Fp8; // Not in {Q8,Q6,Q5,Q4}
        CHECK_FALSE(bad.validate().ok());
    }
    // Far >= near bitwidth rejected
    {
        ElasticKvConfig bad = cfg;
        bad.near_k_dtype = KvDtype::Q6;
        bad.far_k_dtype  = KvDtype::Q8;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.near_v_dtype = KvDtype::Q4;
        bad.far_v_dtype  = KvDtype::Q4;
        CHECK_FALSE(bad.validate().ok());
    }
    // Near window == 0 or unaligned
    {
        ElasticKvConfig bad = cfg;
        bad.near_window_tokens = 0u;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.near_window_tokens = 24u;
        CHECK_FALSE(bad.validate().ok());
    }
    // Pressure ratios out of bounds or inverted
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_trigger_ratio = 0.0f;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_trigger_ratio = 1.1f;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_trigger_ratio = std::numeric_limits<float>::quiet_NaN();
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_target_ratio = -0.1f;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_target_ratio = 0.90f; // > trigger 0.80
        CHECK_FALSE(bad.validate().ok());
    }
}

// ===========================================================================
// 2. ElasticKvController DualTierPool: Pressure, Hysteresis, Shared Prefix,
//    Near-Window Protection, Pinning, FaultInjector OOM & PagedKvManager
// ===========================================================================
TEST_CASE("WP2.3: ElasticKvController DualTierPool pressure trigger, hysteresis, shared-prefix protection & PagedKvManager") {
    auto kv_cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/10u, /*far_blocks=*/12u);
    CHECK(kv_cfg.has_far_full_pool());
    CHECK(kv_cfg.layer_far_k_pool_bytes(0u) > 0u);
    CHECK(kv_cfg.layer_far_v_pool_bytes(0u) > 0u);
    CHECK(kv_cfg.layer_far_k_pool_bytes(0u) < kv_cfg.layer_k_pool_bytes(0u));
    CHECK(kv_cfg.layer_far_k_pool_bytes(1u) == 0u); // SWA layer has no far full pool

    auto mgr_res = PagedKvManager::create(kv_cfg);
    REQUIRE(mgr_res.ok());
    auto mgr = std::move(mgr_res.value());

    ElasticKvConfig ecfg{};
    ecfg.enabled                = true;
    ecfg.mode                   = ElasticKvMode::DualTierPool;
    ecfg.near_k_dtype           = KvDtype::F16;
    ecfg.near_v_dtype           = KvDtype::F16;
    ecfg.far_k_dtype            = KvDtype::Q6;
    ecfg.far_v_dtype            = KvDtype::Q4;
    ecfg.near_window_tokens     = 32u; // Keep latest 2 full blocks in near F16
    ecfg.pressure_trigger_ratio = 0.80f;
    ecfg.pressure_target_ratio  = 0.50f;

    // Controller create validation errors
    CHECK_FALSE(ElasticKvController::create(ecfg, 0u, 2u, 2u, 64u).ok());
    CHECK_FALSE(ElasticKvController::create(ecfg, 10u, 2u, 0u, 64u).ok());
    CHECK_FALSE(ElasticKvController::create(ecfg, 10u, 2u, 2u, 0u).ok());

    auto ctrl_res = ElasticKvController::create(ecfg, 10u, 2u, 2u, 64u);
    REQUIRE(ctrl_res.ok());
    auto ctrl = std::move(ctrl_res.value());
    CHECK(ctrl.enabled());
    CHECK(ctrl.bytes_saved_per_block() > 0u);

    // Allocate seq 1 with 112 tokens (7 blocks = 70% < 80% trigger => no pressure yet)
    auto a1 = mgr.allocate_slots(1u, 112u);
    REQUIRE(a1.ok());
    CHECK_FALSE(ctrl.evaluate_pressure(mgr));
    auto empty_plan = ctrl.plan_downquant_batch(mgr);
    REQUIRE(empty_plan.ok());
    CHECK(empty_plan.value().empty());

    // Fork seq 1 -> seq 2 and truncate seq 2 to 32 tokens (blocks 0 and 1 are in seq 2's near window!)
    REQUIRE(mgr.fork_seq(1u, 2u).ok());
    REQUIRE(mgr.truncate_seq(2u, 32u).ok());
    CHECK(mgr.block_ref_count(mgr.full_block_table(1u)[0]) == 2u);
    CHECK(mgr.block_ref_count(mgr.full_block_table(1u)[1]) == 2u);

    // Pin block 2 explicitly to near tier
    const int32_t pinned_blk = mgr.full_block_table(1u)[2];
    REQUIRE(ctrl.pin_near_block(pinned_blk).ok());
    CHECK(ctrl.is_pinned_near(pinned_blk));
    CHECK_FALSE(ctrl.pin_near_block(-1).ok());
    CHECK_FALSE(ctrl.unpin_near_block(999).ok());

    // Grow seq 1 by 32 more tokens -> 144 tokens (9 blocks = 90% >= 80% trigger!)
    // Logical blocks of seq 1: 0,1,2,3,4,5,6,7,8 (seq_len=144, near_window=32 => near_start=112 => blocks 7,8 protected).
    // Blocks 0,1 are shared with seq 2 whose seq_len=32 (near_start=0 => blocks 0,1 protected!).
    // Block 2 is pinned => protected!
    // Eligible far candidates for seq 1: blocks 3,4,5,6 (4 blocks).
    REQUIRE(mgr.allocate_slots(1u, 32u).ok());
    CHECK(mgr.near_full_utilization() >= 0.89f);

    // Test FaultInjector OOM during far block acquisition => clean rollback (0 leaked far blocks)
    {
        ScopedFault fault(kFaultKvBlockOom, Status::Error(ErrorCode::OutOfMemory, "injected far OOM"));
        const uint32_t far_free_before = mgr.free_far_full_blocks();
        auto oom_plan = ctrl.plan_downquant_batch(mgr);
        CHECK_FALSE(oom_plan.ok());
        CHECK(oom_plan.error_code() == ErrorCode::OutOfMemory);
        CHECK(mgr.free_far_full_blocks() == far_free_before);
    }

    // Plan downquant batch cleanly
    auto plan_res = ctrl.plan_downquant_batch(mgr);
    REQUIRE(plan_res.ok());
    const auto& ops = plan_res.value();
    // Target is 50% (5 near blocks); current is 9 => needs to free 4 blocks => exactly blocks 3,4,5,6!
    REQUIRE(ops.size() == 4u);
    CHECK(ops[0].src_block == mgr.full_block_table(1u)[3]);
    CHECK(ops[1].src_block == mgr.full_block_table(1u)[4]);
    CHECK(ops[2].src_block == mgr.full_block_table(1u)[5]);
    CHECK(ops[3].src_block == mgr.full_block_table(1u)[6]);
    for (const auto& op : ops) {
        CHECK_FALSE(op.in_place);
        CHECK(op.dst_block >= 0);
        CHECK(mgr.far_block_ref_count(op.dst_block) == 1u);
    }

    // Test abort rollback path first
    {
        const uint32_t far_free_before = mgr.free_far_full_blocks();
        ctrl.abort_downquant_batch(mgr, ops);
        CHECK(mgr.free_far_full_blocks() == far_free_before + 4u);
    }

    // Re-plan and commit!
    auto plan2 = ctrl.plan_downquant_batch(mgr);
    REQUIRE(plan2.ok());
    REQUIRE(plan2.value().size() == 4u);
    const uint32_t near_free_before = mgr.stats().free_full_blocks;
    REQUIRE(ctrl.commit_downquant_batch(mgr, plan2.value()).ok());

    // 4 near F16 blocks were FREED back to the near pool!
    const auto st_after = mgr.stats();
    CHECK(st_after.free_full_blocks == near_free_before + 4u);
    CHECK(st_after.active_full_blocks == 5u);
    CHECK(st_after.active_far_full_blocks == 4u);
    CHECK(ctrl.stats().blocks_downquantized == 4u);
    CHECK(ctrl.stats().bytes_saved_estimate == 4u * ctrl.bytes_saved_per_block());
    CHECK(ctrl.stats().pressure_events >= 1u);
    CHECK(ctrl.stats().active_near_blocks == 5u);
    CHECK(ctrl.stats().active_far_blocks == 4u);
    CHECK_FALSE(ctrl.stats().under_pressure); // Hysteresis released at 50% <= 50%!

    // Verify block_table entries: 0,1,2 near; 3,4,5,6 encoded far; 7,8 near
    const auto bt1 = mgr.full_block_table(1u);
    REQUIRE(bt1.size() == 9u);
    CHECK(ctrl.block_tier(bt1[0]) == KvBlockTier::Near);
    CHECK(ctrl.block_tier(bt1[1]) == KvBlockTier::Near);
    CHECK(ctrl.block_tier(bt1[2]) == KvBlockTier::Near);
    CHECK(ctrl.block_tier(bt1[3]) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(bt1[4]) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(bt1[5]) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(bt1[6]) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(bt1[7]) == KvBlockTier::Near);
    CHECK(ctrl.block_tier(bt1[8]) == KvBlockTier::Near);

    std::vector<uint8_t> tiers;
    ctrl.build_block_tiers(bt1, tiers);
    REQUIRE(tiers.size() == 9u);
    CHECK(tiers[0] == 0u);
    CHECK(tiers[3] == 1u);
    CHECK(tiers[7] == 0u);

    // Fork seq 1 -> seq 3 (verifies far-block refcounting on fork, truncate, and free!)
    REQUIRE(mgr.fork_seq(1u, 3u).ok());
    CHECK(mgr.far_block_ref_count(decode_physical_block_id(bt1[3])) == 2u);
    CHECK(mgr.check_invariants());

    REQUIRE(mgr.truncate_seq(3u, 64u).ok()); // Keeps blocks 0..3; releases far blocks 4,5,6 from seq 3
    CHECK(mgr.far_block_ref_count(decode_physical_block_id(bt1[3])) == 2u);
    CHECK(mgr.far_block_ref_count(decode_physical_block_id(bt1[4])) == 1u);
    CHECK(mgr.check_invariants());

    // Unpin block 2 and verify invariants on full teardown
    REQUIRE(ctrl.unpin_near_block(pinned_blk).ok());
    CHECK_FALSE(ctrl.is_pinned_near(pinned_blk));
    REQUIRE(mgr.free_seq(1u).ok());
    REQUIRE(mgr.free_seq(2u).ok());
    REQUIRE(mgr.free_seq(3u).ok());
    CHECK(mgr.stats().active_full_blocks == 0u);
    CHECK(mgr.stats().active_far_full_blocks == 0u);
    CHECK(mgr.check_invariants());

    // Stats & reset_all check
    const auto st = mgr.stats();
    CHECK(st.total_far_full_blocks == 12u);
    CHECK(st.free_far_full_blocks == 12u);
    ctrl.reset_all();
    CHECK(ctrl.stats().blocks_downquantized == 0u);
    CHECK(ctrl.stats().pressure_events == 0u);
}

// ===========================================================================
// 3. ElasticKvController InPlace Mode & CPU Reference Mixed-Tier Attention
// ===========================================================================
TEST_CASE("WP2.3: ElasticKvController InPlace mode & cpu_reference_elastic_kv_attention") {
    auto kv_cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/8u, /*far_blocks=*/0u);
    CHECK_FALSE(kv_cfg.has_far_full_pool());
    auto mgr_res = PagedKvManager::create(kv_cfg);
    REQUIRE(mgr_res.ok());
    auto mgr = std::move(mgr_res.value());

    ElasticKvConfig ecfg{};
    ecfg.enabled                = true;
    ecfg.mode                   = ElasticKvMode::InPlace;
    ecfg.near_k_dtype           = KvDtype::F16;
    ecfg.near_v_dtype           = KvDtype::F16;
    ecfg.far_k_dtype            = KvDtype::Q6;
    ecfg.far_v_dtype            = KvDtype::Q4;
    ecfg.near_window_tokens     = 32u;
    ecfg.pressure_trigger_ratio = 0.75f;
    ecfg.pressure_target_ratio  = 0.50f;
    ecfg.max_ops_per_step       = 2u;

    auto ctrl_res = ElasticKvController::create(ecfg, 8u, 2u, 2u, 64u);
    REQUIRE(ctrl_res.ok());
    auto ctrl = std::move(ctrl_res.value());

    // Allocate 6 blocks (96 tokens = 75% => triggers pressure; blocks 0..3 eligible, capped at 2 by max_ops_per_step)
    REQUIRE(mgr.allocate_slots(1u, 96u).ok());
    auto plan = ctrl.plan_downquant_batch(mgr);
    REQUIRE(plan.ok());
    REQUIRE(plan.value().size() == 2u);
    CHECK(plan.value()[0].in_place);
    CHECK(plan.value()[0].src_block == plan.value()[0].dst_block);
    REQUIRE(ctrl.commit_downquant_batch(mgr, plan.value()).ok());
    CHECK(ctrl.block_tier(plan.value()[0].src_block) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(plan.value()[1].src_block) == KvBlockTier::Far);
    CHECK(ctrl.stats().active_far_blocks == 2u);
    CHECK(ctrl.stats().active_near_blocks == 4u);

    // Build block tiers for InPlace mode
    std::vector<uint8_t> tiers;
    ctrl.build_block_tiers(mgr.full_block_table(1u), tiers);
    REQUIRE(tiers.size() == 6u);
    CHECK(tiers[0] == 1u);
    CHECK(tiers[1] == 1u);
    CHECK(tiers[2] == 0u);

    // Near block reset returns it to Near tier
    ctrl.on_near_block_reset(plan.value()[0].src_block);
    CHECK(ctrl.block_tier(plan.value()[0].src_block) == KvBlockTier::Near);

    // CPU reference mixed-tier attention accuracy check vs pure F16
    constexpr uint32_t T         = 1u;
    constexpr uint32_t n_head_q  = 4u;
    constexpr uint32_t n_head_kv = 2u;
    constexpr uint32_t D         = 64u;
    constexpr uint32_t n_kv      = 64u; // 4 blocks: 0,1 far (Q6/Q4), 2,3 near (F16/F16)
    constexpr uint32_t n_blocks  = 4u;

    const size_t near_k_blk_b = kv_block_bytes(KvDtype::F16, n_head_kv, D);
    const size_t near_v_blk_b = kv_block_bytes(KvDtype::F16, n_head_kv, D);
    const size_t far_k_blk_b  = kv_block_bytes(KvDtype::Q6, n_head_kv, D);
    const size_t far_v_blk_b  = kv_block_bytes(KvDtype::Q4, n_head_kv, D);

    std::vector<uint8_t> pure_k_f16(n_blocks * near_k_blk_b, 0u);
    std::vector<uint8_t> pure_v_f16(n_blocks * near_v_blk_b, 0u);
    std::vector<uint8_t> far_k_pool(2u * far_k_blk_b, 0u);
    std::vector<uint8_t> far_v_pool(2u * far_v_blk_b, 0u);
    std::vector<uint8_t> inplace_k(n_blocks * near_k_blk_b, 0u);
    std::vector<uint8_t> inplace_v(n_blocks * near_v_blk_b, 0u);

    uint32_t rng = 0x13579BDFu;
    auto next_f = [&]() {
        rng ^= rng << 13u;
        rng ^= rng >> 17u;
        rng ^= rng << 5u;
        return (static_cast<int32_t>(rng % 2001u) - 1000) * 0.001f;
    };

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        for (uint32_t h = 0u; h < n_head_kv; ++h) {
            for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                std::vector<float> kv(D), vv(D);
                for (uint32_t d = 0u; d < D; ++d) {
                    kv[d] = next_f();
                    vv[d] = next_f();
                }
                const size_t f16_hb = kv_head_block_bytes(KvDtype::F16, D);
                const size_t fk_hb  = kv_head_block_bytes(KvDtype::Q6, D);
                const size_t fv_hb  = kv_head_block_bytes(KvDtype::Q4, D);

                REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, D, b, h, t, kv, pure_k_f16).ok());
                REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, D, b, h, t, vv, pure_v_f16).ok());

                if (b < 2u) {
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::Q6, n_head_kv, D, b, h, t, kv, far_k_pool).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::Q4, n_head_kv, D, b, h, t, vv, far_v_pool).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::Q6, 1u, D, 0u, 0u, t, kv,
                        std::span<uint8_t>(inplace_k.data() + b * near_k_blk_b + h * f16_hb, fk_hb)).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::Q4, 1u, D, 0u, 0u, t, vv,
                        std::span<uint8_t>(inplace_v.data() + b * near_v_blk_b + h * f16_hb, fv_hb)).ok());
                } else {
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, D, b, h, t, kv, inplace_k).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, D, b, h, t, vv, inplace_v).ok());
                }
            }
        }
    }

    std::vector<uint16_t> q_f16(T * n_head_q * D);
    std::vector<uint16_t> gate_f16(T * n_head_q * D);
    for (size_t i = 0u; i < q_f16.size(); ++i) {
        q_f16[i]    = f32_to_f16(next_f());
        gate_f16[i] = f32_to_f16(next_f());
    }

    const std::vector<int32_t> pure_bt  = {0, 1, 2, 3};
    const std::vector<int32_t> dual_bt  = {encode_far_block_id(0), encode_far_block_id(1), 2, 3};
    const std::vector<uint8_t> ip_tiers = {1u, 1u, 0u, 0u};

    std::vector<float> out_pure(T * n_head_q * D, 0.0f);
    std::vector<float> out_dual(T * n_head_q * D, 0.0f);
    std::vector<float> out_ip(T * n_head_q * D, 0.0f);

    REQUIRE(cpu_reference_elastic_kv_attention(
        q_f16, pure_k_f16, pure_v_f16, {}, {}, gate_f16, pure_bt, {},
        T, n_head_q, n_head_kv, D, n_kv, n_kv - 1u, 0u, 0.0f, true,
        KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out_pure).ok());

    REQUIRE(cpu_reference_elastic_kv_attention(
        q_f16, pure_k_f16, pure_v_f16, far_k_pool, far_v_pool, gate_f16, dual_bt, {},
        T, n_head_q, n_head_kv, D, n_kv, n_kv - 1u, 0u, 0.0f, true,
        KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out_dual).ok());

    REQUIRE(cpu_reference_elastic_kv_attention(
        q_f16, inplace_k, inplace_v, {}, {}, gate_f16, pure_bt, ip_tiers,
        T, n_head_q, n_head_kv, D, n_kv, n_kv - 1u, 0u, 0.0f, true,
        KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out_ip).ok());

    CHECK(cosine_similarity(out_pure, out_dual) >= 0.998);
    CHECK(cosine_similarity(out_dual, out_ip) >= 0.999999);
}

// ===========================================================================
// 4. Clean-Room LoRA Tensor Name Parsing, CLI Parsing & GGUF Roundtrip
// ===========================================================================
TEST_CASE("WP2.3: LoRA tensor name parser, CLI spec parser, synthetic GGUF writer & loader") {
    // ProjectionKind name checks for new M2 entries
    CHECK(projection_kind_name(ProjectionKind::SsmIn) == "ssm_in");
    CHECK(projection_kind_name(ProjectionKind::SsmOut) == "ssm_out");
    CHECK(projection_kind_name(ProjectionKind::MoeUp) == "ffn_up_shexp");
    CHECK(projection_kind_name(ProjectionKind::MoeDown) == "ffn_down_shexp");

    // Valid tensor names across all 13 ProjectionKinds
    struct NameCase {
        const char*    name;
        uint32_t       layer;
        ProjectionKind proj;
        bool           is_b;
    };
    const std::array<NameCase, 14> cases = {{
        {"blk.0.attn_q.weight.lora_a", 0u, ProjectionKind::AttnQ, false},
        {"blk.0.attn_q.weight.lora_b", 0u, ProjectionKind::AttnQ, true},
        {"blk.3.attn_k.weight.lora_a", 3u, ProjectionKind::AttnK, false},
        {"blk.3.attn_v.weight.lora_b", 3u, ProjectionKind::AttnV, true},
        {"blk.5.attn_gate.weight.lora_a", 5u, ProjectionKind::AttnGate, false},
        {"blk.5.attn_output.weight.lora_b", 5u, ProjectionKind::AttnO, true},
        {"blk.7.ffn_gate.weight.lora_a", 7u, ProjectionKind::FfnGate, false},
        {"blk.7.ffn_up.weight.lora_b", 7u, ProjectionKind::FfnUp, true},
        {"blk.7.ffn_down.weight.lora_a", 7u, ProjectionKind::FfnDown, false},
        {"blk.12.ssm_in.weight.lora_a", 12u, ProjectionKind::SsmIn, false},
        {"blk.12.ssm_out.weight.lora_b", 12u, ProjectionKind::SsmOut, true},
        {"blk.14.ffn_up_shexp.weight.lora_a", 14u, ProjectionKind::MoeUp, false},
        {"blk.14.ffn_down_shexp.weight.lora_b", 14u, ProjectionKind::MoeDown, true},
        {"output.weight.lora_b", 0u, ProjectionKind::LmHead, true},
    }};
    for (const auto& c : cases) {
        const auto p = parse_lora_tensor_name(c.name);
        REQUIRE(p.has_value());
        CHECK(p->layer_idx == c.layer);
        CHECK(p->proj == c.proj);
        CHECK(p->is_b == c.is_b);
    }

    // Invalid tensor names
    CHECK_FALSE(parse_lora_tensor_name("").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk.0.attn_q.weight").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk.abc.attn_q.weight.lora_a").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk..attn_q.weight.lora_a").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk.0.unknown_proj.weight.lora_a").has_value());
    CHECK_FALSE(parse_lora_tensor_name("token_embd.weight.lora_a").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk.999999999999.attn_q.weight.lora_a").has_value());

    // CLI spec parser (Unix, Windows drive letter, with & without scale, error cases)
    {
        auto r1 = parse_lora_cli_spec("code=/models/code-lora.gguf");
        REQUIRE(r1.ok());
        CHECK(r1.value().id == "code");
        CHECK(r1.value().path == std::filesystem::path("/models/code-lora.gguf"));
        CHECK(r1.value().scale == doctest::Approx(1.0f));

        auto r2 = parse_lora_cli_spec("style=C:\\models\\style.gguf:0.75");
        REQUIRE(r2.ok());
        CHECK(r2.value().id == "style");
        CHECK(r2.value().path == std::filesystem::path("C:\\models\\style.gguf"));
        CHECK(r2.value().scale == doctest::Approx(0.75f));

        auto r3 = parse_lora_cli_spec("win=C:\\adapters\\my.gguf");
        REQUIRE(r3.ok());
        CHECK(r3.value().id == "win");
        CHECK(r3.value().path == std::filesystem::path("C:\\adapters\\my.gguf"));
        CHECK(r3.value().scale == doctest::Approx(1.0f));

        CHECK_FALSE(parse_lora_cli_spec("no_equals_sign").ok());
        CHECK_FALSE(parse_lora_cli_spec("=path.gguf").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=path.gguf:").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=path.gguf:-0.5").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=path.gguf:150.0").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=path.gguf:abc").ok());
    }

    // Synthetic LoRA GGUF roundtrip across F32, F16, and BF16 tensors
    InMemFs fs;
    SyntheticLoraSpec sspec{};
    sspec.name         = "UnitTest-LoRA";
    sspec.architecture = "muse-glimmer";
    sspec.alpha        = 16.0f;
    sspec.pairs        = {
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 32u, 64u, 8u, GgufQuantType::F32, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnO, 64u, 32u, 4u, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{1u, ProjectionKind::FfnDown, 48u, 32u, 8u, GgufQuantType::BF16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::LmHead, 32u, 40u, 4u, GgufQuantType::F16, {}, {}},
    };
    const std::filesystem::path lora_path = "mem/test_lora.gguf";
    REQUIRE(write_synthetic_lora_gguf(lora_path, sspec, &fs).ok());

    auto loaded = load_lora_adapter_host(lora_path, "adapter_a", 1.0f, &fs);
    REQUIRE(loaded.ok());
    CHECK(loaded.value().spec.id == "adapter_a");
    CHECK(loaded.value().spec.name == "UnitTest-LoRA");
    CHECK(loaded.value().spec.architecture == "muse-glimmer");
    CHECK(loaded.value().spec.alpha == doctest::Approx(16.0f));
    CHECK(loaded.value().spec.max_rank == 8u);
    CHECK(loaded.value().pairs.size() == 4u);
    CHECK(loaded.value().effective_scale(8u, 0.5f) == doctest::Approx(1.0f));
    REQUIRE(loaded.value().find(0u, ProjectionKind::AttnQ) != nullptr);
    CHECK(loaded.value().find(0u, ProjectionKind::AttnQ)->in_dim == 32u);
    CHECK(loaded.value().find(0u, ProjectionKind::AttnQ)->out_dim == 64u);
    CHECK(loaded.value().find(0u, ProjectionKind::AttnQ)->rank == 8u);
    CHECK(loaded.value().find(99u, ProjectionKind::AttnQ) == nullptr);

    // Corrupt / bad scale / empty spec rejection
    CHECK_FALSE(load_lora_adapter_host(lora_path, "bad", -1.0f, &fs).ok());
    CHECK_FALSE(load_lora_adapter_host("mem/missing.gguf", "bad", 1.0f, &fs).ok());
    {
        auto& bytes = fs.mutable_bytes("mem/corrupt.gguf");
        bytes = {0x47, 0x47, 0x55, 0x46, 0x00, 0x00};
        CHECK_FALSE(load_lora_adapter_host("mem/corrupt.gguf", "bad", 1.0f, &fs).ok());
    }
    {
        SyntheticLoraSpec empty_s{};
        CHECK_FALSE(write_synthetic_lora_gguf("mem/empty.gguf", empty_s, &fs).ok());
    }
    {
        SyntheticLoraSpec bad_q = sspec;
        bad_q.pairs[0].qtype = GgufQuantType::Q4_K;
        CHECK_FALSE(write_synthetic_lora_gguf("mem/badq.gguf", bad_q, &fs).ok());
    }
}

// ===========================================================================
// 5. LoraRegistry & Exact Multi-Adapter Linear Composition + TP Row Slicing
// ===========================================================================
TEST_CASE("WP2.3: LoraRegistry & lora_reference_cpu multi-adapter composition + TP row slicing") {
    InMemFs fs;
    // Adapter 1: rank=2, alpha=4.0 (alpha/rank = 2.0), in_dim=4, out_dim=6
    SyntheticLoraSpec s1{};
    s1.alpha = 4.0f;
    SyntheticLoraPairSpec p1{};
    p1.layer_idx = 0u;
    p1.proj      = ProjectionKind::AttnQ;
    p1.in_dim    = 4u;
    p1.out_dim   = 6u;
    p1.rank      = 2u;
    p1.qtype     = GgufQuantType::F32;
    p1.a_f32     = {1.0f, 0.5f, -0.5f, 0.25f,
                    0.0f, 1.0f,  0.5f, -0.5f};
    p1.b_f32     = {1.0f, 0.0f,
                    0.0f, 1.0f,
                    0.5f, 0.5f,
                    -0.5f, 0.25f,
                    0.25f, -0.5f,
                    1.0f, -1.0f};
    s1.pairs = {p1};
    REQUIRE(write_synthetic_lora_gguf("mem/a1.gguf", s1, &fs).ok());

    // Adapter 2: rank=2, alpha=2.0 (alpha/rank = 1.0), same shape
    SyntheticLoraSpec s2{};
    s2.alpha = 2.0f;
    SyntheticLoraPairSpec p2 = p1;
    p2.qtype = GgufQuantType::F16;
    p2.a_f32 = {0.5f, -0.25f, 0.25f, 1.0f,
                -0.5f, 0.5f,  1.0f, 0.0f};
    p2.b_f32 = {0.25f, 0.5f,
                -0.5f, 0.5f,
                1.0f,  0.0f,
                0.0f, -1.0f,
                0.5f,  0.5f,
                -0.25f, 0.75f};
    s2.pairs = {p2};
    REQUIRE(write_synthetic_lora_gguf("mem/a2.gguf", s2, &fs).ok());

    LoraRegistry reg;
    REQUIRE(reg.load_from_gguf("mem/a1.gguf", "a1", 1.0f, &fs).ok());
    REQUIRE(reg.load_from_gguf("mem/a2.gguf", "a2", 1.0f, &fs).ok());
    CHECK(reg.size() == 2u);
    CHECK(reg.max_rank() == 2u);
    CHECK(reg.has_adapter("a1"));
    CHECK(reg.list_ids() == std::vector<std::string>{"a1", "a2"});

    // Duplicate registration rejected
    CHECK_FALSE(reg.load_from_gguf("mem/a1.gguf", "a1", 1.0f, &fs).ok());

    // Validation errors
    const std::array<ActiveLoraRef, 1> bad_unknown = {ActiveLoraRef{"missing", 1.0f}};
    CHECK_FALSE(reg.validate_active_adapters(bad_unknown).ok());
    const std::array<ActiveLoraRef, 1> bad_empty = {ActiveLoraRef{"", 1.0f}};
    CHECK_FALSE(reg.validate_active_adapters(bad_empty).ok());
    const std::array<ActiveLoraRef, 1> bad_scale = {ActiveLoraRef{"a1", -0.5f}};
    CHECK_FALSE(reg.validate_active_adapters(bad_scale).ok());

    // Input x [T=2, in_dim=4]
    const std::vector<float> x_f32 = {
        1.0f, -2.0f, 0.5f, 1.5f,
        -0.5f, 1.0f, 2.0f, -1.0f,
    };
    std::vector<uint16_t> x_f16(x_f32.size());
    for (size_t i = 0u; i < x_f32.size(); ++i) {
        x_f16[i] = f32_to_f16(x_f32[i]);
    }

    const std::array<ActiveLoraRef, 2> both = {
        ActiveLoraRef{"a1", 0.5f},
        ActiveLoraRef{"a2", 0.75f},
    };
    const std::array<ActiveLoraRef, 1> only1 = {both[0]};
    const std::array<ActiveLoraRef, 1> only2 = {both[1]};

    std::vector<float> y1(2u * 6u, 0.0f);
    std::vector<float> y2(2u * 6u, 0.0f);
    std::vector<float> y_both(2u * 6u, 0.0f);
    std::vector<uint16_t> y_both_f16(2u * 6u, 0u);

    REQUIRE(lora_reference_cpu(reg, only1, 0u, ProjectionKind::AttnQ, x_f16, y1, {}, 2u, 4u, 6u, 0u).ok());
    REQUIRE(lora_reference_cpu(reg, only2, 0u, ProjectionKind::AttnQ, x_f16, y2, {}, 2u, 4u, 6u, 0u).ok());
    REQUIRE(lora_reference_cpu(reg, both, 0u, ProjectionKind::AttnQ, x_f16, y_both, y_both_f16, 2u, 4u, 6u, 0u).ok());

    // Linearity: y_both == y1 + y2
    for (size_t i = 0u; i < y_both.size(); ++i) {
        CHECK(y_both[i] == doctest::Approx(y1[i] + y2[i]).epsilon(1e-5f));
        CHECK(f16_to_f32(y_both_f16[i]) == doctest::Approx(y_both[i]).epsilon(5e-3f));
    }

    // TP row slicing: rank0 gets rows [0..3), rank1 gets rows [3..6)
    std::vector<float> y_r0(2u * 3u, 0.0f);
    std::vector<float> y_r1(2u * 3u, 0.0f);
    REQUIRE(lora_reference_cpu(reg, both, 0u, ProjectionKind::AttnQ, x_f16, y_r0, {}, 2u, 4u, 3u, 0u).ok());
    REQUIRE(lora_reference_cpu(reg, both, 0u, ProjectionKind::AttnQ, x_f16, y_r1, {}, 2u, 4u, 3u, 3u).ok());
    for (uint32_t t = 0u; t < 2u; ++t) {
        for (uint32_t c = 0u; c < 3u; ++c) {
            CHECK(y_r0[t * 3u + c] == doctest::Approx(y_both[t * 6u + c]).epsilon(1e-6f));
            CHECK(y_r1[t * 3u + c] == doctest::Approx(y_both[t * 6u + 3u + c]).epsilon(1e-6f));
        }
    }

    // Out-of-bounds TP slice rejected
    CHECK_FALSE(lora_reference_cpu(reg, both, 0u, ProjectionKind::AttnQ, x_f16, y_r1, {}, 2u, 4u, 4u, 4u).ok());
    // Unmatched layer is a clean no-op
    std::vector<float> untouched(2u * 6u, 3.25f);
    REQUIRE(lora_reference_cpu(reg, both, 9u, ProjectionKind::AttnQ, x_f16, untouched, {}, 2u, 4u, 6u, 0u).ok());
    CHECK(untouched[0] == doctest::Approx(3.25f));

    CHECK(reg.unregister_adapter("a2"));
    CHECK_FALSE(reg.unregister_adapter("a2"));
    CHECK(reg.size() == 1u);
    reg.clear();
    CHECK(reg.empty());
}

// ===========================================================================
// 6. Server Protocol JSON `"lora"` Parsing & Scheduler Per-Request Wiring
// ===========================================================================
TEST_CASE("WP2.3: Server OpenAI JSON 'lora' parsing & Scheduler per-request LoRA binding") {
    RuntimeConfigSnapshot rc{};

    // Single string adapter ID in /v1/chat/completions
    {
        nlohmann::json body = {
            {"model", "muse"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"lora", "code-v1"},
        };
        auto req = parse_openai_chat_request(body, rc, "muse");
        REQUIRE(req.ok());
        REQUIRE(req.value().lora_adapters.size() == 1u);
        CHECK(req.value().lora_adapters[0].adapter_id == "code-v1");
        CHECK(req.value().lora_adapters[0].scale == doctest::Approx(1.0f));
    }

    // Array of {id, scale} in /v1/completions (with default scale on second entry)
    {
        nlohmann::json body = {
            {"model", "muse"},
            {"prompt", "hello"},
            {"lora", nlohmann::json::array({
                {{"id", "style"}, {"scale", 0.6}},
                {{"id", "domain"}}
            })},
        };
        auto req = parse_openai_completions_request(body, rc, "muse");
        REQUIRE(req.ok());
        REQUIRE(req.value().lora_adapters.size() == 2u);
        CHECK(req.value().lora_adapters[0].adapter_id == "style");
        CHECK(req.value().lora_adapters[0].scale == doctest::Approx(0.6f));
        CHECK(req.value().lora_adapters[1].adapter_id == "domain");
        CHECK(req.value().lora_adapters[1].scale == doctest::Approx(1.0f));
    }

    // Empty array is valid no-op
    {
        nlohmann::json body = {
            {"model", "muse"},
            {"prompt", "hello"},
            {"lora", nlohmann::json::array()},
        };
        auto req = parse_openai_completions_request(body, rc, "muse");
        REQUIRE(req.ok());
        CHECK(req.value().lora_adapters.empty());
    }

    // Invalid payloads rejected with InvalidArgument (HTTP 400)
    auto expect_bad = [&](const nlohmann::json& lora_val) {
        nlohmann::json body = {
            {"model", "muse"},
            {"prompt", "hello"},
            {"lora", lora_val},
        };
        auto req = parse_openai_completions_request(body, rc, "muse");
        CHECK_FALSE(req.ok());
        CHECK(req.error_code() == ErrorCode::InvalidArgument);
    };
    expect_bad("");
    expect_bad(123);
    expect_bad(nlohmann::json::object({{"id", "x"}}));
    expect_bad(nlohmann::json::array({"not_an_object"}));
    expect_bad(nlohmann::json::array({{{"scale", 1.0}}}));
    expect_bad(nlohmann::json::array({{{"id", ""}}}));
    expect_bad(nlohmann::json::array({{{"id", "a"}, {"scale", "bad"}}}));
    expect_bad(nlohmann::json::array({{{"id", "a"}, {"scale", -0.1}}}));
    expect_bad(nlohmann::json::array({{{"id", "a"}, {"scale", 150.0}}}));

    // Live ServerScheduler CPU test verifying active LoRA binding, graph reset on switch, and HTTP 400 on unknown ID
    InMemFs fs;
    SyntheticLoraSpec s{};
    s.alpha = 8.0f;
    s.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 16u, 16u, 4u, GgufQuantType::F16, {}, {}}};
    REQUIRE(write_synthetic_lora_gguf("mem/code.gguf", s, &fs).ok());
    REQUIRE(write_synthetic_lora_gguf("mem/chat.gguf", s, &fs).ok());

    auto lora_hook = std::make_shared<LoraHook>();
    REQUIRE(lora_hook->registry().load_from_gguf("mem/code.gguf", "code", 1.0f, &fs).ok());
    REQUIRE(lora_hook->registry().load_from_gguf("mem/chat.gguf", "chat", 1.0f, &fs).ok());

    auto tok = make_minimal_tokenizer();
    const int32_t eos_tok = tok.eos_token_id();
    auto runner_owned = std::make_unique<LoraRecordingRunner>(lora_hook, eos_tok);
    auto* runner_ptr  = runner_owned.get();

    RuntimeConfigStore rt_store(rc);
    UnitFakeClock clk;
    SchedulerConfig scfg{};
    scfg.model_id            = "mock-lora-muse";
    scfg.num_slots           = 2u;
    scfg.enable_prompt_cache = false;

    ServerScheduler sched(
        scfg,
        std::move(runner_owned),
        nullptr,
        std::move(tok),
        ChatTemplateEngine{},
        &rt_store,
        &clk,
        nullptr,
        nullptr,
        nullptr,
        {},
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        lora_hook);
    CHECK(sched.registered_lora_ids() == std::vector<std::string>{"chat", "code"});
    sched.start();

    // 1. Unknown LoRA ID rejected cleanly with InvalidArgument (HTTP 400)
    {
        InferenceRequest req{};
        req.protocol      = ApiProtocol::OpenAiCompletions;
        req.is_chat       = false;
        req.raw_prompt    = "test";
        req.max_tokens    = 4u;
        req.lora_adapters = {ActiveLoraRef{"nonexistent", 1.0f}};
        auto res = sched.submit(std::move(req)).wait_for_result();
        CHECK_FALSE(res.ok());
        CHECK(res.error_code() == ErrorCode::InvalidArgument);
    }

    // 2. Valid request with adapter "code" binds "code" and resets graphs once
    {
        InferenceRequest req{};
        req.protocol      = ApiProtocol::OpenAiCompletions;
        req.is_chat       = false;
        req.raw_prompt    = "hello";
        req.max_tokens    = 4u;
        req.lora_adapters = {ActiveLoraRef{"code", 0.8f}};
        auto res = sched.submit(std::move(req)).wait_for_result();
        REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    }

    // 3. Second request with SAME adapter "code" @ 0.8f incurs ZERO extra reset_graphs()
    const uint32_t resets_after_first = runner_ptr->reset_graphs_calls.load();
    CHECK(resets_after_first == 1u);
    {
        InferenceRequest req{};
        req.protocol      = ApiProtocol::OpenAiCompletions;
        req.is_chat       = false;
        req.raw_prompt    = "world";
        req.max_tokens    = 4u;
        req.lora_adapters = {ActiveLoraRef{"code", 0.8f}};
        auto res = sched.submit(std::move(req)).wait_for_result();
        REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    }
    CHECK(runner_ptr->reset_graphs_calls.load() == resets_after_first);

    // 4. Request with empty adapter list clears active LoRA and resets graphs cleanly
    {
        InferenceRequest req{};
        req.protocol   = ApiProtocol::OpenAiCompletions;
        req.is_chat    = false;
        req.raw_prompt = "plain";
        req.max_tokens = 4u;
        auto res = sched.submit(std::move(req)).wait_for_result();
        REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    }
    CHECK(runner_ptr->reset_graphs_calls.load() == resets_after_first + 1u);

    sched.stop();

    const auto calls = runner_ptr->snapshot_calls();
    REQUIRE(calls.size() >= 6u);
    CHECK(calls[0].adapters == std::vector<ActiveLoraRef>{ActiveLoraRef{"code", 0.8f}});
    CHECK(calls.back().adapters.empty());
}

// ===========================================================================
// 7. Comprehensive Zone 1 Edge-Case & Error-Branch Coverage
// ===========================================================================
TEST_CASE("WP2.3: Zone 1 Elastic KV, PagedKvManager far-tier, LoRA & Scheduler edge cases") {
    // 7a. PagedKvManager far-tier error branches & edge cases
    {
        auto cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/4u, /*far_blocks=*/2u);
        auto mgr_res = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto mgr = std::move(mgr_res.value());

        CHECK(mgr.total_far_full_blocks() == 2u);
        CHECK(mgr.free_far_full_blocks() == 2u);
        CHECK(mgr.is_far_block_free(-1));
        CHECK(mgr.is_far_block_free(99));
        CHECK(mgr.far_block_ref_count(-1) == 0u);
        CHECK(mgr.far_block_ref_count(99) == 0u);
        CHECK_FALSE(mgr.retain_far_block(-1).ok());
        CHECK_FALSE(mgr.retain_far_block(0).ok()); // still free
        CHECK_FALSE(mgr.release_far_block(-1).ok());
        CHECK_FALSE(mgr.release_far_block(0).ok()); // active_refs == 0

        auto f0 = mgr.acquire_far_block();
        auto f1 = mgr.acquire_far_block();
        REQUIRE(f0.ok());
        REQUIRE(f1.ok());
        CHECK_FALSE(mgr.is_far_block_free(f0.value()));
        // Far pool exhausted => OOM
        CHECK(mgr.acquire_far_block().error_code() == ErrorCode::OutOfMemory);
        REQUIRE(mgr.retain_far_block(f0.value()).ok());
        CHECK(mgr.far_block_ref_count(f0.value()) == 2u);
        REQUIRE(mgr.release_far_block(f0.value()).ok());
        CHECK(mgr.far_block_ref_count(f0.value()) == 1u);
        // Invalid migrate_full_block_to_far calls
        CHECK_FALSE(mgr.migrate_full_block_to_far(-1, f0.value()).ok());
        CHECK_FALSE(mgr.migrate_full_block_to_far(0, -1).ok());
        CHECK_FALSE(mgr.migrate_full_block_to_far(0, f0.value()).ok()); // near block 0 is free

        REQUIRE(mgr.release_far_block(f0.value()).ok());
        REQUIRE(mgr.release_far_block(f1.value()).ok());
        CHECK(mgr.free_far_full_blocks() == 2u);

        // Invalid far dtype config in PagedKvConfig::validate()
        auto bad_cfg = cfg;
        bad_cfg.far_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(bad_cfg.validate().ok());
        auto bad_cfg2 = cfg;
        bad_cfg2.far_v_dtype = KvDtype::Unknown;
        CHECK_FALSE(bad_cfg2.validate().ok());
    }

    // 7b. ElasticKvController disabled/error branches & launch wrapper parameter validation
    {
        auto cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/4u, /*far_blocks=*/2u);
        auto mgr = PagedKvManager::create(cfg).value();

        ElasticKvConfig disabled_cfg{};
        disabled_cfg.enabled = false;
        auto dctrl = ElasticKvController::create(disabled_cfg, 4u, 2u, 2u, 64u);
        REQUIRE(dctrl.ok());
        CHECK_FALSE(dctrl.value().enabled());
        CHECK_FALSE(dctrl.value().evaluate_pressure(mgr));
        CHECK(dctrl.value().plan_downquant_batch(mgr).value().empty());
        CHECK(dctrl.value().block_tier(-1) == KvBlockTier::Near);
        CHECK(dctrl.value().block_tier(999) == KvBlockTier::Near);
        CHECK_FALSE(dctrl.value().is_pinned_near(-1));
        CHECK_FALSE(dctrl.value().is_pinned_near(999));

        const std::array<ElasticDownquantOp, 1> bad_op = {ElasticDownquantOp{999, 0, 0u, 1u, true}};
        CHECK_FALSE(dctrl.value().commit_downquant_batch(mgr, bad_op).ok());

        // Scratch bytes helper edge cases
        CHECK(elastic_kv_attention_required_scratch_bytes(0u, 4u, 64u, 1024u) == 0u);
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 4u, 64u, 64u) == 0u);
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 4u, 64u, 1024u) > 0u);
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 4u, 64u, 64u, 4u) > 0u);

        // Launcher validation errors (returns before touching GPU)
        valinor::engine::runtime::HipStream dummy_stream{};
        ElasticKvDownquantParams dp{};
        CHECK(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // num_pairs == 0 no-op
        dp.num_pairs = 1u;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // null pairs_dev
        const ElasticBlockPair dummy_pair{0, 0};
        uint8_t dummy_byte = 0u;
        dp.pairs_dev = &dummy_pair;
        dp.n_head_kv = 2u;
        dp.head_dim  = 64u;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // both pools null
        dp.near_k_pool  = &dummy_byte;
        dp.near_k_dtype = KvDtype::Q4;
        dp.far_k_dtype  = KvDtype::Q6;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // invalid K target
        dp.near_k_dtype = KvDtype::F16;
        dp.far_k_dtype  = KvDtype::Q6;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // null far_k_pool in dual-tier
        dp.far_k_pool   = &dummy_byte;
        dp.near_v_pool  = &dummy_byte;
        dp.near_v_dtype = KvDtype::Q4;
        dp.far_v_dtype  = KvDtype::Q8;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // invalid V target
        dp.near_v_dtype = KvDtype::F16;
        dp.far_v_dtype  = KvDtype::Q4;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // null far_v_pool in dual-tier

        ElasticKvAttentionParams ap{};
        CHECK(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // T == 0 no-op
        ap.T = 1u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // missing buffers
        float dummy_f = 0.0f;
        ap.q_f16       = &dummy_byte;
        ap.near_k_pool = &dummy_byte;
        ap.near_v_pool = &dummy_byte;
        ap.out_f32     = &dummy_f;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // missing bt & step_params
        const int32_t dummy_bt = 0;
        ap.block_table_dev = &dummy_bt;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // invalid head geometry
        ap.n_head_q  = 4u;
        ap.n_head_kv = 2u;
        ap.head_dim  = 64u;
        ap.far_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // invalid dtype
        ap.far_k_dtype         = KvDtype::Q6;
        ap.n_kv                = 1024u;
        ap.num_splits_override = 4u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // split scratch too small

        // cpu_reference_elastic_kv_attention error branches
        std::vector<float> tiny_out(4u, 0.0f);
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            {}, {}, {}, {}, {}, {}, {}, {}, 0u, 2u, 2u, 64u, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, tiny_out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            {}, {}, {}, {}, {}, {}, {}, {}, 1u, 2u, 2u, 64u, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, tiny_out).ok());
    }

    // 7c. LoraRegistry & LoraHook error paths + Scheduler without LoraHook rejection
    {
        LoraRegistry reg;
        LoraAdapterWeights bad_empty_id{};
        CHECK_FALSE(reg.register_adapter(bad_empty_id).ok());
        bad_empty_id.spec.id = "empty_pairs";
        CHECK_FALSE(reg.register_adapter(bad_empty_id).ok());

        LoraHook hook;
        CHECK_FALSE(hook.has_active_adapters());
        CHECK_FALSE(hook.gpu_initialized());
        CHECK(hook.set_active_adapters({}).ok());
        const std::array<ActiveLoraRef, 1> unknown_a = {ActiveLoraRef{"nope", 1.0f}};
        CHECK_FALSE(hook.set_active_adapters(unknown_a).ok());
        CHECK_FALSE(hook.upload_adapter_to_gpu("nope").ok());

        // Scheduler with lora_hook == nullptr cleanly rejects request with lora_adapters (HTTP 400)
        RuntimeConfigSnapshot rc{};
        RuntimeConfigStore rt_store(rc);
        UnitFakeClock clk;
        auto tok = make_minimal_tokenizer();
        const int32_t eos_tok = tok.eos_token_id();
        auto runner_owned = std::make_unique<LoraRecordingRunner>(nullptr, eos_tok);
        SchedulerConfig scfg{};
        scfg.model_id            = "plain-muse";
        scfg.num_slots           = 1u;
        scfg.enable_prompt_cache = false;
        ServerScheduler sched(
            scfg,
            std::move(runner_owned),
            nullptr,
            std::move(tok),
            ChatTemplateEngine{},
            &rt_store,
            &clk);
        CHECK(sched.registered_lora_ids().empty());
        sched.start();

        InferenceRequest req{};
        req.protocol      = ApiProtocol::OpenAiCompletions;
        req.is_chat       = false;
        req.raw_prompt    = "hi";
        req.max_tokens    = 4u;
        req.lora_adapters = {ActiveLoraRef{"any", 1.0f}};
        auto res = sched.submit(std::move(req)).wait_for_result();
        CHECK_FALSE(res.ok());
        CHECK(res.error_code() == ErrorCode::InvalidArgument);

        sched.stop();
    }
}

// ===========================================================================
// 8. Exhaustive Zone 1 Branch Coverage for Elastic KV & Clean-Room LoRA Loader
// ===========================================================================
TEST_CASE("WP2.3: Exhaustive Zone 1 branch coverage for elastic_kv.cpp and lora_hook.cpp") {
    // --- 8A. Elastic KV remaining branches ---
    {
        // Invalid config passed to ElasticKvController::create + zero n_full_layers
        ElasticKvConfig bad_cfg{};
        bad_cfg.enabled      = true;
        bad_cfg.near_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(ElasticKvController::create(bad_cfg, 8u, 2u, 2u, 64u).ok());
        bad_cfg.near_k_dtype = KvDtype::F16;
        bad_cfg.far_k_dtype  = KvDtype::Unknown;
        CHECK_FALSE(ElasticKvController::create(bad_cfg, 8u, 2u, 2u, 64u).ok());
        bad_cfg.far_k_dtype  = KvDtype::Q6;
        CHECK_FALSE(ElasticKvController::create(bad_cfg, 8u, 0u, 2u, 64u).ok());

        // Split-KV scratch sizing with base_wgs >= 256 and n_head_q == 0
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 0u, 64u, 1024u) == 0u);
        CHECK(elastic_kv_attention_required_scratch_bytes(32u, 8u, 64u, 1024u) == 0u);

        // Two sequences both with blocks at pos 0 -> exercises tie-breaker (a.src_block < b.src_block),
        // pressure release via evaluate_pressure after free_seq, far-pool exhaustion break,
        // and out-of-range on_near_block_reset / pin / unpin / commit error branches.
        auto kv_cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/6u, /*far_blocks=*/1u);
        auto mgr    = PagedKvManager::create(kv_cfg).value();

        ElasticKvConfig ecfg{};
        ecfg.enabled                = true;
        ecfg.mode                   = ElasticKvMode::DualTierPool;
        ecfg.near_window_tokens     = 16u;
        ecfg.pressure_trigger_ratio = 0.80f;
        ecfg.pressure_target_ratio  = 0.50f;
        auto ctrl = ElasticKvController::create(ecfg, 6u, 2u, 2u, 64u).value();

        // Out-of-range reset & unpin when pin_refs == 0
        ctrl.on_near_block_reset(-1);
        ctrl.on_near_block_reset(999);
        REQUIRE(ctrl.unpin_near_block(0).ok()); // pin_refs already 0

        // Seq 1 gets 48 tokens (3 blocks), Seq 2 gets 48 tokens (3 blocks) => 6/6 = 100% util!
        // Both seq 1 block[0] and seq 2 block[0] have logical_pos == 0 (triggers tie-break sort!).
        // Only 1 far block exists => hits free_far_full_blocks() == 0 break!
        REQUIRE(mgr.allocate_slots(1u, 48u).ok());
        REQUIRE(mgr.allocate_slots(2u, 48u).ok());
        auto plan = ctrl.plan_downquant_batch(mgr);
        REQUIRE(plan.ok());
        REQUIRE(plan.value().size() == 1u);
        REQUIRE(ctrl.commit_downquant_batch(mgr, plan.value()).ok());
        // Still under pressure (5/6 > 0.50); free seq 2 so util drops to 2/6 <= 0.50 -> evaluate_pressure releases!
        CHECK(ctrl.stats().under_pressure);
        REQUIRE(mgr.free_seq(2u).ok());
        CHECK_FALSE(ctrl.evaluate_pressure(mgr));
        CHECK_FALSE(ctrl.stats().under_pressure);

        // commit_downquant_batch with invalid src_block & free near block error
        const std::array<ElasticDownquantOp, 1> neg_op = {ElasticDownquantOp{-1, 0, 0u, 1u, false}};
        CHECK_FALSE(ctrl.commit_downquant_batch(mgr, neg_op).ok());
        // Free seq 1 -> block 0 is free -> migrate_full_block_to_far returns error
        REQUIRE(mgr.free_seq(1u).ok());
        const std::array<ElasticDownquantOp, 1> bad_mig = {ElasticDownquantOp{0, 0, 0u, 1u, false}};
        CHECK_FALSE(ctrl.commit_downquant_batch(mgr, bad_mig).ok());

        // Abort no-op on in_place op and negative dst_block
        const std::array<ElasticDownquantOp, 2> noop_aborts = {
            ElasticDownquantOp{0, 0, 0u, 1u, true},
            ElasticDownquantOp{0, -1, 0u, 1u, false},
        };
        ctrl.abort_downquant_batch(mgr, noop_aborts);

        // Launch wrapper extra validation branches (head_dim > 256, non-multiple of 32, n_head_kv == 0,
        // non-divisible GQA, in-place valid call on CPU build -> UnsupportedHardware)
        valinor::engine::runtime::HipStream dummy_stream{};
        const ElasticBlockPair pair0{0, 0};
        uint8_t byte_buf = 0u;
        float   f_buf    = 0.0f;
        const int32_t bt0 = 0;

        ElasticKvDownquantParams dp{};
        dp.num_pairs    = 1u;
        dp.pairs_dev    = &pair0;
        dp.n_head_kv    = 0u;
        dp.head_dim     = 64u;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok());
        dp.n_head_kv    = 2u;
        dp.head_dim     = 0u;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok());
        dp.head_dim     = 48u; // not multiple of 32
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok());
        dp.head_dim     = 512u; // > 256
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok());
        dp.head_dim     = 64u;
        dp.near_v_pool  = &byte_buf;
        dp.far_v_pool   = &byte_buf;
        dp.near_v_dtype = KvDtype::F16;
        dp.far_v_dtype  = KvDtype::Q4;
        dp.in_place     = true;
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(launch_elastic_kv_downquant(dummy_stream, dp).code == ErrorCode::UnsupportedHardware);
#endif

        ElasticKvAttentionParams ap{};
        ap.T               = 1u;
        ap.q_f16           = &byte_buf;
        ap.near_k_pool     = nullptr;
        ap.near_v_pool     = &byte_buf;
        ap.out_f32         = &f_buf;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.near_k_pool     = &byte_buf;
        ap.near_v_pool     = nullptr;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.near_v_pool     = &byte_buf;
        ap.out_f32         = nullptr;
        ap.out_f16         = nullptr;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.out_f16         = &byte_buf;
        ap.block_table_dev = &bt0;
        ap.n_head_q        = 3u;
        ap.n_head_kv       = 2u; // not divisible
        ap.head_dim        = 64u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.n_head_q        = 4u;
        ap.head_dim        = 512u; // > 256
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.head_dim        = 64u;
        ap.near_v_dtype    = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.near_v_dtype    = KvDtype::F16;
        ap.far_v_dtype     = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.far_v_dtype     = KvDtype::Q4;
        ap.n_kv            = 16u;
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).code == ErrorCode::UnsupportedHardware);
#endif

        // cpu_reference_elastic_kv_attention: non-causal, SWA window, explicit scale, ungated, block_table OOB & in-place OOB
        constexpr uint32_t D = 32u;
        std::vector<uint16_t> q(D, f32_to_f16(0.5f));
        const size_t blk_b = kv_block_bytes(KvDtype::F16, 1u, D);
        std::vector<uint8_t> k_pool(2u * blk_b, 0u);
        std::vector<uint8_t> v_pool(2u * blk_b, 0u);
        std::vector<float> vec(D, 0.25f);
        for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
            REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, 1u, D, 0u, 0u, t, vec, k_pool).ok());
            REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, 1u, D, 0u, 0u, t, vec, v_pool).ok());
            REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, 1u, D, 1u, 0u, t, vec, k_pool).ok());
            REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, 1u, D, 1u, 0u, t, vec, v_pool).ok());
        }
        std::vector<float> out(D, 0.0f);
        const std::vector<int32_t> bt2 = {0, 1};
        REQUIRE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, D, 32u, 20u, 8u, 0.125f, false,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        // Additional geometry / buffer / n_kv==0 / SWA < window checks for >=90% branch coverage
        REQUIRE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, D, 0u, 0u, 8u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 0u, 1u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 0u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 3u, 2u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, 0u, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, 48u, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, std::span<float>(out.data(), 4u)).ok());
        // Additional launch_elastic_kv_paged_attention_decode error branches
        ap.n_head_kv = 0u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.n_head_kv = 2u;
        ap.head_dim  = 0u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.head_dim  = 48u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.head_dim     = 64u;
        ap.near_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.near_k_dtype = KvDtype::F16;
        ap.max_n_kv_hint = 1024u;
        ap.num_splits_override = 4u;
        ap.scratch = &byte_buf;
        ap.scratch_bytes = 8u; // non-null but too small
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        // Additional ElasticKvConfig::validate() checks
        {
            ElasticKvConfig b = ecfg;
            b.near_v_dtype = KvDtype::Unknown;
            CHECK_FALSE(b.validate().ok());
            b = ecfg;
            b.pressure_target_ratio = std::numeric_limits<float>::quiet_NaN();
            CHECK_FALSE(b.validate().ok());
            b = ecfg;
            b.near_k_dtype = KvDtype::F16;
            b.far_k_dtype  = KvDtype::Q6;
            CHECK_FALSE(ElasticKvController::create(b, 6u, 2u, 2u, 48u).ok());
            // Pin already pinned block -> refcount > 1, then unpin twice
            REQUIRE(ctrl.pin_near_block(0).ok());
            REQUIRE(ctrl.pin_near_block(0).ok());
            REQUIRE(ctrl.unpin_near_block(0).ok());
            CHECK(ctrl.is_pinned_near(0));
            REQUIRE(ctrl.unpin_near_block(0).ok());
            CHECK_FALSE(ctrl.is_pinned_near(0));
        }
        // block_table OOB
        const std::vector<int32_t> bt1 = {0};
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt1, {},
            1u, 1u, 1u, D, 32u, 31u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        // in-place OOB (physical block 99 far)
        const std::vector<int32_t> bt_oob = {encode_far_block_id(99)};
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt_oob, {},
            1u, 1u, 1u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
    }

    // --- 8B. Clean-Room LoRA GGUF Loader, Writer, Registry & Hook branches ---
    {
        InMemFs fs;
        // Minimal raw GGUF writer to exercise every corrupt/unsupported metadata & tensor path
        struct RawTensor {
            std::string          name;
            std::vector<uint64_t> dims;
            GgufQuantType        qtype;
            std::vector<uint8_t> data;
        };
        auto write_raw_gguf = [&](
                                  const std::filesystem::path& path,
                                  const std::vector<std::pair<std::string, std::string>>& str_kvs,
                                  std::optional<float> alpha_kv,
                                  const std::vector<RawTensor>& tensors) {
            std::vector<uint8_t> buf;
            auto push_u32 = [&](uint32_t v) {
                for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
            };
            auto push_u64 = [&](uint64_t v) {
                for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
            };
            auto push_f32 = [&](float v) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &v, 4u);
                push_u32(bits);
            };
            auto push_str = [&](std::string_view s) {
                push_u64(s.size());
                buf.insert(buf.end(), s.begin(), s.end());
            };
            buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
            push_u32(3u);
            push_u64(tensors.size());
            push_u64(str_kvs.size() + (alpha_kv.has_value() ? 1u : 0u));
            for (const auto& [k, v] : str_kvs) {
                push_str(k);
                push_u32(8u); // STRING
                push_str(v);
            }
            if (alpha_kv.has_value()) {
                push_str("adapter.lora.alpha");
                push_u32(6u); // FLOAT32
                push_f32(*alpha_kv);
            }
            uint64_t rel = 0u;
            std::vector<uint64_t> offs;
            for (const auto& t : tensors) {
                rel = (rel + 31ull) & ~31ull;
                offs.push_back(rel);
                push_str(t.name);
                push_u32(static_cast<uint32_t>(t.dims.size()));
                for (uint64_t d : t.dims) push_u64(d);
                push_u32(static_cast<uint32_t>(t.qtype));
                push_u64(rel);
                rel += t.data.size();
            }
            while ((buf.size() % 32u) != 0u) buf.push_back(0u);
            const size_t base = buf.size();
            buf.resize(base + static_cast<size_t>(rel), 0u);
            for (size_t i = 0u; i < tensors.size(); ++i) {
                if (!tensors[i].data.empty()) {
                    std::memcpy(buf.data() + base + offs[i], tensors[i].data.data(), tensors[i].data.size());
                }
            }
            REQUIRE(fs.write_all(path, buf).ok());
        };

        // 1. Missing general.type == adapter
        write_raw_gguf("mem/no_gen.gguf", {{"adapter.type", "lora"}}, 8.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/no_gen.gguf", "x", 1.0f, &fs).ok());

        // 2. Wrong adapter.type
        write_raw_gguf("mem/bad_adp.gguf", {{"general.type", "adapter"}, {"adapter.type", "other"}}, 8.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/bad_adp.gguf", "x", 1.0f, &fs).ok());

        // 3. Invalid alpha (<= 0)
        write_raw_gguf("mem/bad_alpha.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, -2.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/bad_alpha.gguf", "x", 1.0f, &fs).ok());

        // 4. Zero LoRA tensor pairs (with one non-LoRA ignored tensor)
        write_raw_gguf("mem/no_pairs.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, std::nullopt,
            {RawTensor{"ignored.meta", {4u}, GgufQuantType::F32, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/no_pairs.gguf", "x", 1.0f, &fs).ok());

        // 5. Unrecognized .lora_a tensor name
        write_raw_gguf("mem/unrec.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.bogus.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/unrec.gguf", "x", 1.0f, &fs).ok());

        // 6. Unpaired lora_a
        write_raw_gguf("mem/unpaired.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/unpaired.gguf", "x", 1.0f, &fs).ok());

        // 7. Non-2D lora tensors
        write_raw_gguf("mem/not2d.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {8u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {8u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/not2d.gguf", "x", 1.0f, &fs).ok());

        // 8. Mismatched ranks
        write_raw_gguf("mem/badrank.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {3u, 4u}, GgufQuantType::F16, std::vector<uint8_t>(24u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/badrank.gguf", "x", 1.0f, &fs).ok());

        // 9. Unsupported quant type (Q8_0) in LoRA tensor (ne0=32 divisible by Q8_0 block_size=32)
        write_raw_gguf("mem/q8.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {32u, 32u}, GgufQuantType::Q8_0, std::vector<uint8_t>(32u * 34u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {32u, 32u}, GgufQuantType::Q8_0, std::vector<uint8_t>(32u * 34u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/q8.gguf", "x", 1.0f, &fs).ok());

        // 9b. Additional shape / metadata error branches: unpaired lora_b, 1D lora_b, rank > 256,
        //     zero dim, missing general.type value, NaN alpha, unrecognized .lora_b
        write_raw_gguf("mem/unpaired_b.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_b", {2u, 4u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/unpaired_b.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/b_1d.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {8u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/b_1d.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/rank_big.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {2u, 257u}, GgufQuantType::F16, std::vector<uint8_t>(2u * 257u * 2u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {257u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(2u * 257u * 2u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/rank_big.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/unrec_b.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.bogus.weight.lora_b", {2u, 4u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/unrec_b.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/nan_alpha.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}},
            std::numeric_limits<float>::quiet_NaN(), {});
        CHECK_FALSE(load_lora_adapter_host("mem/nan_alpha.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/wrong_gen.gguf", {{"general.type", "model"}, {"adapter.type", "lora"}}, 8.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/wrong_gen.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/no_adp_type.gguf", {{"general.type", "adapter"}}, 8.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/no_adp_type.gguf", "x", 1.0f, &fs).ok());

        // 10. Valid F16/F32/BF16 GGUFs read through a short-read FS to exercise truncated payload & read failure checks
        class ShortReadFs final : public IFileSystem {
        public:
            explicit ShortReadFs(const InMemFs& base) : base_(base) {}
            bool exists(const std::filesystem::path& p) const override { return base_.exists(p); }
            bool is_regular_file(const std::filesystem::path& p) const override { return base_.is_regular_file(p); }
            Result<uint64_t> file_size(const std::filesystem::path& p) const override { return base_.file_size(p); }
            Result<int64_t> mtime_ns(const std::filesystem::path& p) const override { return base_.mtime_ns(p); }
            Result<std::vector<uint8_t>> read_all(const std::filesystem::path& p) const override { return base_.read_all(p); }
            Result<std::vector<uint8_t>> read_range(const std::filesystem::path& p, uint64_t off, size_t sz) const override {
                ++calls;
                if (fail_on_call > 0u && calls == fail_on_call) {
                    return Status::Error(ErrorCode::IoError, "injected read_range failure");
                }
                auto res = base_.read_range(p, off, sz);
                if (res.ok() && truncate_on_call > 0u && calls == truncate_on_call && res.value().size() > 2u) {
                    res.value().resize(2u);
                }
                return res;
            }
            Status write_all(const std::filesystem::path& p, std::span<const uint8_t> d) const override { return base_.write_all(p, d); }
            Status create_directories(const std::filesystem::path& p) const override { return base_.create_directories(p); }
            bool remove_file(const std::filesystem::path& p) const override { return base_.remove_file(p); }
            const InMemFs& base_;
            mutable uint32_t calls = 0u;
            uint32_t fail_on_call = 0u;
            uint32_t truncate_on_call = 0u;
        };
        for (const auto qt : {GgufQuantType::F16, GgufQuantType::F32, GgufQuantType::BF16}) {
            SyntheticLoraSpec ts{};
            ts.name.clear();
            ts.architecture.clear();
            ts.alpha = 0.0f; // valid empty name/arch/alpha path in write_synthetic_lora_gguf!
            ts.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 4u, 4u, 2u, qt, {}, {}}};
            const std::filesystem::path tp = "mem/valid_qt_" + std::to_string(static_cast<int>(qt)) + ".gguf";
            REQUIRE(write_synthetic_lora_gguf(tp, ts, &fs).ok());
            // Call 1 = header read_range inside read_gguf_file; Call 2 = lora_a read_range; Call 3 = lora_b read_range
            ShortReadFs sfs_trunc_a(fs);
            sfs_trunc_a.truncate_on_call = 2u;
            CHECK_FALSE(load_lora_adapter_host(tp, "x", 1.0f, &sfs_trunc_a).ok());
            if (qt == GgufQuantType::F16) {
                ShortReadFs sfs_trunc_b(fs);
                sfs_trunc_b.truncate_on_call = 3u;
                CHECK_FALSE(load_lora_adapter_host(tp, "x", 1.0f, &sfs_trunc_b).ok());
                ShortReadFs sfs_fail_a(fs);
                sfs_fail_a.fail_on_call = 2u;
                CHECK_FALSE(load_lora_adapter_host(tp, "x", 1.0f, &sfs_fail_a).ok());
                ShortReadFs sfs_fail_b(fs);
                sfs_fail_b.fail_on_call = 3u;
                CHECK_FALSE(load_lora_adapter_host(tp, "x", 1.0f, &sfs_fail_b).ok());
            }
        }

        // 11. Omitted alpha + omitted id (uses filename stem) + omitted name/arch
        write_raw_gguf("mem/default_alpha_stem.gguf",
            {{"general.type", "adapter"}, {"adapter.type", "lora"}}, std::nullopt,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {2u, 4u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        auto def_res = load_lora_adapter_host("mem/default_alpha_stem.gguf", "", 1.0f, &fs);
        REQUIRE(def_res.ok());
        CHECK(def_res.value().spec.id == "default_alpha_stem");
        CHECK(def_res.value().effective_scale(0u, 1.0f) == doctest::Approx(0.0f));
        CHECK(def_res.value().effective_scale(4u, 0.5f) == doctest::Approx(0.5f)); // alpha == 0 => alpha/rank = 1

        // 12. Extra parse_lora_cli_spec & parse_lora_tensor_name & write_synthetic_lora_gguf edge branches
        CHECK_FALSE(parse_lora_cli_spec("id=:1.0").ok());
        CHECK(parse_lora_cli_spec("id=C:\\dir:sub\\file.gguf").ok());
        CHECK(parse_lora_cli_spec("id=c:\\lower\\file.gguf").ok());
        CHECK(parse_lora_cli_spec("id=a/b:c/file.gguf").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=file.gguf:nan").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=file.gguf:1.0extra").ok());
        CHECK(parse_lora_tensor_name("output.weight.lora_a").has_value());
        CHECK_FALSE(parse_lora_tensor_name("blk.0").has_value());
        CHECK_FALSE(parse_lora_tensor_name("blk.0.weight.lora_a").has_value());
        CHECK_FALSE(parse_lora_tensor_name("foo.bar.weight.lora_a").has_value());
        CHECK_FALSE(load_lora_adapter_host("mem/default_alpha_stem.gguf", "x", 200.0f, &fs).ok());
        CHECK_FALSE(load_lora_adapter_host("mem/default_alpha_stem.gguf", "x", std::numeric_limits<float>::quiet_NaN(), &fs).ok());

        SyntheticLoraSpec bad_dims{};
        bad_dims.name.clear();
        bad_dims.architecture.clear();
        bad_dims.alpha = 0.0f;
        bad_dims.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 0u, 4u, 2u, GgufQuantType::F16, {}, {}}};
        CHECK_FALSE(write_synthetic_lora_gguf("mem/baddims.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].in_dim = 4u;
        bad_dims.pairs[0].out_dim = 0u;
        CHECK_FALSE(write_synthetic_lora_gguf("mem/baddims2.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].out_dim = 4u;
        bad_dims.pairs[0].rank = 0u;
        CHECK_FALSE(write_synthetic_lora_gguf("mem/baddims3.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].rank = kMaxLoraRank + 1u;
        CHECK_FALSE(write_synthetic_lora_gguf("mem/baddims4.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].rank = 2u;
        bad_dims.pairs[0].a_f32  = {1.0f}; // wrong size
        CHECK_FALSE(write_synthetic_lora_gguf("mem/bada.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].a_f32.clear();
        bad_dims.pairs[0].b_f32  = {1.0f}; // wrong size
        CHECK_FALSE(write_synthetic_lora_gguf("mem/badb.gguf", bad_dims, &fs).ok());

        // 13. LoraRegistry::load_from_gguf failure propagation & lora_reference_cpu edge cases
        LoraRegistry reg;
        CHECK_FALSE(reg.load_from_gguf("mem/does_not_exist.gguf", "x", 1.0f, &fs).ok());
        REQUIRE(reg.register_adapter(std::move(def_res.value())).ok());

        const std::array<ActiveLoraRef, 1> bad_ref   = {ActiveLoraRef{"missing", 1.0f}};
        const std::array<ActiveLoraRef, 1> nan_ref   = {ActiveLoraRef{"default_alpha_stem", std::numeric_limits<float>::quiet_NaN()}};
        const std::array<ActiveLoraRef, 1> big_ref   = {ActiveLoraRef{"default_alpha_stem", 200.0f}};
        const std::array<ActiveLoraRef, 1> zero_ref  = {ActiveLoraRef{"default_alpha_stem", 0.0f}};
        const std::array<ActiveLoraRef, 1> valid_ref = {ActiveLoraRef{"default_alpha_stem", 1.0f}};
        CHECK_FALSE(reg.validate_active_adapters(nan_ref).ok());
        CHECK_FALSE(reg.validate_active_adapters(big_ref).ok());
        std::vector<uint16_t> x_in(4u, f32_to_f16(1.0f));
        std::vector<float> y_f32(4u, 0.0f);
        std::vector<uint16_t> y_f16(4u, 0u);

        CHECK_FALSE(lora_reference_cpu(reg, bad_ref, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 1u, 4u, 4u).ok());
        CHECK(lora_reference_cpu(reg, {}, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 1u, 4u, 4u).ok());
        CHECK(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 0u, 4u, 4u).ok());
        CHECK(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 1u, 4u, 0u).ok());
        CHECK_FALSE(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, {}, y_f32, {}, 1u, 4u, 4u).ok());
        CHECK_FALSE(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, std::span<float>(y_f32.data(), 1u), {}, 1u, 4u, 4u).ok());
        CHECK_FALSE(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, {}, std::span<uint16_t>(y_f16.data(), 1u), 1u, 4u, 4u).ok());
        CHECK(lora_reference_cpu(reg, zero_ref, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 1u, 4u, 4u).ok());
        CHECK_FALSE(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, std::vector<uint16_t>(8u, 0u), y_f32, {}, 1u, 8u, 4u).ok()); // in_dim mismatch
        CHECK(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, {}, y_f16, 1u, 4u, 4u).ok()); // f16-only output

        // 14. LoraAdapterGpu::find & LoraHook GPU-rank / apply_delta host validation branches
        LoraAdapterGpu gpu_adp{};
        CHECK(gpu_adp.find(0u, ProjectionKind::AttnQ) == nullptr);
        gpu_adp.pairs[LoraKey{0u, ProjectionKind::AttnQ}] = LoraTensorPairGpu{4u, 4u, 2u, nullptr, nullptr};
        CHECK(gpu_adp.find(0u, ProjectionKind::AttnQ) != nullptr);

        LoraHook hook;
        REQUIRE(hook.registry().load_from_gguf("mem/default_alpha_stem.gguf", "stem", 1.0f, &fs).ok());
        CHECK_FALSE(hook.init_gpu_ranks({}, 16u).ok());
        const std::array<int, 1> dev0 = {0};
        CHECK_FALSE(hook.init_gpu_ranks(dev0, 0u).ok());
        CHECK_FALSE(hook.init_gpu_ranks(dev0, 16u, kMaxLoraRank + 1u).ok());
        CHECK_FALSE(hook.upload_adapter_to_gpu("stem").ok()); // ranks uninitialized
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(hook.init_gpu_ranks(dev0, 16u).code == ErrorCode::UnsupportedHardware);
#endif
        valinor::engine::runtime::HipStream dummy_s{};
        CHECK(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, nullptr, nullptr, true, 1u, 4u, 4u, 0u).ok()); // empty active no-op
        const std::array<ActiveLoraRef, 1> act = {ActiveLoraRef{"stem", 1.0f}};
        REQUIRE(hook.set_active_adapters(act).ok());
        CHECK(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, nullptr, nullptr, true, 0u, 4u, 4u, 0u).ok()); // T == 0
        CHECK(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, nullptr, nullptr, true, 1u, 4u, 0u, 0u).ok()); // out_dim == 0
        CHECK_FALSE(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, nullptr, y_f32.data(), true, 1u, 4u, 4u, 0u).ok()); // null input
        CHECK_FALSE(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, x_in.data(), nullptr, true, 1u, 4u, 4u, 0u).ok()); // null output
        CHECK_FALSE(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, x_in.data(), y_f32.data(), true, 1u, 4u, 4u, 0u).ok()); // rank OOB
    }
}
