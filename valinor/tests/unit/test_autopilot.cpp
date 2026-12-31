#include <doctest.h>

#include "valinor/core/autopilot.hpp"
#include "valinor/core/fault_injector.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

using namespace valinor::core;

namespace {

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

class MockEnv final : public IEnvProvider {
public:
    std::unordered_map<std::string, std::string> vars;
    std::optional<std::string> get(std::string_view name) const override {
        auto it = vars.find(std::string(name));
        return it == vars.end() ? std::nullopt : std::optional<std::string>(it->second);
    }
};

class MockHwProbe final : public IHwProbe {
public:
    explicit MockHwProbe(HardwareSnapshot snap) : snap_(std::move(snap)) {}
    Result<HardwareSnapshot> probe(const IEnvProvider& env) const override {
        HardwareSnapshot out = snap_;
        out.gpus = apply_visible_devices_filter(snap_.gpus, env, out.hip_visible_explicit);
        return out;
    }

private:
    HardwareSnapshot snap_;
};

GpuDeviceInfo make_gpu(
    int idx,
    uint32_t gfx,
    uint64_t total_mib,
    uint64_t used_mib,
    uint64_t budget_mib = 0,
    bool accessible = true) {
    GpuDeviceInfo g;
    g.device_index       = idx;
    g.rocm_ordinal       = idx;
    g.gfx_target_version = gfx;
    g.arch               = classify_gfx_version(gfx);
    g.vram_total_mib     = total_mib;
    g.vram_used_mib      = used_mib;
    g.vram_free_mib      = total_mib > used_mib ? (total_mib - used_mib) : 0;
    g.vram_budget_mib    = budget_mib;
    g.render_accessible  = accessible;
    g.is_unified         = is_unified_gfx_version(gfx);
    g.is_discrete        = !g.is_unified && total_mib >= 7168;
    g.is_free            = is_gpu_free_for_plan(g);
    return g;
}

HardwareSnapshot make_hw(
    bool is_windows,
    uint64_t ram_total_gib,
    uint64_t ram_avail_gib,
    std::vector<GpuDeviceInfo> gpus,
    uint64_t memd_credit_mib = 0) {
    HardwareSnapshot hw;
    hw.probed                   = true;
    hw.is_windows               = is_windows;
    hw.cpu_cores                = 16;
    hw.ram_total_mib            = ram_total_gib * 1024ULL;
    hw.ram_avail_mib            = ram_avail_gib * 1024ULL;
    hw.memd_resident_credit_mib = memd_credit_mib;
    hw.gpus                     = std::move(gpus);
    return hw;
}

GgufModelSummary make_muse_q4k() {
    GgufModelSummary m;
    m.architecture          = "muse-glimmer";
    m.block_count           = 52;
    m.head_count            = 32;
    m.head_count_kv         = 2;
    m.context_length        = 262144;
    m.dense_bytes           = 14900ULL * kMiB; // ~14.55 GiB
    m.q4k_dense_bytes       = 13800ULL * kMiB;
    m.total_tensor_bytes    = m.dense_bytes;
    m.dominant_weight_quant = GgufQuantType::Q4_K;
    m.header_hash           = 0x1111222233334444ULL;
    return m;
}

GgufModelSummary make_cascade3_moe() {
    GgufModelSummary m;
    m.architecture          = "nemotron_h_moe";
    m.block_count           = 52;
    m.head_count            = 32;
    m.head_count_kv         = 2;
    m.expert_count          = 128;
    m.expert_used_count     = 6;
    m.context_length        = 262144;
    m.dense_bytes           = 2400ULL * kMiB;
    m.moe_expert_bytes      = 12800ULL * kMiB;
    m.total_tensor_bytes    = m.dense_bytes + m.moe_expert_bytes;
    m.dominant_weight_quant = GgufQuantType::IQ4_NL;
    m.header_hash           = 0x2222333344445555ULL;
    return m;
}

GgufModelSummary make_nemochonk_iq3() {
    GgufModelSummary m;
    m.architecture          = "nemochonk";
    m.block_count           = 40;
    m.head_count            = 32;
    m.head_count_kv         = 1; // MQA
    m.expert_count          = 128;
    m.expert_used_count     = 6;
    m.context_length        = 1048576;
    m.dense_bytes           = 5200ULL * kMiB;
    m.moe_expert_bytes      = 33690ULL * kMiB; // ~32.9 GiB
    m.total_tensor_bytes    = m.dense_bytes + m.moe_expert_bytes;
    m.dominant_weight_quant = GgufQuantType::IQ3_XXS;
    m.header_hash           = 0x3333444455556666ULL;
    return m;
}

GgufModelSummary make_nemochonk_mxfp4() {
    auto m = make_nemochonk_iq3();
    m.moe_expert_bytes      = 47000ULL * kMiB; // ~45.9 GiB
    m.total_tensor_bytes    = m.dense_bytes + m.moe_expert_bytes;
    m.dominant_weight_quant = GgufQuantType::MXFP4;
    return m;
}

GgufModelSummary make_qwen4_35b() {
    GgufModelSummary m;
    m.architecture          = "qwen4exp";
    m.block_count           = 40;
    m.head_count            = 32;
    m.head_count_kv         = 2;
    m.expert_count          = 256;
    m.expert_used_count     = 8;
    m.context_length        = 1048576;
    m.dense_bytes           = 2560ULL * kMiB;
    m.moe_expert_bytes      = 31744ULL * kMiB; // ~31 GiB
    m.total_tensor_bytes    = m.dense_bytes + m.moe_expert_bytes;
    m.dominant_weight_quant = GgufQuantType::IQ4_K;
    m.header_hash           = 0x4444555566667777ULL;
    return m;
}

GgufModelSummary make_qwen38_125b() {
    GgufModelSummary m;
    m.architecture          = "qwen4exp";
    m.block_count           = 48;
    m.head_count            = 32;
    m.head_count_kv         = 2;
    m.expert_count          = 512;
    m.expert_used_count     = 8;
    m.context_length        = 1048576;
    m.dense_bytes           = 5500ULL * kMiB;
    m.moe_expert_bytes      = 49766ULL * kMiB; // ~48.6 GiB
    m.ple_bytes             = 36659ULL * kMiB; // ~35.8 GiB
    m.total_tensor_bytes    = m.dense_bytes + m.moe_expert_bytes + m.ple_bytes;
    m.dominant_weight_quant = GgufQuantType::IQ4_KS;
    m.header_hash           = 0x5555666677778888ULL;
    return m;
}

GgufModelSummary make_hy4_220b() {
    GgufModelSummary m;
    m.architecture          = "hy_v4_flash";
    m.block_count           = 42;
    m.head_count            = 32;
    m.head_count_kv         = 1;
    m.expert_count          = 512;
    m.expert_used_count     = 16;
    m.context_length        = 262144;
    m.dense_bytes           = 6656ULL * kMiB;
    m.moe_expert_bytes      = 47104ULL * kMiB; // ~46.0 GiB
    m.ple_bytes             = 33894ULL * kMiB; // ~33.1 GiB
    m.total_tensor_bytes    = m.dense_bytes + m.moe_expert_bytes + m.ple_bytes;
    m.dominant_weight_quant = GgufQuantType::IQ2_M;
    m.header_hash           = 0x6666777788889999ULL;
    return m;
}

GgufModelSummary make_dflash2_draft(uint64_t bytes = 1550ULL * kMiB) {
    GgufModelSummary d;
    d.architecture       = "dflash";
    d.draft_kind         = DraftKind::DFlash2;
    d.total_tensor_bytes = bytes;
    d.header_hash        = 0xAAAA1111BBBB2222ULL;
    return d;
}

GgufModelSummary make_dfly2_draft() {
    GgufModelSummary d;
    d.architecture       = "dflash";
    d.draft_kind         = DraftKind::DFly2;
    d.total_tensor_bytes = 463ULL * kMiB;
    d.header_hash        = 0xCCCC3333DDDD4444ULL;
    return d;
}

double sum_shard_weights(const AutopilotPlan& p) {
    double s = 0.0;
    for (const auto& r : p.ranks) s += r.shard_weight;
    return s;
}

double sum_expert_pcts(const AutopilotPlan& p) {
    double s = 0.0;
    for (const auto& r : p.ranks) s += r.expert_pct;
    return s;
}

} // namespace

TEST_CASE("Autopilot matrix: 55+ synthetic hardware profiles across VRAM, RAM, N-GPU, cross-gen, UMA, Windows, and LXC") {
    int profile_count = 0;

    // =========================================================================
    // Group A (Profiles 1-14): Single GPU VRAM tiers 8/12/16/20/24/32/48 GiB
    // =========================================================================
    {
        // P1: 8 GiB RX 9060 XT + Qwen4-35B (2.5 GiB dense fits 8G guard!)
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 120000, 8192, 512)});
        in.model = make_qwen4_35b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 1);
        CHECK(p.n_ctx == 16384);
        CHECK(p.n_batch == 2048);
        ++profile_count;
    }
    {
        // P2: 8 GiB RX 7600 + NemoChonk (5.2 GiB dense triggers 8 GiB OOM guard!)
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 110002, 8192, 512)});
        in.model = make_nemochonk_iq3();
        auto p   = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("OOM guard") != std::string::npos);
        ++profile_count;
    }
    {
        // P3: 8 GiB RX 9060 + Muse Q4_K (14.5 GiB dense exceeds 8 GiB -> OOM guard)
        AutopilotInput in;
        in.hw    = make_hw(false, 32, 28, {make_gpu(0, 120000, 8192, 512)});
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        ++profile_count;
    }
    {
        // P4: 12 GiB RX 7700 XT + Qwen4-35B
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 110001, 12288, 512)});
        in.model = make_qwen4_35b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.n_ctx == 65536);
        CHECK(p.n_batch == 4096);
        ++profile_count;
    }
    {
        // P5: 12 GiB RX 7700 XT + Cascade-3 MoE
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 110001, 12288, 512)});
        in.model = make_cascade3_moe();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.n_ctx == 131072);
        ++profile_count;
    }
    {
        // P6: 16 GiB Windows RX 9070 XT (WDDM budget 15,419 MiB) + Radeon 610M iGPU skip + Muse Q4_K + DFlash2
        // WP 1B.2 DENSE_HOST_STREAM: host_embed=true + interleaved overflow FFN layers + 2-slot DynamicPool staging
        // keeps DFlash2 enabled strictly inside WDDM local budget (0 MiB Shared spill)!
        AutopilotInput in;
        in.hw    = make_hw(true, 64, 56, {
            make_gpu(0, 120001, 16384, 960, 15419),
            make_gpu(1, 100306, 2048, 256, 1792), // 610M iGPU skipped!
        });
        in.model   = make_muse_q4k();
        in.drafter = make_dflash2_draft();
        auto p     = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 1);
        CHECK(p.ranks[0].arch == GpuArch::Gfx12);
        CHECK(p.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p.host_embed);
        CHECK(p.host_stream_ffn_layers > 0u);
        CHECK(p.host_stream_ffn_layers <= 14u);
        CHECK(p.dynamic_pool_bytes > 0u);
        CHECK(p.draft_kind == DraftKind::DFlash2);
        CHECK(p.draft_n_max == 15);
        CHECK((p.kv_k_dtype == KvDtype::Q8 || p.kv_k_dtype == KvDtype::Q6));
        CHECK(p.kv_v_dtype == KvDtype::Q4);
        CHECK(p.n_ctx == 32768);
        CHECK(p.n_batch == 2048);
        CHECK(p.ubatch_fit_nkv);
        CHECK(p.spec_skip_prefill_taps);
        CHECK(p.spec_prefill_evict_tokens == 1024);
        ++profile_count;
    }
    {
        // P7: 16 GiB Linux RX 7800 XT + Qwen4-35B (single GPU)
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 110001, 16384, 512)});
        in.model = make_qwen4_35b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.n_ctx == 131072);
        CHECK(p.n_batch == 8192);
        CHECK(p.host_arena_mode == HostArenaMode::LinuxPinAll);
        ++profile_count;
    }
    {
        // P8: 20 GiB Linux RX 7900 XT + Muse Q4_K + DFlash2 (fits FP16 KV at 131k!)
        AutopilotInput in;
        in.hw      = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256)});
        in.model   = make_muse_q4k();
        in.drafter = make_dflash2_draft(1550ULL * kMiB);
        auto p     = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 1);
        CHECK(p.kv_k_dtype == KvDtype::F16);
        CHECK(p.kv_v_dtype == KvDtype::F16);
        CHECK(p.n_ctx == 131072);
        CHECK(p.host_arena_mode == HostArenaMode::AllVram);
        ++profile_count;
    }
    {
        // P9: 20 GiB RX 7900 XT + Cascade-3 all-VRAM single-GPU MoE fit!
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 110000, 20480, 256)});
        in.model = make_cascade3_moe();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::AllVram);
        CHECK(p.n_ctx == 262144);
        ++profile_count;
    }
    {
        // P10: 20 GiB RX 7900 XT + Hy4.1-flash 220B + DFly2.1
        AutopilotInput in;
        in.hw      = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256)});
        in.model   = make_hy4_220b();
        in.drafter = make_dfly2_draft();
        auto p     = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.n_ctx == 131072);
        CHECK(p.kv_k_dtype == KvDtype::Q8);
        CHECK(p.kv_v_dtype == KvDtype::Q8);
        CHECK(p.moe_tail_skip == 0);
        CHECK(p.draft_n_max == 7);
        CHECK(p.ple_in_ram);
        ++profile_count;
    }
    {
        // P11: 24 GiB RX 7900 XTX + Muse Q4_K + DFlash2 (fits FP16 KV at 262k!)
        AutopilotInput in;
        in.hw      = make_hw(false, 128, 120, {make_gpu(0, 110000, 24576, 256)});
        in.model   = make_muse_q4k();
        in.drafter = make_dflash2_draft();
        auto p     = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.kv_k_dtype == KvDtype::F16);
        CHECK(p.kv_v_dtype == KvDtype::F16);
        CHECK(p.n_ctx == 262144);
        ++profile_count;
    }
    {
        // P12: 24 GiB RX 7900 XTX + Hy4.1-flash 220B (262k ctx on 24G)
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 24576, 256)});
        in.model = make_hy4_220b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.n_ctx == 262144);
        ++profile_count;
    }
    {
        // P13: 32 GiB Radeon AI PRO R9700 (gfx1201) + Qwen3.8 125B
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 120001, 32768, 512)});
        in.model = make_qwen38_125b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.ranks[0].arch == GpuArch::Gfx12);
        CHECK(p.n_ctx == 262144);
        CHECK(p.n_batch == 32768);
        CHECK(p.moe_tail_skip == 5);
        ++profile_count;
    }
    {
        // P14: 48 GiB Radeon PRO W7900 (gfx1100) + NemoChonk IQ3 (all-VRAM 48 GiB fits!)
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 49152, 512)});
        in.model = make_nemochonk_iq3();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::AllVram);
        CHECK(p.n_ctx == 262144);
        ++profile_count;
    }

    // =========================================================================
    // Group B (Profiles 15-26): 2x Symmetric, 2x Mixed VRAM, Cross-Gen, 3x/4x TP
    // =========================================================================
    {
        // P15: 2x RX 7900 XT (20+20G) Linux + Muse Q4_K + DFlash2 (BAR1 P2P, FP16 KV 262k)
        AutopilotInput in;
        in.hw      = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
        in.model   = make_muse_q4k();
        in.drafter = make_dflash2_draft();
        auto p     = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 2);
        CHECK_FALSE(p.is_cross_gen_tp);
        CHECK(p.allreduce_transport == AllReduceTransport::Bar1P2p);
        CHECK(p.kv_k_dtype == KvDtype::F16);
        CHECK(p.n_ctx == 262144);
        CHECK(sum_shard_weights(p) == doctest::Approx(1.0));
        CHECK(sum_expert_pcts(p) == doctest::Approx(100.0));
        // Rank 0 has slightly lower expert_pct than Rank 1 because Rank 0 hosts the drafter!
        CHECK(p.ranks[0].expert_pct < p.ranks[1].expert_pct);
        ++profile_count;
    }
    {
        // P16: 2x RX 7900 XTX (24+24G) Linux + Qwen3.8 125B without draft (symmetric 50/50!)
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 24576, 256), make_gpu(1, 110000, 24576, 256)});
        in.model = make_qwen38_125b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 2);
        CHECK(p.ranks[0].expert_pct == doctest::Approx(50.0));
        CHECK(p.ranks[1].expert_pct == doctest::Approx(50.0));
        ++profile_count;
    }
    {
        // P17: Mixed 7900 XT (20G, idx 0) + 7900 XTX (24G, idx 1), HIP_VISIBLE_DEVICES UNSET
        // -> Autopilot auto-orders larger 24G XTX to Rank 0!
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 24576, 256)});
        in.model = make_qwen38_125b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 2);
        CHECK(p.ranks[0].rocm_ordinal == 1); // 24G XTX promoted to Rank 0
        CHECK(p.ranks[1].rocm_ordinal == 0);
        CHECK(p.ranks[0].shard_weight > p.ranks[1].shard_weight);
        CHECK(p.ranks[0].expert_pct > p.ranks[1].expert_pct);
        ++profile_count;
    }
    {
        // P18: Mixed 7900 XT (20G) + 7900 XTX (24G), HIP_VISIBLE_DEVICES="0,1" EXPLICIT
        // -> Preserves user order (XT stays Rank 0, XTX Rank 1 gets larger expert_pct!)
        MockEnv env;
        env.vars["HIP_VISIBLE_DEVICES"] = "0,1";
        MockHwProbe probe(make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 24576, 256)}));
        AutopilotInput in;
        in.hw    = probe.probe(env).value();
        in.model = make_qwen38_125b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.ranks[0].vram_total_mib == 20480); // User order preserved
        CHECK(p.ranks[1].vram_total_mib == 24576);
        CHECK(p.ranks[1].expert_pct > p.ranks[0].expert_pct);
        ++profile_count;
    }
    {
        // P19: Cross-Gen Heterogeneous TP: RX 9070 XT (gfx1201, 16G) + RX 7900 XT (gfx1100, 20G), no P2P
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 120001, 16384, 256), make_gpu(1, 110000, 20480, 256)});
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 2);
        CHECK(p.is_cross_gen_tp);
        CHECK(p.ranks[0].arch == GpuArch::Gfx11); // 20G 7900 XT ordered to Rank 0
        CHECK(p.ranks[1].arch == GpuArch::Gfx12); // 16G 9070 XT on Rank 1
        CHECK(p.allreduce_transport == AllReduceTransport::CoherentHost);
        CHECK(p.ranks[0].shard_weight > p.ranks[1].shard_weight); // Higher BW + VRAM -> larger shard!
        CHECK(sum_shard_weights(p) == doctest::Approx(1.0));
        ++profile_count;
    }
    {
        // P20: Cross-Gen TP with explicit calibration confirming P2P + custom measured bandwidths
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 120001, 16384, 256), make_gpu(1, 110000, 20480, 256)});
        in.model = make_muse_q4k();
        HardwareCalibration cal;
        cal.gpus = {
            {0, GpuArch::Gfx12, 120001, 640.0, 24.0, true, true},
            {1, GpuArch::Gfx11, 110000, 800.0, 24.0, true, true},
        };
        in.calibration = cal;
        auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.is_cross_gen_tp);
        CHECK(p.allreduce_transport == AllReduceTransport::Bar1P2p);
        ++profile_count;
    }
    {
        // P21: 3-GPU TP (3x RX 7900 XT) with n_head_kv = 2 < 3 -> automatic KV head replication!
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {
            make_gpu(0, 110000, 20480, 256),
            make_gpu(1, 110000, 20480, 256),
            make_gpu(2, 110000, 20480, 256),
        });
        in.model = make_muse_q4k(); // head_count_kv == 2 < 3
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 3);
        CHECK(p.allreduce_transport == AllReduceTransport::CoherentHost);
        REQUIRE(p.ranks.size() == 3);
        for (const auto& r : p.ranks) {
            CHECK(r.kv_head_replicated);
            CHECK(r.kv_heads_on_rank == 2);
        }
        CHECK(sum_shard_weights(p) == doctest::Approx(1.0));
        CHECK(sum_expert_pcts(p) == doctest::Approx(100.0));
        ++profile_count;
    }
    {
        // P22: 4-GPU Heterogeneous Cross-Gen TP (7900 XTX + 7900 XT + 9070 XT + 9070)
        // with generic llama model (n_head_kv = 8 >= 4 -> cleanly sharded 2/rank, NOT replicated!)
        AutopilotInput in;
        in.hw = make_hw(false, 256, 240, {
            make_gpu(0, 120001, 16384, 256),
            make_gpu(1, 110000, 24576, 256),
            make_gpu(2, 110000, 20480, 256),
            make_gpu(3, 120001, 16384, 512),
        });
        GgufModelSummary llama;
        llama.architecture          = "llama";
        llama.block_count           = 64;
        llama.head_count            = 64;
        llama.head_count_kv         = 8;
        llama.dense_bytes           = 40ULL * kGiB;
        llama.total_tensor_bytes    = llama.dense_bytes;
        llama.dominant_weight_quant = GgufQuantType::Q4_K;
        in.model = llama;
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 4);
        CHECK(p.is_cross_gen_tp);
        CHECK(p.ranks[0].vram_total_mib == 24576); // 7900 XTX auto-ranked 0
        for (const auto& r : p.ranks) {
            CHECK_FALSE(r.kv_head_replicated);
            CHECK(r.kv_heads_on_rank == 2);
        }
        CHECK(sum_shard_weights(p) == doctest::Approx(1.0));
        ++profile_count;
    }
    {
        // P23: 2x Windows RX 9070 XT -> always CoherentHost on Windows
        AutopilotInput in;
        in.hw    = make_hw(true, 128, 110, {
            make_gpu(0, 120001, 16384, 512, 15419),
            make_gpu(1, 120001, 16384, 512, 15419),
        });
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 2);
        CHECK(p.allreduce_transport == AllReduceTransport::CoherentHost);
        ++profile_count;
    }
    {
        // P24: --tp-same-gpu virtual 2-rank TP on 1x 24 GiB GPU
        AutopilotInput in;
        in.hw                    = make_hw(false, 64, 58, {make_gpu(0, 110000, 24576, 256)});
        in.model                 = make_qwen4_35b();
        in.overrides.tp_same_gpu = true;
        auto p                   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.is_same_gpu_tp);
        CHECK(p.world_size == 2);
        CHECK(p.allreduce_transport == AllReduceTransport::CoherentHost);
        CHECK(p.n_ctx == 16384);
        CHECK(p.n_batch == 2048);
        CHECK(p.ranks[0].virtual_same_gpu);
        CHECK(p.ranks[1].virtual_same_gpu);
        ++profile_count;
    }
    {
        // P25: --tp-same-gpu-ranks 4 on 1x 48 GiB W7900
        AutopilotInput in;
        in.hw                          = make_hw(false, 128, 120, {make_gpu(0, 110000, 49152, 512)});
        in.model                       = make_qwen4_35b();
        in.overrides.tp_same_gpu       = true;
        in.overrides.tp_same_gpu_ranks = 4;
        auto p                         = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 4);
        CHECK(p.ranks[0].kv_head_replicated);
        ++profile_count;
    }
    {
        // P26: 2x Linux TP with FaultInjector("p2p_unavailable") -> graceful CoherentHost fallback!
        ScopedFault no_p2p(kFaultP2pUnavailable, Status::Error(ErrorCode::UnsupportedHardware, "no p2p"), true);
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 2);
        CHECK(p.allreduce_transport == AllReduceTransport::CoherentHost);
        CHECK_FALSE(p.warnings.empty());
        ++profile_count;
    }

    // =========================================================================
    // Group C (Profiles 27-32): Strix Halo UMA, Busy GPU skip, LXC renderD skip
    // =========================================================================
    for (uint64_t uma_gb : {64ULL, 96ULL, 128ULL}) {
        // P27-P29: Strix Halo gfx1151 UMA (64/96/128 GB)
        AutopilotInput in;
        in.hw    = make_hw(false, uma_gb, uma_gb - 6, {make_gpu(0, 110501, (uma_gb - 16) * 1024, 1024)});
        in.model = make_qwen4_35b();
        in.overrides.has_mmproj   = true;
        in.overrides.mmproj_bytes = 1200ULL * kMiB;
        auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.is_unified_apu);
        CHECK(p.world_size == 1);
        CHECK(p.vram_reserve_mib == 1536);
        CHECK(p.arena_margin_mib >= 6144);
        CHECK(p.cache_ram_mib <= 8192);
        CHECK_FALSE(p.kv_host_sparse);
        CHECK_FALSE(p.mmproj_lazy_gpu);
        CHECK_FALSE(p.ubatch_fit_nkv);
        ++profile_count;
    }
    {
        // P30: Busy GPU 0 skipped -> falls back cleanly to GPU 1 single-GPU!
        AutopilotInput in;
        in.hw = make_hw(false, 128, 120, {
            make_gpu(0, 110000, 20480, 12000), // Busy (only 8G free)
            make_gpu(1, 110000, 20480, 512),   // Free
        });
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 1);
        CHECK(p.ranks[0].rocm_ordinal == 1);
        ++profile_count;
    }
    {
        // P31: LXC container with renderD129 permission denied -> 1x GPU 0 only!
        AutopilotInput in;
        in.hw = make_hw(false, 128, 120, {
            make_gpu(0, 110000, 20480, 256, 0, /*accessible=*/true),
            make_gpu(1, 110000, 20480, 256, 0, /*accessible=*/false),
        });
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 1);
        CHECK(p.ranks[0].rocm_ordinal == 0);
        ++profile_count;
    }
    {
        // P32: LXC container with ALL renderD nodes inaccessible -> clean rejection
        AutopilotInput in;
        in.hw = make_hw(false, 128, 120, {
            make_gpu(0, 110000, 20480, 256, 0, /*accessible=*/false),
        });
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("renderD") != std::string::npos);
        ++profile_count;
    }

    // =========================================================================
    // Group D (Profiles 33-52): Smooth Proportional RAM Sweep 16..256 GB (Linux & Win)
    // =========================================================================
    const std::vector<std::pair<uint64_t, uint64_t>> ram_tiers = {
        {16, 14}, {24, 22}, {32, 29}, {48, 44}, {64, 60},
        {80, 74}, {96, 90}, {128, 120}, {192, 180}, {256, 240},
    };

    // P33-P42: Linux RAM sweep on Qwen3.8 125B (48.6 GiB experts + 35.8 GiB PLE)
    int64_t prev_cram = -1;
    for (const auto& [total_gb, avail_gb] : ram_tiers) {
        AutopilotInput in;
        in.hw    = make_hw(false, total_gb, avail_gb, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
        in.model = make_qwen38_125b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.cache_disk_mib == 16384); // Default ON
        CHECK((p.arena_margin_mib % 512) == 0);
        CHECK((p.cache_ram_mib % 512) == 0);
        if (total_gb <= 48) {
            CHECK(p.host_arena_mode == HostArenaMode::LinuxPartialLru);
            CHECK(p.cache_ram_mib == 0);
            CHECK_FALSE(p.ple_in_ram);
        } else if (total_gb >= 64 && total_gb <= 96) {
            CHECK(p.host_arena_mode == HostArenaMode::LinuxPinAll);
            CHECK_FALSE(p.ple_in_ram); // PLE disk-backed at 64-96 GB
        } else {
            CHECK(p.host_arena_mode == HostArenaMode::LinuxPinAll);
            CHECK(p.ple_in_ram); // PLE fits in RAM at 128-256 GB!
            CHECK(p.cache_ram_mib > 0);
        }
        if (total_gb >= 128) {
            CHECK(p.cache_ram_mib >= prev_cram);
            prev_cram = p.cache_ram_mib;
        }
        ++profile_count;
    }

    // P43-P52: Windows RAM sweep on NemoChonk MXFP4 (45.9 GiB experts)
    for (const auto& [total_gb, avail_gb] : ram_tiers) {
        AutopilotInput in;
        in.hw    = make_hw(true, total_gb, avail_gb, {make_gpu(0, 120001, 16384, 512, 15419)});
        in.model = make_nemochonk_mxfp4();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        if (total_gb <= 48) {
            CHECK(p.host_arena_mode == HostArenaMode::WinDirectIoArena);
            CHECK(p.cache_ram_mib == 0);
        } else if (total_gb >= 64) {
            CHECK(p.host_arena_mode == HostArenaMode::WinPageCache);
        }
        if (total_gb >= 80) {
            CHECK(p.cache_ram_mib > 0);
        }
        ++profile_count;
    }

    // =========================================================================
    // Group E (Profiles 53-62): Long-context knobs, Active Pressure, memd credit,
    //                           Rejections (RDNA2, Legacy Quant, Unsupported Arch)
    // =========================================================================
    {
        // P53: Active RAM pressure cushion (> 25% RAM already occupied under PARTIAL_ARENA)
        AutopilotInput in_idle;
        in_idle.hw    = make_hw(false, 64, 52, {make_gpu(0, 110000, 20480, 256)});
        in_idle.model = make_qwen38_125b();
        in_idle.model.moe_expert_bytes = 55ULL * kGiB; // Force PARTIAL
        auto p_idle = plan_autopilot(in_idle);

        AutopilotInput in_busy = in_idle;
        in_busy.hw = make_hw(false, 128, 52, {make_gpu(0, 110000, 20480, 256)}); // 76/128 GB in use!
        auto p_busy = plan_autopilot(in_busy);
        REQUIRE(p_idle.supported);
        REQUIRE(p_busy.supported);
        CHECK(p_busy.arena_margin_mib > p_idle.arena_margin_mib);
        ++profile_count;
    }
    {
        // P54: valinor-memd resident credit rescues PIN_ALL when model is already held in memd RAM!
        AutopilotInput in_no_credit;
        in_no_credit.hw    = make_hw(false, 64, 24, {make_gpu(0, 110000, 20480, 256)}, /*memd_credit=*/0);
        in_no_credit.model = make_qwen4_35b();
        auto p_no = plan_autopilot(in_no_credit);
        CHECK(p_no.host_arena_mode == HostArenaMode::LinuxPartialLru);

        AutopilotInput in_credit = in_no_credit;
        in_credit.hw.memd_resident_credit_mib = 35 * 1024; // 35 GiB held by valinor-memd
        auto p_yes = plan_autopilot(in_credit);
        CHECK(p_yes.host_arena_mode == HostArenaMode::LinuxPinAll);
        ++profile_count;
    }
    {
        // P55: Long-context knobs auto-enabled on 1x 16 GiB RX 9070 XT running Qwen4-35B @ 512k + DFlash2 + mmproj
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 120001, 16384, 512)});
        in.model = make_qwen4_35b();
        in.drafter = make_dflash2_draft(600ULL * kMiB);
        in.overrides.n_ctx        = 524288;
        in.overrides.src_ctx      = SettingSource::Cli;
        in.overrides.has_mmproj   = true;
        in.overrides.mmproj_bytes = 1200ULL * kMiB;
        auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.kv_host_sparse);
        CHECK(p.ubatch_fit_nkv);
        CHECK(p.spec_prefill_evict_tokens == 16384);
        CHECK(p.spec_skip_prefill_taps);
        CHECK(p.mmproj_lazy_gpu);
        ++profile_count;
    }
    {
        // P56: 2x 20 GiB TP @ 262k keeps kv_host_sparse OFF (fast VRAM decode!), enables @ 1M!
        AutopilotInput in_262;
        in_262.hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
        in_262.model = make_qwen4_35b();
        auto p262 = plan_autopilot(in_262);
        REQUIRE(p262.supported);
        CHECK_FALSE(p262.kv_host_sparse);

        AutopilotInput in_1m = in_262;
        in_1m.overrides.n_ctx   = 1048576;
        in_1m.overrides.src_ctx = SettingSource::Cli;
        auto p1m = plan_autopilot(in_1m);
        REQUIRE(p1m.supported);
        CHECK(p1m.kv_host_sparse);

        // 2x 24 GiB XTX @ 1M Qwen4-35B keeps kv_host_sparse OFF, while Qwen3.8-125B enables it!
        AutopilotInput in_xtx_q4 = in_1m;
        in_xtx_q4.hw = make_hw(false, 128, 120, {make_gpu(0, 110000, 24576, 256), make_gpu(1, 110000, 24576, 256)});
        CHECK_FALSE(plan_autopilot(in_xtx_q4).kv_host_sparse);
        AutopilotInput in_xtx_q38 = in_xtx_q4;
        in_xtx_q38.model = make_qwen38_125b();
        CHECK(plan_autopilot(in_xtx_q38).kv_host_sparse);
        ++profile_count;
    }
    {
        // P57: Pre-M5 RDNA 2 rejection (RX 6900 XT gfx1030)
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 100300, 16384, 512)});
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("RDNA 2") != std::string::npos);
        ++profile_count;
    }
    {
        // P58: Dropped legacy quant rejection (TQ1_0 + F64)
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 120001, 16384, 512)});
        in.model = make_muse_q4k();
        in.model.dropped_legacy_quants = {GgufQuantType::TQ1_0, GgufQuantType::F64};
        auto p = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("TQ1_0") != std::string::npos);
        CHECK(p.reject_reason.find("F64") != std::string::npos);
        ++profile_count;
    }
    {
        // P59: Unsupported architecture rejection
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 120001, 16384, 512)});
        in.model = make_muse_q4k();
        in.model.architecture = "gpt2_legacy";
        auto p = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("Unsupported model architecture") != std::string::npos);
        ++profile_count;
    }
    {
        // P60: Only 610M iGPU present -> clean rejection
        AutopilotInput in;
        in.hw    = make_hw(true, 64, 56, {make_gpu(0, 100306, 2048, 256)});
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("integrated GPU") != std::string::npos);
        ++profile_count;
    }
    {
        // P61: All discrete GPUs busy -> clean rejection
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {make_gpu(0, 110000, 20480, 15000)});
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("busy") != std::string::npos);
        ++profile_count;
    }
    {
        // P62: No AMD GPU at all -> clean rejection
        AutopilotInput in;
        in.hw    = make_hw(false, 64, 58, {});
        in.model = make_muse_q4k();
        auto p   = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        ++profile_count;
    }

    CHECK(profile_count >= 55);
}

TEST_CASE("Autopilot strict precedence: CLI > Env > TunedProfile > Autopilot > Default, --valinor-auto off, and dry-run formatting") {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "valinor_test_autopilot_prec";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    RealFileSystem fs;
    REQUIRE(fs.create_directories(tmp_dir).ok());

    const auto hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
    const auto model = make_muse_q4k();
    const auto draft = make_dflash2_draft();
    const std::string sig = compute_hardware_signature(hw);

    // Save a TunedProfile on disk
    TunedProfile tp;
    tp.hardware_signature  = sig;
    tp.model_header_hash   = model.header_hash;
    tp.drafter_header_hash = draft.header_hash;
    tp.n_batch             = 6144;
    tp.draft_n_max         = 11;
    tp.tree_alpha          = 0.85;
    tp.tree_min_p          = 0.015;
    tp.shard_weights       = {0.55, 0.45};
    tp.expert_pcts         = {46.0, 54.0};
    const auto tp_path = tuned_profile_path(tmp_dir, sig);
    REQUIRE(save_tuned_profile(tp_path, tp, &fs).ok());

    // 1. TunedProfile beats Autopilot when neither CLI nor Env sets those knobs
    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.drafter    = draft;
        in.config_dir = tmp_dir;
        auto p = plan_autopilot(in, &fs);
        REQUIRE(p.supported);
        CHECK(p.n_batch == 6144);
        CHECK(p.src_batch == SettingSource::TunedProfile);
        CHECK(p.draft_n_max == 11);
        CHECK(p.src_draft_n_max == SettingSource::TunedProfile);
        CHECK(p.tree_alpha == doctest::Approx(0.85));
        CHECK(p.ranks[0].shard_weight == doctest::Approx(0.55));
    }

    // 2. Env beats TunedProfile; CLI beats Env!
    {
        MockEnv env;
        env.vars["VALINOR_BATCH_SIZE"]  = "8192";
        env.vars["VALINOR_DRAFT_N_MAX"] = "9";
        env.vars["VALINOR_CTX_SIZE"]    = "65536";
        env.vars["VALINOR_CACHE_DISK"]  = "4096";

        const std::vector<std::string> cli_args = {
            "--batch-size", "16384",
            "--no-cache-disk",
            "-ctk", "q6",
            "-ctv=q4",
            "--valinor-auto-dry-run",
            "--loop-count", "3",
        };
        const UserOverrides ov = parse_user_overrides(cli_args, env);
        CHECK(ov.dry_run);

        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.drafter    = draft;
        in.config_dir = tmp_dir;
        in.overrides  = ov;
        auto p = plan_autopilot(in, &fs);
        REQUIRE(p.supported);

        // CLI > Env > TunedProfile
        CHECK(p.n_batch == 16384);
        CHECK(p.src_batch == SettingSource::Cli);
        CHECK(p.draft_n_max == 9);
        CHECK(p.src_draft_n_max == SettingSource::Env);
        CHECK(p.n_ctx == 65536);
        CHECK(p.src_ctx == SettingSource::Env);
        CHECK(p.cache_disk_mib == 0);
        CHECK(p.src_cache_disk == SettingSource::Cli);
        CHECK(p.kv_k_dtype == KvDtype::Q6);
        CHECK(p.src_kv_k == SettingSource::Cli);
        CHECK(p.kv_v_dtype == KvDtype::Q4);
        CHECK(p.src_kv_v == SettingSource::Cli);
        CHECK(p.loop_count == 3);

        // Dry-run text and JSON formatting
        const std::string text = format_autopilot_plan_text(p);
        CHECK(text.find("Valinor Native Autopilot Plan") != std::string::npos);
        CHECK(text.find("16384 (cli)") != std::string::npos);

        const std::string json_str = format_autopilot_plan_json(p);
        auto j = nlohmann::json::parse(json_str);
        CHECK(j["engine"] == "valinor-native");
        CHECK(j["world_size"] == 2);
        CHECK(j["n_batch"] == 16384);
        CHECK(j["ranks"].size() == 2);
    }

    // 3. --valinor-auto off and VALINOR_AUTO=0 bypass Autopilot cleanly
    {
        MockEnv env;
        env.vars["VALINOR_AUTO"] = "0";
        const auto ov = parse_user_overrides({}, env);
        AutopilotInput in;
        in.hw        = hw;
        in.model     = model;
        in.overrides = ov;
        auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.autopilot_disabled);
        CHECK_FALSE(p.active);
        CHECK(p.world_size == 1);
        CHECK(p.n_ctx == 8192);
        CHECK(p.src_ctx == SettingSource::Default);
    }
    {
        // CLI --valinor-auto on overrides env VALINOR_AUTO=0, while -sm layer forces single-GPU TP off
        MockEnv env;
        env.vars["VALINOR_AUTO"] = "0";
        const auto ov = parse_user_overrides({"--valinor-auto=on", "-sm", "layer"}, env);
        AutopilotInput in;
        in.hw        = hw;
        in.model     = model;
        in.overrides = ov;
        auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.active);
        CHECK(p.world_size == 1);
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("Autopilot exhaustive CLI/Env parser, enum helpers, rescue nudge, drafter kinds, and edge branches") {
    // 1. Enum string/parse helpers
    CHECK(setting_source_name(SettingSource::Default) == "default");
    CHECK(setting_source_name(SettingSource::Autopilot) == "autopilot");
    CHECK(setting_source_name(SettingSource::TunedProfile) == "tuned-profile");
    CHECK(setting_source_name(SettingSource::Env) == "env");
    CHECK(setting_source_name(SettingSource::Cli) == "cli");
    CHECK(setting_source_name(static_cast<SettingSource>(99)) == "default");

    CHECK(kv_dtype_name(KvDtype::F16) == "f16");
    CHECK(kv_dtype_name(KvDtype::Fp8) == "fp8");
    CHECK(kv_dtype_name(KvDtype::Q8) == "q8");
    CHECK(kv_dtype_name(KvDtype::Q6) == "q6");
    CHECK(kv_dtype_name(KvDtype::Q5) == "q5");
    CHECK(kv_dtype_name(KvDtype::Q4) == "q4");
    CHECK(kv_dtype_name(static_cast<KvDtype>(99)) == "q8");

    CHECK(parse_kv_dtype("f16").value() == KvDtype::F16);
    CHECK(parse_kv_dtype("fp16").value() == KvDtype::F16);
    CHECK(parse_kv_dtype("fp8").value() == KvDtype::Fp8);
    CHECK(parse_kv_dtype("f8_e4m3").value() == KvDtype::Fp8);
    CHECK(parse_kv_dtype("fp8_e4m3").value() == KvDtype::Fp8);
    CHECK(parse_kv_dtype("e4m3").value() == KvDtype::Fp8);
    CHECK(parse_kv_dtype("q8").value() == KvDtype::Q8);
    CHECK(parse_kv_dtype("q8_0").value() == KvDtype::Q8);
    CHECK(parse_kv_dtype("q6").value() == KvDtype::Q6);
    CHECK(parse_kv_dtype("q6_0").value() == KvDtype::Q6);
    CHECK(parse_kv_dtype("q6_k").value() == KvDtype::Q6);
    CHECK(parse_kv_dtype("q5").value() == KvDtype::Q5);
    CHECK(parse_kv_dtype("q5_0").value() == KvDtype::Q5);
    CHECK(parse_kv_dtype("q4").value() == KvDtype::Q4);
    CHECK(parse_kv_dtype("q4_0").value() == KvDtype::Q4);
    CHECK_FALSE(parse_kv_dtype("invalid_kv").has_value());

    // Monotonic KV VRAM sizing across explicit individual K/V dtypes (f16/f16 > q8/q8 > q8/q6 > q6/q6 > q8/q4 > q4/q4)
    {
        auto plan_with_kv = [](const char* k, const char* v) {
            MockEnv env;
            AutopilotInput in;
            in.hw        = make_hw(false, 128, 120, {make_gpu(0, 110000, 24576, 256)});
            in.model     = make_muse_q4k();
            in.overrides = parse_user_overrides({"valinor-server", "-c", "65536", "-ctk", k, "-ctv", v}, env);
            return plan_autopilot(in);
        };
        const auto p_f16  = plan_with_kv("f16", "f16");
        const auto p_q88  = plan_with_kv("q8_0", "q8_0");
        const auto p_q86  = plan_with_kv("q8_0", "q6_0");
        const auto p_q66  = plan_with_kv("q6_0", "q6_0");
        const auto p_q84  = plan_with_kv("q8_0", "q4_0");
        const auto p_q44  = plan_with_kv("q4_0", "q4_0");
        REQUIRE(p_f16.supported);
        REQUIRE(p_q88.supported);
        REQUIRE(p_q86.supported);
        REQUIRE(p_q66.supported);
        REQUIRE(p_q84.supported);
        REQUIRE(p_q44.supported);
        CHECK(p_q66.kv_k_dtype == KvDtype::Q6);
        CHECK(p_q66.kv_v_dtype == KvDtype::Q6);
        CHECK(p_f16.planned_state_kv_mib > p_q88.planned_state_kv_mib);
        CHECK(p_q88.planned_state_kv_mib > p_q86.planned_state_kv_mib);
        CHECK(p_q86.planned_state_kv_mib > p_q66.planned_state_kv_mib);
        CHECK(p_q66.planned_state_kv_mib > p_q84.planned_state_kv_mib);
        CHECK(p_q84.planned_state_kv_mib > p_q44.planned_state_kv_mib);
    }

    CHECK(host_arena_mode_name(HostArenaMode::AllVram) == "ALL_VRAM");
    CHECK(host_arena_mode_name(HostArenaMode::DenseHostStream) == "DENSE_HOST_STREAM");
    CHECK(host_arena_mode_name(HostArenaMode::LinuxPinAll) == "LINUX_PIN_ALL");
    CHECK(host_arena_mode_name(HostArenaMode::LinuxPartialLru) == "LINUX_PARTIAL_LRU");
    CHECK(host_arena_mode_name(HostArenaMode::WinPageCache) == "WIN_PAGE_CACHE");
    CHECK(host_arena_mode_name(HostArenaMode::WinDirectIoArena) == "WIN_DIRECT_IO_ARENA");
    CHECK(host_arena_mode_name(static_cast<HostArenaMode>(99)) == "ALL_VRAM");

    CHECK(allreduce_transport_name(AllReduceTransport::None) == "none");
    CHECK(allreduce_transport_name(AllReduceTransport::Bar1P2p) == "bar1_p2p");
    CHECK(allreduce_transport_name(AllReduceTransport::CoherentHost) == "coherent_host");
    CHECK(allreduce_transport_name(static_cast<AllReduceTransport>(99)) == "none");

    // 2. Exhaustive Env parsing (all VALINOR_* variables)
    {
        MockEnv env;
        env.vars["VALINOR_TP"]                    = "1";
        env.vars["VALINOR_TP_SIZE"]               = "2";
        env.vars["VALINOR_TP_SAME_GPU"]           = "1";
        env.vars["VALINOR_CTX_SIZE"]              = "32768";
        env.vars["VALINOR_BATCH_SIZE"]            = "4096";
        env.vars["VALINOR_UBATCH_SIZE"]           = "2048";
        env.vars["VALINOR_KV_K"]                  = "fp8";
        env.vars["VALINOR_KV_V"]                  = "q5";
        env.vars["VALINOR_PARALLEL"]              = "4";
        env.vars["VALINOR_ARENA_MARGIN_MB"]       = "3072";
        env.vars["VALINOR_CACHE_RAM"]             = "8192";
        env.vars["VALINOR_CACHE_DISK"]            = "4096";
        env.vars["VALINOR_PLE_RAM"]               = "1";
        env.vars["VALINOR_KV_HOST_SPARSE"]        = "1";
        env.vars["VALINOR_UBATCH_FIT_NKV"]        = "1";
        env.vars["VALINOR_SPEC_SKIP_PREFILL_TAPS"] = "1";
        env.vars["VALINOR_SPEC_PREFILL_EVICT"]    = "8192";
        env.vars["VALINOR_MMPROJ_LAZY_GPU"]       = "1";
        env.vars["VALINOR_DRAFT_N_MAX"]           = "6";
        env.vars["VALINOR_MOE_TAIL_SKIP"]         = "5";
        env.vars["VALINOR_LOOP_COUNT"]            = "2";

        const auto ov = parse_user_overrides({}, env);
        CHECK(ov.tp_enabled.value() == true);
        CHECK(ov.tp_world_size.value() == 2);
        CHECK(ov.tp_same_gpu.value() == true);
        CHECK(ov.n_ctx.value() == 32768);
        CHECK(ov.n_batch.value() == 4096);
        CHECK(ov.n_ubatch.value() == 2048);
        CHECK(ov.kv_k_dtype.value() == KvDtype::Fp8);
        CHECK(ov.kv_v_dtype.value() == KvDtype::Q5);
        CHECK(ov.parallel_slots.value() == 4);
        CHECK(ov.arena_margin_mib.value() == 3072);
        CHECK(ov.cache_ram_mib.value() == 8192);
        CHECK(ov.cache_disk_mib.value() == 4096);
        CHECK(ov.ple_in_ram.value() == true);
        CHECK(ov.kv_host_sparse.value() == true);
        CHECK(ov.ubatch_fit_nkv.value() == true);
        CHECK(ov.spec_skip_prefill_taps.value() == true);
        CHECK(ov.spec_prefill_evict_tokens.value() == 8192);
        CHECK(ov.mmproj_lazy_gpu.value() == true);
        CHECK(ov.draft_n_max.value() == 6);
        CHECK(ov.moe_tail_skip.value() == 5);
        CHECK(ov.loop_count.value() == 2);
    }

    // 3. Exhaustive CLI flags (positive + negative toggles + invalid tokens ignored safely)
    {
        MockEnv empty_env;
        const std::vector<std::string> args = {
            "--valinor-auto", "off",
            "--no-valinor-auto",
            "--valinor-auto", "maybe",
            "--valinor-auto-dry-run-json",
            "--tp-size", "2",
            "--tp-same-gpu",
            "--tp-same-gpu-ranks", "3",
            "-c", "16384",
            "-b", "4096",
            "-ub", "1024",
            "-np", "2",
            "--arena-margin-mib", "2048",
            "--cache-ram", "4096",
            "--cache-disk", "8192",
            "--ple-ram", "--no-ple-ram",
            "--kv-host-sparse", "--no-kv-host-sparse",
            "--ubatch-fit-nkv", "--no-ubatch-fit-nkv",
            "--spec-skip-prefill-taps", "--no-spec-skip-prefill-taps",
            "--spec-prefill-evict", "4096",
            "--mmproj-lazy-gpu", "--no-mmproj-lazy-gpu",
            "--mmproj-gpu-ttl", "120",
            "--spec-draft-n-max", "5",
            "--moe-tail-skip", "3",
            "--loop-count", "abc", // Invalid int ignored
            "-c", "",              // Empty int ignored
        };
        const auto ov = parse_user_overrides(args, empty_env);
        CHECK(ov.auto_enabled.value() == false);
        CHECK(ov.dry_run_json);
        CHECK(ov.tp_same_gpu_ranks.value() == 3);
        CHECK(ov.n_ctx.value() == 16384);
        CHECK(ov.n_ubatch.value() == 1024);
        CHECK(ov.parallel_slots.value() == 2);
        CHECK(ov.arena_margin_mib.value() == 2048);
        CHECK(ov.cache_ram_mib.value() == 4096);
        CHECK(ov.cache_disk_mib.value() == 8192);
        CHECK(ov.ple_in_ram.value() == false);
        CHECK(ov.kv_host_sparse.value() == false);
        CHECK(ov.ubatch_fit_nkv.value() == false);
        CHECK(ov.spec_skip_prefill_taps.value() == false);
        CHECK(ov.spec_prefill_evict_tokens.value() == 4096);
        CHECK(ov.mmproj_lazy_gpu.value() == false);
        CHECK(ov.mmproj_gpu_ttl_sec.value() == 120);
        CHECK(ov.draft_n_max.value() == 5);
        CHECK(ov.moe_tail_skip.value() == 3);
    }

    // 4. Generalized -1024 MiB PIN_ALL rescue nudge (experts barely miss by 512 MiB)
    {
        AutopilotInput in;
        // 48 GiB avail -> base_margin = floor_512(49152 * 0.085) = 4096 -> room = 45056 MiB
        // Place experts at 45568 MiB (512 MiB over room, <= room + 1024) -> rescued to LINUX_PIN_ALL!
        in.hw    = make_hw(false, 64, 48, {make_gpu(0, 110000, 20480, 256)});
        in.model = make_nemochonk_iq3();
        in.model.moe_expert_bytes = 45568ULL * kMiB;
        auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::LinuxPinAll);
        CHECK(p.arena_margin_mib == 3072);
        CHECK_FALSE(p.notes.empty());
    }

    // 5. Ultra-low free RAM (< 8 GiB) margin scaling & Windows < 11 GiB reserve
    {
        AutopilotInput in;
        in.hw    = make_hw(true, 16, 6, {make_gpu(0, 120000, 10240, 256, 9500)});
        in.model = make_qwen4_35b();
        auto p   = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.vram_reserve_mib == 1280);
        CHECK(p.arena_margin_mib <= 2048);
    }

    // 6. Drafter kinds: MTP (NemoChonk=2, Qwen4=4), DSpine2=7, DFlash2 on Qwen3.8=6, parallel>1 on Muse=7
    {
        const auto hw = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256)});
        GgufModelSummary mtp;
        mtp.draft_kind = DraftKind::Mtp;
        mtp.total_tensor_bytes = 512ULL * kMiB;

        AutopilotInput in_nc;
        in_nc.hw = hw; in_nc.model = make_nemochonk_iq3(); in_nc.drafter = mtp;
        CHECK(plan_autopilot(in_nc).draft_n_max == 2);

        AutopilotInput in_q4;
        in_q4.hw = hw; in_q4.model = make_qwen4_35b(); in_q4.drafter = mtp;
        CHECK(plan_autopilot(in_q4).draft_n_max == 4);

        GgufModelSummary ds2;
        ds2.draft_kind = DraftKind::DSpine2;
        ds2.total_tensor_bytes = 512ULL * kMiB;
        in_q4.drafter = ds2;
        CHECK(plan_autopilot(in_q4).draft_n_max == 7);

        AutopilotInput in_q38;
        in_q38.hw = hw; in_q38.model = make_qwen38_125b(); in_q38.drafter = make_dflash2_draft(600ULL * kMiB);
        CHECK(plan_autopilot(in_q38).draft_n_max == 6);

        AutopilotInput in_muse_par;
        in_muse_par.hw = hw; in_muse_par.model = make_muse_q4k(); in_muse_par.drafter = make_dflash2_draft();
        in_muse_par.overrides.parallel_slots = 4;
        CHECK(plan_autopilot(in_muse_par).draft_n_max == 15);
    }

    // 7. Calibration explicitly disabling P2P on 2x Linux TP + explicit --tp-size on --valinor-auto off
    {
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
        in.model = make_muse_q4k();
        HardwareCalibration cal;
        cal.gpus = {
            {0, GpuArch::Gfx11, 110000, 800.0, 0.0, false, true},
            {1, GpuArch::Gfx11, 110000, 800.0, 0.0, false, true},
        };
        in.calibration = cal;
        auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.allreduce_transport == AllReduceTransport::CoherentHost);

        // --valinor-auto off with explicit --tp-size 2 and VALINOR_TP=1
        in.overrides.auto_enabled  = false;
        in.overrides.tp_world_size = 2;
        auto p_off = plan_autopilot(in);
        CHECK(p_off.autopilot_disabled);
        CHECK(p_off.world_size == 2);
        CHECK(format_autopilot_plan_text(p_off).find("DISABLED") != std::string::npos);

        in.overrides.tp_world_size.reset();
        in.overrides.tp_enabled = true;
        auto p_off_tp = plan_autopilot(in);
        CHECK(p_off_tp.world_size == 2);
    }

    // 8. Format text on REJECTED plan + load_tuned_profile error branches + mismatched profile ignored
    {
        AutopilotInput bad_in;
        bad_in.hw = make_hw(false, 64, 58, {});
        bad_in.model = make_muse_q4k();
        auto bad_p = plan_autopilot(bad_in);
        CHECK(format_autopilot_plan_text(bad_p).find("REJECTED") != std::string::npos);

        const auto tmp = std::filesystem::temp_directory_path() / "valinor_tp_err_test";
        std::error_code ec;
        std::filesystem::remove_all(tmp, ec);
        RealFileSystem fs;
        REQUIRE(fs.create_directories(tmp).ok());
        CHECK_FALSE(load_tuned_profile(tmp / "missing.json", &fs).ok());
        const std::string bad_json = "{bad";
        REQUIRE(fs.write_all(tmp / "bad.json", std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(bad_json.data()), bad_json.size())).ok());
        CHECK_FALSE(load_tuned_profile(tmp / "bad.json", &fs).ok());

        // Mismatched model hash tuned profile is safely ignored
        AutopilotInput in;
        in.hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256)});
        in.model = make_muse_q4k();
        TunedProfile stale;
        stale.hardware_signature = compute_hardware_signature(in.hw);
        stale.model_header_hash  = 0xDEADBEEF;
        stale.n_batch            = 12345;
        in.tuned_profile         = stale;
        auto p = plan_autopilot(in);
        CHECK(p.n_batch != 12345);
        // Full + minimal TunedProfile save/load round-trip (covers every optional JSON branch)
        TunedProfile full_tp;
        full_tp.hardware_signature  = compute_hardware_signature(in.hw);
        full_tp.model_header_hash   = in.model.header_hash;
        full_tp.n_batch             = 4096;
        full_tp.n_ubatch            = 2048;
        full_tp.draft_n_max         = 8;
        full_tp.tree_alpha          = 0.75;
        full_tp.tree_min_p          = 0.03;
        full_tp.moe_tail_skip       = 4;
        full_tp.shard_weights       = {1.0};
        full_tp.expert_pcts         = {100.0};
        REQUIRE(save_tuned_profile(tmp / "full.json", full_tp, &fs).ok());
        auto loaded_full = load_tuned_profile(tmp / "full.json", &fs);
        REQUIRE(loaded_full.ok());
        CHECK(loaded_full.value().n_ubatch.value() == 2048);
        CHECK(loaded_full.value().moe_tail_skip.value() == 4);

        TunedProfile empty_tp;
        empty_tp.hardware_signature = compute_hardware_signature(in.hw);
        REQUIRE(save_tuned_profile(tmp / "empty.json", empty_tp, &fs).ok());
        auto loaded_empty = load_tuned_profile(tmp / "empty.json", &fs);
        REQUIRE(loaded_empty.ok());
        CHECK_FALSE(loaded_empty.value().n_batch.has_value());

        // Exercise CLI long flags, trailing missing-value flag, invalid kv, and KvDtype Fp8/Q6/Q5 sizing
        MockEnv empty_env;
        const auto ov_long = parse_user_overrides({
            "--split-mode", "layer",
            "--ctx-size", "32768",
            "--ubatch-size", "2048",
            "--cache-type-k", "fp8",
            "--cache-type-v", "q6",
            "--parallel", "2",
            "--loop-count", "0",   // below min_val=1 -> ignored
            "--batch-size",        // trailing flag with no value -> ignored
        }, empty_env);
        CHECK(ov_long.layer_split_explicit);
        CHECK(ov_long.n_ctx.value() == 32768);
        CHECK(ov_long.n_ubatch.value() == 2048);
        CHECK(ov_long.kv_k_dtype.value() == KvDtype::Fp8);
        CHECK(ov_long.kv_v_dtype.value() == KvDtype::Q6);
        CHECK_FALSE(ov_long.n_batch.has_value());

        AutopilotInput in_kv;
        in_kv.hw    = make_hw(false, 128, 120, {make_gpu(0, 120001, 20480, 256)});
        in_kv.model = make_cascade3_moe();
        in_kv.overrides.kv_k_dtype = KvDtype::Fp8;
        in_kv.overrides.kv_v_dtype = KvDtype::Q5;
        auto p_kv = plan_autopilot(in_kv);
        REQUIRE(p_kv.supported);
        CHECK(p_kv.kv_k_dtype == KvDtype::Fp8);
        CHECK(p_kv.kv_v_dtype == KvDtype::Q5);
        CHECK(format_autopilot_plan_text(p_kv).find("fp8") != std::string::npos);

        // Exercise format_autopilot_plan_text flags (CROSS-GEN, SAME-GPU, UNIFIED, replicated kv, notes, warnings)
        {
            AutopilotInput in_cg;
            in_cg.hw = make_hw(false, 128, 120, {make_gpu(0, 120001, 16384, 256), make_gpu(1, 110000, 20480, 256)});
            in_cg.model = make_muse_q4k();
            in_cg.model.has_loop_metadata  = true;
            in_cg.model.loop_default_count = 2;
            ScopedFault no_p2p(kFaultP2pUnavailable, Status::Error(ErrorCode::UnsupportedHardware, "no p2p"), true);
            auto p_cg = plan_autopilot(in_cg);
            CHECK(p_cg.loop_count == 2);
            const std::string t_cg = format_autopilot_plan_text(p_cg);
            CHECK(t_cg.find("CROSS-GEN") != std::string::npos);
            CHECK(t_cg.find("Warning:") != std::string::npos);

            // Unknown arch GPU skipped cleanly
            AutopilotInput in_unk;
            in_unk.hw    = make_hw(false, 64, 58, {make_gpu(0, 90000, 16384, 256)});
            in_unk.model = make_muse_q4k();
            CHECK_FALSE(plan_autopilot(in_unk).supported);

            // Same-GPU + Unified text labels & head_count_kv == 0
            AutopilotInput in_sg;
            in_sg.hw = make_hw(false, 64, 58, {make_gpu(0, 110000, 24576, 256)});
            in_sg.model = make_qwen4_35b();
            in_sg.model.head_count_kv = 0;
            in_sg.overrides.tp_same_gpu = true;
            CHECK(format_autopilot_plan_text(plan_autopilot(in_sg)).find("SAME-GPU") != std::string::npos);

            AutopilotInput in_uma;
            in_uma.hw = make_hw(false, 96, 90, {make_gpu(0, 110501, 65536, 1024)});
            in_uma.model = make_qwen4_35b();
            CHECK(format_autopilot_plan_text(plan_autopilot(in_uma)).find("UNIFIED APU") != std::string::npos);

            // Generic dense model with non-standard head/key dims & default fs_ptr on load_tuned_profile
            CHECK(load_tuned_profile(tmp / "full.json").ok());
            CHECK(save_tuned_profile(tmp / "default_fs.json", empty_tp).ok());

            // --valinor-auto off with every explicit override supplied (verifies manual passthrough)
            MockEnv manual_env;
            manual_env.vars["VALINOR_AUTO"]                  = "0";
            manual_env.vars["VALINOR_CTX_SIZE"]              = "16384";
            manual_env.vars["VALINOR_BATCH_SIZE"]            = "1024";
            manual_env.vars["VALINOR_UBATCH_SIZE"]           = "512";
            manual_env.vars["VALINOR_PARALLEL"]              = "2";
            manual_env.vars["VALINOR_KV_K"]                  = "q6";
            manual_env.vars["VALINOR_KV_V"]                  = "q5";
            manual_env.vars["VALINOR_CACHE_RAM"]             = "2048";
            manual_env.vars["VALINOR_CACHE_DISK"]            = "4096";
            manual_env.vars["VALINOR_ARENA_MARGIN_MB"]       = "3072";
            manual_env.vars["VALINOR_KV_HOST_SPARSE"]        = "1";
            manual_env.vars["VALINOR_UBATCH_FIT_NKV"]        = "1";
            manual_env.vars["VALINOR_SPEC_SKIP_PREFILL_TAPS"] = "1";
            manual_env.vars["VALINOR_SPEC_PREFILL_EVICT"]    = "8192";
            manual_env.vars["VALINOR_MMPROJ_LAZY_GPU"]       = "1";
            manual_env.vars["VALINOR_DRAFT_N_MAX"]           = "5";
            manual_env.vars["VALINOR_MOE_TAIL_SKIP"]         = "3";
            AutopilotInput in_man;
            in_man.hw        = make_hw(false, 64, 58, {make_gpu(0, 110000, 20480, 256)});
            in_man.model     = make_muse_q4k();
            in_man.overrides = parse_user_overrides({}, manual_env);
            auto p_man       = plan_autopilot(in_man);
            REQUIRE(p_man.supported);
            CHECK(p_man.autopilot_disabled);
            CHECK(p_man.n_ctx == 16384);
            CHECK(p_man.src_ctx == SettingSource::Env);
            CHECK(p_man.n_ubatch == 512);
            CHECK(p_man.kv_k_dtype == KvDtype::Q6);
            CHECK(p_man.kv_v_dtype == KvDtype::Q5);
            CHECK(p_man.cache_ram_mib == 2048);
            CHECK(p_man.spec_prefill_evict_tokens == 8192);
            CHECK(p_man.moe_tail_skip == 3);

            // Compact VRAM tiers: Hy4.1 on 16G/12G/8G, Cascade-3 on 8G, non-Q4K dense Muse on 12G/16G/20G, context_length clamp
            {
                auto hy_small = make_hy4_220b();
                hy_small.dense_bytes = 3072ULL * kMiB; // Fits 8G/12G/16G dense guard
                AutopilotInput i16{make_hw(false, 128, 120, {make_gpu(0, 120001, 16384, 512)}), hy_small, {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(i16).n_ctx == 65536);
                AutopilotInput i12{make_hw(false, 128, 120, {make_gpu(0, 110001, 12288, 512)}), hy_small, {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(i12).n_ctx == 32768);
                AutopilotInput i8{make_hw(false, 128, 120, {make_gpu(0, 120000, 8192, 512)}), hy_small, {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(i8).n_ctx == 16384);

                AutopilotInput c8{make_hw(false, 64, 58, {make_gpu(0, 120000, 8192, 512)}), make_cascade3_moe(), {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(c8).n_ctx == 65536);

                auto muse_iq3 = make_muse_q4k();
                muse_iq3.dominant_weight_quant = GgufQuantType::IQ3_S;
                muse_iq3.q4k_dense_bytes       = 0;
                muse_iq3.dense_bytes           = 9500ULL * kMiB;
                muse_iq3.total_tensor_bytes    = muse_iq3.dense_bytes;
                AutopilotInput m12{make_hw(false, 64, 58, {make_gpu(0, 110001, 12288, 512)}), muse_iq3, {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(m12).n_ctx == 32768);
                AutopilotInput m8{make_hw(false, 64, 58, {make_gpu(0, 120000, 8192, 512)}), muse_iq3, {}, {}, {}, {}, {}};
                m8.model.dense_bytes = 6000ULL * kMiB;
                CHECK(plan_autopilot(m8).n_ctx == 16384);

                // context_length clamp (< auto_ctx)
                AutopilotInput clamp_in{make_hw(false, 64, 58, {make_gpu(0, 110000, 24576, 256)}), muse_iq3, {}, {}, {}, {}, {}};
                clamp_in.model.context_length = 4096;
                CHECK(plan_autopilot(clamp_in).n_ctx == 4096);

                // Equal-VRAM GPU tie-break ordering by bandwidth and gfx version
                AutopilotInput tie_in;
                tie_in.hw = make_hw(false, 128, 120, {
                    make_gpu(0, 110001, 16384, 512), // 7800 XT 624 GB/s
                    make_gpu(1, 120001, 16384, 512), // 9070 XT 640 GB/s (wins tie-break -> Rank 0!)
                });
                tie_in.model = make_muse_q4k();
                auto p_tie = plan_autopilot(tie_in);
                REQUIRE(p_tie.supported);
                CHECK(p_tie.ranks[0].arch == GpuArch::Gfx12);

                // Equal-VRAM + equal-BW tie-break ordering by gfx_target_version
                AutopilotInput tie_gfx;
                tie_gfx.hw = make_hw(false, 128, 120, {
                    make_gpu(0, 110000, 16384, 512),
                    make_gpu(1, 120001, 16384, 512),
                });
                HardwareCalibration eq_cal;
                eq_cal.gpus = {
                    {0, GpuArch::Gfx11, 110000, 700.0, 0.0, false, true},
                    {1, GpuArch::Gfx12, 120001, 700.0, 0.0, false, true},
                };
                tie_gfx.calibration = eq_cal;
                tie_gfx.model       = make_muse_q4k();
                CHECK(plan_autopilot(tie_gfx).ranks[0].gfx_target_version == 120001);

                // Calibration missing ordinal fallback + non-matching TunedProfile sig/drafter/zero-sum weights
                HardwareCalibration partial_cal;
                partial_cal.gpus = {{99, GpuArch::Gfx11, 110000, 999.0, 24.0, true, true}};
                AutopilotInput cal_miss = tie_in;
                cal_miss.calibration = partial_cal;
                CHECK(plan_autopilot(cal_miss).supported);

                TunedProfile bad_sig;
                bad_sig.hardware_signature = "wrong_sig";
                bad_sig.n_batch            = 7777;
                cal_miss.tuned_profile     = bad_sig;
                CHECK(plan_autopilot(cal_miss).n_batch != 7777);

                TunedProfile zero_w;
                zero_w.hardware_signature = compute_hardware_signature(tie_in.hw);
                zero_w.model_header_hash  = tie_in.model.header_hash;
                zero_w.shard_weights      = {0.0, 0.0};
                zero_w.expert_pcts        = {0.0, 0.0};
                cal_miss.tuned_profile    = zero_w;
                CHECK(sum_shard_weights(plan_autopilot(cal_miss)) == doctest::Approx(1.0));

                // Bad-typed TunedProfile fields ignored safely
                const std::string typed_json =
                    R"({"hardware_signature":"sig","n_batch":"str","tree_alpha":"str","shard_weights":["x",1.0],"expert_pcts":["y",100.0]})";
                REQUIRE(fs.write_all(tmp / "typed.json", std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(typed_json.data()), typed_json.size())).ok());
                auto lt = load_tuned_profile(tmp / "typed.json", &fs);
                REQUIRE(lt.ok());
                CHECK_FALSE(lt.value().n_batch.has_value());
                CHECK(lt.value().shard_weights.size() == 1);

                // Remaining model batch/ctx tiers: 2x 16G Qwen4 (batch 16384), 10G Qwen4 (ctx 32768),
                // 20G NemoChonk PIN_ALL (batch 16384), 20G non-Q4K Muse (ctx 131072), ram_total == 0 fallback,
                // --valinor-auto off with n_head_kv < world_size, and invalid CLI/env edge tokens
                AutopilotInput q4_2x16{make_hw(false, 128, 120, {make_gpu(0, 120001, 16384, 512), make_gpu(1, 120001, 16384, 512)}),
                                       make_qwen4_35b(), {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(q4_2x16).n_batch == 16384);

                AutopilotInput q4_10g{make_hw(false, 64, 58, {make_gpu(0, 120000, 10240, 512)}), make_qwen4_35b(), {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(q4_10g).n_ctx == 32768);

                AutopilotInput nc_20g{make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256)}), make_nemochonk_iq3(), {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(nc_20g).n_batch == 16384);

                auto muse_bf16 = muse_iq3;
                muse_bf16.dense_bytes = 17200ULL * kMiB; // Fits 20G Q8/Q4 @ 131k (not FP16)
                AutopilotInput m20{make_hw(false, 0, 64, {make_gpu(0, 110000, 20480, 256)}), muse_bf16, {}, {}, {}, {}, {}};
                CHECK(plan_autopilot(m20).n_ctx == 131072);

                // --valinor-auto off with 2 GPUs and MQA (n_head_kv = 1 < 2 -> replicated)
                AutopilotInput off_mqa = nc_20g;
                off_mqa.hw = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
                off_mqa.overrides.auto_enabled  = false;
                off_mqa.overrides.tp_world_size = 2;
                auto p_off_mqa = plan_autopilot(off_mqa);
                CHECK(p_off_mqa.ranks[0].kv_head_replicated);

                // L2 regression: --ctx, --tp, --kv-k, --kv-v, --no-suffix-draft CLI aliases
                MockEnv empty_env;
                const auto l2_ov = parse_user_overrides({
                    "--ctx", "4096", "--tp", "2", "--kv-k", "f16", "--kv-v", "f16", "--no-suffix-draft",
                }, empty_env);
                REQUIRE(l2_ov.n_ctx.has_value());
                CHECK(*l2_ov.n_ctx == 4096);
                CHECK(l2_ov.src_ctx == SettingSource::Cli);
                REQUIRE(l2_ov.tp_world_size.has_value());
                CHECK(*l2_ov.tp_world_size == 2);
                REQUIRE(l2_ov.kv_k_dtype.has_value());
                CHECK(*l2_ov.kv_k_dtype == KvDtype::F16);
                REQUIRE(l2_ov.kv_v_dtype.has_value());
                CHECK(*l2_ov.kv_v_dtype == KvDtype::F16);
                REQUIRE(l2_ov.suffix_lookup_depth.has_value());
                CHECK(*l2_ov.suffix_lookup_depth == 0);

                // H1 regression: with --no-dense-host-stream on tight Windows WDDM budget where even 4096 KV
                // exceeds DXGI budget, falls back cleanly to dedicated free VRAM with honest warning
                {
                    AutopilotInput tight_win;
                    tight_win.hw    = make_hw(true, 64, 56, {make_gpu(0, 120001, 16384, 200, 14800)});
                    tight_win.model = make_muse_q4k(); // 14,848 MiB dense (> 14,800 budget, < 16,184 free)
                    tight_win.overrides.dense_host_stream     = false;
                    tight_win.overrides.src_dense_host_stream = SettingSource::Cli;
                    auto pt = plan_autopilot(tight_win);
                    REQUIRE(pt.supported);
                    CHECK(pt.host_arena_mode == HostArenaMode::AllVram);
                    CHECK(pt.n_ctx <= 65536);
                    CHECK(!pt.warnings.empty());
                }

                // Invalid CLI/env tokens ignored cleanly
                MockEnv bad_env;
                bad_env.vars["VALINOR_KV_K"] = "nope";
                bad_env.vars["VALINOR_KV_V"] = "nope";
                const auto bad_ov = parse_user_overrides({
                    "--tp-size=0", "--tp-same-gpu-ranks=1", "--split-mode=row",
                    "--cache-type-k=nope", "--cache-type-v=nope", "--valinor-auto=0",
                }, bad_env);
                CHECK_FALSE(bad_ov.tp_world_size.has_value());
                CHECK_FALSE(bad_ov.kv_k_dtype.has_value());
                CHECK(bad_ov.auto_enabled.value() == false);

                // Verify is_moe() when expert_count == 0 but moe_expert_bytes > 0
                GgufModelSummary moe_by_bytes;
                moe_by_bytes.moe_expert_bytes = 1024;
                CHECK(moe_by_bytes.is_moe());

                // [M-R2-1] Regression: apply_autopilot_draft_decision honors Autopilot disabling drafter
                {
                    // Constrained 16 GiB Windows Muse Q4_K + DFlash2 with --no-dense-host-stream:
                    // Autopilot disables drafter -> clear draft_path
                    AutopilotInput win16;
                    win16.hw      = make_hw(true, 64, 56, {make_gpu(0, 120001, 16384, 512, 15200)});
                    win16.model   = make_muse_q4k();
                    win16.drafter = make_dflash2_draft();
                    win16.overrides.dense_host_stream     = false;
                    win16.overrides.src_dense_host_stream = SettingSource::Cli;
                    const auto plan_off = plan_autopilot(win16);
                    REQUIRE(plan_off.active);
                    REQUIRE(plan_off.supported);
                    REQUIRE(plan_off.draft_kind == DraftKind::None);
                    std::filesystem::path dp = "M:/models/muse-dflash2.gguf";
                    CHECK(apply_autopilot_draft_decision(plan_off, dp));
                    CHECK(dp.empty());
                    // Calling again on already-empty path returns false
                    CHECK_FALSE(apply_autopilot_draft_decision(plan_off, dp));

                    // Default 16 GiB Windows Muse Q4_K + DFlash2 with DENSE_HOST_STREAM keeps DFlash2!
                    AutopilotInput win16_stream = win16;
                    win16_stream.overrides = {};
                    const auto plan_stream = plan_autopilot(win16_stream);
                    REQUIRE(plan_stream.active);
                    REQUIRE(plan_stream.supported);
                    CHECK(plan_stream.host_arena_mode == HostArenaMode::DenseHostStream);
                    CHECK(plan_stream.draft_kind == DraftKind::DFlash2);
                    std::filesystem::path dp_stream = "M:/models/muse-dflash2.gguf";
                    CHECK_FALSE(apply_autopilot_draft_decision(plan_stream, dp_stream));
                    CHECK(dp_stream == "M:/models/muse-dflash2.gguf");

                    // Roomy 24 GiB host where Autopilot keeps DFlash2 -> draft_path preserved
                    AutopilotInput roomy;
                    roomy.hw      = make_hw(false, 64, 56, {make_gpu(0, 110000, 24576, 512)});
                    roomy.model   = make_muse_q4k();
                    roomy.drafter = make_dflash2_draft();
                    const auto plan_on = plan_autopilot(roomy);
                    REQUIRE(plan_on.active);
                    REQUIRE(plan_on.supported);
                    REQUIRE(plan_on.draft_kind == DraftKind::DFlash2);
                    std::filesystem::path dp_keep = "M:/models/muse-dflash2.gguf";
                    CHECK_FALSE(apply_autopilot_draft_decision(plan_on, dp_keep));
                    CHECK(dp_keep == "M:/models/muse-dflash2.gguf");

                    // Inactive or unsupported plan never clears caller's draft_path
                    AutopilotPlan inactive_plan = plan_off;
                    inactive_plan.active = false;
                    CHECK_FALSE(apply_autopilot_draft_decision(inactive_plan, dp_keep));
                    CHECK(dp_keep == "M:/models/muse-dflash2.gguf");

                    AutopilotPlan unsupported_plan = plan_off;
                    unsupported_plan.supported = false;
                    CHECK_FALSE(apply_autopilot_draft_decision(unsupported_plan, dp_keep));
                    CHECK(dp_keep == "M:/models/muse-dflash2.gguf");
                }

                // [M-R2-2] Regression: unified VALINOR_TP env var parser & Autopilot integration
                {
                    for (const char* off_tok : {"0", "off", "OFF", "false", "False", "no", " 0 "}) {
                        const auto p = parse_valinor_tp_env(off_tok);
                        REQUIRE_MESSAGE(p.has_value(), off_tok);
                        CHECK_FALSE(p->enabled);
                        REQUIRE(p->explicit_world_size.has_value());
                        CHECK(*p->explicit_world_size == 1);
                    }
                    for (const char* on_tok : {"1", "on", "ON", "true", "True", "yes", " 1 "}) {
                        const auto p = parse_valinor_tp_env(on_tok);
                        REQUIRE_MESSAGE(p.has_value(), on_tok);
                        CHECK(p->enabled);
                        CHECK_FALSE(p->explicit_world_size.has_value());
                    }
                    for (int32_t n : {2, 3, 4, 8, 64}) {
                        const std::string tok = " " + std::to_string(n) + " ";
                        const auto p = parse_valinor_tp_env(tok);
                        REQUIRE_MESSAGE(p.has_value(), tok);
                        CHECK(p->enabled);
                        REQUIRE(p->explicit_world_size.has_value());
                        CHECK(*p->explicit_world_size == n);
                    }
                    for (const char* bad_tok : {"", "   ", "abc", "-1", "2abc", "65", "9999999999999"}) {
                        CHECK_FALSE(parse_valinor_tp_env(bad_tok).has_value());
                    }

                    // Verify parse_user_overrides maps VALINOR_TP="0"/"off"/"false" -> world_size=1,
                    // "1"/"on"/"true" -> tp_enabled=true (auto-count >=2), "3" -> world_size=3
                    MockEnv e_off;
                    e_off.vars["VALINOR_TP"] = "false";
                    const auto ov_off = parse_user_overrides({}, e_off);
                    CHECK(ov_off.tp_enabled == false);
                    CHECK(ov_off.tp_world_size == 1);
                    CHECK(ov_off.src_tp == SettingSource::Env);

                    MockEnv e_on;
                    e_on.vars["VALINOR_TP"] = "true";
                    const auto ov_on = parse_user_overrides({}, e_on);
                    CHECK(ov_on.tp_enabled == true);
                    CHECK_FALSE(ov_on.tp_world_size.has_value());
                    CHECK(ov_on.src_tp == SettingSource::Env);

                    MockEnv e_n;
                    e_n.vars["VALINOR_TP"] = "3";
                    const auto ov_n = parse_user_overrides({}, e_n);
                    CHECK(ov_n.tp_enabled == true);
                    CHECK(ov_n.tp_world_size == 3);
                    CHECK(ov_n.src_tp == SettingSource::Env);

                    MockEnv e_bad;
                    e_bad.vars["VALINOR_TP"] = "invalid_tp";
                    const auto ov_bad = parse_user_overrides({}, e_bad);
                    CHECK_FALSE(ov_bad.tp_enabled.has_value());
                    CHECK_FALSE(ov_bad.tp_world_size.has_value());
                }
            }
        }

        // Exercise save_tuned_profile FaultInjector disk full
        {
            ScopedFault df(kFaultDiskFull, Status::Error(ErrorCode::IoError, "disk full"), true);
            CHECK_FALSE(save_tuned_profile(tmp / "sub" / "fail.json", empty_tp, &fs).ok());
        }

        std::filesystem::remove_all(tmp, ec);
    }
}

TEST_CASE("WP 1B.2 Autopilot DENSE_HOST_STREAM, dynamic prefill reclamation & CLI/Env overrides") {
    // 1. 16 GiB Windows RX 9070 XT + Muse Q4_K + DFlash2 with real embed_bytes/ffn_dense_bytes/drafter metadata
    {
        AutopilotInput in;
        in.hw    = make_hw(true, 64, 54, {make_gpu(0, 120001, 16191, 2, 15419)});
        in.model = make_muse_q4k();
        in.model.embed_bytes     = 722ULL * kMiB;
        in.model.ffn_dense_bytes = 52ULL * 214ULL * kMiB;
        in.drafter               = make_dflash2_draft(1783ULL * kMiB);
        in.drafter->selector_codebook_bytes = 395ULL * kMiB;
        in.drafter->dflash_fc_bytes         = 121ULL * kMiB;

        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p.host_embed);
        CHECK(p.host_drafter_fc);
        CHECK(p.prefill_slab_decode_staging);
        CHECK(p.host_stream_ffn_layers <= 7u);
        CHECK(p.host_stream_ffn_layers >= 4u);
        CHECK(p.dynamic_pool_bytes > 1000ULL * kMiB);
        CHECK(p.draft_kind == DraftKind::DFlash2);
        CHECK(p.n_ctx == 32768);
        CHECK(p.n_batch == 2048);
        CHECK(p.kv_v_dtype == KvDtype::Q4);
        CHECK(p.ubatch_fit_nkv);
        CHECK(p.spec_skip_prefill_taps);
        CHECK(p.spec_prefill_evict_tokens == 1024);

        const std::string text = format_autopilot_plan_text(p);
        CHECK(text.find("DENSE_HOST_STREAM") != std::string::npos);
        CHECK(text.find("host_embed=on") != std::string::npos);
        CHECK(text.find("host_drafter_fc=on") != std::string::npos);
        CHECK(text.find("prefill_slab_staging=on") != std::string::npos);
        CHECK(text.find("overflow_ffn=") != std::string::npos);
        CHECK(text.find("dynamic_pool=") != std::string::npos);
        CHECK(text.find("VRAM Zones") != std::string::npos);

        auto j = nlohmann::json::parse(format_autopilot_plan_json(p));
        CHECK(j["host_arena_mode"] == "DENSE_HOST_STREAM");
        CHECK(j["host_embed"] == true);
        CHECK(j["host_drafter_fc"] == true);
        CHECK(j["prefill_slab_decode_staging"] == true);
        CHECK(j["host_stream_ffn_layers"] == p.host_stream_ffn_layers);
        CHECK(j["dynamic_pool_bytes"] == p.dynamic_pool_bytes);
        CHECK(j["ubatch_fit_nkv"] == true);
        CHECK(j["spec_skip_prefill_taps"] == true);
        CHECK(j["spec_prefill_evict_tokens"] == 1024);
        const uint64_t j_total_mib =
            j["planned_static_weights_mib"].get<uint64_t>() +
            j["planned_state_kv_mib"].get<uint64_t>() +
            j["planned_scratch_mib"].get<uint64_t>() +
            j["planned_dynamic_pool_mib"].get<uint64_t>();
        CHECK(j_total_mib < 15419u);
    }

    // 2. 16 GiB Windows RX 9070 XT + Muse Q4_K standalone (no drafter): host_embed alone suffices (K == 0!)
    {
        AutopilotInput in;
        in.hw    = make_hw(true, 64, 54, {make_gpu(0, 120001, 16191, 2, 15419)});
        in.model = make_muse_q4k();
        in.model.embed_bytes     = 722ULL * kMiB;
        in.model.ffn_dense_bytes = 52ULL * 214ULL * kMiB;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p.host_embed);
        CHECK(p.host_stream_ffn_layers == 0u);
        CHECK(p.n_ctx == 65536);
    }

    // 3. 20 GiB RX 7900 XT and 128 GiB Strix Halo UMA MUST stay ALL_VRAM (host_embed=false, K=0)
    {
        AutopilotInput rx7900;
        rx7900.hw      = make_hw(false, 64, 58, {make_gpu(0, 110000, 20480, 256)});
        rx7900.model   = make_muse_q4k();
        rx7900.drafter = make_dflash2_draft(1550ULL * kMiB);
        const auto p20 = plan_autopilot(rx7900);
        REQUIRE(p20.supported);
        CHECK(p20.host_arena_mode == HostArenaMode::AllVram);
        CHECK_FALSE(p20.host_embed);
        CHECK(p20.host_stream_ffn_layers == 0u);

        AutopilotInput uma;
        uma.hw      = make_hw(false, 128, 112, {make_gpu(0, 110501, 98304, 1024)});
        uma.model   = make_muse_q4k();
        uma.drafter = make_dflash2_draft(1783ULL * kMiB);
        const auto puma = plan_autopilot(uma);
        REQUIRE(puma.supported);
        CHECK(puma.host_arena_mode == HostArenaMode::AllVram);
        CHECK_FALSE(puma.host_embed);
        CHECK(puma.host_stream_ffn_layers == 0u);
    }

    // 4. Env & CLI overrides (CLI > Env > Autopilot) for --dense-host-stream, --no-dense-host-stream,
    //    --host-embed, --no-host-embed, --overflow-ffn-layers, --no-ubatch-fit-nkv, --no-spec-skip-prefill-taps, --spec-prefill-evict
    {
        MockEnv env;
        env.vars["VALINOR_DENSE_HOST_STREAM"]   = "1";
        env.vars["VALINOR_HOST_EMBED"]          = "0";
        env.vars["VALINOR_OVERFLOW_FFN_LAYERS"] = "4";

        const auto ov_env = parse_user_overrides({}, env);
        CHECK(ov_env.dense_host_stream == true);
        CHECK(ov_env.src_dense_host_stream == SettingSource::Env);
        CHECK(ov_env.host_embed == false);
        CHECK(ov_env.src_host_embed == SettingSource::Env);
        CHECK(ov_env.overflow_ffn_layers == 4u);
        CHECK(ov_env.src_overflow_ffn == SettingSource::Env);

        const auto ov_cli = parse_user_overrides({
            "--dense-host-stream", "--host-embed", "--overflow-ffn-layers", "7",
            "--no-ubatch-fit-nkv", "--no-spec-skip-prefill-taps", "--spec-prefill-evict", "0",
        }, env);
        CHECK(ov_cli.dense_host_stream == true);
        CHECK(ov_cli.src_dense_host_stream == SettingSource::Cli);
        CHECK(ov_cli.host_embed == true);
        CHECK(ov_cli.src_host_embed == SettingSource::Cli);
        CHECK(ov_cli.overflow_ffn_layers == 7u);
        CHECK(ov_cli.src_overflow_ffn == SettingSource::Cli);
        CHECK(ov_cli.ubatch_fit_nkv == false);
        CHECK(ov_cli.spec_skip_prefill_taps == false);
        CHECK(ov_cli.spec_prefill_evict_tokens == 0);

        AutopilotInput in;
        in.hw        = make_hw(false, 64, 58, {make_gpu(0, 110000, 20480, 256)});
        in.model     = make_muse_q4k();
        in.drafter   = make_dflash2_draft(1783ULL * kMiB);
        in.overrides = ov_cli;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p.host_embed);
        CHECK(p.host_stream_ffn_layers == 7u);
        CHECK(p.src_overflow_ffn == SettingSource::Cli);
        CHECK_FALSE(p.ubatch_fit_nkv);
        CHECK_FALSE(p.spec_skip_prefill_taps);
        CHECK(p.spec_prefill_evict_tokens == 0);
    }

    // 5. Explicit --no-dense-host-stream & --no-host-embed
    {
        MockEnv empty_env;
        const auto ov = parse_user_overrides({"--no-dense-host-stream", "--no-host-embed"}, empty_env);
        CHECK(ov.dense_host_stream == false);
        CHECK(ov.host_embed == false);

        AutopilotInput in;
        in.hw        = make_hw(true, 64, 54, {make_gpu(0, 120001, 16191, 2, 15419)});
        in.model     = make_muse_q4k();
        in.drafter   = make_dflash2_draft(1783ULL * kMiB);
        in.overrides = ov;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::AllVram);
        CHECK_FALSE(p.host_embed);
        CHECK(p.host_stream_ffn_layers == 0u);
        CHECK(p.draft_kind == DraftKind::None);
    }

    // 6. Low available RAM (< 8 GiB) disables DENSE_HOST_STREAM; impossible non-FFN dense size hits OOM guard
    {
        AutopilotInput low_ram;
        low_ram.hw      = make_hw(true, 16, 6, {make_gpu(0, 120001, 16191, 2, 15419)});
        low_ram.model   = make_muse_q4k();
        low_ram.drafter = make_dflash2_draft(1783ULL * kMiB);
        const auto plr  = plan_autopilot(low_ram);
        REQUIRE(plr.supported);
        CHECK(plr.host_arena_mode == HostArenaMode::AllVram);
        CHECK(plr.draft_kind == DraftKind::None);

        AutopilotInput huge_non_ffn;
        huge_non_ffn.hw                    = make_hw(true, 64, 54, {make_gpu(0, 120001, 12288, 256, 11500)});
        huge_non_ffn.model                 = make_muse_q4k();
        huge_non_ffn.model.dense_bytes     = 24000ULL * kMiB;
        huge_non_ffn.model.embed_bytes     = 500ULL * kMiB;
        huge_non_ffn.model.ffn_dense_bytes = 8000ULL * kMiB; // non-FFN = 15,500 MiB > 12,032 free!
        const auto poom = plan_autopilot(huge_non_ffn);
        CHECK_FALSE(poom.supported);
        CHECK(poom.reject_reason.find("non-FFN") != std::string::npos);
    }
}

TEST_CASE("WP1C.1 CPU: Autopilot tp_q8_prefill_threshold strict precedence (CLI > Env > TunedProfile > Default) & auto-off") {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "valinor_test_autopilot_q8tp";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    RealFileSystem fs;
    REQUIRE(fs.create_directories(tmp_dir).ok());

    const auto hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
    const auto model = make_muse_q4k();
    const std::string sig = compute_hardware_signature(hw);

    // 1. Default = 64
    {
        AutopilotInput in;
        in.hw    = hw;
        in.model = model;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.tp_q8_prefill_threshold == 64);
        CHECK(p.src_tp_q8_prefill_threshold == SettingSource::Autopilot);
        const std::string txt = format_autopilot_plan_text(p);
        CHECK(txt.find("tp_q8_prefill=64 (autopilot)") != std::string::npos);
        const auto j = nlohmann::json::parse(format_autopilot_plan_json(p));
        CHECK(j.at("tp_q8_prefill_threshold").get<int32_t>() == 64);
        CHECK(j.at("tp_q8_prefill_threshold_source").get<std::string>() == "autopilot");
    }

    // 2. TunedProfile overrides default
    TunedProfile tp{};
    tp.hardware_signature      = sig;
    tp.model_header_hash       = model.header_hash;
    tp.tp_q8_prefill_threshold = 128;
    const auto tp_path = tuned_profile_path(tmp_dir, sig, model.header_hash, 0u);
    REQUIRE(save_tuned_profile(tp_path, tp, &fs).ok());
    auto loaded = load_tuned_profile(tp_path, &fs);
    REQUIRE(loaded.ok());
    CHECK(loaded.value().tp_q8_prefill_threshold.has_value());
    CHECK(*loaded.value().tp_q8_prefill_threshold == 128);

    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.config_dir = tmp_dir;
        const auto p  = plan_autopilot(in, &fs);
        REQUIRE(p.supported);
        CHECK(p.tp_q8_prefill_threshold == 128);
        CHECK(p.src_tp_q8_prefill_threshold == SettingSource::TunedProfile);
    }

    // 3. Env overrides TunedProfile
    MockEnv env;
    env.vars["VALINOR_TP_Q8_PREFILL_THRESHOLD"] = "256";
    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.config_dir = tmp_dir;
        in.overrides  = parse_user_overrides({}, env);
        CHECK(in.overrides.tp_q8_prefill_threshold.value() == 256);
        CHECK(in.overrides.src_tp_q8_prefill_threshold == SettingSource::Env);
        const auto p = plan_autopilot(in, &fs);
        REQUIRE(p.supported);
        CHECK(p.tp_q8_prefill_threshold == 256);
        CHECK(p.src_tp_q8_prefill_threshold == SettingSource::Env);
    }

    // 4. CLI overrides Env and TunedProfile (including 0 = disabled kill switch & = syntax)
    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.config_dir = tmp_dir;
        in.overrides  = parse_user_overrides({"--tp-q8-prefill-threshold", "0"}, env);
        CHECK(in.overrides.tp_q8_prefill_threshold.value() == 0);
        CHECK(in.overrides.src_tp_q8_prefill_threshold == SettingSource::Cli);
        const auto p = plan_autopilot(in, &fs);
        REQUIRE(p.supported);
        CHECK(p.tp_q8_prefill_threshold == 0);
        CHECK(p.src_tp_q8_prefill_threshold == SettingSource::Cli);
    }

    // 5. --valinor-auto off still honors explicit --tp-q8-prefill-threshold
    {
        MockEnv off_env;
        off_env.vars["VALINOR_AUTO"] = "0";
        AutopilotInput in;
        in.hw        = hw;
        in.model     = model;
        in.overrides = parse_user_overrides({"--tp-q8-prefill-threshold=96"}, off_env);
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.autopilot_disabled);
        CHECK(p.tp_q8_prefill_threshold == 96);
        CHECK(p.src_tp_q8_prefill_threshold == SettingSource::Cli);
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("WP1C.2 CPU: Autopilot tp_draft_shard auto threshold (n_layers>=3 vs 1..2) & strict precedence") {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "valinor_test_autopilot_tp_draft_shard";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    RealFileSystem fs;
    REQUIRE(fs.create_directories(tmp_dir).ok());

    // 1. Mode parsing
    CHECK(parse_tp_draft_shard_mode("auto") == TpDraftShardMode::Auto);
    CHECK(parse_tp_draft_shard_mode("AUTO") == TpDraftShardMode::Auto);
    CHECK(parse_tp_draft_shard_mode("on") == TpDraftShardMode::On);
    CHECK(parse_tp_draft_shard_mode("1") == TpDraftShardMode::On);
    CHECK(parse_tp_draft_shard_mode("true") == TpDraftShardMode::On);
    CHECK(parse_tp_draft_shard_mode("yes") == TpDraftShardMode::On);
    CHECK(parse_tp_draft_shard_mode("off") == TpDraftShardMode::Off);
    CHECK(parse_tp_draft_shard_mode("0") == TpDraftShardMode::Off);
    CHECK(parse_tp_draft_shard_mode("false") == TpDraftShardMode::Off);
    CHECK(parse_tp_draft_shard_mode("no") == TpDraftShardMode::Off);
    CHECK_FALSE(parse_tp_draft_shard_mode("bogus").has_value());

    // 2. Auto threshold rule: world_size >= 2 && n_layers >= 3
    CHECK_FALSE(should_auto_tp_shard_drafter(1u, 5u));
    CHECK_FALSE(should_auto_tp_shard_drafter(2u, 0u));
    CHECK_FALSE(should_auto_tp_shard_drafter(2u, 1u)); // 1-layer drafter (e.g. MTP) stays Rank-0 only!
    CHECK_FALSE(should_auto_tp_shard_drafter(2u, 2u)); // 2-layer drafter stays Rank-0 only!
    CHECK(should_auto_tp_shard_drafter(2u, 3u));       // 3-layer drafter auto-shards!
    CHECK(should_auto_tp_shard_drafter(2u, 5u));       // 5-layer Muse DFlash2 auto-shards!
    CHECK(should_auto_tp_shard_drafter(4u, 5u));

    const auto hw    = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
    const auto model = make_muse_q4k();
    auto draft5      = make_dflash2_draft();
    draft5.block_count = 5u;
    auto draft1      = make_dflash2_draft(400ULL * kMiB);
    draft1.block_count = 1u;
    const std::string sig = compute_hardware_signature(hw);

    // 3. Auto policy: 5-layer drafter on 2x TP => ON; 1-layer drafter on 2x TP => OFF; 1x GPU => OFF
    {
        AutopilotInput in;
        in.hw      = hw;
        in.model   = model;
        in.drafter = draft5;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 2);
        CHECK(p.tp_draft_shard);
        CHECK(p.src_tp_draft_shard == SettingSource::Autopilot);
        const std::string txt = format_autopilot_plan_text(p);
        CHECK(txt.find("tp_shard=on (autopilot)") != std::string::npos);
        const auto j = nlohmann::json::parse(format_autopilot_plan_json(p));
        CHECK(j.at("tp_draft_shard").get<bool>());
        CHECK(j.at("tp_draft_shard_source").get<std::string>() == "autopilot");
    }
    {
        AutopilotInput in;
        in.hw      = hw;
        in.model   = model;
        in.drafter = draft1;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK_FALSE(p.tp_draft_shard);
        CHECK(p.src_tp_draft_shard == SettingSource::Autopilot);
    }
    {
        AutopilotInput in1;
        in1.hw      = make_hw(false, 128, 120, {make_gpu(0, 110000, 24576, 256)});
        in1.model   = model;
        in1.drafter = draft5;
        const auto p1 = plan_autopilot(in1);
        REQUIRE(p1.supported);
        CHECK(p1.world_size == 1);
        CHECK_FALSE(p1.tp_draft_shard);
    }

    // 4. TunedProfile overrides Autopilot default & round-trips JSON cleanly
    TunedProfile tp{};
    tp.hardware_signature  = sig;
    tp.model_header_hash   = model.header_hash;
    tp.drafter_header_hash = draft5.header_hash;
    tp.tp_draft_shard      = false;
    const auto tp_path = tuned_profile_path(tmp_dir, sig, model.header_hash, draft5.header_hash);
    REQUIRE(save_tuned_profile(tp_path, tp, &fs).ok());
    auto loaded = load_tuned_profile(tp_path, &fs);
    REQUIRE(loaded.ok());
    REQUIRE(loaded.value().tp_draft_shard.has_value());
    CHECK_FALSE(*loaded.value().tp_draft_shard);

    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.drafter    = draft5;
        in.config_dir = tmp_dir;
        const auto p  = plan_autopilot(in, &fs);
        REQUIRE(p.supported);
        CHECK_FALSE(p.tp_draft_shard);
        CHECK(p.src_tp_draft_shard == SettingSource::TunedProfile);
    }

    // 5. Env (VALINOR_TP_DRAFT_SHARD) overrides TunedProfile
    MockEnv env;
    env.vars["VALINOR_TP_DRAFT_SHARD"] = "on";
    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.drafter    = draft5;
        in.config_dir = tmp_dir;
        in.overrides  = parse_user_overrides({}, env);
        REQUIRE(in.overrides.tp_draft_shard.has_value());
        CHECK(*in.overrides.tp_draft_shard == true);
        CHECK(in.overrides.src_tp_draft_shard == SettingSource::Env);
        const auto p = plan_autopilot(in, &fs);
        REQUIRE(p.supported);
        CHECK(p.tp_draft_shard);
        CHECK(p.src_tp_draft_shard == SettingSource::Env);
    }

    // 6. CLI (--tp-draft-shard off / --no-tp-draft-shard / --tp-draft-shard=auto) overrides Env & TunedProfile
    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.drafter    = draft5;
        in.config_dir = tmp_dir;
        in.overrides  = parse_user_overrides({"--tp-draft-shard", "off"}, env);
        REQUIRE(in.overrides.tp_draft_shard.has_value());
        CHECK(*in.overrides.tp_draft_shard == false);
        CHECK(in.overrides.src_tp_draft_shard == SettingSource::Cli);
        const auto p = plan_autopilot(in, &fs);
        REQUIRE(p.supported);
        CHECK_FALSE(p.tp_draft_shard);
        CHECK(p.src_tp_draft_shard == SettingSource::Cli);
    }
    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.drafter    = draft5;
        in.config_dir = tmp_dir;
        in.overrides  = parse_user_overrides({"--no-tp-draft-shard"}, env);
        REQUIRE(in.overrides.tp_draft_shard.has_value());
        CHECK(*in.overrides.tp_draft_shard == false);
        CHECK(in.overrides.src_tp_draft_shard == SettingSource::Cli);
    }
    {
        AutopilotInput in;
        in.hw         = hw;
        in.model      = model;
        in.drafter    = draft5;
        in.config_dir = tmp_dir;
        in.overrides  = parse_user_overrides({"--tp-draft-shard=auto"}, env);
        CHECK_FALSE(in.overrides.tp_draft_shard.has_value());
        const auto p = plan_autopilot(in, &fs);
        REQUIRE(p.supported);
        // TunedProfile still has false unless overridden, whereas without TunedProfile auto => true
        CHECK_FALSE(p.tp_draft_shard);
        AutopilotInput in_no_tp = in;
        in_no_tp.config_dir.clear();
        CHECK(plan_autopilot(in_no_tp).tp_draft_shard);
    }
    {
        // Invalid CLI/Env tokens ignored cleanly
        MockEnv bad_env;
        bad_env.vars["VALINOR_TP_DRAFT_SHARD"] = "invalid_val";
        const auto ov = parse_user_overrides({"--tp-draft-shard=not_a_mode"}, bad_env);
        CHECK_FALSE(ov.tp_draft_shard.has_value());
    }

    // 7. --valinor-auto off still honors explicit --tp-draft-shard on/off
    {
        MockEnv off_env;
        off_env.vars["VALINOR_AUTO"] = "0";
        AutopilotInput in;
        in.hw        = hw;
        in.model     = model;
        in.drafter   = draft1; // 1-layer, explicitly forced ON by CLI
        in.overrides = parse_user_overrides({"--tp", "2", "--tp-draft-shard=on"}, off_env);
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.autopilot_disabled);
        CHECK(p.tp_draft_shard);
        CHECK(p.src_tp_draft_shard == SettingSource::Cli);
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("Autopilot: gfx12_native_wmma mode parser, auto selection, CLI/Env precedence & kill switch") {
    // 1. Mode parser: auto, on, off, whitespace, invalid
    CHECK(parse_gfx12_native_wmma_mode("auto") == Gfx12NativeWmmaMode::Auto);
    CHECK(parse_gfx12_native_wmma_mode(" AUTO ") == Gfx12NativeWmmaMode::Auto);
    CHECK(parse_gfx12_native_wmma_mode("on") == Gfx12NativeWmmaMode::On);
    CHECK(parse_gfx12_native_wmma_mode("1") == Gfx12NativeWmmaMode::On);
    CHECK(parse_gfx12_native_wmma_mode("true") == Gfx12NativeWmmaMode::On);
    CHECK(parse_gfx12_native_wmma_mode("yes") == Gfx12NativeWmmaMode::On);
    CHECK(parse_gfx12_native_wmma_mode("off") == Gfx12NativeWmmaMode::Off);
    CHECK(parse_gfx12_native_wmma_mode("0") == Gfx12NativeWmmaMode::Off);
    CHECK(parse_gfx12_native_wmma_mode("false") == Gfx12NativeWmmaMode::Off);
    CHECK(parse_gfx12_native_wmma_mode("no") == Gfx12NativeWmmaMode::Off);
    CHECK_FALSE(parse_gfx12_native_wmma_mode("").has_value());
    CHECK_FALSE(parse_gfx12_native_wmma_mode("   ").has_value());
    CHECK_FALSE(parse_gfx12_native_wmma_mode("invalid").has_value());

    // 2. Rank auto predicate: true iff any active rank is GpuArch::Gfx12
    {
        std::vector<RankPlan> empty_ranks;
        CHECK_FALSE(should_auto_gfx12_native_wmma(empty_ranks));

        RankPlan r11;
        r11.arch = GpuArch::Gfx11;
        RankPlan r12;
        r12.arch = GpuArch::Gfx12;
        CHECK_FALSE(should_auto_gfx12_native_wmma({r11}));
        CHECK(should_auto_gfx12_native_wmma({r12}));
        CHECK(should_auto_gfx12_native_wmma({r11, r12}));
    }

    const auto hw_gfx12 = make_hw(true, 64, 48, {make_gpu(0, 120001, 16384, 256, 15419)});
    const auto hw_gfx11 = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256)});
    const auto model    = make_muse_q4k();

    // 3. Auto ON on gfx12, Auto OFF on gfx11 (text + JSON formatting)
    {
        AutopilotInput in12;
        in12.hw    = hw_gfx12;
        in12.model = model;
        const auto p12 = plan_autopilot(in12);
        REQUIRE(p12.supported);
        CHECK(p12.gfx12_native_wmma == true);
        CHECK(p12.src_gfx12_native_wmma == SettingSource::Autopilot);
        const std::string txt = format_autopilot_plan_text(p12);
        CHECK(txt.find("gfx12_native_wmma=on (autopilot)") != std::string::npos);
        const std::string js = format_autopilot_plan_json(p12);
        CHECK(js.find("\"gfx12_native_wmma\": true") != std::string::npos);

        AutopilotInput in11;
        in11.hw    = hw_gfx11;
        in11.model = model;
        const auto p11 = plan_autopilot(in11);
        REQUIRE(p11.supported);
        CHECK(p11.gfx12_native_wmma == false);
        CHECK(p11.src_gfx12_native_wmma == SettingSource::Autopilot);
        CHECK(format_autopilot_plan_text(p11).find("gfx12_native_wmma=off (autopilot)") != std::string::npos);
    }

    // 4. Env kill switch VALINOR_GFX12_NATIVE_WMMA=0 / 1 / auto / invalid
    {
        MockEnv env_off;
        env_off.vars["VALINOR_GFX12_NATIVE_WMMA"] = "0";
        AutopilotInput in;
        in.hw        = hw_gfx12;
        in.model     = model;
        in.overrides = parse_user_overrides({}, env_off);
        REQUIRE(in.overrides.gfx12_native_wmma.has_value());
        CHECK(*in.overrides.gfx12_native_wmma == false);
        CHECK(in.overrides.src_gfx12_native_wmma == SettingSource::Env);
        const auto p = plan_autopilot(in);
        CHECK(p.gfx12_native_wmma == false);
        CHECK(p.src_gfx12_native_wmma == SettingSource::Env);
    }
    {
        MockEnv env_auto;
        env_auto.vars["VALINOR_GFX12_NATIVE_WMMA"] = "auto";
        const auto ov = parse_user_overrides({}, env_auto);
        CHECK_FALSE(ov.gfx12_native_wmma.has_value());
        CHECK(ov.src_gfx12_native_wmma == SettingSource::Default);
    }
    {
        MockEnv env_bad;
        env_bad.vars["VALINOR_GFX12_NATIVE_WMMA"] = "bogus";
        const auto ov = parse_user_overrides({"--gfx12-native-wmma=bogus"}, env_bad);
        CHECK_FALSE(ov.gfx12_native_wmma.has_value());
    }

    // 5. CLI > Env > Autopilot precedence + --no-gfx12-native-wmma + --gfx12-native-wmma=auto
    {
        MockEnv env_off;
        env_off.vars["VALINOR_GFX12_NATIVE_WMMA"] = "0";
        AutopilotInput in;
        in.hw        = hw_gfx12;
        in.model     = model;
        in.overrides = parse_user_overrides({"--gfx12-native-wmma", "on"}, env_off);
        REQUIRE(in.overrides.gfx12_native_wmma.has_value());
        CHECK(*in.overrides.gfx12_native_wmma == true);
        CHECK(in.overrides.src_gfx12_native_wmma == SettingSource::Cli);
        const auto p = plan_autopilot(in);
        CHECK(p.gfx12_native_wmma == true);
        CHECK(p.src_gfx12_native_wmma == SettingSource::Cli);
    }
    {
        MockEnv env_on;
        env_on.vars["VALINOR_GFX12_NATIVE_WMMA"] = "1";
        const auto ov_no = parse_user_overrides({"--no-gfx12-native-wmma"}, env_on);
        REQUIRE(ov_no.gfx12_native_wmma.has_value());
        CHECK(*ov_no.gfx12_native_wmma == false);
        CHECK(ov_no.src_gfx12_native_wmma == SettingSource::Cli);

        const auto ov_auto = parse_user_overrides({"--gfx12-native-wmma=auto"}, env_on);
        CHECK_FALSE(ov_auto.gfx12_native_wmma.has_value());
        CHECK(ov_auto.src_gfx12_native_wmma == SettingSource::Default);
    }

    // 6. --valinor-auto off still detects gfx12 by default and honors explicit kill switch
    {
        MockEnv off_env;
        off_env.vars["VALINOR_AUTO"] = "0";
        AutopilotInput in12;
        in12.hw        = hw_gfx12;
        in12.model     = model;
        in12.overrides = parse_user_overrides({}, off_env);
        const auto p12 = plan_autopilot(in12);
        CHECK(p12.autopilot_disabled);
        CHECK(p12.gfx12_native_wmma == true);
        CHECK(p12.src_gfx12_native_wmma == SettingSource::Default);

        in12.overrides = parse_user_overrides({"--no-gfx12-native-wmma"}, off_env);
        const auto p12_off = plan_autopilot(in12);
        CHECK(p12_off.gfx12_native_wmma == false);
        CHECK(p12_off.src_gfx12_native_wmma == SettingSource::Cli);

        AutopilotInput in11;
        in11.hw        = hw_gfx11;
        in11.model     = model;
        in11.overrides = parse_user_overrides({}, off_env);
        const auto p11 = plan_autopilot(in11);
        CHECK(p11.gfx12_native_wmma == false);
    }
}

TEST_CASE("WP 1C.4 Autopilot 16 GiB DENSE_HOST_STREAM Layer Minimization (K <= 7), host_drafter_fc, q6/q4 & Override Precedence") {
    // Realistic RX 9070 XT 16 GiB Windows 11 + Muse-Glimmer-1.5-30B-INT4-Q4_K + DFlash2 Q4_K
    auto make_real_muse = []() {
        GgufModelSummary m = make_muse_q4k();
        m.embedding_length       = 6656;
        m.feed_forward_length    = 19968;
        m.head_count             = 32;
        m.head_count_kv          = 2;
        m.key_length             = 128;
        m.sliding_window         = 2048;
        m.vocab_size             = 202048;
        m.dense_bytes            = 14947ULL * kMiB; // Exact Muse-Glimmer-1.5-30B-INT4-Q4_K weight sum
        m.total_tensor_bytes     = 14947ULL * kMiB;
        m.embed_bytes            = 722ULL * kMiB;
        m.ffn_dense_bytes        = 11122ULL * kMiB; // 52 * 213.89 MiB
        return m;
    };
    auto make_real_dflash = []() {
        GgufModelSummary d = make_dflash2_draft(1984ULL * kMiB); // Exact dflash-Muse-Q4_K tensor sum
        d.block_count             = 5;
        d.selector_codebook_bytes = 395ULL * kMiB;
        d.dflash_fc_bytes         = 121ULL * kMiB;
        return d;
    };

    const auto win_rx9070 = make_hw(true, 64, 54, {make_gpu(0, 120001, 16191, 2, 15419)});

    // 1. Default Autopilot minimizes offloaded FFN layers from 10 down to K == 6 (<= 7!) with higher-precision q8/q4 KV & 0 WDDM spill
    {
        AutopilotInput in;
        in.hw      = win_rx9070;
        in.model   = make_real_muse();
        in.drafter = make_real_dflash();
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p.host_stream_ffn_layers == 6u);
        CHECK(p.host_embed);
        CHECK(p.host_drafter_fc);
        CHECK(p.src_host_drafter_fc == SettingSource::Autopilot);
        CHECK(p.prefill_slab_decode_staging);
        CHECK(p.kv_k_dtype == KvDtype::Q8);
        CHECK(p.kv_v_dtype == KvDtype::Q4);
        // 1024-token threshold ensures 1,656-token 2k prompts evict DFlash2 for 2-slot VRAM staging
        // while keeping short (< 1024 tok) chat prompts eviction-free!
        CHECK(p.spec_prefill_evict_tokens == 1024);
        CHECK(1656 >= p.spec_prefill_evict_tokens);
        CHECK(512 < p.spec_prefill_evict_tokens);
        CHECK(p.n_ctx == 32768);
        CHECK(p.n_ubatch == 2048);
        const double total_planned = p.planned_static_weights_mib + p.planned_state_kv_mib +
                                     p.planned_scratch_mib + p.planned_dynamic_pool_mib;
        // planned_scratch_mib now includes ~350 MiB Windows WDDM/HIP runtime/code-object overhead,
        // so total_planned (~15,325 MiB) tracks real OS VRAM (15,339 MiB) within <1% while leaving >70 MiB headroom!
        CHECK(total_planned <= 15419.0 - 70.0);
        CHECK(total_planned >= 15200.0);
        CHECK(p.planned_static_weights_mib > 12000.0);
        CHECK(p.planned_state_kv_mib > 150.0);
        CHECK(p.planned_scratch_mib > 500.0);
        CHECK(p.planned_dynamic_pool_mib > 1400.0);
    }

    // 2. Under tighter 16 GiB WDDM budget (15380 MiB), Autopilot automatically steps down to q6/q4 to hold K == 6,
    //    while explicit -ctk q8 override is respected (does NOT silently downgrade to q6!).
    {
        const auto win_rx9070_tight = make_hw(true, 64, 54, {make_gpu(0, 120001, 16191, 2, 15380)});
        {
            AutopilotInput in_tight;
            in_tight.hw      = win_rx9070_tight;
            in_tight.model   = make_real_muse();
            in_tight.drafter = make_real_dflash();
            const auto pt = plan_autopilot(in_tight);
            REQUIRE(pt.supported);
            CHECK(pt.kv_k_dtype == KvDtype::Q6);
            CHECK(pt.kv_v_dtype == KvDtype::Q4);
            CHECK(pt.host_drafter_fc);
            CHECK(pt.host_stream_ffn_layers == 6u);
        }
        MockEnv env;
        AutopilotInput in;
        in.hw        = win_rx9070_tight;
        in.model     = make_real_muse();
        in.drafter   = make_real_dflash();
        in.overrides = parse_user_overrides({"-ctk", "q8"}, env);
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.kv_k_dtype == KvDtype::Q8);
        CHECK(p.src_kv_k == SettingSource::Cli);
        CHECK(p.host_stream_ffn_layers == 7u);
    }

    // 3. Explicit --no-host-drafter-fc / VALINOR_HOST_DRAFTER_FC=0 vs CLI --host-drafter-fc precedence
    {
        MockEnv env;
        env.vars["VALINOR_HOST_DRAFTER_FC"] = "0";
        const auto ov_env = parse_user_overrides({}, env);
        REQUIRE(ov_env.host_drafter_fc.has_value());
        CHECK(*ov_env.host_drafter_fc == false);
        CHECK(ov_env.src_host_drafter_fc == SettingSource::Env);

        AutopilotInput in_env;
        in_env.hw        = win_rx9070;
        in_env.model     = make_real_muse();
        in_env.drafter   = make_real_dflash();
        in_env.overrides = ov_env;
        const auto p_env = plan_autopilot(in_env);
        REQUIRE(p_env.supported);
        CHECK_FALSE(p_env.host_drafter_fc);
        CHECK(p_env.src_host_drafter_fc == SettingSource::Env);
        CHECK(p_env.host_stream_ffn_layers == 7u);

        // CLI --host-drafter-fc overrides env=0
        const auto ov_cli = parse_user_overrides({"--host-drafter-fc"}, env);
        REQUIRE(ov_cli.host_drafter_fc.has_value());
        CHECK(*ov_cli.host_drafter_fc == true);
        CHECK(ov_cli.src_host_drafter_fc == SettingSource::Cli);
        AutopilotInput in_cli = in_env;
        in_cli.overrides = ov_cli;
        const auto p_cli = plan_autopilot(in_cli);
        REQUIRE(p_cli.supported);
        CHECK(p_cli.host_drafter_fc);
        CHECK(p_cli.src_host_drafter_fc == SettingSource::Cli);
        CHECK(p_cli.host_stream_ffn_layers == 6u);

        // CLI --no-host-drafter-fc overrides env=1
        env.vars["VALINOR_HOST_DRAFTER_FC"] = "1";
        const auto ov_no = parse_user_overrides({"--no-host-drafter-fc"}, env);
        REQUIRE(ov_no.host_drafter_fc.has_value());
        CHECK(*ov_no.host_drafter_fc == false);
        CHECK(ov_no.src_host_drafter_fc == SettingSource::Cli);
    }

    // 4. Explicit --spec-prefill-evict 0 disables prefill_slab_decode_staging (sums drafter + 2-slot staging!)
    {
        MockEnv env;
        AutopilotInput in;
        in.hw        = win_rx9070;
        in.model     = make_real_muse();
        in.drafter   = make_real_dflash();
        in.overrides = parse_user_overrides({"--spec-prefill-evict", "0"}, env);
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK_FALSE(p.prefill_slab_decode_staging);
        CHECK(p.spec_prefill_evict_tokens == 0);
        CHECK(p.host_stream_ffn_layers >= 8u);
    }

    // 5. Explicit --no-host-embed keeps embed in VRAM and increases K to stay inside LocalBudget
    {
        MockEnv env;
        AutopilotInput in;
        in.hw        = win_rx9070;
        in.model     = make_real_muse();
        in.drafter   = make_real_dflash();
        in.overrides = parse_user_overrides({"--no-host-embed"}, env);
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK_FALSE(p.host_embed);
        CHECK(p.host_stream_ffn_layers >= 9u);
    }

    // 6. Linux 16 GiB tight-VRAM uses 384 MiB driver safety & covers F16/Fp8/Q5 explicit KV branches
    {
        MockEnv env;
        AutopilotInput in;
        in.hw      = make_hw(false, 64, 58, {make_gpu(0, 120001, 16384, 256)});
        in.model   = make_real_muse();
        in.drafter = make_real_dflash();
        for (const char* kv_str : {"f16", "fp8", "q5"}) {
            in.overrides = parse_user_overrides({"-ctk", kv_str, "-ctv", kv_str}, env);
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            CHECK(p.host_arena_mode == HostArenaMode::DenseHostStream);
            CHECK(p.host_stream_ffn_layers <= 9u);
        }
    }

    // 7. 20 GiB Linux 1x & 2x TP NEVER activate host_embed, host_drafter_fc, or prefill_slab_decode_staging
    {
        AutopilotInput in1;
        in1.hw      = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256)});
        in1.model   = make_real_muse();
        in1.drafter = make_real_dflash();
        const auto p1 = plan_autopilot(in1);
        REQUIRE(p1.supported);
        CHECK(p1.host_arena_mode == HostArenaMode::AllVram);
        CHECK_FALSE(p1.host_embed);
        CHECK_FALSE(p1.host_drafter_fc);
        CHECK_FALSE(p1.prefill_slab_decode_staging);
        CHECK(p1.host_stream_ffn_layers == 0u);

        AutopilotInput in2 = in1;
        in2.hw = make_hw(false, 128, 120, {make_gpu(0, 110000, 20480, 256), make_gpu(1, 110000, 20480, 256)});
        const auto p2 = plan_autopilot(in2);
        REQUIRE(p2.supported);
        CHECK(p2.host_arena_mode == HostArenaMode::AllVram);
        CHECK_FALSE(p2.host_embed);
        CHECK_FALSE(p2.host_drafter_fc);
        CHECK_FALSE(p2.prefill_slab_decode_staging);
        CHECK(p2.host_stream_ffn_layers == 0u);
    }

    // 8. --valinor-auto off still honors explicit --host-drafter-fc
    {
        MockEnv off_env;
        off_env.vars["VALINOR_AUTO"] = "0";
        AutopilotInput in;
        in.hw        = win_rx9070;
        in.model     = make_real_muse();
        in.drafter   = make_real_dflash();
        in.overrides = parse_user_overrides({"--host-drafter-fc"}, off_env);
        const auto p = plan_autopilot(in);
        CHECK(p.autopilot_disabled);
        CHECK(p.host_drafter_fc);
        CHECK(p.src_host_drafter_fc == SettingSource::Cli);
    }
}

TEST_CASE("Track 1 Issue #2: --ignore-busy Dry-Run & Always-Populated Pre-Load VRAM Breakdown") {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    MockEnv env;

    // 1. Busy Windows 16 GiB RX 9070 XT (model already loaded -> vram_free=1200 MiB):
    //    Without --ignore-busy -> rejected; WITH --ignore-busy -> supported with full VRAM breakdown!
    {
        auto busy_gpu = make_gpu(0, 120001, 16191, 14991, 15419); // free = 1200 MiB (< 25% of 16191!)
        busy_gpu.vram_free_mib = 1200;
        AutopilotInput in;
        in.hw    = make_hw(true, 64, 48, {busy_gpu});
        in.model = make_muse_q4k();
        in.model.dense_bytes = 10500ULL * kMiB; // Ora-2.5bpw / IQ3_S class (fits ALL_VRAM!)
        in.drafter = make_dflash2_draft();
        in.overrides = parse_user_overrides({"--valinor-auto-dry-run", "--json"}, env);
        CHECK_FALSE(in.overrides.ignore_busy_gpus);
        const auto p_busy = plan_autopilot(in);
        CHECK_FALSE(p_busy.supported);

        in.overrides = parse_user_overrides({"--valinor-auto-dry-run", "--json", "--ignore-busy"}, env);
        CHECK(in.overrides.ignore_busy_gpus);
        const auto p_idle = plan_autopilot(in);
        REQUIRE(p_idle.supported);
        CHECK(p_idle.host_arena_mode == HostArenaMode::AllVram);
        CHECK(p_idle.planned_static_weights_mib > 0u);
        CHECK(p_idle.planned_state_kv_mib > 0u);
        CHECK(p_idle.planned_scratch_mib > 0u);
        CHECK(p_idle.planned_dynamic_pool_mib > 0u);
        CHECK(p_idle.planned_vram_budget_mib == 15419u);
        CHECK(p_idle.planned_vram_total_mib == 16191u);
        CHECK(p_idle.planned_total_vram_mib ==
              p_idle.planned_static_weights_mib + p_idle.planned_state_kv_mib +
              p_idle.planned_scratch_mib + p_idle.planned_dynamic_pool_mib +
              p_idle.planned_vision_extra_mib);

        const auto js = nlohmann::json::parse(format_autopilot_plan_json(p_idle));
        CHECK(js["supported"] == true);
        CHECK(js["planned_static_weights_mib"].get<uint64_t>() == p_idle.planned_static_weights_mib);
        CHECK(js["planned_state_kv_mib"].get<uint64_t>() == p_idle.planned_state_kv_mib);
        CHECK(js["planned_scratch_mib"].get<uint64_t>() == p_idle.planned_scratch_mib);
        CHECK(js["planned_dynamic_pool_mib"].get<uint64_t>() == p_idle.planned_dynamic_pool_mib);
        CHECK(js["planned_vision_extra_mib"].get<uint64_t>() == p_idle.planned_vision_extra_mib);
        CHECK(js["planned_total_vram_mib"].get<uint64_t>() == p_idle.planned_total_vram_mib);
        CHECK(js["planned_vram_budget_mib"].get<uint64_t>() == 15419u);
        CHECK(js["planned_vram_total_mib"].get<uint64_t>() == 16191u);
        CHECK(js.contains("vram_fits"));
        CHECK(js["vram_fits"].is_boolean());
        const std::string txt = format_autopilot_plan_text(p_idle);
        CHECK(txt.find("VRAM Zones:") != std::string::npos);
        CHECK(txt.find("VisionExtra=") != std::string::npos);
        CHECK(txt.find("budget=") != std::string::npos);
    }

    // 2. Busy Linux 2x 20 GiB 7900 XT TP=2 + mmproj with --ignore-busy:
    //    uniformly normalizes idle VRAM to vram_total - 256, splits static weights across 2 ranks,
    //    and obeys CAT4-08 mmproj_lazy_gpu streaming headroom (0 when dynamic_pool >= 320, >0 when eager)!
    {
        auto g0 = make_gpu(0, 110000, 20480, 19500);
        auto g1 = make_gpu(1, 110000, 20480, 19500);
        AutopilotInput in;
        in.hw      = make_hw(false, 128, 100, {g0, g1});
        in.model   = make_muse_q4k();
        in.drafter = make_dflash2_draft();
        in.overrides = parse_user_overrides({"--ignore-busy"}, env);
        in.overrides.has_mmproj   = true;
        in.overrides.mmproj_bytes = 950ULL * kMiB;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.world_size == 2);
        CHECK(p.planned_vram_total_mib == 20480u);
        CHECK(p.planned_vram_budget_mib == 20480u - 256u);
        CHECK(p.planned_static_weights_mib > 5000u);
        CHECK(p.planned_static_weights_mib < 10000u); // Halved across TP=2 ranks!
        CHECK(p.planned_state_kv_mib > 0u);
        CHECK(p.planned_scratch_mib > 0u);
        CHECK(p.mmproj_lazy_gpu);
        CHECK(p.planned_vision_extra_mib == 0u); // CAT4-08: lazy streaming reuses DynamicPool (>= 320 MiB)!
        CHECK(p.planned_total_vram_mib <= p.planned_vram_budget_mib);
        const auto js = nlohmann::json::parse(format_autopilot_plan_json(p));
        CHECK(js["vram_fits"] == true);

        // With explicit --no-mmproj-lazy-gpu (eager resident vision), full vision VRAM is reserved!
        AutopilotInput in_eager = in;
        in_eager.overrides = parse_user_overrides({"--ignore-busy", "--no-mmproj-lazy-gpu"}, env);
        in_eager.overrides.has_mmproj   = true;
        in_eager.overrides.mmproj_bytes = 950ULL * kMiB;
        const auto p_eager = plan_autopilot(in_eager);
        REQUIRE(p_eager.supported);
        CHECK_FALSE(p_eager.mmproj_lazy_gpu);
        CHECK(p_eager.planned_vision_extra_mib == 950u + 160u);
        CHECK(p_eager.planned_total_vram_mib <= p_eager.planned_vram_budget_mib);

        // With lazy GPU enabled and NO drafter (dynamic_pool=2 MiB < 320 MiB), streaming extra = 318 MiB!
        AutopilotInput in_nodraft = in;
        in_nodraft.drafter = std::nullopt;
        const auto p_nodraft = plan_autopilot(in_nodraft);
        REQUIRE(p_nodraft.supported);
        CHECK(p_nodraft.mmproj_lazy_gpu);
        CHECK(p_nodraft.planned_vision_extra_mib == 320u - p_nodraft.planned_dynamic_pool_mib);
    }

    // 3. MoE model (Qwen4-35B on 24 GiB) AND --valinor-auto off BOTH populate planned_*_mib!
    {
        AutopilotInput in_moe;
        in_moe.hw    = make_hw(false, 64, 56, {make_gpu(0, 110000, 24576, 256)});
        in_moe.model = make_qwen4_35b();
        const auto pm = plan_autopilot(in_moe);
        REQUIRE(pm.supported);
        CHECK(pm.planned_static_weights_mib > 0u);
        CHECK(pm.planned_state_kv_mib > 0u);
        CHECK(pm.planned_scratch_mib > 0u);
        CHECK(pm.planned_total_vram_mib ==
              pm.planned_static_weights_mib + pm.planned_state_kv_mib +
              pm.planned_scratch_mib + pm.planned_dynamic_pool_mib +
              pm.planned_vision_extra_mib);

        MockEnv off_env;
        off_env.vars["VALINOR_AUTO"] = "0";
        AutopilotInput in_off;
        in_off.hw        = make_hw(true, 64, 48, {make_gpu(0, 120001, 16191, 200, 15419)});
        in_off.model     = make_muse_q4k();
        in_off.overrides = parse_user_overrides({"-c", "32768", "--ignore-busy"}, off_env);
        const auto poff  = plan_autopilot(in_off);
        REQUIRE(poff.supported);
        CHECK(poff.autopilot_disabled);
        CHECK(poff.planned_static_weights_mib > 0u);
        CHECK(poff.planned_state_kv_mib > 0u);
        CHECK(poff.planned_scratch_mib > 0u);
        CHECK(poff.planned_vram_budget_mib == 15419u);
        CHECK(poff.planned_vram_total_mib == 16191u);
        CHECK(poff.planned_total_vram_mib > 0u);
    }
}

TEST_CASE("WP 1D.2 Autopilot --gfx12-tiled-act / VALINOR_GFX12_TILED_ACT parsing, precedence & JSON") {
    // 1. Mode parser covers all valid/invalid tokens
    CHECK(parse_gfx12_tiled_act_mode("auto") == Gfx12TiledActMode::Auto);
    CHECK(parse_gfx12_tiled_act_mode("AUTO") == Gfx12TiledActMode::Auto);
    CHECK(parse_gfx12_tiled_act_mode("on") == Gfx12TiledActMode::On);
    CHECK(parse_gfx12_tiled_act_mode("1") == Gfx12TiledActMode::On);
    CHECK(parse_gfx12_tiled_act_mode("true") == Gfx12TiledActMode::On);
    CHECK(parse_gfx12_tiled_act_mode("yes") == Gfx12TiledActMode::On);
    CHECK(parse_gfx12_tiled_act_mode("off") == Gfx12TiledActMode::Off);
    CHECK(parse_gfx12_tiled_act_mode("0") == Gfx12TiledActMode::Off);
    CHECK(parse_gfx12_tiled_act_mode("false") == Gfx12TiledActMode::Off);
    CHECK(parse_gfx12_tiled_act_mode("no") == Gfx12TiledActMode::Off);
    CHECK_FALSE(parse_gfx12_tiled_act_mode("bogus").has_value());
    CHECK_FALSE(parse_gfx12_tiled_act_mode("").has_value());

    // 2. Auto-enable policy: ON only when gfx12 rank present AND gfx12_native_wmma is active
    RankPlan r12{};
    r12.arch = GpuArch::Gfx12;
    RankPlan r11{};
    r11.arch = GpuArch::Gfx11;
    CHECK(should_auto_gfx12_tiled_act({r12}, true));
    CHECK_FALSE(should_auto_gfx12_tiled_act({r12}, false));
    CHECK_FALSE(should_auto_gfx12_tiled_act({r11}, true));
    CHECK_FALSE(should_auto_gfx12_tiled_act({}, true));

    // 3. Env & CLI override precedence (CLI > Env > Autopilot)
    {
        MockEnv env_off;
        env_off.vars["VALINOR_GFX12_TILED_ACT"] = "off";
        const auto ov_env = parse_user_overrides({}, env_off);
        REQUIRE(ov_env.gfx12_tiled_act.has_value());
        CHECK_FALSE(*ov_env.gfx12_tiled_act);
        CHECK(ov_env.src_gfx12_tiled_act == SettingSource::Env);

        const auto ov_cli_on = parse_user_overrides({"--gfx12-tiled-act", "on"}, env_off);
        REQUIRE(ov_cli_on.gfx12_tiled_act.has_value());
        CHECK(*ov_cli_on.gfx12_tiled_act);
        CHECK(ov_cli_on.src_gfx12_tiled_act == SettingSource::Cli);

        const auto ov_cli_auto = parse_user_overrides({"--gfx12-tiled-act", "auto"}, env_off);
        CHECK_FALSE(ov_cli_auto.gfx12_tiled_act.has_value());
        CHECK(ov_cli_auto.src_gfx12_tiled_act == SettingSource::Default);

        MockEnv env_auto;
        env_auto.vars["VALINOR_GFX12_TILED_ACT"] = "auto";
        const auto ov_env_auto = parse_user_overrides({}, env_auto);
        CHECK_FALSE(ov_env_auto.gfx12_tiled_act.has_value());
        CHECK(ov_env_auto.src_gfx12_tiled_act == SettingSource::Default);

        MockEnv env_on;
        env_on.vars["VALINOR_GFX12_TILED_ACT"] = "1";
        const auto ov_no_cli = parse_user_overrides({"--no-gfx12-tiled-act"}, env_on);
        REQUIRE(ov_no_cli.gfx12_tiled_act.has_value());
        CHECK_FALSE(*ov_no_cli.gfx12_tiled_act);
        CHECK(ov_no_cli.src_gfx12_tiled_act == SettingSource::Cli);
    }

    // 4. End-to-end AutopilotPlan resolution on gfx12 vs gfx11, text & JSON output, and --valinor-auto off
    {
        MockEnv empty_env;
        AutopilotInput in12;
        in12.hw    = make_hw(true, 64, 54, {make_gpu(0, 120001, 16191, 200, 15419)});
        in12.model = make_muse_q4k();
        const auto p12 = plan_autopilot(in12);
        REQUIRE(p12.supported);
        CHECK(p12.gfx12_native_wmma);
        CHECK(p12.gfx12_tiled_act);
        CHECK(p12.src_gfx12_tiled_act == SettingSource::Autopilot);
        const std::string txt12 = format_autopilot_plan_text(p12);
        CHECK(txt12.find("gfx12_tiled_act=on (autopilot)") != std::string::npos);
        const auto j12 = nlohmann::json::parse(format_autopilot_plan_json(p12));
        CHECK(j12.at("gfx12_tiled_act").get<bool>());
        CHECK(j12.at("gfx12_tiled_act_source").get<std::string>() == "autopilot");

        // Turning off --gfx12-native-wmma auto-disables gfx12_tiled_act
        AutopilotInput in12_nowmma = in12;
        in12_nowmma.overrides      = parse_user_overrides({"--no-gfx12-native-wmma"}, empty_env);
        const auto p12_nw          = plan_autopilot(in12_nowmma);
        REQUIRE(p12_nw.supported);
        CHECK_FALSE(p12_nw.gfx12_native_wmma);
        CHECK_FALSE(p12_nw.gfx12_tiled_act);
        CHECK(p12_nw.src_gfx12_tiled_act == SettingSource::Autopilot);

        // Explicit --gfx12-tiled-act off kill switch keeps gfx12_native_wmma ON and disables tiled act
        AutopilotInput in12_kill = in12;
        in12_kill.overrides      = parse_user_overrides({"--gfx12-tiled-act", "off"}, empty_env);
        const auto p12_kill      = plan_autopilot(in12_kill);
        REQUIRE(p12_kill.supported);
        CHECK(p12_kill.gfx12_native_wmma);
        CHECK_FALSE(p12_kill.gfx12_tiled_act);
        CHECK(p12_kill.src_gfx12_tiled_act == SettingSource::Cli);

        // RDNA 3 (gfx1100): auto OFF
        AutopilotInput in11;
        in11.hw    = make_hw(false, 64, 56, {make_gpu(0, 110000, 20480, 256)});
        in11.model = make_muse_q4k();
        const auto p11 = plan_autopilot(in11);
        REQUIRE(p11.supported);
        CHECK_FALSE(p11.gfx12_native_wmma);
        CHECK_FALSE(p11.gfx12_tiled_act);
        CHECK(p11.src_gfx12_tiled_act == SettingSource::Autopilot);

        // --valinor-auto off preserves Default on gfx12 and honors explicit CLI override
        MockEnv off_env;
        off_env.vars["VALINOR_AUTO"] = "0";
        AutopilotInput in_off = in12;
        in_off.overrides      = parse_user_overrides({}, off_env);
        const auto poff_def   = plan_autopilot(in_off);
        CHECK(poff_def.gfx12_tiled_act);
        CHECK(poff_def.src_gfx12_tiled_act == SettingSource::Default);

        in_off.overrides    = parse_user_overrides({"--no-gfx12-tiled-act"}, off_env);
        const auto poff_cli = plan_autopilot(in_off);
        CHECK_FALSE(poff_cli.gfx12_tiled_act);
        CHECK(poff_cli.src_gfx12_tiled_act == SettingSource::Cli);
    }
}

TEST_CASE("Round 1 Audit Regressions (F-AUTO-01, F-AUTO-02, F-AUTO-04, CAT4-01, CAT4-08): Live Hardware VRAM Parity & --ignore-busy") {
    auto make_real_muse_q4k = []() {
        GgufModelSummary m = make_muse_q4k();
        m.embedding_length    = 6656;
        m.feed_forward_length = 19968;
        m.head_count          = 32;
        m.head_count_kv       = 2;
        m.key_length          = 128;
        m.sliding_window      = 2048;
        m.vocab_size          = 202048;
        m.dense_bytes         = 14947ULL * kMiB;
        m.total_tensor_bytes  = 14947ULL * kMiB;
        m.embed_bytes         = 722ULL * kMiB;
        m.ffn_dense_bytes     = 11122ULL * kMiB;
        return m;
    };
    auto make_real_dflash_ct121 = []() {
        // Real Muse-Glimmer DFlash2 Q4_K GGUF on CT 121 / Windows:
        // body+fc = 1,588 MiB, selector codebooks = 200 MiB (total = 1,788 MiB), fc = 119 MiB.
        GgufModelSummary d = make_dflash2_draft(1788ULL * kMiB);
        d.block_count             = 5;
        d.selector_codebook_bytes = 200ULL * kMiB;
        d.dflash_fc_bytes         = 119ULL * kMiB;
        return d;
    };

    // 1. F-AUTO-02 / CAT4-01 (Windows): Busy RX 9070 XT (16,191 MiB total) whose WDDM DXGI Local.Budget
    //    shrank to 12,540 MiB (77.45% >= old broken 75% floor!) under a live 30B model.
    //    With --ignore-busy, Autopilot MUST restore ~15,419 MiB idle budget and plan K=6 (NOT K=21!),
    //    matching live OS VRAM (15,339 MiB) within < 1.5%!
    {
        auto busy_wddm = make_gpu(0, 120001, 16191, 15339, 12540);
        busy_wddm.vram_free_mib = 852;
        AutopilotInput in;
        in.hw      = make_hw(true, 64, 48, {busy_wddm});
        in.model   = make_real_muse_q4k();
        in.drafter = make_real_dflash_ct121();
        in.overrides.ignore_busy_gpus = true;

        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p.planned_vram_budget_mib == 15419u);
        CHECK(p.host_stream_ffn_layers == 6u);
        CHECK(p.n_ubatch == 2048);
        CHECK(p.prefill_slab_decode_staging);
        CHECK(p.planned_total_vram_mib <= p.planned_vram_budget_mib);
        // Live Windows OS VRAM = 15,339 MiB; must stay within < 2% drift!
        const double drift_pct =
            std::abs(15339.0 - static_cast<double>(p.planned_total_vram_mib)) /
            static_cast<double>(p.planned_total_vram_mib) * 100.0;
        MESSAGE("Win 1x RX 9070 XT Q4_K planned: K=" << p.host_stream_ffn_layers
                << " total=" << p.planned_total_vram_mib
                << " MiB (W=" << p.planned_static_weights_mib
                << " KV=" << p.planned_state_kv_mib
                << " S=" << p.planned_scratch_mib
                << " D=" << p.planned_dynamic_pool_mib
                << " budget=" << p.planned_vram_budget_mib
                << ", drift_vs_15339=" << drift_pct << "%)");
        CHECK(drift_pct < 2.0);
    }

    // 2. F-AUTO-02 (Linux): CT 121 2x 20,464 MiB RX 7900 XT with GPU 0 busy (500 MiB free) and
    //    GPU 1 idle (20,435 MiB free) + --ignore-busy MUST NOT invert Rank 0/1 or skew shard weights!
    {
        auto g0_busy = make_gpu(0, 110000, 20464, 19964); // 500 MiB free
        auto g1_idle = make_gpu(1, 110000, 20464, 29);    // 20,435 MiB free
        AutopilotInput in;
        in.hw      = make_hw(false, 128, 100, {g0_busy, g1_idle});
        in.model   = make_real_muse_q4k();
        in.drafter = make_real_dflash_ct121();
        in.overrides.ignore_busy_gpus = true;

        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        REQUIRE(p.world_size == 2);
        REQUIRE(p.ranks.size() == 2u);
        CHECK(p.ranks[0].rocm_ordinal == 0);
        CHECK(p.ranks[1].rocm_ordinal == 1);
        CHECK(p.ranks[0].vram_free_mib == 20464u - 256u);
        CHECK(p.ranks[1].vram_free_mib == 20464u - 256u);
        CHECK(p.ranks[0].shard_weight == doctest::Approx(0.500).epsilon(1e-6));
        CHECK(p.ranks[1].shard_weight == doctest::Approx(0.500).epsilon(1e-6));
        CHECK(p.ranks[0].expert_pct == doctest::Approx(50.0).epsilon(1e-4));
        CHECK(p.ranks[1].expert_pct == doctest::Approx(50.0).epsilon(1e-4));
    }

    // 3. F-AUTO-01 / F-AUTO-04: Exact CT 121 2x RX 7900 XT (live OS GPU0=12,299 MiB) &
    //    CT 121 1x RX 7900 XT (live OS GPU0=20,156 MiB) VRAM parity (< 2% drift!)
    {
        // CT 121 2x TP (262k F16 KV, ub=4096, sharded DFlash2, Rank-0 200 MiB selector codebooks)
        AutopilotInput in2;
        in2.hw = make_hw(false, 128, 100, {
            make_gpu(0, 110000, 20464, 29),
            make_gpu(1, 110000, 20464, 29),
        });
        in2.model   = make_real_muse_q4k();
        in2.drafter = make_real_dflash_ct121();
        const auto p2 = plan_autopilot(in2);
        REQUIRE(p2.supported);
        CHECK(p2.world_size == 2);
        CHECK(p2.host_arena_mode == HostArenaMode::AllVram);
        CHECK(p2.n_ctx == 262144);
        CHECK(p2.kv_k_dtype == KvDtype::F16);
        CHECK(p2.kv_v_dtype == KvDtype::F16);
        CHECK(p2.tp_draft_shard);
        // Cross-check ALL_VRAM 2x SWA KV block count matches MuseGlimmerRunner (17,192 blocks -> ~1,903 MiB)
        CHECK(p2.planned_state_kv_mib >= 1895u);
        CHECK(p2.planned_state_kv_mib <= 1915u);
        // Cross-check Scratch includes tap_bufs_f16 (260) + TP P2P/inboxes (325) + codebooks (200) + ROCm runtime (340)
        CHECK(p2.planned_scratch_mib >= 1600u);
        CHECK(p2.planned_scratch_mib <= 1750u);
        const double drift2_pct =
            std::abs(12299.0 - static_cast<double>(p2.planned_total_vram_mib)) /
            static_cast<double>(p2.planned_total_vram_mib) * 100.0;
        MESSAGE("CT121 2x Q4_K planned: total=" << p2.planned_total_vram_mib
                << " MiB (W=" << p2.planned_static_weights_mib
                << " KV=" << p2.planned_state_kv_mib
                << " S=" << p2.planned_scratch_mib
                << " D=" << p2.planned_dynamic_pool_mib
                << " budget=" << p2.planned_vram_budget_mib
                << ", drift_vs_12299=" << drift2_pct << "%)");
        CHECK(drift2_pct < 2.0);
        CHECK(p2.planned_total_vram_mib <= p2.planned_vram_budget_mib);

        // CT 121 1x (--tp 1, 131k F16 KV, ub=4096, DFlash2 + 200 MiB codebooks)
        AutopilotInput in1 = in2;
        in1.overrides.tp_world_size = 1;
        in1.overrides.tp_enabled    = false;
        in1.overrides.src_tp        = SettingSource::Cli;
        const auto p1 = plan_autopilot(in1);
        REQUIRE(p1.supported);
        CHECK(p1.world_size == 1);
        CHECK(p1.host_arena_mode == HostArenaMode::AllVram);
        CHECK(p1.n_ctx == 131072);
        CHECK(p1.kv_k_dtype == KvDtype::F16);
        CHECK(p1.kv_v_dtype == KvDtype::F16);
        // Cross-check ALL_VRAM 1x KV block count matches MuseGlimmerRunner (9,000 blocks -> ~2,142 MiB)
        CHECK(p1.planned_state_kv_mib >= 2135u);
        CHECK(p1.planned_state_kv_mib <= 2150u);
        const double drift1_pct =
            std::abs(20156.0 - static_cast<double>(p1.planned_total_vram_mib)) /
            static_cast<double>(p1.planned_total_vram_mib) * 100.0;
        MESSAGE("CT121 1x Q4_K planned: total=" << p1.planned_total_vram_mib
                << " MiB (W=" << p1.planned_static_weights_mib
                << " KV=" << p1.planned_state_kv_mib
                << " S=" << p1.planned_scratch_mib
                << " D=" << p1.planned_dynamic_pool_mib
                << " budget=" << p1.planned_vram_budget_mib
                << ", drift_vs_20156=" << drift1_pct << "%)");
        CHECK(drift1_pct < 2.0);
        CHECK(p1.planned_total_vram_mib <= p1.planned_vram_budget_mib);

        // Also verify CT 121 1x with --ignore-busy while GPU 0 is busy (20,156 MiB used) gives identical plan!
        AutopilotInput in1_busy = in1;
        in1_busy.hw = make_hw(false, 128, 100, {
            make_gpu(0, 110000, 20464, 20156),
            make_gpu(1, 110000, 20464, 29),
        });
        in1_busy.overrides.ignore_busy_gpus = true;
        const auto p1_busy = plan_autopilot(in1_busy);
        REQUIRE(p1_busy.supported);
        CHECK(p1_busy.world_size == 1);
        CHECK(p1_busy.n_ctx == 131072);
        CHECK(p1_busy.kv_k_dtype == KvDtype::F16);
        CHECK(p1_busy.planned_total_vram_mib == p1.planned_total_vram_mib);
    }

    // 4. CAT4-08: Direct plan_autopilot() with mmproj_lazy_gpu=true on budget==0 (--valinor-auto off)
    //    and tight/roomy budgets respects lazy vs eager vision extra MiB.
    {
        AutopilotInput in;
        in.hw = make_hw(false, 128, 100, {make_gpu(0, 110000, 24576, 256)});
        in.model = make_real_muse_q4k();
        in.overrides.has_mmproj      = true;
        in.overrides.mmproj_bytes    = 1200ULL * kMiB;
        in.overrides.mmproj_lazy_gpu = true;
        in.overrides.src_mmproj_lazy = SettingSource::Cli;
        const auto p_lazy = plan_autopilot(in);
        REQUIRE(p_lazy.supported);
        CHECK(p_lazy.mmproj_lazy_gpu);
        // No drafter -> dynamic_pool=2 MiB -> streaming vision extra = 320 - 2 = 318 MiB (NOT full 1360 MiB!)
        CHECK(p_lazy.planned_vision_extra_mib == 320u - p_lazy.planned_dynamic_pool_mib);

        // With budget == 0 (manual synthetic rank without budget), lazy still caps at streaming_vis!
        AutopilotInput in_nobudget = in;
        in_nobudget.hw.gpus[0].vram_total_mib = 0;
        in_nobudget.hw.gpus[0].vram_free_mib  = 0;
        in_nobudget.hw.gpus[0].is_discrete    = true;
        in_nobudget.overrides.auto_enabled     = false;
        in_nobudget.overrides.ignore_busy_gpus = true;
        const auto p_nb_lazy = plan_autopilot(in_nobudget);
        REQUIRE(p_nb_lazy.supported);
        CHECK(p_nb_lazy.planned_vision_extra_mib == 320u - p_nb_lazy.planned_dynamic_pool_mib);

        in_nobudget.overrides.mmproj_lazy_gpu = false;
        const auto p_nb_eager = plan_autopilot(in_nobudget);
        REQUIRE(p_nb_eager.supported);
        CHECK(p_nb_eager.planned_vision_extra_mib == 1200u + 160u);
    }

    // 5. Additional edge-case coverage: malformed numeric double overrides, small-layer non-muse
    //    dense models with unknown head counts, DSpine/Other drafters, and Linux Rank-0 selector
    //    codebook spill under tight budgets or DenseHostStream overrides.
    {
        MockEnv bad_env;
        bad_env.vars["VALINOR_TREE_ALPHA"] = "";
        bad_env.vars["VALINOR_TREE_MIN_P"] = "abc";
        const auto ov_bad = parse_user_overrides({"--tree-alpha", "nan"}, bad_env);
        CHECK_FALSE(ov_bad.tree_alpha.has_value());
        CHECK_FALSE(ov_bad.tree_min_p.has_value());

        // Small non-muse dense model (layers=16 < 32, swa_window=128 < 256, head_count=0, head_count_kv=0, parallel=2)
        AutopilotInput small_in;
        small_in.hw = make_hw(false, 64, 56, {make_gpu(0, 110000, 16384, 256)});
        small_in.model = make_real_muse_q4k();
        small_in.model.architecture       = "llama";
        small_in.model.block_count        = 16u;
        small_in.model.sliding_window     = 128u;
        small_in.model.head_count         = 0u;
        small_in.model.head_count_kv      = 0u;
        small_in.model.dense_bytes        = 4096ULL * kMiB;
        small_in.model.ffn_dense_bytes    = 2560ULL * kMiB;
        small_in.model.total_tensor_bytes = 4096ULL * kMiB;
        small_in.overrides.parallel_slots = 2;
        small_in.overrides.n_ubatch       = 64; // < 128 to exercise unrounded T_fp8 branch
        small_in.overrides.src_ubatch     = SettingSource::Cli;
        // Drafter classified as DSpine, then Other
        GgufModelSummary dspine_dr{};
        dspine_dr.architecture       = "dspine";
        dspine_dr.draft_kind         = DraftKind::DSpine;
        dspine_dr.total_tensor_bytes = 512ULL * kMiB;
        dspine_dr.dense_bytes        = 512ULL * kMiB;
        small_in.drafter             = dspine_dr;
        const auto p_dspine = plan_autopilot(small_in);
        REQUIRE(p_dspine.supported);
        CHECK(p_dspine.draft_kind == DraftKind::DSpine);

        small_in.drafter->architecture = "custom_drafter";
        small_in.drafter->draft_kind   = DraftKind::Other;
        const auto p_other = plan_autopilot(small_in);
        REQUIRE(p_other.supported);
        CHECK(p_other.draft_kind == DraftKind::Other);

        // Linux Rank-0 selector codebook spill when budget is tight (pre + cb + 64 > budget)
        // AND when host_embed / host_drafter_fc / host_stream_ffn_layers are explicitly enabled.
        AutopilotInput cb_in;
        cb_in.hw      = make_hw(false, 128, 100, {make_gpu(0, 110000, 18600, 200)});
        cb_in.model   = make_real_muse_q4k();
        cb_in.drafter = make_real_dflash_ct121();
        cb_in.overrides.n_ctx      = 8192;
        cb_in.overrides.src_ctx    = SettingSource::Cli;
        cb_in.overrides.kv_k_dtype = KvDtype::Q8;
        cb_in.overrides.kv_v_dtype = KvDtype::Q4;
        cb_in.overrides.src_kv_k   = SettingSource::Cli;
        cb_in.overrides.src_kv_v   = SettingSource::Cli;
        const auto p_cb_tight = plan_autopilot(cb_in);
        REQUIRE(p_cb_tight.supported);
        CHECK(p_cb_tight.planned_total_vram_mib <= p_cb_tight.planned_vram_budget_mib);

        // Explicit host_embed, then explicit host_drafter_fc, then explicit overflow_ffn_layers
        AutopilotInput cb_he = cb_in;
        cb_he.hw = make_hw(false, 128, 100, {make_gpu(0, 110000, 24576, 256)});
        cb_he.overrides.host_embed = true;
        cb_he.overrides.src_host_embed = SettingSource::Cli;
        REQUIRE(plan_autopilot(cb_he).supported);

        AutopilotInput cb_fc = cb_in;
        cb_fc.hw = make_hw(false, 128, 100, {make_gpu(0, 110000, 24576, 256)});
        cb_fc.overrides.dense_host_stream = true;
        cb_fc.overrides.src_dense_host_stream = SettingSource::Cli;
        cb_fc.overrides.overflow_ffn_layers = 2u;
        cb_fc.overrides.src_overflow_ffn = SettingSource::Cli;
        REQUIRE(plan_autopilot(cb_fc).supported);
    }
}

TEST_CASE("Host Sparse KV on dense Muse-Glimmer: Auto stays off; explicit --kv-host-sparse drops StateAndKv VRAM to ~1 MiB") {
    auto make_muse_30b = [](uint64_t dense_mib) {
        GgufModelSummary m = make_muse_q4k();
        m.embedding_length    = 6656;
        m.feed_forward_length = 19968;
        m.head_count          = 32;
        m.head_count_kv       = 2;
        m.key_length          = 128;
        m.sliding_window      = 2048;
        m.vocab_size          = 202048;
        m.dense_bytes         = dense_mib * kMiB;
        m.total_tensor_bytes  = dense_mib * kMiB;
        m.embed_bytes         = 722ULL * kMiB;
        m.ffn_dense_bytes     = (dense_mib > 4000ULL) ? ((dense_mib - 3800ULL) * kMiB) : (dense_mib / 2ULL * kMiB);
        return m;
    };

    MockEnv empty_env;

    // 1. Auto default on Muse-Glimmer MUST stay kv_host_sparse == false (preserves Gate G1D matrices!)
    for (int32_t ctx : {65536, 262144}) {
        AutopilotInput in;
        in.hw        = make_hw(true, 64, 56, {make_gpu(0, 120001, 16384, 960, 15419)});
        in.model     = make_muse_30b(14947ULL);
        in.overrides = parse_user_overrides({"-c", std::to_string(ctx), "-ctk", "q8", "-ctv", "q4"}, empty_env);
        const auto p_auto = plan_autopilot(in);
        REQUIRE(p_auto.supported);
        CHECK_FALSE(p_auto.kv_host_sparse);
        CHECK(p_auto.src_host_sparse == SettingSource::Autopilot);
        CHECK(p_auto.planned_state_kv_mib > 250u);
    }

    // 2. Tight 16 GiB RX 9070 XT (DENSE_HOST_STREAM) at 64K and 256K: --kv-host-sparse drops StateAndKv to ~1 MiB
    //    AND reduces overflow FFN layers (especially dramatically at 256K!).
    for (int32_t ctx : {65536, 262144}) {
        AutopilotInput base;
        base.hw    = make_hw(true, 64, 56, {make_gpu(0, 120001, 16384, 960, 15419)});
        base.model = make_muse_30b(14947ULL);

        AutopilotInput in_off = base;
        in_off.overrides = parse_user_overrides(
            {"-c", std::to_string(ctx), "-ctk", "q8", "-ctv", "q4", "--no-kv-host-sparse"}, empty_env);
        const auto p_off = plan_autopilot(in_off);
        REQUIRE(p_off.supported);
        CHECK_FALSE(p_off.kv_host_sparse);
        CHECK(p_off.src_host_sparse == SettingSource::Cli);

        AutopilotInput in_on = base;
        in_on.overrides = parse_user_overrides(
            {"-c", std::to_string(ctx), "-ctk", "q8", "-ctv", "q4", "--kv-host-sparse"}, empty_env);
        const auto p_on = plan_autopilot(in_on);
        REQUIRE(p_on.supported);
        CHECK(p_on.kv_host_sparse);
        CHECK(p_on.src_host_sparse == SettingSource::Cli);
        CHECK(p_on.planned_state_kv_mib <= 2u);
        CHECK(p_on.planned_state_kv_mib < p_off.planned_state_kv_mib);
        CHECK(p_off.planned_state_kv_mib - p_on.planned_state_kv_mib >= (ctx >= 262144 ? 900u : 250u));
        // Freed KV VRAM reduces total VRAM when K==0 (64K no-draft) and strictly reduces overflow FFN layers at 256K!
        CHECK(p_on.host_stream_ffn_layers <= p_off.host_stream_ffn_layers);
        if (ctx >= 262144) {
            CHECK(p_off.host_stream_ffn_layers > 0u);
            CHECK(p_on.host_stream_ffn_layers < p_off.host_stream_ffn_layers);
        } else {
            CHECK(p_on.planned_total_vram_mib < p_off.planned_total_vram_mib);
        }
        // Host RAM accounting reduces auto cache_ram when pinned host KV consumes host headroom
        CHECK(p_on.cache_ram_mib <= p_off.cache_ram_mib);
    }

    // 2b. Tight 16 GiB RX 9070 XT + DFlash2 drafter at 64K and 256K: --kv-host-sparse strictly reduces
    //     overflow FFN layers at BOTH 64K and 256K!
    for (int32_t ctx : {65536, 262144}) {
        AutopilotInput base;
        base.hw      = make_hw(true, 64, 56, {make_gpu(0, 120001, 16384, 960, 15419)});
        base.model   = make_muse_30b(14947ULL);
        base.drafter = make_dflash2_draft(1788ULL * kMiB);
        base.drafter->block_count             = 5;
        base.drafter->selector_codebook_bytes = 200ULL * kMiB;
        base.drafter->dflash_fc_bytes         = 119ULL * kMiB;

        AutopilotInput in_off = base;
        in_off.overrides = parse_user_overrides(
            {"-c", std::to_string(ctx), "-ctk", "q8", "-ctv", "q4", "--no-kv-host-sparse"}, empty_env);
        const auto p_off = plan_autopilot(in_off);
        REQUIRE(p_off.supported);

        AutopilotInput in_on = base;
        in_on.overrides = parse_user_overrides(
            {"-c", std::to_string(ctx), "-ctk", "q8", "-ctv", "q4", "--kv-host-sparse"}, empty_env);
        const auto p_on = plan_autopilot(in_on);
        REQUIRE(p_on.supported);
        CHECK(p_on.kv_host_sparse);
        CHECK(p_on.planned_state_kv_mib <= 2u);
        CHECK(p_on.host_stream_ffn_layers < p_off.host_stream_ffn_layers);
    }

    // 3. Smaller dense model fitting in ALL_VRAM (e.g. Ora-2.5bpw ~10.5 GiB on 16 GiB RX 9070 XT) at 64K & 256K:
    //    --kv-host-sparse drops StateAndKv AND Total VRAM by the full KV pool size!
    for (int32_t ctx : {65536, 262144}) {
        AutopilotInput base;
        base.hw    = make_hw(true, 64, 56, {make_gpu(0, 120001, 16384, 960, 15419)});
        base.model = make_muse_30b(10500ULL);

        AutopilotInput in_off = base;
        in_off.overrides = parse_user_overrides(
            {"-c", std::to_string(ctx), "-ctk", "q8", "-ctv", "q4", "--no-kv-host-sparse"}, empty_env);
        const auto p_off = plan_autopilot(in_off);
        REQUIRE(p_off.supported);
        CHECK(p_off.host_arena_mode == HostArenaMode::AllVram);
        CHECK_FALSE(p_off.kv_host_sparse);

        AutopilotInput in_on = base;
        in_on.overrides = parse_user_overrides(
            {"-c", std::to_string(ctx), "-ctk", "q8", "-ctv", "q4", "--kv-host-sparse"}, empty_env);
        const auto p_on = plan_autopilot(in_on);
        REQUIRE(p_on.supported);
        CHECK(p_on.host_arena_mode == HostArenaMode::AllVram);
        CHECK(p_on.kv_host_sparse);
        CHECK(p_on.planned_state_kv_mib <= 2u);
        CHECK(p_off.planned_state_kv_mib - p_on.planned_state_kv_mib >= (ctx >= 262144 ? 950u : 250u));
        CHECK(p_off.planned_total_vram_mib - p_on.planned_total_vram_mib >= (ctx >= 262144 ? 950u : 250u));
    }

    // 4. --valinor-auto off + --kv-host-sparse (and VALINOR_KV_HOST_SPARSE=1 env var) ALSO drops StateAndKv to ~1 MiB!
    {
        AutopilotInput in_off;
        in_off.hw    = make_hw(true, 64, 56, {make_gpu(0, 120001, 16384, 960, 15419)});
        in_off.model = make_muse_30b(10500ULL);
        in_off.overrides = parse_user_overrides(
            {"--valinor-auto", "off", "-c", "262144", "-ctk", "q8", "-ctv", "q4", "--no-kv-host-sparse"}, empty_env);
        const auto p_off = plan_autopilot(in_off);
        REQUIRE(p_off.supported);
        CHECK(p_off.autopilot_disabled);
        CHECK_FALSE(p_off.kv_host_sparse);
        CHECK(p_off.planned_state_kv_mib > 950u);

        MockEnv sparse_env;
        sparse_env.vars["VALINOR_KV_HOST_SPARSE"] = "1";
        AutopilotInput in_env = in_off;
        in_env.overrides = parse_user_overrides(
            {"--valinor-auto", "off", "-c", "262144", "-ctk", "q8", "-ctv", "q4"}, sparse_env);
        const auto p_env = plan_autopilot(in_env);
        REQUIRE(p_env.supported);
        CHECK(p_env.autopilot_disabled);
        CHECK(p_env.kv_host_sparse);
        CHECK(p_env.src_host_sparse == SettingSource::Env);
        CHECK(p_env.planned_state_kv_mib <= 2u);
        CHECK(p_off.planned_total_vram_mib - p_env.planned_total_vram_mib >= 950u);

        // Verify JSON dry-run output emits kv_host_sparse=true and planned_state_kv_mib <= 2
        const auto j = nlohmann::json::parse(format_autopilot_plan_json(p_env));
        CHECK(j.at("kv_host_sparse").get<bool>() == true);
        CHECK(j.at("planned_state_kv_mib").get<uint64_t>() <= 2u);
    }
}

