#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/reference_cpu.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;

namespace {

int pick_gpu_device() {
    auto devs = query_hip_device_info();
    REQUIRE_MESSAGE(devs.ok(), devs.status().to_string());
    auto chosen = select_preferred_hip_device(devs.value());
    REQUIRE_MESSAGE(chosen.ok(), chosen.status().to_string());
    return chosen.value();
}

uint32_t next_rng(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

float rand_f32(uint32_t& rng, float scale = 1.0f) noexcept {
    return (static_cast<int32_t>(next_rng(rng) % 2001u) - 1000) * 0.001f * scale;
}

std::vector<int32_t> make_shuffled_block_table(uint32_t n_blocks, uint32_t seed) {
    std::vector<int32_t> bt(n_blocks);
    std::iota(bt.begin(), bt.end(), 0);
    uint32_t rng = seed ? seed : 1u;
    for (uint32_t i = n_blocks; i > 1u; --i) {
        const uint32_t j = next_rng(rng) % i;
        std::swap(bt[i - 1u], bt[j]);
    }
    return bt;
}

float max_abs_diff_f32(std::span<const float> a, std::span<const float> b) noexcept {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

float max_abs_diff_f16(std::span<const uint16_t> a, std::span<const uint16_t> b) noexcept {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = f16_to_f32(a[i]);
        const float fb = f16_to_f32(b[i]);
        if (std::isnan(fa) || std::isnan(fb)) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(fa - fb));
    }
    return m;
}

template <typename T>
HipDeviceBuffer upload_vec(int dev_id, const std::vector<T>& host) {
    const size_t bytes = std::max<size_t>(host.size() * sizeof(T), 64u);
    auto buf = HipDeviceBuffer::allocate(bytes, dev_id);
    REQUIRE_MESSAGE(buf.ok(), buf.status().to_string());
    if (!host.empty()) {
        REQUIRE(buf.value().copy_from_host(host.data(), host.size() * sizeof(T)).ok());
    }
    return std::move(buf.value());
}

template <typename T>
std::vector<T> download_vec(const HipDeviceBuffer& buf, size_t count) {
    std::vector<T> out(count);
    if (count > 0u) {
        REQUIRE(buf.copy_to_host(out.data(), count * sizeof(T)).ok());
    }
    return out;
}

// Helper: populate paged KV pools on host using exact CPU quantizer and upload to GPU
struct PagedKvFixture {
    std::vector<int32_t> block_table;
    std::vector<uint8_t> h_k_pool;
    std::vector<uint8_t> h_v_pool;
    std::vector<float>   h_k_raw; // [n_kv, n_head_kv, head_dim] unquantized FP32
    std::vector<float>   h_v_raw;
    HipDeviceBuffer      d_bt;
    HipDeviceBuffer      d_k_pool;
    HipDeviceBuffer      d_v_pool;
};

PagedKvFixture build_paged_kv_fixture(
    int dev_id,
    uint32_t n_kv,
    uint32_t n_head_kv,
    uint32_t head_dim,
    KvDtype k_dtype,
    KvDtype v_dtype,
    uint32_t seed,
    uint32_t swa_ring_blocks = 0u) {
    PagedKvFixture fx{};
    const uint32_t logical_blocks = std::max<uint32_t>(1u, (n_kv + kKvBlockSize - 1u) / kKvBlockSize);
    const uint32_t n_phys_blocks  = (swa_ring_blocks > 0u) ? swa_ring_blocks : logical_blocks;
    fx.block_table = make_shuffled_block_table(n_phys_blocks, seed ^ 0xA5A5u);

    const uint64_t k_blk_bytes = kv_block_bytes(k_dtype, n_head_kv, head_dim);
    const uint64_t v_blk_bytes = kv_block_bytes(v_dtype, n_head_kv, head_dim);
    fx.h_k_pool.assign(static_cast<size_t>(k_blk_bytes * n_phys_blocks), 0u);
    fx.h_v_pool.assign(static_cast<size_t>(v_blk_bytes * n_phys_blocks), 0u);
    fx.h_k_raw.resize(static_cast<size_t>(n_kv) * n_head_kv * head_dim);
    fx.h_v_raw.resize(static_cast<size_t>(n_kv) * n_head_kv * head_dim);

    uint32_t rng = seed ? seed : 1u;
    std::vector<float> tmp(head_dim);
    for (uint32_t pos = 0u; pos < n_kv; ++pos) {
        const uint32_t l_blk  = pos / kKvBlockSize;
        const uint32_t tok_in = pos % kKvBlockSize;
        const uint32_t bt_idx = (swa_ring_blocks > 0u) ? (l_blk % swa_ring_blocks) : l_blk;
        const uint32_t p_blk  = static_cast<uint32_t>(fx.block_table[bt_idx]);
        for (uint32_t h = 0u; h < n_head_kv; ++h) {
            const size_t off = (static_cast<size_t>(pos) * n_head_kv + h) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const float kv = rand_f32(rng, 1.5f);
                fx.h_k_raw[off + d] = kv;
                tmp[d] = kv;
            }
            REQUIRE(kv_quantize_vec_cpu(k_dtype, n_head_kv, head_dim, p_blk, h, tok_in, tmp, fx.h_k_pool).ok());

            for (uint32_t d = 0u; d < head_dim; ++d) {
                const float vv = rand_f32(rng, 1.5f);
                fx.h_v_raw[off + d] = vv;
                tmp[d] = vv;
            }
            REQUIRE(kv_quantize_vec_cpu(v_dtype, n_head_kv, head_dim, p_blk, h, tok_in, tmp, fx.h_v_pool).ok());
        }
    }

    fx.d_bt     = upload_vec(dev_id, fx.block_table);
    fx.d_k_pool = upload_vec(dev_id, fx.h_k_pool);
    fx.d_v_pool = upload_vec(dev_id, fx.h_v_pool);
    return fx;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. k_m_turn + launch_rmsnorm_f32_to_f16 + launch_logit_scale_softcap
// ---------------------------------------------------------------------------
TEST_CASE("GPU: k_m_turn (all modes, StepParams dynamic capture_taps, H=6656) & logit_scale_softcap") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t kH = 6656u; // Muse-Glimmer-1.5-30B hidden dimension
    uint32_t rng = 0x11223344u;

    std::vector<float> h_post_w(kH), h_pre_w(kH);
    for (uint32_t i = 0; i < kH; ++i) {
        h_post_w[i] = 0.75f + rand_f32(rng, 0.5f);
        h_pre_w[i]  = 0.85f + rand_f32(rng, 0.5f);
    }
    auto d_post_w = upload_vec(dev_id, h_post_w);
    auto d_pre_w  = upload_vec(dev_id, h_pre_w);

    auto sp_res = StepParamsBuffer::create(dev_id, true);
    REQUIRE(sp_res.ok());
    StepParamsBuffer& sp = sp_res.value();

    for (uint32_t T : {1u, 16u, 129u}) {
        const size_t elems = static_cast<size_t>(T) * kH;
        std::vector<float> h_res_init(elems), h_delta(elems);
        for (size_t i = 0; i < elems; ++i) {
            h_res_init[i] = rand_f32(rng, 2.0f);
            h_delta[i]    = rand_f32(rng, 1.5f);
        }
        auto d_delta = upload_vec(dev_id, h_delta);

        // Mode A: Full fused (post_norm + residual add + dynamic StepParams capture_taps=1 + pre_norm -> f16)
        {
            auto d_res   = upload_vec(dev_id, h_res_init);
            auto d_tap16 = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
            auto d_tap32 = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
            auto d_out16 = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();

            sp.host_ptr()->capture_taps = 1u;
            REQUIRE(sp.upload_async(stream).ok());

            MTurnParams p{};
            p.residual_f32    = d_res.as<float>();
            p.delta_f32       = d_delta.as<float>();
            p.post_norm_w_f32 = d_post_w.as<float>();
            p.tap_out_f16     = d_tap16.data();
            p.tap_out_f32     = d_tap32.as<float>();
            p.pre_norm_w_f32  = d_pre_w.as<float>();
            p.norm_out_f16    = d_out16.data();
            p.step_params_dev = sp.device_ptr();
            p.T               = T;
            p.H               = kH;
            p.rms_eps         = 1e-6f;
            REQUIRE(launch_m_turn(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<float>    ref_res = h_res_init;
            std::vector<uint16_t> ref_tap16(elems), ref_out16(elems);
            std::vector<float>    ref_tap32(elems);
            cpu_reference_m_turn(ref_res, h_delta, h_post_w, ref_tap16, ref_tap32, h_pre_w, ref_out16, T, kH, 1e-6f, true);

            auto gpu_res   = download_vec<float>(d_res, elems);
            auto gpu_tap16 = download_vec<uint16_t>(d_tap16, elems);
            auto gpu_tap32 = download_vec<float>(d_tap32, elems);
            auto gpu_out16 = download_vec<uint16_t>(d_out16, elems);

            CHECK(max_abs_diff_f32(gpu_res, ref_res) < 1e-4f);
            CHECK(max_abs_diff_f32(gpu_tap32, ref_tap32) < 1e-4f);
            CHECK(max_abs_diff_f16(gpu_tap16, ref_tap16) < 4e-3f);
            CHECK(max_abs_diff_f16(gpu_out16, ref_out16) < 4e-3f);
        }

        // Mode B: StepParams capture_taps=0 MUST leave tap buffers completely untouched!
        if (T == 16u) {
            auto d_res = upload_vec(dev_id, h_res_init);
            std::vector<float> sentinel_tap(elems, -77.5f);
            auto d_tap32 = upload_vec(dev_id, sentinel_tap);
            auto d_out16 = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();

            sp.host_ptr()->capture_taps = 0u;
            REQUIRE(sp.upload_async(stream).ok());

            MTurnParams p{};
            p.residual_f32    = d_res.as<float>();
            p.delta_f32       = d_delta.as<float>();
            p.post_norm_w_f32 = nullptr; // Direct residual add without post_norm
            p.tap_out_f32     = d_tap32.as<float>();
            p.pre_norm_w_f32  = d_pre_w.as<float>();
            p.norm_out_f16    = d_out16.data();
            p.step_params_dev = sp.device_ptr();
            p.T               = T;
            p.H               = kH;
            p.rms_eps         = 1e-6f;
            REQUIRE(launch_m_turn(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            auto gpu_tap32 = download_vec<float>(d_tap32, elems);
            CHECK(std::memcmp(gpu_tap32.data(), sentinel_tap.data(), elems * sizeof(float)) == 0);

            std::vector<float>    ref_res = h_res_init;
            std::vector<uint16_t> ref_out16(elems);
            cpu_reference_m_turn(ref_res, h_delta, {}, {}, {}, h_pre_w, ref_out16, T, kH, 1e-6f, false);
            CHECK(max_abs_diff_f32(download_vec<float>(d_res, elems), ref_res) < 1e-5f);
            CHECK(max_abs_diff_f16(download_vec<uint16_t>(d_out16, elems), ref_out16) < 4e-3f);
        }
    }

    // Convenience wrapper launch_rmsnorm_f32_to_f16 (delta == nullptr)
    {
        constexpr uint32_t T = 7u;
        const size_t elems   = static_cast<size_t>(T) * kH;
        std::vector<float> h_x(elems);
        for (float& v : h_x) v = rand_f32(rng, 2.0f);
        auto d_x   = upload_vec(dev_id, h_x);
        auto d_out = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
        REQUIRE(launch_rmsnorm_f32_to_f16(stream, d_x.as<float>(), d_pre_w.as<float>(), d_out.data(), T, kH, 1e-6f).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<uint16_t> ref_out(elems);
        std::vector<float>    x_copy = h_x;
        cpu_reference_m_turn(x_copy, {}, {}, {}, {}, h_pre_w, ref_out, T, kH, 1e-6f, false);
        CHECK(max_abs_diff_f16(download_vec<uint16_t>(d_out, elems), ref_out) < 4e-3f);
    }

    // launch_logit_scale_softcap (with & without softcap)
    {
        constexpr uint32_t T = 16u;
        constexpr uint32_t V = 4096u;
        std::vector<float> h_logits(T * V);
        for (float& v : h_logits) v = rand_f32(rng, 40.0f);
        auto d_logits = upload_vec(dev_id, h_logits);
        REQUIRE(launch_logit_scale_softcap(stream, d_logits.as<float>(), T, V, 0.75f, 30.0f).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref = h_logits;
        cpu_reference_logit_scale_softcap(ref, 0.75f, 30.0f);
        CHECK(max_abs_diff_f32(download_vec<float>(d_logits, T * V), ref) < 1e-4f);
    }
}

// ---------------------------------------------------------------------------
// 2. k_qkv_prep: NeoX & Interleaved RoPE, Per-Head QK-RMSNorm & All-6 KV Dtypes
// ---------------------------------------------------------------------------
TEST_CASE("GPU: k_qkv_prep across NeoX/Interleaved RoPE, QK-RMSNorm, DFS positions, and all 6 KV dtypes") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t T     = 6u;
    constexpr uint32_t nHQ   = 8u;
    constexpr uint32_t nHKV  = 2u;
    constexpr uint32_t D     = 128u;
    constexpr uint32_t nBlks = 4u;
    uint32_t rng = 0x22334455u;

    std::vector<uint16_t> h_q(T * nHQ * D), h_k(T * nHKV * D), h_v(T * nHKV * D);
    std::vector<float>    h_qnw(D), h_knw(D);
    for (auto& x : h_q) x = f32_to_f16(rand_f32(rng, 2.0f));
    for (auto& x : h_k) x = f32_to_f16(rand_f32(rng, 2.0f));
    for (auto& x : h_v) x = f32_to_f16(rand_f32(rng, 2.0f));
    for (uint32_t d = 0; d < D; ++d) {
        h_qnw[d] = 0.8f + rand_f32(rng, 0.4f);
        h_knw[d] = 0.9f + rand_f32(rng, 0.4f);
    }

    // Shuffled block table + cross-block write slots + DFS non-monotonic RoPE positions + 1 skipped dummy slot
    const std::vector<int32_t> bt      = make_shuffled_block_table(nBlks, 0xCAFEu);
    const std::vector<int32_t> wslots  = {14, 15, 16, 17, 32, -1};
    const std::vector<int32_t> ropepos = {14, 15, 15, 16, 15, 0};

    auto d_q     = upload_vec(dev_id, h_q);
    auto d_k     = upload_vec(dev_id, h_k);
    auto d_v     = upload_vec(dev_id, h_v);
    auto d_qnw   = upload_vec(dev_id, h_qnw);
    auto d_knw   = upload_vec(dev_id, h_knw);
    auto d_bt    = upload_vec(dev_id, bt);
    auto d_wslot = upload_vec(dev_id, wslots);
    auto d_rpos  = upload_vec(dev_id, ropepos);

    for (RopeMode rmode : {RopeMode::NeoX, RopeMode::Interleaved}) {
        for (size_t i = 0; i < kAllKvDtypes.size(); ++i) {
            const KvDtype kt = kAllKvDtypes[i];
            const KvDtype vt = kAllKvDtypes[(i + 2u) % kAllKvDtypes.size()];
            const uint32_t rope_dim = (rmode == RopeMode::NeoX) ? D : 64u; // Test partial RoPE too!

            const size_t k_pool_bytes = static_cast<size_t>(kv_block_bytes(kt, nHKV, D) * nBlks);
            const size_t v_pool_bytes = static_cast<size_t>(kv_block_bytes(vt, nHKV, D) * nBlks);
            std::vector<uint8_t> ref_k_pool(k_pool_bytes, 0u);
            std::vector<uint8_t> ref_v_pool(v_pool_bytes, 0u);
            std::vector<uint16_t> ref_q_out(T * nHQ * D, 0u);

            REQUIRE(cpu_reference_qkv_prep(
                h_q, h_k, h_v, ref_q_out, ref_k_pool, ref_v_pool, h_qnw, h_knw, bt, wslots, ropepos,
                T, nHQ, nHKV, D, rope_dim, 0u, 0u, 1e-6f, 500000.0f, 1.0f, rmode, kt, vt).ok());

            auto d_q_out  = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(uint16_t), dev_id).value();
            auto d_k_pool = upload_vec(dev_id, std::vector<uint8_t>(k_pool_bytes, 0u));
            auto d_v_pool = upload_vec(dev_id, std::vector<uint8_t>(v_pool_bytes, 0u));

            QkvPrepParams p{};
            p.q_in_f16        = d_q.data();
            p.k_in_f16        = d_k.data();
            p.v_in_f16        = d_v.data();
            p.q_out_f16       = d_q_out.data();
            p.k_pool          = d_k_pool.data();
            p.v_pool          = d_v_pool.data();
            p.q_norm_w_f32    = d_qnw.as<float>();
            p.k_norm_w_f32    = d_knw.as<float>();
            p.block_table_dev = d_bt.as<int32_t>();
            p.write_slots_dev = d_wslot.as<int32_t>();
            p.positions_dev   = d_rpos.as<int32_t>();
            p.T               = T;
            p.n_head_q        = nHQ;
            p.n_head_kv       = nHKV;
            p.head_dim        = D;
            p.rope_dim        = rope_dim;
            p.rms_eps         = 1e-6f;
            p.freq_base       = 500000.0f;
            p.rope_mode       = rmode;
            p.k_dtype         = kt;
            p.v_dtype         = vt;

            REQUIRE(launch_qkv_prep(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            auto gpu_q_out  = download_vec<uint16_t>(d_q_out, T * nHQ * D);
            auto gpu_k_pool = download_vec<uint8_t>(d_k_pool, k_pool_bytes);
            auto gpu_v_pool = download_vec<uint8_t>(d_v_pool, v_pool_bytes);

            CHECK_MESSAGE(max_abs_diff_f16(gpu_q_out, ref_q_out) < 4e-3f,
                          "q_out mismatch for " << kv_dtype_name(kt));

            // Compare dequantized K & V at every written slot (handles 1-ULP rounding boundary between CPU/GPU exp/cos)
            std::vector<float> gk(D), rk(D), gv(D), rv(D);
            const float k_tol = (kt == KvDtype::F16) ? 4e-3f : ((kt == KvDtype::Q4) ? 0.35f : 0.15f);
            const float v_tol = 1e-5f; // V has no norm/RoPE -> bit-exact!
            for (uint32_t t = 0u; t < T; ++t) {
                if (wslots[t] < 0) continue;
                const uint32_t p_blk = static_cast<uint32_t>(bt[static_cast<uint32_t>(wslots[t]) / kKvBlockSize]);
                const uint32_t tok   = static_cast<uint32_t>(wslots[t]) % kKvBlockSize;
                for (uint32_t h = 0u; h < nHKV; ++h) {
                    REQUIRE(kv_dequantize_vec_cpu(kt, nHKV, D, p_blk, h, tok, gpu_k_pool, gk).ok());
                    REQUIRE(kv_dequantize_vec_cpu(kt, nHKV, D, p_blk, h, tok, ref_k_pool, rk).ok());
                    REQUIRE(kv_dequantize_vec_cpu(vt, nHKV, D, p_blk, h, tok, gpu_v_pool, gv).ok());
                    REQUIRE(kv_dequantize_vec_cpu(vt, nHKV, D, p_blk, h, tok, ref_v_pool, rv).ok());
                    CHECK_MESSAGE(max_abs_diff_f32(gk, rk) < k_tol, "K mismatch kt=" << kv_dtype_name(kt));
                    CHECK_MESSAGE(max_abs_diff_f32(gv, rv) <= v_tol, "V mismatch vt=" << kv_dtype_name(vt));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Paged Split-Scale FlashAttention — ALL 36 (K_T, V_T) Pairs (Decode & Prefill)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Paged FlashAttention ALL 36 (K_T, V_T) independent pairs (decode + prefill, shuffled blocks)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t nHQ  = 8u;
    constexpr uint32_t nHKV = 2u;
    constexpr uint32_t D    = 128u;
    constexpr uint32_t nKV  = 65u; // Adversarial non-multiple-of-16 across 5 shuffled blocks

    uint32_t rng = 0x33445566u;
    std::vector<uint16_t> h_q_dec(4u * nHQ * D);
    std::vector<uint16_t> h_q_pre(21u * nHQ * D);
    for (auto& x : h_q_dec) x = f32_to_f16(rand_f32(rng, 1.0f));
    for (auto& x : h_q_pre) x = f32_to_f16(rand_f32(rng, 1.0f));
    auto d_q_dec = upload_vec(dev_id, h_q_dec);
    auto d_q_pre = upload_vec(dev_id, h_q_pre);
    auto d_out_dec = HipDeviceBuffer::allocate(4u * nHQ * D * sizeof(float), dev_id).value();
    auto d_out_pre = HipDeviceBuffer::allocate(21u * nHQ * D * sizeof(float), dev_id).value();

    uint32_t pairs_tested = 0u;
    for (KvDtype kt : kAllKvDtypes) {
        for (KvDtype vt : kAllKvDtypes) {
            auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, kt, vt, 0x9000u + pairs_tested);

            // A) Decode (T=4 at q_pos_base = 61..64)
            {
                PagedAttentionParams p{};
                p.q_f16           = d_q_dec.data();
                p.k_pool          = fx.d_k_pool.data();
                p.v_pool          = fx.d_v_pool.data();
                p.out_f32         = d_out_dec.as<float>();
                p.block_table_dev = fx.d_bt.as<int32_t>();
                p.T               = 4u;
                p.n_head_q        = nHQ;
                p.n_head_kv       = nHKV;
                p.head_dim        = D;
                p.n_kv            = nKV;
                p.q_pos_base      = nKV - 4u;
                p.causal          = true;
                p.k_dtype         = kt;
                p.v_dtype         = vt;

                REQUIRE(launch_paged_attention(stream, p).ok());
                REQUIRE(stream.synchronize().ok());

                std::vector<float> ref(4u * nHQ * D, 0.0f);
                REQUIRE(cpu_reference_paged_attention(
                    h_q_dec, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, {},
                    4u, nHQ, nHKV, D, nKV, nKV - 4u, 0u, 0u, 0.0f, true, kt, vt, ref).ok());

                const float err = max_abs_diff_f32(download_vec<float>(d_out_dec, 4u * nHQ * D), ref);
                CHECK_MESSAGE(err < 1e-3f,
                              "decode (" << kv_dtype_name(kt) << "," << kv_dtype_name(vt) << ") err=" << err);
            }

            // B) Prefill (T=21 at q_pos_base = 44..64)
            {
                PagedAttentionParams p{};
                p.q_f16           = d_q_pre.data();
                p.k_pool          = fx.d_k_pool.data();
                p.v_pool          = fx.d_v_pool.data();
                p.out_f32         = d_out_pre.as<float>();
                p.block_table_dev = fx.d_bt.as<int32_t>();
                p.T               = 21u;
                p.n_head_q        = nHQ;
                p.n_head_kv       = nHKV;
                p.head_dim        = D;
                p.n_kv            = nKV;
                p.q_pos_base      = nKV - 21u;
                p.causal          = true;
                p.k_dtype         = kt;
                p.v_dtype         = vt;

                REQUIRE(launch_paged_attention(stream, p).ok());
                REQUIRE(stream.synchronize().ok());

                std::vector<float> ref(21u * nHQ * D, 0.0f);
                REQUIRE(cpu_reference_paged_attention(
                    h_q_pre, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, {},
                    21u, nHQ, nHKV, D, nKV, nKV - 21u, 0u, 0u, 0.0f, true, kt, vt, ref).ok());

                const float err = max_abs_diff_f32(download_vec<float>(d_out_pre, 21u * nHQ * D), ref);
                CHECK_MESSAGE(err < 1e-3f,
                              "prefill (" << kv_dtype_name(kt) << "," << kv_dtype_name(vt) << ") err=" << err);
            }

            ++pairs_tested;
        }
    }
    CHECK(pairs_tested == 36u);
}

// ---------------------------------------------------------------------------
// 4. Paged FlashAttention Adversarial Matrix: n_kv, SWA Ring, GQA=16, Gate, Non-Causal, DFS Tree Mask
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Paged FlashAttention adversarial n_kv, Muse GQA=16, SWA ring, fused gate, non-causal, DFS tree mask") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    uint32_t rng = 0x44556677u;

    // A) Adversarial n_kv in {1, 15, 16, 17, 63, 64, 65, 1024, 3584} with Muse GQA=16 (32Q/2KV) + fused sigmoid gate!
    {
        constexpr uint32_t nHQ  = 32u;
        constexpr uint32_t nHKV = 2u;
        constexpr uint32_t D    = 128u;
        constexpr uint32_t kMaxKv = 3584u;

        auto fx = build_paged_kv_fixture(dev_id, kMaxKv, nHKV, D, KvDtype::Q8, KvDtype::Q4, 0xABCDu);
        std::vector<uint16_t> h_q(nHQ * D), h_gate(nHQ * D);
        for (auto& x : h_q)    x = f32_to_f16(rand_f32(rng, 1.0f));
        for (auto& x : h_gate) x = f32_to_f16(rand_f32(rng, 2.5f));

        auto d_q    = upload_vec(dev_id, h_q);
        auto d_gate = upload_vec(dev_id, h_gate);
        auto d_o32  = HipDeviceBuffer::allocate(nHQ * D * sizeof(float), dev_id).value();
        auto d_o16  = HipDeviceBuffer::allocate(nHQ * D * sizeof(uint16_t), dev_id).value();

        const size_t sc_bytes = paged_attention_required_scratch_bytes(1u, nHQ, D, kMaxKv);
        REQUIRE(sc_bytes > 0u);
        auto d_scratch = HipDeviceBuffer::allocate(sc_bytes, dev_id).value();

        for (uint32_t n_kv : {1u, 15u, 16u, 17u, 63u, 64u, 65u, 1024u, 3584u}) {
            PagedAttentionParams p{};
            p.q_f16           = d_q.data();
            p.k_pool          = fx.d_k_pool.data();
            p.v_pool          = fx.d_v_pool.data();
            p.gate_f16_opt    = d_gate.data();
            p.out_f16         = d_o16.data();
            p.out_f32         = d_o32.as<float>();
            p.block_table_dev = fx.d_bt.as<int32_t>();
            p.scratch         = d_scratch.data();
            p.scratch_bytes   = sc_bytes;
            p.T               = 1u;
            p.n_head_q        = nHQ;
            p.n_head_kv       = nHKV;
            p.head_dim        = D;
            p.n_kv            = n_kv;
            p.q_pos_base      = n_kv - 1u;
            p.causal          = true;
            p.k_dtype         = KvDtype::Q8;
            p.v_dtype         = KvDtype::Q4;

            REQUIRE(launch_paged_attention(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<float> ref(nHQ * D, 0.0f);
            REQUIRE(cpu_reference_paged_attention(
                h_q, fx.h_k_pool, fx.h_v_pool, h_gate, fx.block_table, {},
                1u, nHQ, nHKV, D, n_kv, n_kv - 1u, 0u, 0u, 0.0f, true, KvDtype::Q8, KvDtype::Q4, ref).ok());

            const auto gpu_o32 = download_vec<float>(d_o32, nHQ * D);
            const auto gpu_o16 = download_vec<uint16_t>(d_o16, nHQ * D);
            CHECK_MESSAGE(max_abs_diff_f32(gpu_o32, ref) < 1e-3f, "Muse GQA=16 n_kv=" << n_kv);
            std::vector<uint16_t> ref16(nHQ * D);
            for (size_t i = 0; i < ref.size(); ++i) ref16[i] = f32_to_f16(ref[i]);
            CHECK_MESSAGE(max_abs_diff_f16(gpu_o16, ref16) < 4e-3f, "Muse GQA=16 f16 n_kv=" << n_kv);
        }

        // 10x back-to-back bit-determinism on split-KV long-context (n_kv = 3584)
        PagedAttentionParams det_p{};
        det_p.q_f16           = d_q.data();
        det_p.k_pool          = fx.d_k_pool.data();
        det_p.v_pool          = fx.d_v_pool.data();
        det_p.gate_f16_opt    = d_gate.data();
        det_p.out_f32         = d_o32.as<float>();
        det_p.block_table_dev = fx.d_bt.as<int32_t>();
        det_p.scratch         = d_scratch.data();
        det_p.scratch_bytes   = sc_bytes;
        det_p.T               = 1u;
        det_p.n_head_q        = nHQ;
        det_p.n_head_kv       = nHKV;
        det_p.head_dim        = D;
        det_p.n_kv            = kMaxKv;
        det_p.q_pos_base      = kMaxKv - 1u;
        det_p.causal          = true;
        det_p.k_dtype         = KvDtype::Q8;
        det_p.v_dtype         = KvDtype::Q4;

        REQUIRE(launch_paged_attention(stream, det_p).ok());
        REQUIRE(stream.synchronize().ok());
        const auto first_run = download_vec<float>(d_o32, nHQ * D);
        for (int iter = 0; iter < 10; ++iter) {
            REQUIRE(launch_paged_attention(stream, det_p).ok());
            REQUIRE(stream.synchronize().ok());
            const auto run_i = download_vec<float>(d_o32, nHQ * D);
            CHECK(std::memcmp(first_run.data(), run_i.data(), first_run.size() * sizeof(float)) == 0);
        }
    }

    // B) Wrapped SWA ring (swa_window = 64, swa_ring_blocks = 5, at pos = 200 -> n_kv = 201) + head_dim=256
    {
        constexpr uint32_t nHQ  = 4u;
        constexpr uint32_t nHKV = 2u;
        constexpr uint32_t D    = 256u;
        constexpr uint32_t nKV  = 201u;
        constexpr uint32_t swa  = 64u;
        constexpr uint32_t ring = 5u; // ceil(64/16) + 1 = 5 physical blocks

        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::Fp8, KvDtype::Q6, 0x51A0u, ring);
        std::vector<uint16_t> h_q(nHQ * D);
        for (auto& x : h_q) x = f32_to_f16(rand_f32(rng, 1.0f));
        auto d_q   = upload_vec(dev_id, h_q);
        auto d_out = HipDeviceBuffer::allocate(nHQ * D * sizeof(float), dev_id).value();

        PagedAttentionParams p{};
        p.q_f16           = d_q.data();
        p.k_pool          = fx.d_k_pool.data();
        p.v_pool          = fx.d_v_pool.data();
        p.out_f32         = d_out.as<float>();
        p.block_table_dev = fx.d_bt.as<int32_t>();
        p.T               = 1u;
        p.n_head_q        = nHQ;
        p.n_head_kv       = nHKV;
        p.head_dim        = D;
        p.n_kv            = nKV;
        p.q_pos_base      = 200u;
        p.swa_window      = swa;
        p.swa_ring_blocks = ring;
        p.causal          = true;
        p.k_dtype         = KvDtype::Fp8;
        p.v_dtype         = KvDtype::Q6;

        REQUIRE(launch_paged_attention(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref(nHQ * D, 0.0f);
        REQUIRE(cpu_reference_paged_attention(
            h_q, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, {},
            1u, nHQ, nHKV, D, nKV, 200u, swa, ring, 0.0f, true, KvDtype::Fp8, KvDtype::Q6, ref).ok());
        CHECK(max_abs_diff_f32(download_vec<float>(d_out, nHQ * D), ref) < 1e-3f);
    }

    // C) Non-causal attention (causal = false for DFlash2, 32Q/8KV, D=64, T=16 decode & T=25 prefill) + gated prefill
    {
        constexpr uint32_t nHQ  = 32u;
        constexpr uint32_t nHKV = 8u;
        constexpr uint32_t D    = 64u;
        constexpr uint32_t nKV  = 48u;
        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::F16, KvDtype::F16, 0xDF12u);

        for (uint32_t T : {16u, 25u}) {
            std::vector<uint16_t> h_q(T * nHQ * D), h_gate(T * nHQ * D);
            for (auto& x : h_q)    x = f32_to_f16(rand_f32(rng, 1.0f));
            for (auto& x : h_gate) x = f32_to_f16(rand_f32(rng, 2.0f));
            auto d_q    = upload_vec(dev_id, h_q);
            auto d_gate = upload_vec(dev_id, h_gate);
            auto d_out  = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();

            PagedAttentionParams p{};
            p.q_f16           = d_q.data();
            p.k_pool          = fx.d_k_pool.data();
            p.v_pool          = fx.d_v_pool.data();
            p.gate_f16_opt    = d_gate.data();
            p.out_f32         = d_out.as<float>();
            p.block_table_dev = fx.d_bt.as<int32_t>();
            p.T               = T;
            p.n_head_q        = nHQ;
            p.n_head_kv       = nHKV;
            p.head_dim        = D;
            p.n_kv            = nKV;
            p.q_pos_base      = 0u;
            p.causal          = false;
            p.k_dtype         = KvDtype::F16;
            p.v_dtype         = KvDtype::F16;

            REQUIRE(launch_paged_attention(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<float> ref(T * nHQ * D, 0.0f);
            REQUIRE(cpu_reference_paged_attention(
                h_q, fx.h_k_pool, fx.h_v_pool, h_gate, fx.block_table, {},
                T, nHQ, nHKV, D, nKV, 0u, 0u, 0u, 0.0f, false, KvDtype::F16, KvDtype::F16, ref).ok());
            CHECK(max_abs_diff_f32(download_vec<float>(d_out, T * nHQ * D), ref) < 1e-3f);
        }
    }

    // D) DFS 15-node padded T=16 tree mask via StepParams (slot 15 is padded dummy with mask=0 -> zero NaN!)
    {
        constexpr uint32_t T        = 16u;
        constexpr uint32_t nHQ      = 8u;
        constexpr uint32_t nHKV     = 2u;
        constexpr uint32_t D        = 128u;
        constexpr uint32_t nPrefix  = 37u;
        constexpr uint32_t nKV      = nPrefix + T;

        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::Q6, KvDtype::Q5, 0xDF50u);
        std::vector<uint16_t> h_q(T * nHQ * D);
        for (auto& x : h_q) x = f32_to_f16(rand_f32(rng, 1.0f));
        auto d_q   = upload_vec(dev_id, h_q);
        auto d_out = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();

        // Build 15-node DFS tree parent array + ancestor bitmasks; node 15 is padded dummy (mask=0)
        const std::vector<int32_t> parents = {-1, 0, 1, 2, 3, 2, 5, 1, 7, 8, 0, 10, 11, 10, 13, -2};
        std::vector<uint32_t> tmask(T, 0u);
        for (uint32_t i = 0u; i < 15u; ++i) {
            int32_t cur = static_cast<int32_t>(i);
            while (cur >= 0) {
                tmask[i] |= (1u << static_cast<uint32_t>(cur));
                cur = parents[static_cast<size_t>(cur)];
            }
        }
        tmask[15] = 0u; // Padded dummy slot!
        auto d_tmask = upload_vec(dev_id, tmask);

        auto sp = StepParamsBuffer::create(dev_id, true).value();
        sp.host_ptr()->n_kv               = nKV;
        sp.host_ptr()->pos                = nPrefix;
        sp.host_ptr()->kv_block_table_dev = fx.d_bt.as<int32_t>();
        sp.host_ptr()->tree_mask_dev      = d_tmask.as<uint32_t>();
        REQUIRE(sp.upload_async(stream).ok());

        PagedAttentionParams p{};
        p.q_f16           = d_q.data();
        p.k_pool          = fx.d_k_pool.data();
        p.v_pool          = fx.d_v_pool.data();
        p.out_f32         = d_out.as<float>();
        p.step_params_dev = sp.device_ptr();
        p.T               = T;
        p.n_head_q        = nHQ;
        p.n_head_kv       = nHKV;
        p.head_dim        = D;
        p.causal          = true;
        p.k_dtype         = KvDtype::Q6;
        p.v_dtype         = KvDtype::Q5;

        REQUIRE(launch_paged_attention(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref(T * nHQ * D, 0.0f);
        REQUIRE(cpu_reference_paged_attention(
            h_q, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, tmask,
            T, nHQ, nHKV, D, nKV, nPrefix, 0u, 0u, 0.0f, true, KvDtype::Q6, KvDtype::Q5, ref).ok());

        const auto gpu_out = download_vec<float>(d_out, T * nHQ * D);
        CHECK(max_abs_diff_f32(gpu_out, ref) < 1e-3f);
    }
}

// ---------------------------------------------------------------------------
// 5. k_kv_compact_tail Across Block-Boundary Crossings (Bit-Exact!)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: k_kv_compact_tail crosses BLOCK_SIZE=16 boundaries bit-exactly for multiple (K_T, V_T) pairs") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t nHKV     = 4u;
    constexpr uint32_t D        = 128u;
    constexpr uint32_t baseSlot = 13u;
    constexpr uint32_t nKV      = baseSlot + 16u; // Spans logical blocks 0 (13..15) and 1 (16..28)
    const std::vector<int32_t> accepted_slots = {0, 4, 9, 14}; // 13->13, 17(blk1)->14(blk0), 22(blk1)->15(blk0), 27(blk1)->16(blk1)

    auto d_acc = upload_vec(dev_id, accepted_slots);

    const std::array<std::pair<KvDtype, KvDtype>, 4> pairs = {{
        {KvDtype::F16, KvDtype::F16},
        {KvDtype::Fp8, KvDtype::Q8},
        {KvDtype::Q6,  KvDtype::Q5},
        {KvDtype::Q4,  KvDtype::Q4},
    }};

    for (size_t i = 0; i < pairs.size(); ++i) {
        const KvDtype kt = pairs[i].first;
        const KvDtype vt = pairs[i].second;
        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, kt, vt, 0xC000u + static_cast<uint32_t>(i));

        // CPU reference compaction
        REQUIRE(cpu_reference_kv_compact_tail(
            fx.h_k_pool, fx.h_v_pool, fx.block_table, accepted_slots, baseSlot, nHKV, D, 0u, kt, vt).ok());

        // GPU single-launch compaction
        KvCompactTailParams p{};
        p.k_pool             = fx.d_k_pool.data();
        p.v_pool             = fx.d_v_pool.data();
        p.block_table_dev    = fx.d_bt.as<int32_t>();
        p.accepted_slots_dev = d_acc.as<int32_t>();
        p.base_slot          = baseSlot;
        p.accepted_count     = static_cast<uint32_t>(accepted_slots.size());
        p.n_head_kv          = nHKV;
        p.head_dim           = D;
        p.k_dtype            = kt;
        p.v_dtype            = vt;

        REQUIRE(launch_kv_compact_tail(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        const auto gpu_k = download_vec<uint8_t>(fx.d_k_pool, fx.h_k_pool.size());
        const auto gpu_v = download_vec<uint8_t>(fx.d_v_pool, fx.h_v_pool.size());
        CHECK(std::memcmp(gpu_k.data(), fx.h_k_pool.data(), fx.h_k_pool.size()) == 0);
        CHECK(std::memcmp(gpu_v.data(), fx.h_v_pool.data(), fx.h_v_pool.size()) == 0);
    }
}

// ---------------------------------------------------------------------------
// 6. k_tp_add_peer, k_apply_grammar_bitmask, k_tp_vtopk (V=202048, 1/2/4 Ranks) & k_gpu_dfs_reject_sample
// ---------------------------------------------------------------------------
TEST_CASE("GPU: tp_add_peer, grammar bitmask, split-row tp_vtopk (V=202048, 1/2/4 ranks), and CoherentMailbox DFS sampler") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    uint32_t rng = 0x778899AAu;

    // A) tp_add_peer: N=2 fast direct FP16 with post_norm + residual, AND N=4 pointer-table FP32
    {
        constexpr uint32_t T = 8u;
        constexpr uint32_t H = 2048u;
        std::vector<uint16_t> h0(T * H), h1(T * H);
        std::vector<float>    res(T * H), pw(H);
        for (size_t i = 0; i < T * H; ++i) {
            h0[i]  = f32_to_f16(rand_f32(rng, 2.0f));
            h1[i]  = f32_to_f16(rand_f32(rng, 2.0f));
            res[i] = rand_f32(rng, 3.0f);
        }
        for (float& w : pw) w = 0.8f + rand_f32(rng, 0.4f);

        auto d_h0  = upload_vec(dev_id, h0);
        auto d_h1  = upload_vec(dev_id, h1);
        auto d_res = upload_vec(dev_id, res);
        auto d_pw  = upload_vec(dev_id, pw);
        auto d_o16 = HipDeviceBuffer::allocate(T * H * sizeof(uint16_t), dev_id).value();

        TpAddPeerParams p{};
        p.local_partial_dev = d_h0.data();
        p.peer_partial_dev  = d_h1.data();
        p.post_norm_w_f32   = d_pw.as<float>();
        p.residual_f32      = d_res.as<float>();
        p.out_f16           = d_o16.data();
        p.world_size        = 2u;
        p.T                 = T;
        p.H                 = H;
        p.rms_eps           = 1e-6f;
        p.inputs_are_fp16   = true;
        REQUIRE(launch_tp_add_peer(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float>    ref_res = res;
        std::vector<uint16_t> ref_o16(T * H);
        const std::array<const uint16_t*, 2> ptrs = {h0.data(), h1.data()};
        cpu_reference_tp_add_peer({}, ptrs, pw, ref_res, {}, ref_o16, T, H, 1e-6f);
        CHECK(max_abs_diff_f32(download_vec<float>(d_res, T * H), ref_res) < 1e-4f);
        CHECK(max_abs_diff_f16(download_vec<uint16_t>(d_o16, T * H), ref_o16) < 4e-3f);

        // N=4 pointer table FP32 without post-norm
        std::array<std::vector<float>, 4> r_vecs;
        std::array<HipDeviceBuffer, 4>    r_bufs;
        std::vector<const void*>          h_ptrs(4u);
        std::array<const float*, 4>       ref_ptrs{};
        for (size_t r = 0; r < 4u; ++r) {
            r_vecs[r].resize(T * H);
            for (float& v : r_vecs[r]) v = rand_f32(rng, 1.5f);
            r_bufs[r]   = upload_vec(dev_id, r_vecs[r]);
            h_ptrs[r]   = r_bufs[r].data();
            ref_ptrs[r] = r_vecs[r].data();
        }
        auto d_ptrs = upload_vec(dev_id, h_ptrs);
        auto d_o32  = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id).value();

        TpAddPeerParams p4{};
        p4.peer_ptrs_dev   = d_ptrs.as<const void*>();
        p4.out_f32         = d_o32.as<float>();
        p4.world_size      = 4u;
        p4.T               = T;
        p4.H               = H;
        p4.inputs_are_fp16 = false;
        REQUIRE(launch_tp_add_peer(stream, p4).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref_o32(T * H, 0.0f);
        cpu_reference_tp_add_peer(ref_ptrs, {}, {}, {}, ref_o32, {}, T, H, 1e-6f);
        CHECK(max_abs_diff_f32(download_vec<float>(d_o32, T * H), ref_o32) < 1e-5f);
    }

    // B) Grammar bitmask (split-row offset + dynamic StepParams skip + degenerate all-zero mask)
    {
        constexpr uint32_t T          = 3u;
        constexpr uint32_t vocabTotal = 4096u;
        constexpr uint32_t vocabOff   = 2048u;
        constexpr uint32_t vocabLocal = 2048u;
        constexpr uint32_t words      = vocabTotal / 32u;

        std::vector<float> h_logits(T * vocabLocal);
        for (float& v : h_logits) v = rand_f32(rng, 8.0f);
        std::vector<uint32_t> h_mask(T * words, 0u);
        for (uint32_t w = 0u; w < words; ++w) {
            h_mask[0u * words + w] = 0x55AA33CCu; // Row 0: normal mask
            h_mask[1u * words + w] = 0x00000000u; // Row 1: degenerate all-zero mask -> preserved!
            h_mask[2u * words + w] = (w == 70u) ? 0x00000005u : 0u; // Row 2: sparse mask
        }

        auto d_logits = upload_vec(dev_id, h_logits);
        auto d_mask   = upload_vec(dev_id, h_mask);
        auto sp       = StepParamsBuffer::create(dev_id, true).value();

        // use_grammar_mask == 0 -> must not modify logits!
        sp.host_ptr()->use_grammar_mask = 0u;
        sp.host_ptr()->grammar_mask_dev = d_mask.as<uint32_t>();
        REQUIRE(sp.upload_async(stream).ok());

        GrammarBitmaskParams gp{};
        gp.logits_f32           = d_logits.as<float>();
        gp.step_params_dev      = sp.device_ptr();
        gp.T                    = T;
        gp.vocab_local          = vocabLocal;
        gp.vocab_offset         = vocabOff;
        gp.vocab_total          = vocabTotal;
        gp.bitmask_stride_words = words;
        REQUIRE(launch_apply_grammar_bitmask(stream, gp).ok());
        REQUIRE(stream.synchronize().ok());
        CHECK(std::memcmp(download_vec<float>(d_logits, T * vocabLocal).data(),
                          h_logits.data(), h_logits.size() * sizeof(float)) == 0);

        // use_grammar_mask == 1 -> matches CPU reference bit-for-bit!
        sp.host_ptr()->use_grammar_mask = 1u;
        REQUIRE(sp.upload_async(stream).ok());
        REQUIRE(launch_apply_grammar_bitmask(stream, gp).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref = h_logits;
        cpu_reference_apply_grammar_bitmask(ref, h_mask, T, vocabLocal, vocabOff, vocabTotal, words);
        const auto gpu = download_vec<float>(d_logits, T * vocabLocal);
        CHECK(std::memcmp(gpu.data(), ref.data(), ref.size() * sizeof(float)) == 0);
    }

    // C) Split-row tp_vtopk on V = 202048 (single-GPU + 2-rank & 4-rank merge + 10x bit-determinism)
    {
        constexpr uint32_t T = 4u;
        constexpr uint32_t V = 202048u; // Full Muse-Glimmer / Qwen4 vocab size!
        constexpr uint32_t K = 256u;

        std::vector<float> h_logits(static_cast<size_t>(T) * V);
        for (size_t i = 0; i < h_logits.size(); ++i) {
            h_logits[i] = rand_f32(rng, 10.0f);
        }
        // Inject exact ties across different rank shards to verify lowest-ID tie breaking!
        for (uint32_t t = 0u; t < T; ++t) {
            float* row = h_logits.data() + static_cast<size_t>(t) * V;
            row[17]      = 25.0f;
            row[50512]   = 25.0f;
            row[101024]  = 25.0f;
            row[199999]  = 25.0f;
            row[42]      = 26.5f + static_cast<float>(t);
            row[150000]  = -std::numeric_limits<float>::infinity();
        }

        // Exact CPU reference across full 202048 vocab
        std::vector<VTopKRow> cpu_ref(T);
        for (uint32_t t = 0u; t < T; ++t) {
            cpu_ref[t] = cpu_reference_vtopk_local_row(
                std::span<const float>(h_logits.data() + static_cast<size_t>(t) * V, V), 0u, K);
        }

        // C1) Single-GPU full V=202048 + 10x bit-determinism
        auto d_full = upload_vec(dev_id, h_logits);
        auto d_out1 = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
        const size_t sc1 = vtopk_local_required_scratch_bytes(T, V);
        auto d_sc1  = HipDeviceBuffer::allocate(sc1, dev_id).value();

        VTopKLocalParams vp1{};
        vp1.logits_f32    = d_full.as<float>();
        vp1.out_rows_dev  = d_out1.as<VTopKRow>();
        vp1.scratch       = d_sc1.data();
        vp1.scratch_bytes = sc1;
        vp1.T             = T;
        vp1.vocab_local   = V;
        vp1.vocab_offset  = 0u;
        vp1.k             = K;
        REQUIRE(launch_tp_vtopk_local(stream, vp1).ok());
        REQUIRE(stream.synchronize().ok());

        const auto gpu1 = download_vec<VTopKRow>(d_out1, T);
        for (uint32_t t = 0u; t < T; ++t) {
            CHECK(gpu1[t].k == K);
            CHECK(gpu1[t].max_logit == cpu_ref[t].max_logit);
            CHECK(gpu1[t].lse == doctest::Approx(cpu_ref[t].lse).epsilon(1e-4f));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(gpu1[t].ids[i] == cpu_ref[t].ids[i]);
                CHECK(gpu1[t].logits[i] == cpu_ref[t].logits[i]);
            }
        }

        // 10x back-to-back bit-determinism on V=202048
        for (int iter = 0; iter < 10; ++iter) {
            REQUIRE(launch_tp_vtopk_local(stream, vp1).ok());
            REQUIRE(stream.synchronize().ok());
            const auto run_i = download_vec<VTopKRow>(d_out1, T);
            CHECK(std::memcmp(gpu1.data(), run_i.data(), T * sizeof(VTopKRow)) == 0);
        }

        // C2) 2-rank & 4-rank split-row merge on V=202048
        for (uint32_t world : {2u, 4u}) {
            const uint32_t shard_v = V / world;
            REQUIRE(shard_v * world == V);
            std::vector<HipDeviceBuffer> shard_logits;
            std::vector<HipDeviceBuffer> shard_rows;
            std::vector<const VTopKRow*> row_ptrs(world);
            const size_t sc_shard = vtopk_local_required_scratch_bytes(T, shard_v);
            auto d_sc_shard = HipDeviceBuffer::allocate(std::max<size_t>(sc_shard, 256u), dev_id).value();

            for (uint32_t r = 0u; r < world; ++r) {
                std::vector<float> sbuf(static_cast<size_t>(T) * shard_v);
                for (uint32_t t = 0u; t < T; ++t) {
                    std::memcpy(
                        sbuf.data() + static_cast<size_t>(t) * shard_v,
                        h_logits.data() + static_cast<size_t>(t) * V + static_cast<size_t>(r) * shard_v,
                        shard_v * sizeof(float));
                }
                shard_logits.push_back(upload_vec(dev_id, sbuf));
                shard_rows.push_back(HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value());
                row_ptrs[r] = shard_rows.back().as<VTopKRow>();

                VTopKLocalParams lp{};
                lp.logits_f32    = shard_logits.back().as<float>();
                lp.out_rows_dev  = shard_rows.back().as<VTopKRow>();
                lp.scratch       = d_sc_shard.data();
                lp.scratch_bytes = sc_shard;
                lp.T             = T;
                lp.vocab_local   = shard_v;
                lp.vocab_offset  = r * shard_v;
                lp.k             = 128u;
                REQUIRE(launch_tp_vtopk_local(stream, lp).ok());
            }

            auto d_row_ptrs = upload_vec(dev_id, row_ptrs);
            auto d_merged   = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
            VTopKMergeRanksParams mp{};
            mp.rank_rows_dev = d_row_ptrs.as<const VTopKRow*>();
            mp.out_rows_dev  = d_merged.as<VTopKRow>();
            mp.world_size    = world;
            mp.T             = T;
            mp.k             = 128u;
            REQUIRE(launch_tp_vtopk_merge_ranks(stream, mp).ok());
            REQUIRE(stream.synchronize().ok());

            const auto gpu_merged = download_vec<VTopKRow>(d_merged, T);
            for (uint32_t t = 0u; t < T; ++t) {
                CHECK(gpu_merged[t].k == 128u);
                CHECK(gpu_merged[t].max_logit == cpu_ref[t].max_logit);
                CHECK(gpu_merged[t].lse == doctest::Approx(cpu_ref[t].lse).epsilon(1e-4f));
                for (uint32_t i = 0u; i < 128u; ++i) {
                    CHECK(gpu_merged[t].ids[i] == cpu_ref[t].ids[i]);
                    CHECK(gpu_merged[t].logits[i] == cpu_ref[t].logits[i]);
                }
            }
        }
    }

    // D) On-GPU DFS Rejection + Gumbel-Max Sampler via CoherentMailbox (ZERO hipStreamSynchronize!)
    {
        constexpr uint32_t T = 6u;
        auto make_row = [](std::initializer_list<std::pair<int32_t, float>> items) {
            VTopKRow r{};
            r.k = static_cast<uint32_t>(items.size());
            double m = -1e30;
            uint32_t idx = 0u;
            for (auto [id, l] : items) {
                r.ids[idx]    = id;
                r.logits[idx] = l;
                m             = std::max(m, static_cast<double>(l));
                ++idx;
            }
            double s = 0.0;
            for (uint32_t i = 0u; i < r.k; ++i) s += std::exp(static_cast<double>(r.logits[i]) - m);
            r.max_logit = static_cast<float>(m);
            r.sum_exp   = static_cast<float>(s);
            r.lse       = static_cast<float>(m + std::log(s));
            return r;
        };

        // DFS tree: 0 -> 1(100) -> 2(200) -> 3(300); 0 -> 4(400) -> 5(500)
        std::vector<VTopKRow> h_rows(T);
        h_rows[0] = make_row({{100, 6.0f}, {400, 5.5f}, {700, 3.0f}, {800, 2.0f}, {900, 1.0f}});
        h_rows[1] = make_row({{200, 7.0f}, {201, 4.0f}, {202, 2.0f}});
        h_rows[2] = make_row({{300, 7.0f}, {301, 7.0f}, {302, 1.0f}}); // Exact tie: 300 < 301 wins!
        h_rows[3] = make_row({{999, 8.0f}, {998, 2.0f}});
        h_rows[4] = make_row({{500, 6.5f}, {501, 4.0f}});
        h_rows[5] = make_row({{888, 9.0f}, {887, 3.0f}});

        const std::vector<int32_t> h_dtoks   = {0, 100, 200, 300, 400, 500};
        const std::vector<int32_t> h_parents = {-1, 0, 1, 2, 0, 4};
        const std::vector<float>   h_dprobs  = {1.0f, 0.5f, 0.5f, 0.5f, 0.4f, 0.5f};
        const std::vector<int32_t> h_hist    = {100, 100, 700};

        auto d_rows    = upload_vec(dev_id, h_rows);
        auto d_dtoks   = upload_vec(dev_id, h_dtoks);
        auto d_parents = upload_vec(dev_id, h_parents);
        auto d_dprobs  = upload_vec(dev_id, h_dprobs);
        auto d_hist    = upload_vec(dev_id, h_hist);
        auto mb        = CoherentMailboxBuffer::create().value();
        mb.reset_seq(0u);

        auto verify_case = [&](uint64_t seq, float temp, int32_t top_k, float top_p, float min_p,
                               float rep_pen, float pres_pen, float freq_pen,
                               uint64_t seed, uint64_t counter, bool use_hist) {
            DfsSampleParams sp{};
            sp.vtopk_dev          = d_rows.as<VTopKRow>();
            sp.draft_tokens_dev   = d_dtoks.as<int32_t>();
            sp.tree_parent_dev    = d_parents.as<int32_t>();
            sp.draft_probs_dev    = d_dprobs.as<float>();
            sp.history_tokens_dev = use_hist ? d_hist.as<int32_t>() : nullptr;
            sp.mailbox_dev        = mb.device_ptr();
            sp.step_seq           = seq;
            sp.T                  = T;
            sp.n_nodes            = T;
            sp.history_len        = use_hist ? static_cast<uint32_t>(h_hist.size()) : 0u;
            sp.temperature        = temp;
            sp.top_k              = top_k;
            sp.top_p              = top_p;
            sp.min_p              = min_p;
            sp.repeat_penalty     = rep_pen;
            sp.presence_penalty   = pres_pen;
            sp.frequency_penalty  = freq_pen;
            sp.rng_seed           = seed;
            sp.rng_counter        = counter;

            REQUIRE(launch_gpu_dfs_reject_sample(stream, sp).ok());
            // ZERO hipStreamSynchronize! CoherentMailbox lock-free wait with non-blocking WDDM flush!
            REQUIRE(mb.wait_for_seq(seq, std::chrono::milliseconds(5000), &stream).ok());

            CpuDfsSampleConfig cfg{};
            cfg.step_seq          = seq;
            cfg.n_nodes           = T;
            cfg.temperature       = temp;
            cfg.top_k             = top_k;
            cfg.top_p             = top_p;
            cfg.min_p             = min_p;
            cfg.repeat_penalty    = rep_pen;
            cfg.presence_penalty  = pres_pen;
            cfg.frequency_penalty = freq_pen;
            cfg.rng_seed          = seed;
            cfg.rng_counter       = counter;
            const auto ref = cpu_reference_dfs_reject_sample(
                h_rows, h_dtoks, h_parents, h_dprobs,
                use_hist ? std::span<const int32_t>(h_hist) : std::span<const int32_t>{}, cfg);

            const CoherentMailbox* got = mb.host_ptr();
            CHECK(got->completed_seq == ref.completed_seq);
            CHECK(got->accepted_count == ref.accepted_count);
            CHECK(got->next_anchor_id == ref.next_anchor_id);
            for (uint32_t i = 0u; i < ref.accepted_count; ++i) {
                CHECK(got->accepted_tokens[i] == ref.accepted_tokens[i]);
                CHECK(got->accepted_slots[i] == ref.accepted_slots[i]);
            }
        };

        // 1. Greedy primary spine acceptance (with tie-breaking 300 < 301) -> slots [0,1,2,3], tokens [100,200,300,999]
        verify_case(1u, 0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0ull, 0ull, false);
        CHECK(mb.host_ptr()->accepted_count == 4u);
        CHECK(mb.host_ptr()->accepted_tokens[3] == 999);

        // 2. Greedy side-branch acceptance via repeat/presence/frequency penalty on token 100 -> slots [0,4,5], tokens [400,500,888]
        verify_case(2u, 0.0f, 0, 1.0f, 0.0f, 1.8f, 0.4f, 0.2f, 0ull, 0ull, true);
        CHECK(mb.host_ptr()->accepted_count == 3u);
        CHECK(mb.host_ptr()->accepted_slots[1] == 4);
        CHECK(mb.host_ptr()->accepted_tokens[2] == 888);

        // 3. Stochastic exact-LSE (temp=1.0) across multiple Philox counters
        for (uint64_t ctr = 0u; ctr < 6u; ++ctr) {
            verify_case(3u + ctr, 1.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0xCAFEBABEull, ctr, false);
        }

        // 4. Stochastic with temperature + top_k + top_p + min_p + penalties across multiple Philox counters
        for (uint64_t ctr = 0u; ctr < 6u; ++ctr) {
            verify_case(10u + ctr, 0.85f, 4, 0.92f, 0.05f, 1.25f, 0.2f, 0.1f, 0x1337C0DEull, ctr, true);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Full Fused Chain HIP Graph vs. --no-graphs Bit-Exact Equivalence (20x Mutated StepParams Replays)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: HIP Graph vs --no-graphs bit-exact equivalence (memcmp == 0) across 20x mutated StepParams replays") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t T         = 4u;
    constexpr uint32_t H         = 512u;
    constexpr uint32_t nHQ       = 4u;
    constexpr uint32_t nHKV      = 2u;
    constexpr uint32_t D         = 128u;
    constexpr uint32_t V         = 4096u;
    constexpr uint32_t kMaxBlks  = 16u;
    constexpr uint32_t kReplays  = 20u;

    uint32_t rng = 0x99AABBCCu;

    // Static inputs shared identically by Graph run and Direct (--no-graphs) run
    std::vector<float>    h_res0(T * H), h_delta(T * H), h_pw(H), h_prew(H), h_qnw(D), h_knw(D), h_logits0(T * V);
    std::vector<uint16_t> h_q(T * nHQ * D), h_k(T * nHKV * D), h_v(T * nHKV * D), h_gate(T * nHQ * D);
    for (float& v : h_res0)    v = rand_f32(rng, 1.5f);
    for (float& v : h_delta)   v = rand_f32(rng, 1.0f);
    for (float& v : h_pw)      v = 0.9f + rand_f32(rng, 0.2f);
    for (float& v : h_prew)    v = 0.9f + rand_f32(rng, 0.2f);
    for (float& v : h_qnw)     v = 1.0f + rand_f32(rng, 0.2f);
    for (float& v : h_knw)     v = 1.0f + rand_f32(rng, 0.2f);
    for (float& v : h_logits0) v = rand_f32(rng, 8.0f);
    for (auto& x : h_q)        x = f32_to_f16(rand_f32(rng, 1.0f));
    for (auto& x : h_k)        x = f32_to_f16(rand_f32(rng, 1.0f));
    for (auto& x : h_v)        x = f32_to_f16(rand_f32(rng, 1.0f));
    for (auto& x : h_gate)     x = f32_to_f16(rand_f32(rng, 1.5f));

    const std::vector<int32_t> bt      = make_shuffled_block_table(kMaxBlks, 0xFACEu);
    const std::vector<int32_t> parents = {-1, 0, 1, 0};
    const std::vector<int32_t> dtoks   = {0, 10, 20, 30};
    const std::vector<uint32_t> tmask  = {0b0001u, 0b0011u, 0b0111u, 0b1001u};
    std::vector<uint32_t> gmask(V / 32u, 0x55555555u);
    gmask[0] |= (1u << 10u) | (1u << 20u) | (1u << 30u);

    const size_t k_pool_bytes = static_cast<size_t>(kv_block_bytes(KvDtype::Q8, nHKV, D) * kMaxBlks);
    const size_t v_pool_bytes = static_cast<size_t>(kv_block_bytes(KvDtype::Q4, nHKV, D) * kMaxBlks);
    const size_t attn_sc_b    = paged_attention_required_scratch_bytes(T, nHQ, D, kMaxBlks * kKvBlockSize, 4u);

    auto run_sequence = [&](bool use_graphs) {
        struct StepSnapshot {
            std::vector<float>    res;
            std::vector<float>    tap;
            std::vector<float>    attn;
            std::vector<VTopKRow> vtopk;
            CoherentMailbox       mb;
        };

        auto d_res     = upload_vec(dev_id, h_res0);
        auto d_delta   = upload_vec(dev_id, h_delta);
        auto d_pw      = upload_vec(dev_id, h_pw);
        auto d_prew    = upload_vec(dev_id, h_prew);
        auto d_tap     = upload_vec(dev_id, std::vector<float>(T * H, 0.0f));
        auto d_norm16  = HipDeviceBuffer::allocate(T * H * sizeof(uint16_t), dev_id).value();
        auto d_q       = upload_vec(dev_id, h_q);
        auto d_k       = upload_vec(dev_id, h_k);
        auto d_v       = upload_vec(dev_id, h_v);
        auto d_q_rot   = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(uint16_t), dev_id).value();
        auto d_gate    = upload_vec(dev_id, h_gate);
        auto d_qnw     = upload_vec(dev_id, h_qnw);
        auto d_knw     = upload_vec(dev_id, h_knw);
        auto d_k_pool  = upload_vec(dev_id, std::vector<uint8_t>(k_pool_bytes, 0u));
        auto d_v_pool  = upload_vec(dev_id, std::vector<uint8_t>(v_pool_bytes, 0u));
        auto d_attn    = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();
        auto d_attn_sc = HipDeviceBuffer::allocate(attn_sc_b, dev_id).value();
        auto d_logits  = upload_vec(dev_id, h_logits0);
        auto d_vtopk   = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
        auto d_bt      = upload_vec(dev_id, bt);
        auto d_parents = upload_vec(dev_id, parents);
        auto d_dtoks   = upload_vec(dev_id, dtoks);
        auto d_tmask   = upload_vec(dev_id, tmask);
        auto d_gmask   = upload_vec(dev_id, gmask);

        auto sp = StepParamsBuffer::create(dev_id, true).value();
        auto mb = CoherentMailboxBuffer::create().value();
        mb.reset_seq(0u);

        GraphCache cache(use_graphs);
        const GraphKey key{1u, T, 0u};

        auto record_chain = [&](HipStream& s) -> Status {
            MTurnParams mp{};
            mp.residual_f32    = d_res.as<float>();
            mp.delta_f32       = d_delta.as<float>();
            mp.post_norm_w_f32 = d_pw.as<float>();
            mp.tap_out_f32     = d_tap.as<float>();
            mp.pre_norm_w_f32  = d_prew.as<float>();
            mp.norm_out_f16    = d_norm16.data();
            mp.step_params_dev = sp.device_ptr();
            mp.T               = T;
            mp.H               = H;
            if (auto st = launch_m_turn(s, mp); !st.ok()) return st;

            QkvPrepParams qp{};
            qp.q_in_f16        = d_q.data();
            qp.k_in_f16        = d_k.data();
            qp.v_in_f16        = d_v.data();
            qp.q_out_f16       = d_q_rot.data();
            qp.k_pool          = d_k_pool.data();
            qp.v_pool          = d_v_pool.data();
            qp.q_norm_w_f32    = d_qnw.as<float>();
            qp.k_norm_w_f32    = d_knw.as<float>();
            qp.step_params_dev = sp.device_ptr();
            qp.T               = T;
            qp.n_head_q        = nHQ;
            qp.n_head_kv       = nHKV;
            qp.head_dim        = D;
            qp.k_dtype         = KvDtype::Q8;
            qp.v_dtype         = KvDtype::Q4;
            if (auto st = launch_qkv_prep(s, qp); !st.ok()) return st;

            PagedAttentionParams ap{};
            ap.q_f16               = d_q_rot.data();
            ap.k_pool              = d_k_pool.data();
            ap.v_pool              = d_v_pool.data();
            ap.gate_f16_opt        = d_gate.data();
            ap.out_f32             = d_attn.as<float>();
            ap.step_params_dev     = sp.device_ptr();
            ap.scratch             = d_attn_sc.data();
            ap.scratch_bytes       = attn_sc_b;
            ap.T                   = T;
            ap.n_head_q            = nHQ;
            ap.n_head_kv           = nHKV;
            ap.head_dim            = D;
            ap.max_n_kv_hint       = kMaxBlks * kKvBlockSize;
            ap.num_splits_override = 4u;
            ap.causal              = true;
            ap.k_dtype             = KvDtype::Q8;
            ap.v_dtype             = KvDtype::Q4;
            if (auto st = launch_paged_attention(s, ap); !st.ok()) return st;

            GrammarBitmaskParams gmp{};
            gmp.logits_f32      = d_logits.as<float>();
            gmp.step_params_dev = sp.device_ptr();
            gmp.T               = T;
            gmp.vocab_local     = V;
            gmp.vocab_offset    = 0u;
            gmp.vocab_total     = V;
            if (auto st = launch_apply_grammar_bitmask(s, gmp); !st.ok()) return st;

            VTopKLocalParams vp{};
            vp.logits_f32   = d_logits.as<float>();
            vp.out_rows_dev = d_vtopk.as<VTopKRow>();
            vp.T            = T;
            vp.vocab_local  = V;
            vp.vocab_offset = 0u;
            vp.k            = 128u;
            if (auto st = launch_tp_vtopk_local(s, vp); !st.ok()) return st;

            DfsSampleParams dsp{};
            dsp.vtopk_dev       = d_vtopk.as<VTopKRow>();
            dsp.step_params_dev = sp.device_ptr();
            dsp.T               = T;
            dsp.n_nodes         = T;
            return launch_gpu_dfs_reject_sample(s, dsp);
        };

        std::vector<StepSnapshot> snaps;
        snaps.reserve(kReplays);

        for (uint32_t step = 0u; step < kReplays; ++step) {
            // Reset logits each step before grammar toggle test
            REQUIRE(d_logits.copy_from_host_async(h_logits0.data(), h_logits0.size() * sizeof(float), stream).ok());

            StepParams* hp         = sp.host_ptr();
            hp->step_seq           = step + 1ull;
            hp->pos                = step * T;
            hp->n_kv               = (step + 1u) * T;
            hp->n_tokens           = T;
            hp->capture_taps       = (step & 1u);
            hp->use_grammar_mask   = ((step % 3u) == 0u) ? 1u : 0u;
            hp->temperature        = ((step & 1u) == 0u) ? 0.0f : 0.8f;
            hp->top_k              = 32;
            hp->top_p              = 0.9f;
            hp->min_p              = 0.05f;
            hp->rng_seed           = 0xABCDEF01ull;
            hp->rng_counter        = step;
            hp->draft_n_nodes      = T;
            hp->kv_block_table_dev = d_bt.as<int32_t>();
            hp->kv_write_slots_dev = nullptr;
            hp->active_tokens_dev  = d_dtoks.as<int32_t>();
            hp->tree_parent_dev    = d_parents.as<int32_t>();
            hp->tree_mask_dev      = d_tmask.as<uint32_t>();
            hp->grammar_mask_dev   = d_gmask.as<uint32_t>();
            hp->mailbox_dev        = mb.device_ptr();
            REQUIRE(sp.upload_async(stream).ok());

            REQUIRE(cache.execute_or_capture(key, stream, record_chain).ok());
            REQUIRE(mb.wait_for_seq(step + 1ull, std::chrono::milliseconds(5000), &stream).ok());
            REQUIRE(stream.synchronize().ok());

            StepSnapshot snap{};
            snap.res   = download_vec<float>(d_res, T * H);
            snap.tap   = download_vec<float>(d_tap, T * H);
            snap.attn  = download_vec<float>(d_attn, T * nHQ * D);
            snap.vtopk = download_vec<VTopKRow>(d_vtopk, T);
            snap.mb    = *mb.host_ptr();
            snaps.push_back(std::move(snap));
        }

        if (use_graphs) {
            CHECK(cache.stats().captures == 1u);
            CHECK(cache.stats().hits == kReplays - 1u);
        } else {
            CHECK(cache.stats().captures == 0u);
            CHECK(cache.stats().direct_launches == kReplays);
        }
        return snaps;
    };

    const auto graph_snaps  = run_sequence(/*use_graphs=*/true);
    const auto direct_snaps = run_sequence(/*use_graphs=*/false);
    REQUIRE(graph_snaps.size() == kReplays);
    REQUIRE(direct_snaps.size() == kReplays);

    for (uint32_t step = 0u; step < kReplays; ++step) {
        CHECK_MESSAGE(
            std::memcmp(graph_snaps[step].res.data(), direct_snaps[step].res.data(),
                        graph_snaps[step].res.size() * sizeof(float)) == 0,
            "res mismatch at replay " << step);
        CHECK_MESSAGE(
            std::memcmp(graph_snaps[step].tap.data(), direct_snaps[step].tap.data(),
                        graph_snaps[step].tap.size() * sizeof(float)) == 0,
            "tap mismatch at replay " << step);
        CHECK_MESSAGE(
            std::memcmp(graph_snaps[step].attn.data(), direct_snaps[step].attn.data(),
                        graph_snaps[step].attn.size() * sizeof(float)) == 0,
            "attn mismatch at replay " << step);
        CHECK_MESSAGE(
            std::memcmp(graph_snaps[step].vtopk.data(), direct_snaps[step].vtopk.data(),
                        graph_snaps[step].vtopk.size() * sizeof(VTopKRow)) == 0,
            "vtopk mismatch at replay " << step);
        CHECK_MESSAGE(
            std::memcmp(&graph_snaps[step].mb, &direct_snaps[step].mb, sizeof(CoherentMailbox)) == 0,
            "CoherentMailbox mismatch at replay " << step);
    }
}

// ---------------------------------------------------------------------------
// Regression M6: TP=2 FP16 peer-exchange symmetry in k_m_turn (bit-identical Rank 0 vs Rank 1)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: k_m_turn TP=2 FP16 peer exchange is bit-identical across Rank 0 and Rank 1 (M6)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    // Test both fast LDS vectorized path (H=6656, H%4==0) and scalar fallback path (H=257)
    for (const uint32_t H : {6656u, 257u}) {
        const uint32_t T = 16u;
        const size_t   N = static_cast<size_t>(T) * H;

        uint32_t rng = 0x51A7BEEFu ^ H;
        std::vector<float>    h_res_init(N);
        std::vector<float>    h_d0(N);
        std::vector<float>    h_d1(N);
        std::vector<uint16_t> h_d0_f16(N);
        std::vector<uint16_t> h_d1_f16(N);
        std::vector<float>    h_post_w(H);
        std::vector<float>    h_pre_w(H);

        for (size_t i = 0; i < N; ++i) {
            // Deliberately non-FP16-representable FP32 values to expose any asymmetric rounding
            h_res_init[i] = rand_f32(rng, 4.0f) + 0.000137f;
            h_d0[i]       = rand_f32(rng, 5.0f) + 0.000319f;
            h_d1[i]       = rand_f32(rng, 5.0f) - 0.000271f;
            h_d0_f16[i]   = f32_to_f16(h_d0[i]);
            h_d1_f16[i]   = f32_to_f16(h_d1[i]);
        }
        for (uint32_t h = 0; h < H; ++h) {
            h_post_w[h] = 0.8f + 0.4f * (static_cast<float>(h % 17u) / 16.0f);
            h_pre_w[h]  = 0.9f + 0.2f * (static_cast<float>(h % 13u) / 12.0f);
        }

        auto d_res0   = upload_vec(dev_id, h_res_init);
        auto d_res1   = upload_vec(dev_id, h_res_init);
        auto d_d0     = upload_vec(dev_id, h_d0);
        auto d_d1     = upload_vec(dev_id, h_d1);
        auto d_d0_f16 = upload_vec(dev_id, h_d0_f16);
        auto d_d1_f16 = upload_vec(dev_id, h_d1_f16);
        auto d_post_w = upload_vec(dev_id, h_post_w);
        auto d_pre_w  = upload_vec(dev_id, h_pre_w);
        auto d_norm0  = HipDeviceBuffer::allocate(N * sizeof(uint16_t), dev_id).value();
        auto d_norm1  = HipDeviceBuffer::allocate(N * sizeof(uint16_t), dev_id).value();

        // Test both with post_norm_w_f32 (Muse path) and without post_norm_w_f32
        for (const bool with_post_norm : {true, false}) {
            REQUIRE(d_res0.copy_from_host(h_res_init.data(), N * sizeof(float)).ok());
            REQUIRE(d_res1.copy_from_host(h_res_init.data(), N * sizeof(float)).ok());

            MTurnParams p0{};
            p0.residual_f32     = d_res0.as<float>();
            p0.delta_f32        = d_d0.as<float>();
            p0.delta_peer_f16   = d_d1_f16.data();
            p0.post_norm_w_f32  = with_post_norm ? d_post_w.as<float>() : nullptr;
            p0.pre_norm_w_f32   = d_pre_w.as<float>();
            p0.norm_out_f16     = d_norm0.data();
            p0.T                = T;
            p0.H                = H;
            p0.rms_eps          = 1e-5f;
            p0.peer_first_order = false; // Rank 0: fp16(r0) + fp16(r1)

            MTurnParams p1      = p0;
            p1.residual_f32     = d_res1.as<float>();
            p1.delta_f32        = d_d1.as<float>();
            p1.delta_peer_f16   = d_d0_f16.data();
            p1.norm_out_f16     = d_norm1.data();
            p1.peer_first_order = true;  // Rank 1: fp16(r0) + fp16(r1)

            REQUIRE(launch_m_turn(stream, p0).ok());
            REQUIRE(launch_m_turn(stream, p1).ok());
            REQUIRE(stream.synchronize().ok());

            const auto out_res0  = download_vec<float>(d_res0, N);
            const auto out_res1  = download_vec<float>(d_res1, N);
            const auto out_norm0 = download_vec<uint16_t>(d_norm0, N);
            const auto out_norm1 = download_vec<uint16_t>(d_norm1, N);

            CHECK_MESSAGE(
                std::memcmp(out_res0.data(), out_res1.data(), N * sizeof(float)) == 0,
                "Rank 0 vs Rank 1 residual diverged for H=" << H << " post_norm=" << with_post_norm);
            CHECK_MESSAGE(
                std::memcmp(out_norm0.data(), out_norm1.data(), N * sizeof(uint16_t)) == 0,
                "Rank 0 vs Rank 1 norm_out_f16 diverged for H=" << H << " post_norm=" << with_post_norm);
        }
    }
}

TEST_CASE("GPU: k_kv_compact_tail_batched compacts multi-layer Full+SWA pools in one launch matching CPU reference") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t kNumLayers = 4u;
    constexpr uint32_t kHeadKv    = 2u;
    constexpr uint32_t kHeadDim   = 128u;
    constexpr uint32_t kBaseSlot  = 14u; // Spans BLOCK_SIZE=16 boundary!
    constexpr uint32_t kNKv       = kBaseSlot + 16u;
    constexpr uint32_t kSwaRing   = 2u;

    const std::vector<int32_t> accepted_slots = {0, 3, 5, 8, 12};
    auto d_acc = upload_vec(dev_id, accepted_slots);

    std::vector<PagedKvFixture>     fixtures;
    std::vector<KvCompactLayerDesc> h_descs(kNumLayers);
    fixtures.reserve(kNumLayers);

    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const bool is_swa = (l % 2u == 1u);
        fixtures.push_back(build_paged_kv_fixture(
            dev_id, kNKv, kHeadKv, kHeadDim, KvDtype::F16, KvDtype::F16, 0xD100u + l));
        auto& fx = fixtures.back();

        h_descs[l].k_pool          = fx.d_k_pool.data();
        h_descs[l].v_pool          = fx.d_v_pool.data();
        h_descs[l].block_table_dev = fx.d_bt.as<const int32_t>();
        h_descs[l].swa_ring_blocks = is_swa ? kSwaRing : 0u;

        REQUIRE(cpu_reference_kv_compact_tail(
                    fx.h_k_pool, fx.h_v_pool, fx.block_table,
                    accepted_slots, kBaseSlot, kHeadKv, kHeadDim,
                    is_swa ? kSwaRing : 0u, KvDtype::F16, KvDtype::F16)
                    .ok());
    }

    auto d_descs = upload_vec(dev_id, h_descs);

    KvCompactTailBatchedParams p{};
    p.layers_dev         = d_descs.as<const KvCompactLayerDesc>();
    p.accepted_slots_dev = d_acc.as<const int32_t>();
    p.n_layers           = kNumLayers;
    p.base_slot          = kBaseSlot;
    p.accepted_count     = static_cast<uint32_t>(accepted_slots.size());
    p.n_head_kv          = kHeadKv;
    p.head_dim           = kHeadDim;
    p.k_dtype            = KvDtype::F16;
    p.v_dtype            = KvDtype::F16;
    REQUIRE(launch_kv_compact_tail_batched(stream, p).ok());
    REQUIRE(stream.synchronize().ok());

    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const auto& fx    = fixtures[l];
        const auto  got_k = download_vec<uint8_t>(fx.d_k_pool, fx.h_k_pool.size());
        const auto  got_v = download_vec<uint8_t>(fx.d_v_pool, fx.h_v_pool.size());
        CHECK(std::memcmp(got_k.data(), fx.h_k_pool.data(), fx.h_k_pool.size()) == 0);
        CHECK(std::memcmp(got_v.data(), fx.h_v_pool.data(), fx.h_v_pool.size()) == 0);
    }

    // No-op & error branches
    KvCompactTailBatchedParams noop_p = p;
    noop_p.accepted_count = 0u;
    CHECK(launch_kv_compact_tail_batched(stream, noop_p).ok());
    KvCompactTailBatchedParams bad_p = p;
    bad_p.layers_dev = nullptr;
    CHECK_FALSE(launch_kv_compact_tail_batched(stream, bad_p).ok());
}

TEST_CASE("GPU: gated k_paged_fa2_prefill_wmma_128x32 is bit-exact deterministic across repeated launches (GFX11 TRANS hazard regression)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t T    = 512u; // Exercises BM=128, BN=32 WMMA prefill kernel (4 T-tiles x 16 heads = 64 WGs)
    constexpr uint32_t nHQ  = 16u;
    constexpr uint32_t nHKV = 2u;
    constexpr uint32_t D    = 128u;
    constexpr uint32_t nKV  = T;

    uint32_t rng = 0xFA212832u;
    auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::F16, KvDtype::F16, 0xFA20u);

    const size_t n_elems = static_cast<size_t>(T) * nHQ * D;
    std::vector<uint16_t> h_q(n_elems);
    std::vector<uint16_t> h_gate(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        h_q[i]    = f32_to_f16(rand_f32(rng, 1.5f));
        // Realistic negative-skewed gate logits [-6.0, +2.0] that heavily exercise sigmoid(gate) in the epilogue
        h_gate[i] = f32_to_f16(-2.0f + rand_f32(rng, 4.0f));
    }

    auto d_q    = upload_vec(dev_id, h_q);
    auto d_gate = upload_vec(dev_id, h_gate);
    auto d_out  = HipDeviceBuffer::allocate(n_elems * sizeof(uint16_t), dev_id).value();

    PagedAttentionParams p{};
    p.q_f16           = d_q.data();
    p.k_pool          = fx.d_k_pool.data();
    p.v_pool          = fx.d_v_pool.data();
    p.gate_f16_opt    = d_gate.data();
    p.out_f16         = d_out.data();
    p.block_table_dev = fx.d_bt.as<int32_t>();
    p.T               = T;
    p.n_head_q        = nHQ;
    p.n_head_kv       = nHKV;
    p.head_dim        = D;
    p.n_kv            = nKV;
    p.q_pos_base      = 0u;
    p.causal          = true;
    p.k_dtype         = KvDtype::F16;
    p.v_dtype         = KvDtype::F16;

    REQUIRE(launch_paged_attention(stream, p).ok());
    REQUIRE(stream.synchronize().ok());
    const auto baseline = download_vec<uint16_t>(d_out, n_elems);

    // 16 back-to-back launches must be 100% bit-identical (catches GFX11 VALUTransUseHazard corruption)
    for (int iter = 0; iter < 16; ++iter) {
        REQUIRE(launch_paged_attention(stream, p).ok());
        REQUIRE(stream.synchronize().ok());
        const auto cur = download_vec<uint16_t>(d_out, n_elems);
        REQUIRE_MESSAGE(
            std::memcmp(cur.data(), baseline.data(), n_elems * sizeof(uint16_t)) == 0,
            "Gated FA2 128x32 non-deterministic on iteration " << iter);
    }

    // Spot-check numerical accuracy of the last 8 tokens (longest causal prefix = 512 KV tokens) against CPU reference
    constexpr uint32_t kSpotT = 8u;
    constexpr uint32_t kSpot0 = T - kSpotT;
    std::vector<uint16_t> spot_q(
        h_q.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kSpot0) * nHQ * D), h_q.end());
    std::vector<uint16_t> spot_g(
        h_gate.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kSpot0) * nHQ * D), h_gate.end());
    std::vector<float> ref_spot(static_cast<size_t>(kSpotT) * nHQ * D, 0.0f);
    REQUIRE(cpu_reference_paged_attention(
                spot_q, fx.h_k_pool, fx.h_v_pool, spot_g, fx.block_table, {},
                kSpotT, nHQ, nHKV, D, nKV, kSpot0, 0u, 0u, 0.0f, true, KvDtype::F16, KvDtype::F16, ref_spot)
                .ok());
    std::vector<uint16_t> ref_spot_f16(ref_spot.size());
    for (size_t i = 0; i < ref_spot.size(); ++i) {
        ref_spot_f16[i] = f32_to_f16(ref_spot[i]);
    }
    std::vector<uint16_t> got_spot(
        baseline.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kSpot0) * nHQ * D), baseline.end());
    CHECK(max_abs_diff_f16(got_spot, ref_spot_f16) < 8e-3f);
}
