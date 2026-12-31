#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/blocks/attention_block.hpp"
#include "valinor/engine/blocks/dense_ffn_block.hpp"
#include "valinor/engine/hooks/lora_hook.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

using valinor::core::ErrorCode;
using valinor::core::GgufQuantType;
using valinor::core::IFileSystem;
using valinor::core::Result;
using valinor::core::Status;
using namespace valinor::engine;
using namespace valinor::engine::blocks;
using namespace valinor::engine::hooks;
using namespace valinor::engine::kernels;
using namespace valinor::engine::kv;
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

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return -1.0;
        }
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff_f32(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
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

class GpuTestMemFs final : public IFileSystem {
public:
    bool exists(const std::filesystem::path& path) const override {
        return files_.find(path.generic_string()) != files_.end();
    }
    bool is_regular_file(const std::filesystem::path& path) const override { return exists(path); }
    Result<uint64_t> file_size(const std::filesystem::path& path) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        return static_cast<uint64_t>(it->second.size());
    }
    Result<int64_t> mtime_ns(const std::filesystem::path& path) const override {
        if (!exists(path)) return Status::Error(ErrorCode::NotFound, "not found");
        return int64_t{1000};
    }
    Result<std::vector<uint8_t>> read_all(const std::filesystem::path& path) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        return it->second;
    }
    Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& path, uint64_t offset, size_t size) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        if (offset >= it->second.size()) return std::vector<uint8_t>{};
        const size_t take = std::min<size_t>(size, it->second.size() - static_cast<size_t>(offset));
        return std::vector<uint8_t>(
            it->second.begin() + static_cast<std::ptrdiff_t>(offset),
            it->second.begin() + static_cast<std::ptrdiff_t>(offset + take));
    }
    Status write_all(const std::filesystem::path& path, std::span<const uint8_t> data) const override {
        files_[path.generic_string()].assign(data.begin(), data.end());
        return Status::Ok();
    }
    Status create_directories(const std::filesystem::path&) const override { return Status::Ok(); }
    bool remove_file(const std::filesystem::path& path) const override {
        return files_.erase(path.generic_string()) > 0u;
    }

private:
    mutable std::unordered_map<std::string, std::vector<uint8_t>> files_;
};

struct RepackedF16Matrix {
    HipDeviceBuffer buf;
    WeightTensor    tensor{};
};

RepackedF16Matrix make_f16_weight(int dev_id, uint32_t rows, uint32_t cols, std::span<const float> row_major_f32) {
    REQUIRE(row_major_f32.size() == static_cast<size_t>(rows) * cols);
    std::vector<uint8_t> raw_f16(static_cast<size_t>(rows) * cols * 2u, 0u);
    for (size_t i = 0u; i < row_major_f32.size(); ++i) {
        const uint16_t h = f32_to_f16(row_major_f32[i]);
        std::memcpy(raw_f16.data() + i * 2u, &h, 2u);
    }
    const uint64_t rep_bytes = repacked_matrix_bytes(QuantId::F16, rows, cols);
    std::vector<uint8_t> repacked(static_cast<size_t>(rep_bytes), 0u);
    REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::F16, raw_f16, 0u, rows, cols, repacked).ok());

    auto dbuf = upload_vec(dev_id, repacked);
    WeightTensor wt = WeightTensor::make_repacked(dbuf.data(), rows, cols, QuantId::F16);
    wt.fp8_w_scale  = compute_tile32x256_fp8_w_scale(QuantId::F16, repacked, rows, cols);
    REQUIRE(wt.valid());
    return RepackedF16Matrix{std::move(dbuf), wt};
}

} // namespace

// ===========================================================================
// 1. GPU Elastic KV Down-Quantization (F16->Q6, F16->Q4, F16->Q8, Q8->Q4)
//    Both DualTierPool and InPlace modes verified against kv_dequantize_vec_cpu
// ===========================================================================
TEST_CASE("WP2.3 GPU: k_elastic_kv_downquant_k/v DualTierPool & InPlace accuracy across dtypes") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    const auto& stream = stream_res.value();

    constexpr uint32_t n_blocks  = 6u;
    constexpr uint32_t n_head_kv = 4u;
    constexpr uint32_t head_dim  = 128u;

    struct DtypePair {
        KvDtype near_k;
        KvDtype near_v;
        KvDtype far_k;
        KvDtype far_v;
        double  min_cos_k;
        double  min_cos_v;
    };
    const std::array<DtypePair, 4> cases = {{
        {KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, 0.998, 0.990},
        {KvDtype::F16, KvDtype::F16, KvDtype::Q8, KvDtype::Q6, 0.999, 0.998},
        {KvDtype::F16, KvDtype::F16, KvDtype::Q4, KvDtype::Q4, 0.990, 0.990},
        {KvDtype::Q8,  KvDtype::Q8,  KvDtype::Q4, KvDtype::Q4, 0.990, 0.990},
    }};

    uint32_t rng = 0x20261231u;
    for (const auto& c : cases) {
        const size_t near_k_hb = kv_head_block_bytes(c.near_k, head_dim);
        const size_t near_v_hb = kv_head_block_bytes(c.near_v, head_dim);
        const size_t far_k_hb  = kv_head_block_bytes(c.far_k, head_dim);
        const size_t far_v_hb  = kv_head_block_bytes(c.far_v, head_dim);
        const size_t near_k_bb = kv_block_bytes(c.near_k, n_head_kv, head_dim);
        const size_t near_v_bb = kv_block_bytes(c.near_v, n_head_kv, head_dim);
        const size_t far_k_bb  = kv_block_bytes(c.far_k, n_head_kv, head_dim);
        const size_t far_v_bb  = kv_block_bytes(c.far_v, n_head_kv, head_dim);

        std::vector<uint8_t> h_near_k(n_blocks * near_k_bb, 0u);
        std::vector<uint8_t> h_near_v(n_blocks * near_v_bb, 0u);
        std::vector<float>   orig_k(n_blocks * n_head_kv * kKvBlockSize * head_dim);
        std::vector<float>   orig_v(n_blocks * n_head_kv * kKvBlockSize * head_dim);

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            for (uint32_t h = 0u; h < n_head_kv; ++h) {
                for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                    const size_t base = ((static_cast<size_t>(b) * n_head_kv + h) * kKvBlockSize + t) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        orig_k[base + d] = rand_f32(rng, 2.5f);
                        orig_v[base + d] = rand_f32(rng, 2.0f);
                    }
                    REQUIRE(kv_quantize_vec_cpu(
                        c.near_k, n_head_kv, head_dim, b, h, t,
                        std::span<const float>(orig_k.data() + base, head_dim),
                        h_near_k).ok());
                    REQUIRE(kv_quantize_vec_cpu(
                        c.near_v, n_head_kv, head_dim, b, h, t,
                        std::span<const float>(orig_v.data() + base, head_dim),
                        h_near_v).ok());
                }
            }
        }

        // --- Mode A: DualTierPool (non-trivial src -> dst permutation) ---
        {
            const std::vector<ElasticBlockPair> pairs = {{0, 3}, {2, 0}, {5, 1}, {1, 2}};
            auto d_near_k = upload_vec(dev_id, h_near_k);
            auto d_near_v = upload_vec(dev_id, h_near_v);
            auto d_far_k  = HipDeviceBuffer::allocate(4u * far_k_bb, dev_id);
            auto d_far_v  = HipDeviceBuffer::allocate(4u * far_v_bb, dev_id);
            REQUIRE(d_far_k.ok());
            REQUIRE(d_far_v.ok());
            auto d_pairs = upload_vec(dev_id, pairs);

            ElasticKvDownquantParams dp{};
            dp.near_k_pool  = d_near_k.data();
            dp.near_v_pool  = d_near_v.data();
            dp.far_k_pool   = d_far_k.value().data();
            dp.far_v_pool   = d_far_v.value().data();
            dp.pairs_dev    = static_cast<const ElasticBlockPair*>(d_pairs.data());
            dp.num_pairs    = static_cast<uint32_t>(pairs.size());
            dp.n_head_kv    = n_head_kv;
            dp.head_dim     = head_dim;
            dp.near_k_dtype = c.near_k;
            dp.near_v_dtype = c.near_v;
            dp.far_k_dtype  = c.far_k;
            dp.far_v_dtype  = c.far_v;
            dp.in_place     = false;

            {
                HotLoopGuard guard;
                REQUIRE_MESSAGE(launch_elastic_kv_downquant(stream, dp).ok(), "dual-tier downquant failed");
                REQUIRE(stream.synchronize().ok());
                CHECK(guard.violation_count() == 0u);
            }

            const auto h_far_k = download_vec<uint8_t>(d_far_k.value(), 4u * far_k_bb);
            const auto h_far_v = download_vec<uint8_t>(d_far_v.value(), 4u * far_v_bb);

            std::vector<float> ref_k_all, got_k_all, ref_v_all, got_v_all;
            std::vector<float> dq(head_dim);
            for (const auto& pr : pairs) {
                for (uint32_t h = 0u; h < n_head_kv; ++h) {
                    for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                        const size_t base = ((static_cast<size_t>(pr.src_block) * n_head_kv + h) * kKvBlockSize + t) * head_dim;
                        REQUIRE(kv_dequantize_vec_cpu(
                            c.far_k, n_head_kv, head_dim, static_cast<uint32_t>(pr.dst_block), h, t,
                            h_far_k, dq).ok());
                        ref_k_all.insert(ref_k_all.end(), orig_k.begin() + static_cast<std::ptrdiff_t>(base), orig_k.begin() + static_cast<std::ptrdiff_t>(base + head_dim));
                        got_k_all.insert(got_k_all.end(), dq.begin(), dq.end());

                        REQUIRE(kv_dequantize_vec_cpu(
                            c.far_v, n_head_kv, head_dim, static_cast<uint32_t>(pr.dst_block), h, t,
                            h_far_v, dq).ok());
                        ref_v_all.insert(ref_v_all.end(), orig_v.begin() + static_cast<std::ptrdiff_t>(base), orig_v.begin() + static_cast<std::ptrdiff_t>(base + head_dim));
                        got_v_all.insert(got_v_all.end(), dq.begin(), dq.end());
                    }
                }
            }
            CHECK(cosine_similarity(ref_k_all, got_k_all) >= c.min_cos_k);
            CHECK(cosine_similarity(ref_v_all, got_v_all) >= c.min_cos_v);
        }

        // --- Mode B: InPlace (re-encodes directly inside near_k_pool / near_v_pool) ---
        {
            const std::vector<ElasticBlockPair> pairs = {{0, 0}, {3, 3}, {5, 5}};
            auto d_near_k = upload_vec(dev_id, h_near_k);
            auto d_near_v = upload_vec(dev_id, h_near_v);
            auto d_pairs  = upload_vec(dev_id, pairs);

            ElasticKvDownquantParams dp{};
            dp.near_k_pool  = d_near_k.data();
            dp.near_v_pool  = d_near_v.data();
            dp.far_k_pool   = d_near_k.data();
            dp.far_v_pool   = d_near_v.data();
            dp.pairs_dev    = static_cast<const ElasticBlockPair*>(d_pairs.data());
            dp.num_pairs    = static_cast<uint32_t>(pairs.size());
            dp.n_head_kv    = n_head_kv;
            dp.head_dim     = head_dim;
            dp.near_k_dtype = c.near_k;
            dp.near_v_dtype = c.near_v;
            dp.far_k_dtype  = c.far_k;
            dp.far_v_dtype  = c.far_v;
            dp.in_place     = true;

            REQUIRE(launch_elastic_kv_downquant(stream, dp).ok());
            REQUIRE(stream.synchronize().ok());

            const auto h_ip_k = download_vec<uint8_t>(d_near_k, n_blocks * near_k_bb);
            const auto h_ip_v = download_vec<uint8_t>(d_near_v, n_blocks * near_v_bb);

            std::vector<float> ref_k_all, got_k_all, ref_v_all, got_v_all;
            std::vector<float> dq(head_dim);
            for (const auto& pr : pairs) {
                for (uint32_t h = 0u; h < n_head_kv; ++h) {
                    for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                        const size_t base = ((static_cast<size_t>(pr.src_block) * n_head_kv + h) * kKvBlockSize + t) * head_dim;
                        REQUIRE(kv_dequantize_vec_cpu(
                            c.far_k, 1u, head_dim, 0u, 0u, t,
                            std::span<const uint8_t>(h_ip_k.data() + static_cast<size_t>(pr.src_block) * near_k_bb + h * near_k_hb, far_k_hb),
                            dq).ok());
                        ref_k_all.insert(ref_k_all.end(), orig_k.begin() + static_cast<std::ptrdiff_t>(base), orig_k.begin() + static_cast<std::ptrdiff_t>(base + head_dim));
                        got_k_all.insert(got_k_all.end(), dq.begin(), dq.end());

                        REQUIRE(kv_dequantize_vec_cpu(
                            c.far_v, 1u, head_dim, 0u, 0u, t,
                            std::span<const uint8_t>(h_ip_v.data() + static_cast<size_t>(pr.src_block) * near_v_bb + h * near_v_hb, far_v_hb),
                            dq).ok());
                        ref_v_all.insert(ref_v_all.end(), orig_v.begin() + static_cast<std::ptrdiff_t>(base), orig_v.begin() + static_cast<std::ptrdiff_t>(base + head_dim));
                        got_v_all.insert(got_v_all.end(), dq.begin(), dq.end());
                    }
                }
            }
            CHECK(cosine_similarity(ref_k_all, got_k_all) >= c.min_cos_k);
            CHECK(cosine_similarity(ref_v_all, got_v_all) >= c.min_cos_v);
        }
    }
}

// ===========================================================================
// 2. GPU Mixed-Tier Elastic KV Paged Attention Decode
//    n_kv in {32, 64, 256, 1024}, DualTierPool & InPlace, vs Pure F16 CPU Ref,
//    plus Static HIP Graph == --no-graphs bit-identity!
// ===========================================================================
TEST_CASE("WP2.3 GPU: k_elastic_kv_paged_attention_decode mixed near-F16 / far-Q6/Q4 & HIP Graph bit-identity") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    auto& stream = stream_res.value();

    constexpr uint32_t T         = 1u;
    constexpr uint32_t n_head_q  = 8u;
    constexpr uint32_t n_head_kv = 2u;
    constexpr uint32_t head_dim  = 128u;

    const std::array<uint32_t, 4> n_kv_cases = {32u, 64u, 256u, 1024u};
    uint32_t rng = 0x51A2B3C4u;

    for (uint32_t n_kv : n_kv_cases) {
        const uint32_t n_blocks  = (n_kv + kKvBlockSize - 1u) / kKvBlockSize;
        const uint32_t far_count = n_blocks / 2u; // Older half far (Q6/Q4), newer half near (F16/F16)

        const size_t near_k_bb = kv_block_bytes(KvDtype::F16, n_head_kv, head_dim);
        const size_t near_v_bb = kv_block_bytes(KvDtype::F16, n_head_kv, head_dim);
        const size_t far_k_bb  = kv_block_bytes(KvDtype::Q6, n_head_kv, head_dim);
        const size_t far_v_bb  = kv_block_bytes(KvDtype::Q4, n_head_kv, head_dim);

        std::vector<uint8_t> h_near_k(n_blocks * near_k_bb, 0u);
        std::vector<uint8_t> h_near_v(n_blocks * near_v_bb, 0u);
        std::vector<int32_t> pure_bt(n_blocks);
        std::iota(pure_bt.begin(), pure_bt.end(), 0);

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            for (uint32_t h = 0u; h < n_head_kv; ++h) {
                for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                    std::vector<float> kv(head_dim), vv(head_dim);
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        kv[d] = rand_f32(rng, 1.0f);
                        vv[d] = rand_f32(rng, 1.0f);
                    }
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, head_dim, b, h, t, kv, h_near_k).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, head_dim, b, h, t, vv, h_near_v).ok());
                }
            }
        }

        std::vector<uint16_t> h_q(T * n_head_q * head_dim);
        std::vector<uint16_t> h_gate(T * n_head_q * head_dim);
        for (size_t i = 0u; i < h_q.size(); ++i) {
            h_q[i]    = f32_to_f16(rand_f32(rng, 1.0f));
            h_gate[i] = f32_to_f16(rand_f32(rng, 1.5f));
        }

        // Pure F16 CPU reference
        std::vector<float> ref_pure_f16(T * n_head_q * head_dim, 0.0f);
        REQUIRE(cpu_reference_elastic_kv_attention(
            h_q, h_near_k, h_near_v, {}, {}, h_gate, pure_bt, {},
            T, n_head_q, n_head_kv, head_dim, n_kv, n_kv - 1u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, ref_pure_f16).ok());

        // Down-quantize older half on GPU into dedicated far pool
        auto d_near_k = upload_vec(dev_id, h_near_k);
        auto d_near_v = upload_vec(dev_id, h_near_v);
        auto d_far_k  = HipDeviceBuffer::allocate(std::max<size_t>(far_count * far_k_bb, 64u), dev_id);
        auto d_far_v  = HipDeviceBuffer::allocate(std::max<size_t>(far_count * far_v_bb, 64u), dev_id);
        REQUIRE(d_far_k.ok());
        REQUIRE(d_far_v.ok());

        std::vector<ElasticBlockPair> pairs;
        std::vector<int32_t> dual_bt(n_blocks);
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            if (b < far_count) {
                pairs.push_back(ElasticBlockPair{static_cast<int32_t>(b), static_cast<int32_t>(b)});
                dual_bt[b] = encode_far_block_id(static_cast<int32_t>(b));
            } else {
                dual_bt[b] = static_cast<int32_t>(b);
            }
        }
        auto d_pairs = upload_vec(dev_id, pairs);

        ElasticKvDownquantParams dp{};
        dp.near_k_pool  = d_near_k.data();
        dp.near_v_pool  = d_near_v.data();
        dp.far_k_pool   = d_far_k.value().data();
        dp.far_v_pool   = d_far_v.value().data();
        dp.pairs_dev    = static_cast<const ElasticBlockPair*>(d_pairs.data());
        dp.num_pairs    = static_cast<uint32_t>(pairs.size());
        dp.n_head_kv    = n_head_kv;
        dp.head_dim     = head_dim;
        dp.near_k_dtype = KvDtype::F16;
        dp.near_v_dtype = KvDtype::F16;
        dp.far_k_dtype  = KvDtype::Q6;
        dp.far_v_dtype  = KvDtype::Q4;
        dp.in_place     = false;
        REQUIRE(launch_elastic_kv_downquant(stream, dp).ok());
        REQUIRE(stream.synchronize().ok());

        auto d_q    = upload_vec(dev_id, h_q);
        auto d_gate = upload_vec(dev_id, h_gate);
        auto d_bt   = upload_vec(dev_id, dual_bt);

        const size_t scratch_b = elastic_kv_attention_required_scratch_bytes(T, n_head_q, head_dim, n_kv);
        auto d_scratch = HipDeviceBuffer::allocate(std::max<size_t>(scratch_b, 64u), dev_id);
        REQUIRE(d_scratch.ok());
        auto d_out_eager = HipDeviceBuffer::allocate(T * n_head_q * head_dim * sizeof(float), dev_id);
        auto d_out_graph = HipDeviceBuffer::allocate(T * n_head_q * head_dim * sizeof(float), dev_id);
        auto d_out_f16   = HipDeviceBuffer::allocate(T * n_head_q * head_dim * sizeof(uint16_t), dev_id);
        REQUIRE(d_out_eager.ok());
        REQUIRE(d_out_graph.ok());
        REQUIRE(d_out_f16.ok());

        ElasticKvAttentionParams ap{};
        ap.q_f16           = d_q.data();
        ap.near_k_pool     = d_near_k.data();
        ap.near_v_pool     = d_near_v.data();
        ap.far_k_pool      = d_far_k.value().data();
        ap.far_v_pool      = d_far_v.value().data();
        ap.gate_f16_opt    = d_gate.data();
        ap.out_f16         = d_out_f16.value().data();
        ap.out_f32         = static_cast<float*>(d_out_eager.value().data());
        ap.block_table_dev = static_cast<const int32_t*>(d_bt.data());
        ap.scratch         = d_scratch.value().data();
        ap.scratch_bytes   = scratch_b;
        ap.T               = T;
        ap.n_head_q        = n_head_q;
        ap.n_head_kv       = n_head_kv;
        ap.head_dim        = head_dim;
        ap.n_kv            = n_kv;
        ap.q_pos_base      = n_kv - 1u;
        ap.max_n_kv_hint   = n_kv;
        ap.causal          = true;
        ap.near_k_dtype    = KvDtype::F16;
        ap.near_v_dtype    = KvDtype::F16;
        ap.far_k_dtype     = KvDtype::Q6;
        ap.far_v_dtype     = KvDtype::Q4;

        // Eager run under HotLoopGuard
        {
            HotLoopGuard guard;
            REQUIRE_MESSAGE(launch_elastic_kv_paged_attention_decode(stream, ap).ok(), "elastic attention eager failed");
            REQUIRE(stream.synchronize().ok());
            CHECK(guard.violation_count() == 0u);
        }

        const auto h_eager = download_vec<float>(d_out_eager.value(), T * n_head_q * head_dim);
        const double cos_vs_f16 = cosine_similarity(ref_pure_f16, h_eager);
        CHECK_MESSAGE(cos_vs_f16 >= 0.998, "n_kv=" << n_kv << " cos=" << cos_vs_f16);

        // Static HIP Graph capture & replay must be BIT-IDENTICAL to eager!
        ap.out_f32 = static_cast<float*>(d_out_graph.value().data());
        GraphCache gcache;
        const GraphKey gkey{0xE1A5u, T, n_kv};
        REQUIRE(gcache.execute_or_capture(
            gkey, stream, [&](HipStream& s) { return launch_elastic_kv_paged_attention_decode(s, ap); }).ok());
        // Replay cached graph a second time to confirm cached launch hit!
        REQUIRE(gcache.execute_or_capture(
            gkey, stream, [&](HipStream& s) { return launch_elastic_kv_paged_attention_decode(s, ap); }).ok());
        CHECK(gcache.stats().hits == 1u);
        REQUIRE(stream.synchronize().ok());
        const auto h_graph = download_vec<float>(d_out_graph.value(), T * n_head_q * head_dim);
        CHECK(std::memcmp(h_eager.data(), h_graph.data(), h_eager.size() * sizeof(float)) == 0);

        // Also verify InPlace mode on GPU (n_kv == 256)
        if (n_kv == 256u) {
            std::vector<ElasticBlockPair> ip_pairs;
            std::vector<uint8_t> h_tiers(n_blocks, 0u);
            for (uint32_t b = 0u; b < far_count; ++b) {
                ip_pairs.push_back(ElasticBlockPair{static_cast<int32_t>(b), static_cast<int32_t>(b)});
                h_tiers[b] = 1u;
            }
            auto d_ip_pairs = upload_vec(dev_id, ip_pairs);
            auto d_tiers    = upload_vec(dev_id, h_tiers);
            auto d_pure_bt  = upload_vec(dev_id, pure_bt);

            ElasticKvDownquantParams ip_dp = dp;
            ip_dp.far_k_pool = d_near_k.data();
            ip_dp.far_v_pool = d_near_v.data();
            ip_dp.pairs_dev  = static_cast<const ElasticBlockPair*>(d_ip_pairs.data());
            ip_dp.in_place   = true;
            REQUIRE(launch_elastic_kv_downquant(stream, ip_dp).ok());
            REQUIRE(stream.synchronize().ok());

            ElasticKvAttentionParams ip_ap = ap;
            ip_ap.far_k_pool      = nullptr;
            ip_ap.far_v_pool      = nullptr;
            ip_ap.block_table_dev = static_cast<const int32_t*>(d_pure_bt.data());
            ip_ap.block_tiers_dev = static_cast<const uint8_t*>(d_tiers.data());
            ip_ap.out_f32         = static_cast<float*>(d_out_graph.value().data());
            REQUIRE(launch_elastic_kv_paged_attention_decode(stream, ip_ap).ok());
            REQUIRE(stream.synchronize().ok());

            const auto h_ip = download_vec<float>(d_out_graph.value(), T * n_head_q * head_dim);
            CHECK(std::memcmp(h_eager.data(), h_ip.data(), h_eager.size() * sizeof(float)) == 0);
        }
    }
}

// ===========================================================================
// 3. GPU LoraHook::apply_delta Matrix: T, rank, FP32/FP16, Multi-Adapter,
//    TP out_row_offset, Zero/Empty No-Op, HotLoopGuard & HIP Graph Bit-Identity
// ===========================================================================
TEST_CASE("WP2.3 GPU: LoraHook::apply_delta exhaustive T/rank/dtype/multi-adapter/TP/Graph parity") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    auto& stream = stream_res.value();

    GpuTestMemFs fs;
    constexpr uint32_t in_dim  = 256u;
    constexpr uint32_t out_dim = 320u;

    const std::array<uint32_t, 5> ranks = {4u, 8u, 16u, 32u, 64u};
    const std::array<uint32_t, 5> t_vals = {1u, 4u, 16u, 64u, 256u};

    LoraHook hook;
    for (uint32_t r : ranks) {
        SyntheticLoraSpec s1{};
        s1.alpha = static_cast<float>(r * 2u);
        s1.seed  = 0x1000ULL + r;
        s1.pairs = {
            SyntheticLoraPairSpec{r, ProjectionKind::AttnQ, in_dim, out_dim, r, GgufQuantType::F16, {}, {}},
        };
        const std::filesystem::path p1 = "mem/lora1_r" + std::to_string(r) + ".gguf";
        REQUIRE(write_synthetic_lora_gguf(p1, s1, &fs).ok());
        REQUIRE(hook.registry().load_from_gguf(p1, "a1_r" + std::to_string(r), 1.0f, &fs).ok());

        SyntheticLoraSpec s2{};
        s2.alpha = static_cast<float>(r);
        s2.seed  = 0x9000ULL + r;
        s2.pairs = {
            SyntheticLoraPairSpec{r, ProjectionKind::AttnQ, in_dim, out_dim, r, GgufQuantType::F32, {}, {}},
        };
        const std::filesystem::path p2 = "mem/lora2_r" + std::to_string(r) + ".gguf";
        REQUIRE(write_synthetic_lora_gguf(p2, s2, &fs).ok());
        REQUIRE(hook.registry().load_from_gguf(p2, "a2_r" + std::to_string(r), 1.0f, &fs).ok());
    }

    const std::array<int, 1> dev_ids = {dev_id};
    REQUIRE(hook.init_gpu_ranks(dev_ids, 256u).ok());
    REQUIRE(hook.gpu_initialized());
    CHECK(hook.max_T() == 256u);
    CHECK(hook.max_rank() == 64u);

    uint32_t rng = 0x77AA88BBu;
    std::vector<uint16_t> h_x_full(256u * in_dim);
    std::vector<float>    h_base_f32_full(256u * out_dim);
    std::vector<uint16_t> h_base_f16_full(256u * out_dim);
    for (auto& v : h_x_full) {
        v = f32_to_f16(rand_f32(rng, 0.8f));
    }
    for (size_t i = 0u; i < h_base_f32_full.size(); ++i) {
        const float f = rand_f32(rng, 0.5f);
        h_base_f32_full[i] = f;
        h_base_f16_full[i] = f32_to_f16(f);
    }

    auto d_x       = upload_vec(dev_id, h_x_full);
    auto d_out_f32 = HipDeviceBuffer::allocate(256u * out_dim * sizeof(float), dev_id);
    auto d_out_f16 = HipDeviceBuffer::allocate(256u * out_dim * sizeof(uint16_t), dev_id);
    REQUIRE(d_out_f32.ok());
    REQUIRE(d_out_f16.ok());

    // 3a. Empty & zero-scale no-op leaves output untouched
    {
        REQUIRE(d_out_f32.value().copy_from_host(h_base_f32_full.data(), 16u * out_dim * sizeof(float)).ok());
        hook.clear_active_adapters();
        REQUIRE(hook.apply_delta(stream, 0u, 16u, ProjectionKind::AttnQ,
                                 d_x.data(), d_out_f32.value().data(), true, 16u, in_dim, out_dim, 0u).ok());
        const std::array<ActiveLoraRef, 1> zero_ref = {ActiveLoraRef{"a1_r16", 0.0f}};
        REQUIRE(hook.set_active_adapters(zero_ref).ok());
        REQUIRE(hook.apply_delta(stream, 0u, 16u, ProjectionKind::AttnQ,
                                 d_x.data(), d_out_f32.value().data(), true, 16u, in_dim, out_dim, 0u).ok());
        REQUIRE(stream.synchronize().ok());
        const auto got = download_vec<float>(d_out_f32.value(), 16u * out_dim);
        CHECK(std::memcmp(got.data(), h_base_f32_full.data(), got.size() * sizeof(float)) == 0);
    }

    // 3b. Sweep T x rank x {output_is_f32=true, false} with multi-adapter composition + TP out_row_offset
    for (uint32_t r : ranks) {
        const std::array<ActiveLoraRef, 2> active = {
            ActiveLoraRef{"a1_r" + std::to_string(r), 0.7f},
            ActiveLoraRef{"a2_r" + std::to_string(r), 0.4f},
        };
        REQUIRE(hook.set_active_adapters(active).ok());

        for (uint32_t T : t_vals) {
            const uint32_t tp_off = (T == 16u) ? 96u : 0u;
            const uint32_t tp_out = (T == 16u) ? 160u : out_dim;

            // FP32 output check
            std::vector<float> ref_f32(h_base_f32_full.begin(), h_base_f32_full.begin() + static_cast<std::ptrdiff_t>(T * tp_out));
            REQUIRE(lora_reference_cpu(
                hook.registry(), active, r, ProjectionKind::AttnQ,
                std::span<const uint16_t>(h_x_full.data(), static_cast<size_t>(T) * in_dim),
                ref_f32, {}, T, in_dim, tp_out, tp_off).ok());

            REQUIRE(d_out_f32.value().copy_from_host(h_base_f32_full.data(), static_cast<size_t>(T) * tp_out * sizeof(float)).ok());
            {
                HotLoopGuard guard;
                REQUIRE(hook.apply_delta(
                    stream, 0u, r, ProjectionKind::AttnQ,
                    d_x.data(), d_out_f32.value().data(), true, T, in_dim, tp_out, tp_off).ok());
                REQUIRE(stream.synchronize().ok());
                CHECK(guard.violation_count() == 0u);
            }
            const auto got_f32 = download_vec<float>(d_out_f32.value(), static_cast<size_t>(T) * tp_out);
            const float err_f32 = max_abs_diff_f32(ref_f32, got_f32);
            CHECK_MESSAGE(err_f32 <= 2e-3f, "FP32 T=" << T << " r=" << r << " err=" << err_f32);

            // FP16 output check
            std::vector<uint16_t> ref_f16(h_base_f16_full.begin(), h_base_f16_full.begin() + static_cast<std::ptrdiff_t>(T * tp_out));
            REQUIRE(lora_reference_cpu(
                hook.registry(), active, r, ProjectionKind::AttnQ,
                std::span<const uint16_t>(h_x_full.data(), static_cast<size_t>(T) * in_dim),
                {}, ref_f16, T, in_dim, tp_out, tp_off).ok());

            REQUIRE(d_out_f16.value().copy_from_host(h_base_f16_full.data(), static_cast<size_t>(T) * tp_out * sizeof(uint16_t)).ok());
            REQUIRE(hook.apply_delta(
                stream, 0u, r, ProjectionKind::AttnQ,
                d_x.data(), d_out_f16.value().data(), false, T, in_dim, tp_out, tp_off).ok());
            REQUIRE(stream.synchronize().ok());
            const auto got_f16 = download_vec<uint16_t>(d_out_f16.value(), static_cast<size_t>(T) * tp_out);
            std::vector<float> ref_f16_as_f32(ref_f16.size()), got_f16_as_f32(got_f16.size());
            for (size_t i = 0u; i < ref_f16.size(); ++i) {
                ref_f16_as_f32[i] = f16_to_f32(ref_f16[i]);
                got_f16_as_f32[i] = f16_to_f32(got_f16[i]);
            }
            const float err_f16 = max_abs_diff_f32(ref_f16_as_f32, got_f16_as_f32);
            CHECK_MESSAGE(err_f16 <= 2e-3f, "FP16 T=" << T << " r=" << r << " err=" << err_f16);
        }
    }

    // 3c. HIP Graph capture & replay bit-identical to eager
    {
        const std::array<ActiveLoraRef, 2> active = {
            ActiveLoraRef{"a1_r32", 0.65f},
            ActiveLoraRef{"a2_r32", 0.35f},
        };
        REQUIRE(hook.set_active_adapters(active).ok());
        constexpr uint32_t T = 16u;

        REQUIRE(d_out_f32.value().copy_from_host(h_base_f32_full.data(), T * out_dim * sizeof(float)).ok());
        REQUIRE(hook.apply_delta(stream, 0u, 32u, ProjectionKind::AttnQ,
                                 d_x.data(), d_out_f32.value().data(), true, T, in_dim, out_dim, 0u).ok());
        REQUIRE(stream.synchronize().ok());
        const auto eager = download_vec<float>(d_out_f32.value(), T * out_dim);

        auto d_graph_out = HipDeviceBuffer::allocate(T * out_dim * sizeof(float), dev_id);
        REQUIRE(d_graph_out.ok());
        REQUIRE(d_graph_out.value().copy_from_host(h_base_f32_full.data(), T * out_dim * sizeof(float)).ok());
        GraphCache gcache;
        const GraphKey gk{0x104Au, T, 32u};
        REQUIRE(gcache.execute_or_capture(gk, stream, [&](HipStream& s) {
            return hook.apply_delta(s, 0u, 32u, ProjectionKind::AttnQ,
                                    d_x.data(), d_graph_out.value().data(), true, T, in_dim, out_dim, 0u);
        }).ok());
        REQUIRE(stream.synchronize().ok());
        const auto graph_res = download_vec<float>(d_graph_out.value(), T * out_dim);
        CHECK(std::memcmp(eager.data(), graph_res.data(), eager.size() * sizeof(float)) == 0);
    }
}

// ===========================================================================
// 4. Full Live AttentionBlock & DenseFfnBlock with Active LoraHook
//    Proves GPU output == merged W_base*x + scale*(x*A^T)*B^T end-to-end!
// ===========================================================================
TEST_CASE("WP2.3 GPU: Live AttentionBlock & DenseFfnBlock with active LoraHook match merged base+LoRA weights") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    const auto& stream = stream_res.value();

    constexpr uint32_t T         = 4u;
    constexpr uint32_t H         = 256u;
    constexpr uint32_t ffn_dim   = 256u;
    constexpr uint32_t n_head_q  = 4u;
    constexpr uint32_t n_head_kv = 2u;
    constexpr uint32_t head_dim  = 64u;
    constexpr uint32_t q_dim     = n_head_q * head_dim;
    constexpr uint32_t kv_dim    = n_head_kv * head_dim;
    constexpr uint32_t rank      = 8u;
    constexpr float    alpha     = 16.0f;
    constexpr float    req_scale = 0.75f;
    const float        eff_scale = req_scale * (alpha / static_cast<float>(rank));

    uint32_t rng = 0xCAFEBABEu;
    auto gen_mat = [&](uint32_t rows, uint32_t cols, float s = 0.15f) {
        std::vector<float> m(static_cast<size_t>(rows) * cols);
        for (auto& v : m) v = rand_f32(rng, s);
        return m;
    };

    const auto w_q_base    = gen_mat(q_dim, H);
    const auto w_k_base    = gen_mat(kv_dim, H);
    const auto w_v_base    = gen_mat(kv_dim, H);
    const auto w_gate_base = gen_mat(q_dim, H);
    const auto w_o_base    = gen_mat(H, q_dim);

    const auto w_fgate_base = gen_mat(ffn_dim, H);
    const auto w_fup_base   = gen_mat(ffn_dim, H);
    const auto w_fdown_base = gen_mat(H, ffn_dim);

    // Build synthetic LoRA for AttnQ, AttnK, AttnV, AttnGate, AttnO, and FfnDown
    GpuTestMemFs fs;
    SyntheticLoraSpec lspec{};
    lspec.alpha = alpha;
    lspec.seed  = 0x42424242ULL;
    lspec.pairs = {
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ,    H,       q_dim,  rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnK,    H,       kv_dim, rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnV,    H,       kv_dim, rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnGate, H,       q_dim,  rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnO,    q_dim,   H,      rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnDown,  ffn_dim, H,      rank, GgufQuantType::F16, {}, {}},
    };
    REQUIRE(write_synthetic_lora_gguf("mem/block_lora.gguf", lspec, &fs).ok());

    LoraHook hook;
    REQUIRE(hook.registry().load_from_gguf("mem/block_lora.gguf", "blk", 1.0f, &fs).ok());
    const std::array<int, 1> dev_ids = {dev_id};
    REQUIRE(hook.init_gpu_ranks(dev_ids, 16u).ok());
    const std::array<ActiveLoraRef, 1> active = {ActiveLoraRef{"blk", req_scale}};
    REQUIRE(hook.set_active_adapters(active).ok());

    const auto* host_adp = hook.registry().find("blk");
    REQUIRE(host_adp != nullptr);

    auto merge_lora_into_weight = [&](const std::vector<float>& w_base, uint32_t out_d, uint32_t in_d, ProjectionKind pk) {
        const auto* pr = host_adp->find(0u, pk);
        REQUIRE(pr != nullptr);
        std::vector<float> merged = w_base;
        for (uint32_t row = 0u; row < out_d; ++row) {
            for (uint32_t col = 0u; col < in_d; ++col) {
                double delta = 0.0;
                for (uint32_t k = 0u; k < rank; ++k) {
                    const double b = static_cast<double>(f16_to_f32(pr->b_f16[row * rank + k]));
                    const double a = static_cast<double>(f16_to_f32(pr->a_f16[k * in_d + col]));
                    delta += b * a;
                }
                merged[row * in_d + col] += static_cast<float>(eff_scale * delta);
            }
        }
        return merged;
    };

    // Input activations x_norm [T, H] FP16
    std::vector<uint16_t> h_x(T * H);
    for (auto& v : h_x) v = f32_to_f16(rand_f32(rng, 0.7f));
    auto d_x = upload_vec(dev_id, h_x);

    // --- Part 4A: DenseFfnBlock live forward with LoraHook vs merged W_down ---
    {
        auto m_gate       = make_f16_weight(dev_id, ffn_dim, H, w_fgate_base);
        auto m_up         = make_f16_weight(dev_id, ffn_dim, H, w_fup_base);
        auto m_down_base  = make_f16_weight(dev_id, H, ffn_dim, w_fdown_base);
        auto m_down_merge = make_f16_weight(dev_id, H, ffn_dim,
            merge_lora_into_weight(w_fdown_base, H, ffn_dim, ProjectionKind::FfnDown));

        DenseFfnConfig fcfg{};
        fcfg.layer_idx      = 0u;
        fcfg.rank           = 0u;
        fcfg.hidden_size    = H;
        fcfg.ffn_local_size = ffn_dim;
        fcfg.ffn_row_offset = 0u;

        DenseFfnBlock blk_base(fcfg, DenseFfnWeights{m_gate.tensor, m_up.tensor, m_down_base.tensor});
        DenseFfnBlock blk_merge(fcfg, DenseFfnWeights{m_gate.tensor, m_up.tensor, m_down_merge.tensor});
        REQUIRE(blk_base.validate().ok());
        REQUIRE(blk_merge.validate().ok());

        const size_t scratch_b = std::max<size_t>(blk_base.required_gemm_scratch_bytes(T), 64u);
        auto d_scratch = HipDeviceBuffer::allocate(scratch_b, dev_id);
        auto d_hidden  = HipDeviceBuffer::allocate(T * ffn_dim * sizeof(uint16_t), dev_id);
        auto d_out_l   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        auto d_out_m   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        REQUIRE(d_scratch.ok());
        REQUIRE(d_hidden.ok());
        REQUIRE(d_out_l.ok());
        REQUIRE(d_out_m.ok());

        REQUIRE(blk_base.forward_local(
            stream, d_x.data(), d_hidden.value().data(), static_cast<float*>(d_out_l.value().data()),
            T, d_scratch.value().data(), scratch_b, &hook).ok());
        REQUIRE(blk_merge.forward_local(
            stream, d_x.data(), d_hidden.value().data(), static_cast<float*>(d_out_m.value().data()),
            T, d_scratch.value().data(), scratch_b, nullptr).ok());
        REQUIRE(stream.synchronize().ok());

        const auto h_lora  = download_vec<float>(d_out_l.value(), T * H);
        const auto h_merge = download_vec<float>(d_out_m.value(), T * H);
        const float diff = max_abs_diff_f32(h_lora, h_merge);
        CHECK_MESSAGE(diff <= 2e-3f, "DenseFfnBlock LoRA vs merged max_abs_err=" << diff);
        CHECK(cosine_similarity(h_lora, h_merge) >= 0.9999);
    }

    // --- Part 4B: AttentionBlock live forward with LoraHook (AttnQ/K/V/Gate/O) vs merged weights ---
    {
        auto m_q_b  = make_f16_weight(dev_id, q_dim, H, w_q_base);
        auto m_k_b  = make_f16_weight(dev_id, kv_dim, H, w_k_base);
        auto m_v_b  = make_f16_weight(dev_id, kv_dim, H, w_v_base);
        auto m_g_b  = make_f16_weight(dev_id, q_dim, H, w_gate_base);
        auto m_o_b  = make_f16_weight(dev_id, H, q_dim, w_o_base);

        auto m_q_m  = make_f16_weight(dev_id, q_dim, H, merge_lora_into_weight(w_q_base, q_dim, H, ProjectionKind::AttnQ));
        auto m_k_m  = make_f16_weight(dev_id, kv_dim, H, merge_lora_into_weight(w_k_base, kv_dim, H, ProjectionKind::AttnK));
        auto m_v_m  = make_f16_weight(dev_id, kv_dim, H, merge_lora_into_weight(w_v_base, kv_dim, H, ProjectionKind::AttnV));
        auto m_g_m  = make_f16_weight(dev_id, q_dim, H, merge_lora_into_weight(w_gate_base, q_dim, H, ProjectionKind::AttnGate));
        auto m_o_m  = make_f16_weight(dev_id, H, q_dim, merge_lora_into_weight(w_o_base, H, q_dim, ProjectionKind::AttnO));

        AttentionBlockConfig acfg{};
        acfg.layer_idx        = 0u;
        acfg.rank             = 0u;
        acfg.hidden_size      = H;
        acfg.n_head_q_local   = n_head_q;
        acfg.n_head_kv_local  = n_head_kv;
        acfg.gqa_ratio_global = n_head_q / n_head_kv;
        acfg.head_dim         = head_dim;
        acfg.rope_dim         = head_dim;
        acfg.k_dtype          = KvDtype::F16;
        acfg.v_dtype          = KvDtype::F16;
        acfg.causal           = true;

        AttentionBlockWeights aw_base{};
        aw_base.W_q      = m_q_b.tensor;
        aw_base.W_k      = m_k_b.tensor;
        aw_base.W_v      = m_v_b.tensor;
        aw_base.W_gate   = m_g_b.tensor;
        aw_base.W_o      = m_o_b.tensor;
        aw_base.has_gate = true;

        AttentionBlockWeights aw_merge{};
        aw_merge.W_q      = m_q_m.tensor;
        aw_merge.W_k      = m_k_m.tensor;
        aw_merge.W_v      = m_v_m.tensor;
        aw_merge.W_gate   = m_g_m.tensor;
        aw_merge.W_o      = m_o_m.tensor;
        aw_merge.has_gate = true;

        AttentionBlock ablk_base(acfg, aw_base);
        AttentionBlock ablk_merge(acfg, aw_merge);
        REQUIRE(ablk_base.validate().ok());
        REQUIRE(ablk_merge.validate().ok());

        const size_t gemm_b = std::max<size_t>(ablk_base.required_gemm_scratch_bytes(T), 64u);
        const size_t fa2_b  = std::max<size_t>(ablk_base.required_fa2_scratch_bytes(T, 16u), 64u);
        const size_t kv_b   = kv_block_bytes(KvDtype::F16, n_head_kv, head_dim) * 2u;

        auto d_q_s     = HipDeviceBuffer::allocate(T * q_dim * sizeof(uint16_t), dev_id);
        auto d_k_s     = HipDeviceBuffer::allocate(T * kv_dim * sizeof(uint16_t), dev_id);
        auto d_v_s     = HipDeviceBuffer::allocate(T * kv_dim * sizeof(uint16_t), dev_id);
        auto d_g_s     = HipDeviceBuffer::allocate(T * q_dim * sizeof(uint16_t), dev_id);
        auto d_ao_s    = HipDeviceBuffer::allocate(T * q_dim * sizeof(uint16_t), dev_id);
        auto d_gemm_s  = HipDeviceBuffer::allocate(gemm_b, dev_id);
        auto d_fa2_s   = HipDeviceBuffer::allocate(fa2_b, dev_id);
        auto d_k_pool1 = HipDeviceBuffer::allocate(kv_b, dev_id);
        auto d_v_pool1 = HipDeviceBuffer::allocate(kv_b, dev_id);
        auto d_k_pool2 = HipDeviceBuffer::allocate(kv_b, dev_id);
        auto d_v_pool2 = HipDeviceBuffer::allocate(kv_b, dev_id);
        auto d_out_l   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        auto d_out_m   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        REQUIRE(d_q_s.ok()); REQUIRE(d_k_s.ok()); REQUIRE(d_v_s.ok()); REQUIRE(d_g_s.ok());
        REQUIRE(d_ao_s.ok()); REQUIRE(d_gemm_s.ok()); REQUIRE(d_fa2_s.ok());
        REQUIRE(d_k_pool1.ok()); REQUIRE(d_v_pool1.ok()); REQUIRE(d_k_pool2.ok()); REQUIRE(d_v_pool2.ok());
        REQUIRE(d_out_l.ok()); REQUIRE(d_out_m.ok());

        const std::vector<int32_t> h_bt    = {0, 1};
        const std::vector<int32_t> h_slots = {0, 1, 2, 3};
        const std::vector<int32_t> h_pos   = {0, 1, 2, 3};
        auto d_bt    = upload_vec(dev_id, h_bt);
        auto d_slots = upload_vec(dev_id, h_slots);
        auto d_pos   = upload_vec(dev_id, h_pos);

        AttentionScratchBuffers sc{};
        sc.q_f16        = d_q_s.value().data();
        sc.k_f16        = d_k_s.value().data();
        sc.v_f16        = d_v_s.value().data();
        sc.gate_f16     = d_g_s.value().data();
        sc.attn_out_f16 = d_ao_s.value().data();
        sc.gemm_scratch = d_gemm_s.value().data();
        sc.gemm_bytes   = gemm_b;
        sc.fa2_scratch  = d_fa2_s.value().data();
        sc.fa2_bytes    = fa2_b;

        AttentionForwardInputs in_lora{};
        in_lora.x_norm_f16      = d_x.data();
        in_lora.out_partial_f32 = static_cast<float*>(d_out_l.value().data());
        in_lora.k_pool_dev      = d_k_pool1.value().data();
        in_lora.v_pool_dev      = d_v_pool1.value().data();
        in_lora.block_table_dev = static_cast<const int32_t*>(d_bt.data());
        in_lora.write_slots_dev = static_cast<const int32_t*>(d_slots.data());
        in_lora.positions_dev   = static_cast<const int32_t*>(d_pos.data());
        in_lora.T               = T;
        in_lora.n_kv            = T;
        in_lora.pos_base        = 0u;
        in_lora.max_n_kv_hint   = 16u;
        in_lora.lora_hook       = &hook;

        AttentionForwardInputs in_merge = in_lora;
        in_merge.out_partial_f32 = static_cast<float*>(d_out_m.value().data());
        in_merge.k_pool_dev      = d_k_pool2.value().data();
        in_merge.v_pool_dev      = d_v_pool2.value().data();
        in_merge.lora_hook       = nullptr;

        REQUIRE(ablk_base.forward_local(stream, in_lora, sc).ok());
        REQUIRE(ablk_merge.forward_local(stream, in_merge, sc).ok());
        REQUIRE(stream.synchronize().ok());

        const auto h_lora  = download_vec<float>(d_out_l.value(), T * H);
        const auto h_merge = download_vec<float>(d_out_m.value(), T * H);
        const float diff = max_abs_diff_f32(h_lora, h_merge);
        CHECK_MESSAGE(diff <= 3e-3f, "AttentionBlock LoRA vs merged max_abs_err=" << diff);
        CHECK(cosine_similarity(h_lora, h_merge) >= 0.9999);
    }
}

// ===========================================================================
// 5. WP 2.3B GPU: TokenEmbd LoRA (k_lora_embed_add_f32) Exhaustive Rank/T,
//    Multi-Adapter Composition, Out-of-Range Token Safety, Zero/Empty No-Op,
//    HotLoopGuard & HIP Graph Bit-Exact Replay
// ===========================================================================
TEST_CASE("WP2.3B GPU: LoraHook::apply_embedding_delta (TokenEmbd) parity, multi-adapter, bounds & Graph") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    auto& stream = stream_res.value();

    GpuTestMemFs fs;
    constexpr uint32_t vocab_size  = 1024u;
    constexpr uint32_t hidden_size = 384u;
    const std::array<uint32_t, 5> ranks  = {1u, 4u, 16u, 64u, 128u};
    const std::array<uint32_t, 4> t_vals = {1u, 8u, 32u, 128u};

    LoraHook hook;
    for (uint32_t r : ranks) {
        SyntheticLoraSpec s1{};
        s1.alpha = static_cast<float>(r * 2u);
        s1.seed  = 0xE100ULL + r;
        s1.pairs = {
            SyntheticLoraPairSpec{0u, ProjectionKind::TokenEmbd, vocab_size, hidden_size, r, GgufQuantType::F16, {}, {}},
        };
        const std::filesystem::path p1 = "mem/emb_lora1_r" + std::to_string(r) + ".gguf";
        REQUIRE(write_synthetic_lora_gguf(p1, s1, &fs).ok());
        REQUIRE(hook.registry().load_from_gguf(p1, "e1_r" + std::to_string(r), 1.0f, &fs).ok());

        SyntheticLoraSpec s2{};
        s2.alpha = static_cast<float>(r);
        s2.seed  = 0xE900ULL + r;
        s2.pairs = {
            SyntheticLoraPairSpec{0u, ProjectionKind::TokenEmbd, vocab_size, hidden_size, r, GgufQuantType::BF16, {}, {}},
        };
        const std::filesystem::path p2 = "mem/emb_lora2_r" + std::to_string(r) + ".gguf";
        REQUIRE(write_synthetic_lora_gguf(p2, s2, &fs).ok());
        REQUIRE(hook.registry().load_from_gguf(p2, "e2_r" + std::to_string(r), 0.5f, &fs).ok());
    }

    const std::array<int, 1> dev_ids = {dev_id};
    REQUIRE(hook.init_gpu_ranks(dev_ids, 128u).ok());

    uint32_t rng = 0xCAFE5511u;
    std::vector<int32_t> h_toks_full(128u);
    for (uint32_t i = 0u; i < 128u; ++i) {
        h_toks_full[i] = static_cast<int32_t>(next_rng(rng) % vocab_size);
    }
    // Include negative and >= vocab_size sentinel IDs to verify safe bounds guard
    h_toks_full[0] = -1;
    h_toks_full[3] = static_cast<int32_t>(vocab_size + 7u);

    std::vector<float> h_res_base(128u * hidden_size);
    for (float& v : h_res_base) {
        v = rand_f32(rng, 0.5f);
    }
    auto d_toks  = upload_vec(dev_id, h_toks_full);
    auto d_res   = HipDeviceBuffer::allocate(128u * hidden_size * sizeof(float), dev_id);
    auto d_graph = HipDeviceBuffer::allocate(128u * hidden_size * sizeof(float), dev_id);
    REQUIRE(d_res.ok());
    REQUIRE(d_graph.ok());

    // 5a. Empty & zero-scale no-op leaves residual untouched
    {
        REQUIRE(d_res.value().copy_from_host(h_res_base.data(), 16u * hidden_size * sizeof(float)).ok());
        hook.clear_active_adapters();
        REQUIRE(hook.apply_embedding_delta(
            stream, static_cast<const int32_t*>(d_toks.data()), 16u,
            static_cast<float*>(d_res.value().data()), hidden_size, vocab_size).ok());
        const std::array<ActiveLoraRef, 1> zero_ref = {ActiveLoraRef{"e1_r16", 0.0f}};
        REQUIRE(hook.set_active_adapters(zero_ref).ok());
        REQUIRE(hook.apply_embedding_delta(
            stream, static_cast<const int32_t*>(d_toks.data()), 16u,
            static_cast<float*>(d_res.value().data()), hidden_size, vocab_size).ok());
        REQUIRE(stream.synchronize().ok());
        const auto got = download_vec<float>(d_res.value(), 16u * hidden_size);
        CHECK(std::memcmp(got.data(), h_res_base.data(), got.size() * sizeof(float)) == 0);
    }

    // 5b. Multi-adapter GPU vs FP64 CPU reference parity across ranks & T + HotLoopGuard
    for (uint32_t r : ranks) {
        const std::array<ActiveLoraRef, 2> active = {
            ActiveLoraRef{"e1_r" + std::to_string(r), 0.8f},
            ActiveLoraRef{"e2_r" + std::to_string(r), 0.35f},
        };
        REQUIRE(hook.set_active_adapters(active).ok());

        for (uint32_t T : t_vals) {
            std::vector<float> ref(h_res_base.begin(), h_res_base.begin() + static_cast<std::ptrdiff_t>(T * hidden_size));
            REQUIRE(lora_embedding_reference_cpu(
                hook.registry(), active,
                std::span<const int32_t>(h_toks_full.data(), T),
                ref, hidden_size, vocab_size).ok());

            REQUIRE(d_res.value().copy_from_host(h_res_base.data(), static_cast<size_t>(T) * hidden_size * sizeof(float)).ok());
            {
                HotLoopGuard guard;
                REQUIRE(hook.apply_embedding_delta(
                    stream, static_cast<const int32_t*>(d_toks.data()), T,
                    static_cast<float*>(d_res.value().data()), hidden_size, vocab_size).ok());
                REQUIRE(stream.synchronize().ok());
                CHECK(guard.violation_count() == 0u);
            }
            const auto got = download_vec<float>(d_res.value(), static_cast<size_t>(T) * hidden_size);
            const float diff = max_abs_diff_f32(ref, got);
            CHECK_MESSAGE(diff <= 2e-3f, "TokenEmbd GPU vs CPU r=" << r << " T=" << T << " max_abs_err=" << diff);
            // Out-of-range token row 0 (-1) must remain bit-identical to base residual
            CHECK(std::memcmp(got.data(), h_res_base.data(), hidden_size * sizeof(float)) == 0);
        }
    }

    // 5c. Static HIP Graph capture & replay bit-exact equivalence
    {
        const std::array<ActiveLoraRef, 2> active = {
            ActiveLoraRef{"e1_r16", 0.9f},
            ActiveLoraRef{"e2_r16", 0.6f},
        };
        REQUIRE(hook.set_active_adapters(active).ok());
        constexpr uint32_t T = 32u;
        REQUIRE(d_res.value().copy_from_host(h_res_base.data(), T * hidden_size * sizeof(float)).ok());
        REQUIRE(hook.apply_embedding_delta(
            stream, static_cast<const int32_t*>(d_toks.data()), T,
            static_cast<float*>(d_res.value().data()), hidden_size, vocab_size).ok());
        REQUIRE(stream.synchronize().ok());
        const auto h_eager = download_vec<float>(d_res.value(), T * hidden_size);

        GraphCache gcache;
        const GraphKey gkey{0xE1B0u, T, 16u};
        REQUIRE(d_graph.value().copy_from_host(h_res_base.data(), T * hidden_size * sizeof(float)).ok());
        REQUIRE(gcache.execute_or_capture(gkey, stream, [&](HipStream& s) {
            return hook.apply_embedding_delta(
                s, static_cast<const int32_t*>(d_toks.data()), T,
                static_cast<float*>(d_graph.value().data()), hidden_size, vocab_size);
        }).ok());
        REQUIRE(stream.synchronize().ok());
        REQUIRE(d_graph.value().copy_from_host(h_res_base.data(), T * hidden_size * sizeof(float)).ok());
        REQUIRE(gcache.execute_or_capture(gkey, stream, [&](HipStream& s) {
            return hook.apply_embedding_delta(
                s, static_cast<const int32_t*>(d_toks.data()), T,
                static_cast<float*>(d_graph.value().data()), hidden_size, vocab_size);
        }).ok());
        CHECK(gcache.stats().hits == 1u);
        REQUIRE(stream.synchronize().ok());
        const auto h_graph = download_vec<float>(d_graph.value(), T * hidden_size);
        CHECK_MESSAGE(
            std::memcmp(h_eager.data(), h_graph.data(), h_eager.size() * sizeof(float)) == 0,
            "max_abs_diff=" << max_abs_diff_f32(h_eager, h_graph));
    }
}
