#include <doctest.h>

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/valcache.hpp"

#include <cstring>
#include <filesystem>
#include <vector>

using namespace valinor::core;

namespace {

void resign_valcache_header(std::vector<uint8_t>& buf, uint32_t header_bytes) {
    std::vector<uint8_t> hdr(buf.begin(), buf.begin() + header_bytes);
    std::memset(hdr.data() + 56, 0, 8);
    const uint32_t crc = crc32_ieee(hdr);
    const uint64_t fnv = fnv1a_64(hdr);
    const uint32_t hi  = static_cast<uint32_t>(fnv ^ (fnv >> 32));
    const uint64_t cs  = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(crc);
    std::memcpy(buf.data() + 56, &cs, sizeof(cs));
}

} // namespace

TEST_CASE(".valcache 4 KiB alignment, streaming readback, and strict invalidation checks") {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "valinor_test_valcache";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    RealFileSystem fs;
    REQUIRE(fs.create_directories(tmp_dir).ok());

    const auto cache_path = tmp_dir / "muse.valcache";
    const SourceGgufFingerprint fp{15'000'000'000ULL, 1'700'000'000'123'456LL, 0xCAFEBABE12345678ULL};

    std::vector<uint8_t> t1_data(137);
    for (size_t i = 0; i < t1_data.size(); ++i) t1_data[i] = static_cast<uint8_t>((i * 13) & 0xFF);
    std::vector<uint8_t> t2_data(5000);
    for (size_t i = 0; i < t2_data.size(); ++i) t2_data[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);

    ValcacheWriter writer;
    CHECK_FALSE(writer.add_tensor({"a", GgufQuantType::Q4_K, WeightLayout::RdnaQ4kTiled, 1, {256, 1, 1, 1}, t1_data}).ok());
    CHECK_FALSE(writer.finalize().ok());
    CHECK_FALSE(writer.begin({}, fp, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled).ok());
    CHECK_FALSE(writer.begin(cache_path, fp, GpuArch::Unknown, WeightLayout::RdnaQ4kTiled).ok());

    REQUIRE(writer.begin(cache_path, fp, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled).ok());
    // Validation errors on add_tensor
    CHECK_FALSE(writer.add_tensor({"", GgufQuantType::Q4_K, WeightLayout::RdnaQ4kTiled, 1, {256, 1, 1, 1}, t1_data}).ok());
    CHECK_FALSE(writer.add_tensor({"bad_dims0", GgufQuantType::Q4_K, WeightLayout::RdnaQ4kTiled, 0, {256, 1, 1, 1}, t1_data}).ok());
    CHECK_FALSE(writer.add_tensor({"bad_dims5", GgufQuantType::Q4_K, WeightLayout::RdnaQ4kTiled, 5, {256, 1, 1, 1}, t1_data}).ok());

    REQUIRE(writer.add_tensor({"blk.0.attn_q.weight", GgufQuantType::Q4_K, WeightLayout::RdnaQ4kTiled,
                               2, {256, 4, 1, 1}, t1_data}).ok());
    CHECK_FALSE(writer.add_tensor({"blk.0.attn_q.weight", GgufQuantType::Q4_K, WeightLayout::RdnaQ4kTiled,
                                   2, {256, 4, 1, 1}, t1_data}).ok());
    REQUIRE(writer.add_tensor({"blk.0.ffn_down.weight", GgufQuantType::IQ4_KS, WeightLayout::RdnaTile32x256,
                               2, {512, 16, 1, 1}, t2_data}).ok());
    REQUIRE(writer.add_tensor({"empty.placeholder", GgufQuantType::F32, WeightLayout::RawGguf,
                               1, {0, 1, 1, 1}, {}}).ok());

    // FaultInjector disk-full & write-fail errors during finalize
    {
        ScopedFault disk_full(kFaultDiskFull, Status::Error(ErrorCode::IoError, "disk full"), true);
        CHECK(writer.finalize(&fs).code == ErrorCode::IoError);
    }
    {
        ScopedFault write_fail(kFaultIoWriteFail, Status::Error(ErrorCode::IoError, "write fail"), true);
        CHECK(writer.finalize(&fs).code == ErrorCode::IoError);
    }

    REQUIRE(writer.finalize(&fs).ok());

    auto open_res = ValcacheReader::open(cache_path, fp, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled, &fs);
    REQUIRE(open_res.ok());
    const auto& reader = open_res.value();

    CHECK(reader.header().version == ValcacheHeader::kFormatVersion);
    CHECK((reader.header().header_bytes % 4096) == 0);
    CHECK(reader.tensors().size() == 3);

    for (const auto& desc : reader.tensors()) {
        CHECK((desc.file_offset % 4096) == 0);
        CHECK((desc.padded_size % 4096) == 0);
        CHECK(desc.padded_size >= desc.byte_size);
    }

    auto read1 = reader.read_tensor("blk.0.attn_q.weight", &fs);
    REQUIRE(read1.ok());
    CHECK(read1.value() == t1_data);

    auto read_empty = reader.read_tensor("empty.placeholder", &fs);
    REQUIRE(read_empty.ok());
    CHECK(read_empty.value().empty());
    CHECK(reader.read_tensor_into("empty.placeholder", {}, &fs).ok());

    std::vector<uint8_t> dst2(t2_data.size());
    REQUIRE(reader.read_tensor_into("blk.0.ffn_down.weight", dst2, &fs).ok());
    CHECK(dst2 == t2_data);

    std::vector<uint8_t> small_buf(10);
    CHECK(reader.read_tensor_into("blk.0.ffn_down.weight", small_buf).code == ErrorCode::InvalidArgument);
    CHECK(reader.read_tensor_into("missing.tensor", dst2).code == ErrorCode::NotFound);
    CHECK(reader.read_tensor("does.not.exist").error_code() == ErrorCode::NotFound);
    CHECK(ValcacheReader::open(tmp_dir / "missing.valcache", fp, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled).error_code() == ErrorCode::NotFound);

    {
        ScopedFault io_fail(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "read fail"), true);
        CHECK_FALSE(reader.read_tensor("blk.0.attn_q.weight").ok());
        CHECK_FALSE(reader.read_tensor_into("blk.0.ffn_down.weight", dst2).ok());
    }
    {
        ScopedFault corrupt(kFaultCorruptValcache, Status::Error(ErrorCode::CorruptFormat, "injected"), true);
        CHECK_FALSE(ValcacheReader::open(cache_path, fp, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled).ok());
    }

    // Invalidation checks
    {
        auto fp_mtime = fp; fp_mtime.mtime_ns += 1;
        CHECK(ValcacheReader::open(cache_path, fp_mtime, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled).error_code() == ErrorCode::StaleCache);
    }
    {
        auto fp_size = fp; fp_size.file_size += 4096;
        CHECK(ValcacheReader::open(cache_path, fp_size, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled).error_code() == ErrorCode::StaleCache);
    }
    {
        auto fp_hash = fp; fp_hash.header_hash ^= 1ULL;
        CHECK(ValcacheReader::open(cache_path, fp_hash, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled).error_code() == ErrorCode::StaleCache);
    }
    CHECK(ValcacheReader::open(cache_path, fp, GpuArch::Gfx11, WeightLayout::RdnaQ4kTiled).error_code() == ErrorCode::StaleCache);
    CHECK(ValcacheReader::open(cache_path, fp, GpuArch::Gfx12, WeightLayout::RdnaPlanar64).error_code() == ErrorCode::StaleCache);

    auto orig_bytes = fs.read_all(cache_path);
    REQUIRE(orig_bytes.ok());

    auto write_and_open = [&](const std::string& name, const std::vector<uint8_t>& buf) {
        const auto p = tmp_dir / name;
        REQUIRE(fs.write_all(p, buf).ok());
        return ValcacheReader::open(p, fp, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled);
    };

    // File < 4 KiB
    CHECK(write_and_open("tiny.valcache", std::vector<uint8_t>(100, 0)).error_code() == ErrorCode::CorruptFormat);

    // Checksum corruption
    {
        auto bad = orig_bytes.value();
        bad[70] ^= 0x01;
        CHECK(write_and_open("bad_crc.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }

    // Bad magic
    {
        auto bad = orig_bytes.value();
        bad[0] = 'X';
        CHECK(write_and_open("bad_magic.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }

    // Wrong version
    {
        auto bad = orig_bytes.value();
        uint32_t ver99 = 99;
        std::memcpy(bad.data() + 8, &ver99, 4);
        CHECK(write_and_open("ver99.valcache", bad).error_code() == ErrorCode::StaleCache);
    }

    // Misaligned header_bytes (4100)
    {
        auto bad = orig_bytes.value();
        uint32_t hb = 4100;
        std::memcpy(bad.data() + 12, &hb, 4);
        CHECK(write_and_open("bad_hb.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }

    // Excessive tensor_count
    {
        auto bad = orig_bytes.value();
        uint32_t tc = 500'000;
        std::memcpy(bad.data() + 52, &tc, 4);
        CHECK(write_and_open("huge_tc.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }

    // Re-signed directory corruption: unaligned tensor file_offset (4097)
    {
        auto bad = orig_bytes.value();
        // Entry 0 starts at byte 64: name_len(4) + 19 + quant(4) + layout(4) + ndims(4) + dims(32) = +67 -> offset at 131
        uint64_t unaligned_off = 4097;
        std::memcpy(bad.data() + 64 + 4 + 19 + 4 + 4 + 4 + 32, &unaligned_off, 8);
        resign_valcache_header(bad, 4096);
        CHECK(write_and_open("unaligned_off.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }

    // Re-signed directory corruption: invalid n_dims = 9
    {
        auto bad = orig_bytes.value();
        uint32_t bad_ndims = 9;
        std::memcpy(bad.data() + 64 + 4 + 19 + 4 + 4, &bad_ndims, 4);
        resign_valcache_header(bad, 4096);
        CHECK(write_and_open("bad_ndims.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }

    // Re-signed directory corruption: zero name_len, misaligned padded_size, file_offset < header_bytes, padded < byte_size, duplicate name
    {
        auto bad = orig_bytes.value();
        uint32_t zero = 0;
        std::memcpy(bad.data() + 64, &zero, 4);
        resign_valcache_header(bad, 4096);
        CHECK(write_and_open("bad_name.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }
    {
        auto bad = orig_bytes.value();
        uint64_t bad_pad = 123;
        std::memcpy(bad.data() + 64 + 4 + 19 + 4 + 4 + 4 + 32 + 16, &bad_pad, 8);
        resign_valcache_header(bad, 4096);
        CHECK(write_and_open("bad_pad.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }
    {
        auto bad = orig_bytes.value();
        uint64_t low_off = 0;
        std::memcpy(bad.data() + 64 + 4 + 19 + 4 + 4 + 4 + 32, &low_off, 8);
        resign_valcache_header(bad, 4096);
        CHECK(write_and_open("low_off.valcache", bad).error_code() == ErrorCode::CorruptFormat);
    }
    {
        auto bad = orig_bytes.value();
        // Rename entry 1 ("blk.0.ffn_down.weight" = 21 bytes) to same name as entry 0? Easier: make entry 0 & 1 share exact length "blk.0.attn_q.weight"
        ValcacheWriter wdup;
        REQUIRE(wdup.begin(tmp_dir / "dup_src.valcache", fp, GpuArch::Gfx12, WeightLayout::RdnaQ4kTiled).ok());
        REQUIRE(wdup.add_tensor({"t0", GgufQuantType::F32, WeightLayout::RawGguf, 1, {4, 1, 1, 1}, t1_data}).ok());
        REQUIRE(wdup.add_tensor({"t1", GgufQuantType::F32, WeightLayout::RawGguf, 1, {4, 1, 1, 1}, t1_data}).ok());
        REQUIRE(wdup.finalize(&fs).ok());
        auto dup_bytes = fs.read_all(tmp_dir / "dup_src.valcache").value();
        // Entry 0 is 70 bytes starting at 64 -> Entry 1 starts at 134, name at 138 ("t1" -> "t0")
        dup_bytes[138 + 1] = '0';
        resign_valcache_header(dup_bytes, 4096);
        CHECK(write_and_open("dup_entry.valcache", dup_bytes).error_code() == ErrorCode::CorruptFormat);
    }

    // Truncated payload
    {
        auto trunc = orig_bytes.value();
        trunc.resize(4096 + 100);
        CHECK(write_and_open("trunc.valcache", trunc).error_code() == ErrorCode::CorruptFormat);
    }

    CHECK(weight_layout_name(WeightLayout::RawGguf) == "RawGguf");
    CHECK(weight_layout_name(WeightLayout::RdnaQ4kTiled) == "RdnaQ4kTiled");
    CHECK(weight_layout_name(WeightLayout::RdnaPlanar64) == "RdnaPlanar64");
    CHECK(weight_layout_name(WeightLayout::RdnaMxfp4Tiled) == "RdnaMxfp4Tiled");
    CHECK(weight_layout_name(WeightLayout::RdnaTile32x256) == "RdnaTile32x256");
    CHECK(weight_layout_name(static_cast<WeightLayout>(99)) == "Unknown");

    std::filesystem::remove_all(tmp_dir, ec);
}
