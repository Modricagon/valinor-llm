#include "valinor/core/valcache.hpp"
#include "valinor/core/fault_injector.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace valinor::core {

namespace {

constexpr uint32_t kMaxValcacheTensors = 200'000;
constexpr uint32_t kMaxValcacheHeader  = 64U * 1024 * 1024;
constexpr size_t   kFixedHeaderBytes   = 64;

uint64_t align_up_4k(uint64_t v) noexcept {
    constexpr uint64_t kMask = ValcacheHeader::kBlockAlignment - 1;
    return (v + kMask) & ~kMask;
}

void append_bytes(std::vector<uint8_t>& out, const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    out.insert(out.end(), p, p + n);
}

template <typename T>
void append_le(std::vector<uint8_t>& out, T val) {
    static_assert(std::is_trivially_copyable_v<T>);
    append_bytes(out, &val, sizeof(T));
}

template <typename T>
bool read_le(std::span<const uint8_t> buf, size_t& pos, T& out) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    if (pos + sizeof(T) > buf.size()) {
        return false;
    }
    std::memcpy(&out, buf.data() + pos, sizeof(T));
    pos += sizeof(T);
    return true;
}

uint64_t compute_header_checksum(std::span<const uint8_t> header_buf) noexcept {
    // Compute combined CRC32 (low 32) and FNV-1a-64 folded to 32-bit (high 32),
    // zeroing out the 8-byte checksum slot at offset [56..64).
    std::vector<uint8_t> copy(header_buf.begin(), header_buf.end());
    if (copy.size() >= kFixedHeaderBytes) {
        std::memset(copy.data() + 56, 0, 8);
    }
    const uint32_t crc = crc32_ieee(copy);
    const uint64_t fnv = fnv1a_64(copy);
    const uint32_t hi  = static_cast<uint32_t>(fnv ^ (fnv >> 32));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(crc);
}

} // namespace

std::string_view weight_layout_name(WeightLayout layout) noexcept {
    switch (layout) {
        case WeightLayout::RawGguf:        return "RawGguf";
        case WeightLayout::RdnaQ4kTiled:   return "RdnaQ4kTiled";
        case WeightLayout::RdnaPlanar64:   return "RdnaPlanar64";
        case WeightLayout::RdnaMxfp4Tiled: return "RdnaMxfp4Tiled";
        case WeightLayout::RdnaTile32x256: return "RdnaTile32x256";
    }
    return "Unknown";
}

Status ValcacheWriter::begin(
    const std::filesystem::path& output_path,
    const SourceGgufFingerprint& fingerprint,
    GpuArch gpu_arch,
    WeightLayout layout) {
    if (output_path.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "valcache output path cannot be empty");
    }
    if (gpu_arch == GpuArch::Unknown) {
        return Status::Error(ErrorCode::InvalidArgument, "valcache gpu_arch cannot be Unknown");
    }
    begun_       = true;
    output_path_ = output_path;
    fingerprint_ = fingerprint;
    gpu_arch_    = gpu_arch;
    layout_      = layout;
    tensors_.clear();
    return Status::Ok();
}

Status ValcacheWriter::add_tensor(const ValcacheTensorWriteInput& tensor) {
    if (!begun_) {
        return Status::Error(ErrorCode::InvalidArgument, "ValcacheWriter::begin must be called first");
    }
    if (tensor.name.empty() || tensor.name.size() > 4096) {
        return Status::Error(ErrorCode::InvalidArgument, "invalid valcache tensor name");
    }
    if (tensor.n_dims == 0 || tensor.n_dims > 4) {
        return Status::Error(ErrorCode::InvalidArgument, "invalid valcache tensor n_dims");
    }
    for (const auto& existing : tensors_) {
        if (existing.desc.name == tensor.name) {
            return Status::Error(ErrorCode::InvalidArgument, "duplicate tensor in valcache: " + tensor.name);
        }
    }

    StagedTensor st;
    st.desc.name           = tensor.name;
    st.desc.original_quant = tensor.original_quant;
    st.desc.layout         = tensor.layout;
    st.desc.n_dims         = tensor.n_dims;
    st.desc.dims           = tensor.dims;
    st.desc.byte_size      = tensor.payload.size();
    st.desc.padded_size    = align_up_4k(tensor.payload.size());
    st.data.assign(tensor.payload.begin(), tensor.payload.end());
    tensors_.push_back(std::move(st));
    return Status::Ok();
}

Status ValcacheWriter::finalize(const IFileSystem* fs_ptr) {
    if (!begun_) {
        return Status::Error(ErrorCode::InvalidArgument, "ValcacheWriter::begin must be called before finalize");
    }
    RealFileSystem real_fs;
    const IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;

    // 1. Measure serialized directory size to determine 4 KiB-aligned header_bytes.
    uint64_t dir_bytes = 0;
    for (const auto& st : tensors_) {
        // Per entry: name_len(4) + name + quant(4) + layout(4) + n_dims(4) + dims[4](32) +
        //            file_offset(8) + byte_size(8) + padded_size(8) = 68 + name.size()
        dir_bytes += 68ULL + st.desc.name.size();
    }
    const uint64_t header_bytes_u64 = std::max<uint64_t>(
        ValcacheHeader::kBlockAlignment,
        align_up_4k(kFixedHeaderBytes + dir_bytes));
    if (header_bytes_u64 > kMaxValcacheHeader) {
        return Status::Error(ErrorCode::Overflow, "valcache header exceeds maximum size");
    }
    const uint32_t header_bytes = static_cast<uint32_t>(header_bytes_u64);

    // 2. Assign exact 4 KiB-aligned file offsets for every tensor.
    uint64_t cur_offset = header_bytes;
    for (auto& st : tensors_) {
        st.desc.file_offset = cur_offset;
        cur_offset += st.desc.padded_size;
    }

    // 3. Serialize header + directory (zero-padded to header_bytes) and stamp checksum.
    std::vector<uint8_t> image;
    image.reserve(static_cast<size_t>(cur_offset));

    // Fixed header (64 bytes):
    // [0..8)   magic "VALCACHE"
    // [8..12)  version (u32)
    // [12..16) header_bytes (u32)
    // [16..24) source_file_size (u64)
    // [24..32) source_mtime_ns (i64)
    // [32..40) source_header_hash (u64)
    // [40..44) layout (u32)
    // [44..48) gpu_arch (u32)
    // [48..52) flags (u32)
    // [52..56) tensor_count (u32)
    // [56..64) checksum (u64)
    append_bytes(image, ValcacheHeader::kMagic.data(), 8);
    append_le<uint32_t>(image, ValcacheHeader::kFormatVersion);
    append_le<uint32_t>(image, header_bytes);
    append_le<uint64_t>(image, fingerprint_.file_size);
    append_le<int64_t>(image, fingerprint_.mtime_ns);
    append_le<uint64_t>(image, fingerprint_.header_hash);
    append_le<uint32_t>(image, static_cast<uint32_t>(layout_));
    append_le<uint32_t>(image, static_cast<uint32_t>(gpu_arch_));
    append_le<uint32_t>(image, 0u);
    append_le<uint32_t>(image, static_cast<uint32_t>(tensors_.size()));
    append_le<uint64_t>(image, 0ULL); // Checksum placeholder

    for (const auto& st : tensors_) {
        append_le<uint32_t>(image, static_cast<uint32_t>(st.desc.name.size()));
        append_bytes(image, st.desc.name.data(), st.desc.name.size());
        append_le<uint32_t>(image, static_cast<uint32_t>(st.desc.original_quant));
        append_le<uint32_t>(image, static_cast<uint32_t>(st.desc.layout));
        append_le<uint32_t>(image, st.desc.n_dims);
        for (uint64_t d : st.desc.dims) {
            append_le<uint64_t>(image, d);
        }
        append_le<uint64_t>(image, st.desc.file_offset);
        append_le<uint64_t>(image, st.desc.byte_size);
        append_le<uint64_t>(image, st.desc.padded_size);
    }

    // Pad header block to exact 4 KiB boundary.
    image.resize(header_bytes, 0);

    const uint64_t checksum = compute_header_checksum(std::span<const uint8_t>(image.data(), header_bytes));
    std::memcpy(image.data() + 56, &checksum, sizeof(checksum));

    // 4. Append 4 KiB-padded tensor payloads.
    for (const auto& st : tensors_) {
        if (!st.data.empty()) {
            image.insert(image.end(), st.data.begin(), st.data.end());
        }
        const uint64_t pad = st.desc.padded_size - st.desc.byte_size;
        if (pad > 0) {
            image.insert(image.end(), static_cast<size_t>(pad), 0);
        }
    }

    if (Status st = fs.create_directories(output_path_.parent_path()); !st.ok()) {
        return st;
    }
    Status write_st = fs.write_all(output_path_, image);
    if (!write_st.ok()) {
        return write_st;
    }

    begun_ = false;
    tensors_.clear();
    return Status::Ok();
}

Result<ValcacheReader> ValcacheReader::open(
    const std::filesystem::path& path,
    const SourceGgufFingerprint& expected_fingerprint,
    GpuArch expected_arch,
    WeightLayout expected_layout,
    const IFileSystem* fs_ptr) {
    if (Status f = FaultInjector::instance().check(kFaultCorruptValcache); !f.ok()) {
        return f;
    }

    RealFileSystem real_fs;
    const IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;

    auto sz_res = fs.file_size(path);
    if (!sz_res.ok()) {
        return sz_res.status();
    }
    const uint64_t file_size = sz_res.value();
    if (file_size < ValcacheHeader::kBlockAlignment) {
        return Status::Error(ErrorCode::CorruptFormat,
                             "valcache file smaller than 4 KiB header: " + path.string());
    }

    auto fixed_res = fs.read_range(path, 0, kFixedHeaderBytes);
    if (!fixed_res.ok()) {
        return fixed_res.status();
    }
    const auto& fixed = fixed_res.value();
    if (fixed.size() < kFixedHeaderBytes ||
        std::memcmp(fixed.data(), ValcacheHeader::kMagic.data(), 8) != 0) {
        return Status::Error(ErrorCode::CorruptFormat, "invalid VALCACHE magic");
    }

    // Fixed header is already bounds-verified to be exactly kFixedHeaderBytes (64 B).
    auto read_unchecked = [](std::span<const uint8_t> buf, size_t& p, auto& out) noexcept {
        std::memcpy(&out, buf.data() + p, sizeof(out));
        p += sizeof(out);
    };

    ValcacheHeader hdr;
    size_t pos = 8;
    uint32_t raw_layout = 0;
    uint32_t raw_arch   = 0;
    read_unchecked(fixed, pos, hdr.version);
    read_unchecked(fixed, pos, hdr.header_bytes);
    read_unchecked(fixed, pos, hdr.fingerprint.file_size);
    read_unchecked(fixed, pos, hdr.fingerprint.mtime_ns);
    read_unchecked(fixed, pos, hdr.fingerprint.header_hash);
    read_unchecked(fixed, pos, raw_layout);
    read_unchecked(fixed, pos, raw_arch);
    read_unchecked(fixed, pos, hdr.flags);
    read_unchecked(fixed, pos, hdr.tensor_count);
    read_unchecked(fixed, pos, hdr.checksum);

    if (hdr.version != ValcacheHeader::kFormatVersion) {
        return Status::Error(ErrorCode::StaleCache,
                             "VALCACHE format version mismatch (" + std::to_string(hdr.version) + ")");
    }
    const bool hdr_size_ok =
        (hdr.header_bytes >= ValcacheHeader::kBlockAlignment) &&
        ((hdr.header_bytes % ValcacheHeader::kBlockAlignment) == 0) &&
        (hdr.header_bytes <= kMaxValcacheHeader) &&
        (hdr.header_bytes <= file_size);
    if (!hdr_size_ok) {
        return Status::Error(ErrorCode::CorruptFormat, "invalid VALCACHE header_bytes alignment or size");
    }
    if (hdr.tensor_count > kMaxValcacheTensors) {
        return Status::Error(ErrorCode::CorruptFormat, "VALCACHE tensor_count exceeds safety limit");
    }

    hdr.layout   = static_cast<WeightLayout>(raw_layout);
    hdr.gpu_arch = static_cast<GpuArch>(raw_arch);

    // Read full header block and verify checksum before trusting any directory bytes.
    auto hdr_res = fs.read_range(path, 0, hdr.header_bytes);
    if (!hdr_res.ok()) {
        return hdr_res.status();
    }
    const auto& hdr_buf = hdr_res.value();
    if (hdr_buf.size() != hdr.header_bytes) {
        return Status::Error(ErrorCode::CorruptFormat, "short read on VALCACHE header block");
    }

    const uint64_t expected_crc = compute_header_checksum(hdr_buf);
    if (expected_crc != hdr.checksum) {
        return Status::Error(ErrorCode::CorruptFormat, "VALCACHE header checksum mismatch");
    }

    // Validate compatibility against source GGUF fingerprint, GPU arch, and WeightLayout.
    if (hdr.fingerprint != expected_fingerprint) {
        return Status::Error(ErrorCode::StaleCache, "VALCACHE source GGUF fingerprint mismatch");
    }
    if (hdr.gpu_arch != expected_arch) {
        return Status::Error(ErrorCode::StaleCache, "VALCACHE target GPU architecture mismatch");
    }
    if (hdr.layout != expected_layout) {
        return Status::Error(ErrorCode::StaleCache, "VALCACHE weight layout mismatch");
    }

    // Parse tensor directory entries and verify strict 4 KiB alignment and bounds.
    ValcacheReader reader;
    reader.path_   = path;
    reader.header_ = hdr;
    reader.tensors_.reserve(hdr.tensor_count);
    reader.index_.reserve(hdr.tensor_count);

    constexpr size_t kFixedEntryTailBytes = 64; // quant(4)+layout(4)+ndims(4)+dims(32)+off(8)+sz(8)+pad(8)
    size_t dpos = kFixedHeaderBytes;
    for (uint32_t i = 0; i < hdr.tensor_count; ++i) {
        uint32_t name_len = 0;
        if (!read_le(hdr_buf, dpos, name_len) || name_len == 0 || name_len > 4096 ||
            dpos + name_len + kFixedEntryTailBytes > hdr_buf.size()) {
            return Status::Error(ErrorCode::CorruptFormat, "corrupt VALCACHE tensor entry header");
        }
        ValcacheTensorDesc desc;
        desc.name.assign(reinterpret_cast<const char*>(hdr_buf.data() + dpos), name_len);
        dpos += name_len;

        uint32_t raw_q = 0;
        uint32_t raw_l = 0;
        read_unchecked(hdr_buf, dpos, raw_q);
        read_unchecked(hdr_buf, dpos, raw_l);
        read_unchecked(hdr_buf, dpos, desc.n_dims);
        if (desc.n_dims == 0 || desc.n_dims > 4) {
            return Status::Error(ErrorCode::CorruptFormat, "invalid VALCACHE tensor n_dims");
        }
        for (uint64_t& d : desc.dims) {
            read_unchecked(hdr_buf, dpos, d);
        }
        read_unchecked(hdr_buf, dpos, desc.file_offset);
        read_unchecked(hdr_buf, dpos, desc.byte_size);
        read_unchecked(hdr_buf, dpos, desc.padded_size);

        desc.original_quant = get_quant_type_info_raw(raw_q).type;
        desc.layout         = static_cast<WeightLayout>(raw_l);

        const bool entry_bounds_ok =
            ((desc.file_offset % ValcacheHeader::kBlockAlignment) == 0) &&
            ((desc.padded_size % ValcacheHeader::kBlockAlignment) == 0) &&
            (desc.file_offset >= hdr.header_bytes) &&
            (desc.padded_size >= desc.byte_size) &&
            (desc.file_offset <= file_size) &&
            (desc.padded_size <= file_size - desc.file_offset);
        if (!entry_bounds_ok) {
            return Status::Error(ErrorCode::CorruptFormat,
                                 "VALCACHE tensor alignment or bounds invalid for " + desc.name);
        }

        if (reader.index_.find(desc.name) != reader.index_.end()) {
            return Status::Error(ErrorCode::CorruptFormat, "duplicate VALCACHE tensor: " + desc.name);
        }
        reader.index_.emplace(desc.name, reader.tensors_.size());
        reader.tensors_.push_back(std::move(desc));
    }

    return reader;
}

const ValcacheTensorDesc* ValcacheReader::find_tensor(std::string_view name) const noexcept {
    auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

Result<std::vector<uint8_t>> ValcacheReader::read_tensor(
    std::string_view name,
    const IFileSystem* fs_ptr) const {
    const auto* desc = find_tensor(name);
    if (!desc) {
        return Status::Error(ErrorCode::NotFound, "tensor not found in VALCACHE: " + std::string(name));
    }
    RealFileSystem real_fs;
    const IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;
    return fs.read_range(path_, desc->file_offset, static_cast<size_t>(desc->byte_size));
}

Status ValcacheReader::read_tensor_into(
    std::string_view name,
    std::span<uint8_t> destination,
    const IFileSystem* fs_ptr) const {
    const auto* desc = find_tensor(name);
    if (!desc) {
        return Status::Error(ErrorCode::NotFound, "tensor not found in VALCACHE: " + std::string(name));
    }
    if (destination.size() < desc->byte_size) {
        return Status::Error(ErrorCode::InvalidArgument, "destination buffer too small for VALCACHE tensor");
    }
    auto res = read_tensor(name, fs_ptr);
    if (!res.ok()) {
        return res.status();
    }
    if (!res.value().empty()) {
        std::memcpy(destination.data(), res.value().data(), res.value().size());
    }
    return Status::Ok();
}

} // namespace valinor::core
