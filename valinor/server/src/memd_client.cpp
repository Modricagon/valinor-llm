#include "valinor/server/memd_client.hpp"

#include <charconv>
#include <cstring>
#include <string>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace valinor::server {

namespace {

std::string_view strip_crlf(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1u);
    }
    return sv;
}

bool parse_u64_strict(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) {
        return false;
    }
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), out);
    return res.ec == std::errc{} && res.ptr == (sv.data() + sv.size());
}

} // namespace

core::Result<std::string> format_memd_open_request(std::string_view model_path) {
    if (model_path.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "memd model path is empty");
    }
    for (char c : model_path) {
        if (c == '\r' || c == '\n' || c == '\0') {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "memd model path contains forbidden control characters");
        }
    }
    std::string req;
    req.reserve(6u + model_path.size());
    req.append("OPEN ");
    req.append(model_path);
    req.push_back('\n');
    return req;
}

std::string format_memd_status_request() {
    return "STATUS\n";
}

core::Result<MemdOpenReply> parse_memd_open_response(std::string_view line) {
    const std::string_view trimmed = strip_crlf(line);
    if (trimmed.empty()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "empty memd OPEN response");
    }
    if (trimmed.size() >= 3u && trimmed.substr(0u, 3u) == "OK ") {
        uint64_t sz = 0u;
        if (!parse_u64_strict(trimmed.substr(3u), sz)) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "invalid byte size in memd OK reply");
        }
        return MemdOpenReply{true, sz, {}};
    }
    if (trimmed == "OK") {
        return MemdOpenReply{true, 0u, {}};
    }
    if (trimmed.size() >= 4u && trimmed.substr(0u, 4u) == "ERR ") {
        return MemdOpenReply{false, 0u, std::string(trimmed.substr(4u))};
    }
    if (trimmed == "ERR") {
        return MemdOpenReply{false, 0u, "unknown memd error"};
    }
    return core::Status::Error(
        core::ErrorCode::CorruptFormat,
        "unexpected memd OPEN response: " + std::string(trimmed));
}

core::Result<MemdStatus> parse_memd_status_response(std::string_view payload) {
    if (payload.empty()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "empty memd STATUS response");
    }
    MemdStatus st{};
    size_t pos = 0u;
    bool saw_header = false;

    while (pos < payload.size()) {
        size_t nl = payload.find('\n', pos);
        if (nl == std::string_view::npos) {
            nl = payload.size();
        }
        const std::string_view line = strip_crlf(payload.substr(pos, nl - pos));
        pos = (nl < payload.size()) ? (nl + 1u) : payload.size();

        if (line.empty()) {
            continue;
        }
        if (!saw_header) {
            saw_header = true;
            if (line.size() >= 4u && line.substr(0u, 4u) == "ERR ") {
                return core::Status::Error(core::ErrorCode::IoError, std::string(line.substr(4u)));
            }
            if (line == "OK" || (line.size() >= 3u && line.substr(0u, 3u) == "OK ")) {
                if (line.size() > 3u) {
                    uint64_t total = 0u;
                    if (parse_u64_strict(line.substr(3u), total)) {
                        st.total_resident_bytes = total;
                    }
                }
                continue;
            }
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "invalid memd STATUS header: " + std::string(line));
        }

        // Subsequent lines: `<size_bytes> <path>` or `FILE <size_bytes> <path>`
        std::string_view rest = line;
        if (rest.size() >= 5u && rest.substr(0u, 5u) == "FILE ") {
            rest.remove_prefix(5u);
        }
        const size_t sp = rest.find(' ');
        if (sp == std::string_view::npos || sp == 0u || sp + 1u >= rest.size()) {
            continue;
        }
        uint64_t bytes = 0u;
        if (!parse_u64_strict(rest.substr(0u, sp), bytes)) {
            continue;
        }
        st.files.push_back(MemdResidentEntry{std::string(rest.substr(sp + 1u)), bytes});
    }

    if (st.total_resident_bytes == 0u) {
        for (const auto& f : st.files) {
            st.total_resident_bytes += f.size_bytes;
        }
    }
    return st;
}

MappedMemdFile::MappedMemdFile(int fd, const void* mapped_ptr, size_t size_bytes, std::string path) noexcept
    : fd_(fd), mapped_ptr_(mapped_ptr), size_bytes_(size_bytes), path_(std::move(path)) {}

MappedMemdFile::~MappedMemdFile() noexcept {
    reset();
}

MappedMemdFile::MappedMemdFile(MappedMemdFile&& other) noexcept
    : fd_(other.fd_),
      mapped_ptr_(other.mapped_ptr_),
      size_bytes_(other.size_bytes_),
      path_(std::move(other.path_)) {
    other.fd_         = -1;
    other.mapped_ptr_ = nullptr;
    other.size_bytes_ = 0u;
}

MappedMemdFile& MappedMemdFile::operator=(MappedMemdFile&& other) noexcept {
    if (this != &other) {
        reset();
        fd_         = other.fd_;
        mapped_ptr_ = other.mapped_ptr_;
        size_bytes_ = other.size_bytes_;
        path_       = std::move(other.path_);
        other.fd_         = -1;
        other.mapped_ptr_ = nullptr;
        other.size_bytes_ = 0u;
    }
    return *this;
}

void MappedMemdFile::reset() noexcept {
#if defined(__linux__)
    if (mapped_ptr_ != nullptr && size_bytes_ > 0u) {
        ::munmap(const_cast<void*>(mapped_ptr_), size_bytes_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
#endif
    fd_         = -1;
    mapped_ptr_ = nullptr;
    size_bytes_ = 0u;
    path_.clear();
}

bool MemdClient::is_supported_platform() noexcept {
#if defined(__linux__)
    return true;
#else
    return false;
#endif
}

core::Result<MappedMemdFile> MemdClient::open_file(
    const std::filesystem::path& socket_path,
    const std::filesystem::path& model_path) {
#if !defined(__linux__)
    (void)socket_path;
    (void)model_path;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "valinor-memd UNIX socket client is only supported on Linux");
#else
    auto req_res = format_memd_open_request(model_path.string());
    if (!req_res.ok()) {
        return req_res.status();
    }
    const std::string sock_str = socket_path.string();
    if (sock_str.empty() || sock_str.size() >= sizeof(sockaddr_un::sun_path)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid UNIX socket path length");
    }

    int sfd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (sfd < 0) {
        return core::Status::Error(core::ErrorCode::IoError, "socket(AF_UNIX) failed");
    }
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } sock_guard{sfd};

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_str.data(), sock_str.size() + 1u);
    if (::connect(sfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        return core::Status::Error(core::ErrorCode::IoError, "failed to connect to valinor-memd at " + sock_str);
    }

    const std::string& req = req_res.value();
    size_t sent = 0u;
    while (sent < req.size()) {
        const ssize_t w = ::send(sfd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
        if (w <= 0) {
            return core::Status::Error(core::ErrorCode::IoError, "failed writing OPEN request to valinor-memd");
        }
        sent += static_cast<size_t>(w);
    }

    char reply_buf[512]{};
    iovec iov{};
    iov.iov_base = reply_buf;
    iov.iov_len  = sizeof(reply_buf) - 1u;

    union {
        char    buf[CMSG_SPACE(sizeof(int))];
        cmsghdr align;
    } cmsg_storage{};

    msghdr msg{};
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1u;
    msg.msg_control    = cmsg_storage.buf;
    msg.msg_controllen = sizeof(cmsg_storage.buf);

    const ssize_t nread = ::recvmsg(sfd, &msg, MSG_CMSG_CLOEXEC);
    if (nread <= 0) {
        return core::Status::Error(core::ErrorCode::IoError, "failed receiving SCM_RIGHTS reply from valinor-memd");
    }

    int received_fd = -1;
    for (cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm != nullptr; cm = CMSG_NXTHDR(&msg, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS &&
            cm->cmsg_len >= CMSG_LEN(sizeof(int))) {
            std::memcpy(&received_fd, CMSG_DATA(cm), sizeof(int));
            break;
        }
    }

    auto parsed = parse_memd_open_response(std::string_view(reply_buf, static_cast<size_t>(nread)));
    if (!parsed.ok()) {
        if (received_fd >= 0) ::close(received_fd);
        return parsed.status();
    }
    if (!parsed.value().ok) {
        if (received_fd >= 0) ::close(received_fd);
        return core::Status::Error(core::ErrorCode::NotFound, "valinor-memd rejected OPEN: " + parsed.value().error_reason);
    }
    if (received_fd < 0) {
        return core::Status::Error(core::ErrorCode::IoError, "valinor-memd replied OK without SCM_RIGHTS memfd");
    }

    struct stat st{};
    if (::fstat(received_fd, &st) != 0 || st.st_size <= 0) {
        ::close(received_fd);
        return core::Status::Error(core::ErrorCode::IoError, "fstat failed on received memfd");
    }
    const size_t map_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, map_size, PROT_READ, MAP_SHARED, received_fd, 0);
    if (mapped == MAP_FAILED) {
        ::close(received_fd);
        return core::Status::Error(core::ErrorCode::OutOfMemory, "mmap(PROT_READ) failed on received memfd");
    }

    return MappedMemdFile(received_fd, mapped, map_size, model_path.string());
#endif
}

core::Result<MemdStatus> MemdClient::query_status(const std::filesystem::path& socket_path) {
#if !defined(__linux__)
    (void)socket_path;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "valinor-memd UNIX socket client is only supported on Linux");
#else
    const std::string sock_str = socket_path.string();
    if (sock_str.empty() || sock_str.size() >= sizeof(sockaddr_un::sun_path)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid UNIX socket path length");
    }

    int sfd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (sfd < 0) {
        return core::Status::Error(core::ErrorCode::IoError, "socket(AF_UNIX) failed");
    }
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } sock_guard{sfd};

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_str.data(), sock_str.size() + 1u);
    if (::connect(sfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        return core::Status::Error(core::ErrorCode::IoError, "failed to connect to valinor-memd at " + sock_str);
    }

    const std::string req = format_memd_status_request();
    if (::send(sfd, req.data(), req.size(), MSG_NOSIGNAL) != static_cast<ssize_t>(req.size())) {
        return core::Status::Error(core::ErrorCode::IoError, "failed writing STATUS request to valinor-memd");
    }

    std::string payload;
    char buf[1024];
    for (;;) {
        const ssize_t r = ::recv(sfd, buf, sizeof(buf), 0);
        if (r <= 0) {
            break;
        }
        payload.append(buf, static_cast<size_t>(r));
        if (payload.size() > 1024u * 1024u) {
            break;
        }
    }
    return parse_memd_status_response(payload);
#endif
}

} // namespace valinor::server
