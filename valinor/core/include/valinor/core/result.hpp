#pragma once

#include <cassert>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace valinor::core {

enum class ErrorCode : uint32_t {
    Ok                  = 0,
    InvalidArgument     = 1,
    NotFound            = 2,
    IoError             = 3,
    CorruptFormat       = 4,
    UnsupportedFormat   = 5,
    UnsupportedHardware = 6,
    OutOfMemory         = 7,
    Overflow            = 8,
    PermissionDenied    = 9,
    StaleCache          = 10,
    InjectedFault       = 11,
    InternalError       = 12,
    Cancelled           = 13,
    ServiceUnavailable  = 14,
};

[[nodiscard]] inline std::string_view error_code_name(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok:                  return "Ok";
        case ErrorCode::InvalidArgument:     return "InvalidArgument";
        case ErrorCode::NotFound:            return "NotFound";
        case ErrorCode::IoError:             return "IoError";
        case ErrorCode::CorruptFormat:       return "CorruptFormat";
        case ErrorCode::UnsupportedFormat:   return "UnsupportedFormat";
        case ErrorCode::UnsupportedHardware: return "UnsupportedHardware";
        case ErrorCode::OutOfMemory:         return "OutOfMemory";
        case ErrorCode::Overflow:            return "Overflow";
        case ErrorCode::PermissionDenied:    return "PermissionDenied";
        case ErrorCode::StaleCache:          return "StaleCache";
        case ErrorCode::InjectedFault:       return "InjectedFault";
        case ErrorCode::InternalError:       return "InternalError";
        case ErrorCode::Cancelled:           return "Cancelled";
        case ErrorCode::ServiceUnavailable:  return "ServiceUnavailable";
    }
    return "Unknown";
}

struct Status {
    ErrorCode   code = ErrorCode::Ok;
    std::string message;

    [[nodiscard]] bool ok() const noexcept { return code == ErrorCode::Ok; }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }

    [[nodiscard]] static Status Ok() { return Status{ErrorCode::Ok, {}}; }
    [[nodiscard]] static Status Error(ErrorCode c, std::string msg) {
        assert(c != ErrorCode::Ok);
        return Status{c, std::move(msg)};
    }
    [[nodiscard]] static Status Cancelled(std::string msg = "cancelled") {
        return Status{ErrorCode::Cancelled, std::move(msg)};
    }

    [[nodiscard]] std::string to_string() const {
        if (ok()) {
            return "Ok";
        }
        std::string out(error_code_name(code));
        if (!message.empty()) {
            out += ": ";
            out += message;
        }
        return out;
    }
};

template <typename T>
class Result {
public:
    Result(T val) : storage_(std::move(val)) {}
    Result(Status err) : storage_(std::move(err)) {
        assert(!std::get<Status>(storage_).ok());
    }

    [[nodiscard]] bool ok() const noexcept { return std::holds_alternative<T>(storage_); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }

    [[nodiscard]] const T& value() const& {
        assert(ok());
        return std::get<T>(storage_);
    }
    [[nodiscard]] T& value() & {
        assert(ok());
        return std::get<T>(storage_);
    }
    [[nodiscard]] T&& value() && {
        assert(ok());
        return std::get<T>(std::move(storage_));
    }

    [[nodiscard]] const Status& status() const {
        if (ok()) {
            static const Status kOk = Status::Ok();
            return kOk;
        }
        return std::get<Status>(storage_);
    }

    [[nodiscard]] ErrorCode error_code() const noexcept {
        return ok() ? ErrorCode::Ok : std::get<Status>(storage_).code;
    }

    [[nodiscard]] T value_or(T fallback) const& {
        return ok() ? std::get<T>(storage_) : std::move(fallback);
    }

private:
    std::variant<T, Status> storage_;
};

} // namespace valinor::core
