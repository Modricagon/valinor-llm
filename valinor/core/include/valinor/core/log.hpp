#pragma once

#include <cstdint>
#include <functional>
#include <string_view>

namespace valinor::core {

enum class LogLevel : uint8_t {
    Trace = 0,
    Debug = 1,
    Info  = 2,
    Warn  = 3,
    Error = 4,
    Fatal = 5,
    Off   = 6,
};

using LogSink = std::function<void(LogLevel level, std::string_view tag, std::string_view message)>;

[[nodiscard]] std::string_view log_level_name(LogLevel level) noexcept;

void set_log_level(LogLevel level) noexcept;
[[nodiscard]] LogLevel get_log_level() noexcept;

// Pass an empty LogSink {} to restore the default stderr sink.
void set_log_sink(LogSink sink);

void log_message(LogLevel level, std::string_view tag, std::string_view message);

void log_printf(LogLevel level, std::string_view tag, const char* fmt, ...)
#if defined(__clang__) || defined(__GNUC__)
    __attribute__((format(printf, 3, 4)))
#endif
;

} // namespace valinor::core
