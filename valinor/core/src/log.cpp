#include "valinor/core/log.hpp"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace valinor::core {

namespace {

std::atomic<uint8_t> g_log_level{static_cast<uint8_t>(LogLevel::Info)};
std::mutex           g_sink_mu;
LogSink              g_log_sink;

} // namespace

std::string_view log_level_name(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO";
        case LogLevel::Warn:  return "WARN";
        case LogLevel::Error: return "ERROR";
        case LogLevel::Fatal: return "FATAL";
        case LogLevel::Off:   return "OFF";
    }
    return "UNKNOWN";
}

void set_log_level(LogLevel level) noexcept {
    g_log_level.store(static_cast<uint8_t>(level), std::memory_order_release);
}

LogLevel get_log_level() noexcept {
    return static_cast<LogLevel>(g_log_level.load(std::memory_order_acquire));
}

void set_log_sink(LogSink sink) {
    std::lock_guard<std::mutex> lock(g_sink_mu);
    g_log_sink = std::move(sink);
}

void log_message(LogLevel level, std::string_view tag, std::string_view message) {
    const LogLevel cur = get_log_level();
    if (cur == LogLevel::Off || static_cast<uint8_t>(level) < static_cast<uint8_t>(cur)) {
        return;
    }

    LogSink sink_copy;
    {
        std::lock_guard<std::mutex> lock(g_sink_mu);
        sink_copy = g_log_sink;
    }

    if (sink_copy) {
        sink_copy(level, tag, message);
        return;
    }

    const std::string_view lvl = log_level_name(level);
    std::fprintf(stderr, "[%.*s][%.*s] %.*s\n",
                 static_cast<int>(lvl.size()), lvl.data(),
                 static_cast<int>(tag.size()), tag.data(),
                 static_cast<int>(message.size()), message.data());
    std::fflush(stderr);
}

void log_printf(LogLevel level, std::string_view tag, const char* fmt, ...) {
    const LogLevel cur = get_log_level();
    if (cur == LogLevel::Off || static_cast<uint8_t>(level) < static_cast<uint8_t>(cur)) {
        return;
    }
    if (!fmt) {
        return;
    }

    char stack_buf[512];
    va_list args;
    va_start(args, fmt);
    va_list args_copy;
    va_copy(args_copy, args);
    const int needed = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, args);
    va_end(args);

    if (needed < 0) {
        va_end(args_copy);
        return;
    }

    if (static_cast<size_t>(needed) < sizeof(stack_buf)) {
        va_end(args_copy);
        log_message(level, tag, std::string_view(stack_buf, static_cast<size_t>(needed)));
        return;
    }

    std::vector<char> heap_buf(static_cast<size_t>(needed) + 1);
    std::vsnprintf(heap_buf.data(), heap_buf.size(), fmt, args_copy);
    va_end(args_copy);
    log_message(level, tag, std::string_view(heap_buf.data(), static_cast<size_t>(needed)));
}

} // namespace valinor::core
