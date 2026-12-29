#pragma once

#include "valinor/core/result.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace valinor::core {

// Canonical named fault points (ADR-0010 Zone 2)
inline constexpr std::string_view kFaultHipOom          = "hip_oom";
inline constexpr std::string_view kFaultP2pUnavailable  = "p2p_unavailable";
inline constexpr std::string_view kFaultDiskFull        = "disk_full";
inline constexpr std::string_view kFaultIoReadFail      = "io_read_fail";
inline constexpr std::string_view kFaultIoWriteFail     = "io_write_fail";
inline constexpr std::string_view kFaultCorruptValcache  = "corrupt_valcache";
inline constexpr std::string_view kFaultHwProbeFail      = "hw_probe_fail";
inline constexpr std::string_view kFaultDxgiFactoryStale = "dxgi_factory_stale";
inline constexpr std::string_view kFaultDxgiQueryVmiFail = "dxgi_query_vmi_fail";

class FaultInjector {
public:
    static FaultInjector& instance() noexcept;

    // Zero-cost fast path when no faults are armed.
    [[nodiscard]] bool has_active_faults() const noexcept {
        return active_count_.load(std::memory_order_acquire) != 0;
    }

    void inject_once(std::string_view name,
                     Status err = Status::Error(ErrorCode::InjectedFault, "injected fault"));

    void inject_after(std::string_view name,
                      uint32_t skip_count,
                      uint32_t fail_count,
                      Status err = Status::Error(ErrorCode::InjectedFault, "injected fault"));

    void inject_always(std::string_view name,
                       Status err = Status::Error(ErrorCode::InjectedFault, "injected fault"));

    void clear(std::string_view name);
    void clear_all();

    [[nodiscard]] Status check(std::string_view name);
    [[nodiscard]] uint32_t trigger_count(std::string_view name) const;

private:
    FaultInjector() = default;

    struct Rule {
        uint32_t skip_remaining = 0;
        uint32_t fail_remaining = 0; // UINT32_MAX means always
        uint32_t triggers       = 0;
        Status   error;
    };

    std::atomic<uint32_t>                  active_count_{0};
    mutable std::mutex                     mu_;
    std::unordered_map<std::string, Rule>  rules_;
};

// Move-only RAII guard ensuring test-injected faults are always cleared on scope exit.
class ScopedFault {
public:
    ScopedFault(std::string_view name,
                Status err = Status::Error(ErrorCode::InjectedFault, "injected fault"),
                bool always = false,
                uint32_t skip_count = 0,
                uint32_t fail_count = 1);
    ~ScopedFault();

    ScopedFault(const ScopedFault&) = delete;
    ScopedFault& operator=(const ScopedFault&) = delete;
    ScopedFault(ScopedFault&& other) noexcept;
    ScopedFault& operator=(ScopedFault&& other) noexcept;

private:
    std::string name_;
    bool        active_ = false;
};

} // namespace valinor::core
