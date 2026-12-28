#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <cstdint>
#include <memory>
#include <string_view>

namespace valinor::core {

enum class ThrottleLevel : uint8_t {
    Normal   = 0,
    Warm     = 1,
    Critical = 2,
};

[[nodiscard]] std::string_view throttle_level_name(ThrottleLevel level) noexcept;

struct HealthReading {
    double   max_temp_c          = 0.0;
    bool     temp_available      = false;
    double   vram_pressure_ratio = 0.0;
    bool     vram_available      = false;
    uint64_t vram_used_mib       = 0;
    uint64_t vram_budget_mib     = 0;
};

struct HealthGuardConfig {
    bool     enabled              = true;
    double   thermal_soft_c       = 88.0;
    double   thermal_hard_c       = 95.0;
    double   thermal_hysteresis_c = 5.0;
    double   vram_soft_ratio      = 0.92;
    double   vram_hard_ratio      = 0.97;
    double   vram_recover_ratio   = 0.85;
    uint32_t critical_cooldown_ms = 25u;
    uint32_t poll_interval_ms     = 500u;
};

struct HealthDecision {
    ThrottleLevel level            = ThrottleLevel::Normal;
    uint32_t      max_active_slots = 1u;
    uint32_t      draft_n_max_cap  = 0u;
    uint32_t      cooldown_ms      = 0u;
    HealthReading last_reading{};
    uint64_t      sensor_errors    = 0u;

    [[nodiscard]] bool throttled() const noexcept {
        return level != ThrottleLevel::Normal;
    }
};

// Injectable thermal/VRAM sensor for deterministic Zone 1 unit testing (ADR-0009, ADR-0010).
class IHealthSensor {
public:
    virtual ~IHealthSensor() = default;
    [[nodiscard]] virtual Result<HealthReading> read() = 0;
};

// OS-level thermal/VRAM probe implemented in hw_probe_linux.cpp / hw_probe_win.cpp.
[[nodiscard]] Result<HealthReading> probe_os_health();

class RealHealthSensor final : public IHealthSensor {
public:
    [[nodiscard]] Result<HealthReading> read() override;
};

// Hysteresis state machine protecting GPUs against thermal runaway and VRAM exhaustion.
class SystemHealthGuard {
public:
    explicit SystemHealthGuard(
        HealthGuardConfig cfg = {},
        std::shared_ptr<IHealthSensor> sensor = nullptr,
        std::shared_ptr<const IClock> clock = nullptr);

    [[nodiscard]] HealthDecision evaluate(
        uint32_t configured_slots,
        uint32_t base_draft_n_max,
        bool force_poll = false);

    [[nodiscard]] HealthDecision apply_reading(
        const HealthReading& reading,
        uint32_t configured_slots,
        uint32_t base_draft_n_max);

    [[nodiscard]] const HealthGuardConfig& config() const noexcept { return cfg_; }
    void update_config(const HealthGuardConfig& cfg) noexcept;

    [[nodiscard]] ThrottleLevel level() const noexcept { return level_; }
    [[nodiscard]] const HealthDecision& last_decision() const noexcept { return last_decision_; }

private:
    HealthDecision make_decision(uint32_t configured_slots, uint32_t base_draft_n_max) const noexcept;

    HealthGuardConfig              cfg_{};
    std::shared_ptr<IHealthSensor> sensor_;
    std::shared_ptr<const IClock>  clock_;
    ThrottleLevel                  level_         = ThrottleLevel::Normal;
    HealthReading                  last_reading_{};
    HealthDecision                 last_decision_{};
    uint64_t                       sensor_errors_ = 0u;
    int64_t                        last_poll_ns_  = 0;
    bool                           has_polled_    = false;
};

} // namespace valinor::core
