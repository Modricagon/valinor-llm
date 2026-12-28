#include "valinor/core/health_guard.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace valinor::core {

std::string_view throttle_level_name(ThrottleLevel level) noexcept {
    switch (level) {
        case ThrottleLevel::Normal:   return "normal";
        case ThrottleLevel::Warm:     return "warm";
        case ThrottleLevel::Critical: return "critical";
    }
    return "normal";
}

Result<HealthReading> RealHealthSensor::read() {
    return probe_os_health();
}

SystemHealthGuard::SystemHealthGuard(
    HealthGuardConfig cfg,
    std::shared_ptr<IHealthSensor> sensor,
    std::shared_ptr<const IClock> clock)
    : cfg_(cfg),
      sensor_(sensor ? std::move(sensor) : std::make_shared<RealHealthSensor>()),
      clock_(clock ? std::move(clock) : std::make_shared<RealClock>()) {}

void SystemHealthGuard::update_config(const HealthGuardConfig& cfg) noexcept {
    cfg_ = cfg;
    if (!cfg_.enabled) {
        level_ = ThrottleLevel::Normal;
    }
}

HealthDecision SystemHealthGuard::make_decision(
    uint32_t configured_slots,
    uint32_t base_draft_n_max) const noexcept {
    const uint32_t slots = std::max<uint32_t>(1u, configured_slots);
    HealthDecision d;
    d.level         = cfg_.enabled ? level_ : ThrottleLevel::Normal;
    d.last_reading  = last_reading_;
    d.sensor_errors = sensor_errors_;

    if (!cfg_.enabled || d.level == ThrottleLevel::Normal) {
        d.max_active_slots = slots;
        d.draft_n_max_cap  = base_draft_n_max;
        d.cooldown_ms      = 0u;
    } else if (d.level == ThrottleLevel::Warm) {
        d.max_active_slots = std::max<uint32_t>(1u, slots / 2u);
        d.draft_n_max_cap  = (base_draft_n_max > 0u)
                                 ? std::max<uint32_t>(1u, base_draft_n_max / 2u)
                                 : 0u;
        d.cooldown_ms      = 0u;
    } else {
        d.max_active_slots = 1u;
        d.draft_n_max_cap  = 0u;
        d.cooldown_ms      = cfg_.critical_cooldown_ms;
    }
    return d;
}

HealthDecision SystemHealthGuard::apply_reading(
    const HealthReading& reading,
    uint32_t configured_slots,
    uint32_t base_draft_n_max) {
    last_reading_ = reading;
    if (last_reading_.vram_available) {
        if (!std::isfinite(last_reading_.vram_pressure_ratio)) {
            last_reading_.vram_pressure_ratio = 0.0;
        } else {
            last_reading_.vram_pressure_ratio = std::clamp(last_reading_.vram_pressure_ratio, 0.0, 1.0);
        }
    }
    if (last_reading_.temp_available && !std::isfinite(last_reading_.max_temp_c)) {
        last_reading_.temp_available = false;
        last_reading_.max_temp_c     = 0.0;
    }

    if (!cfg_.enabled) {
        level_         = ThrottleLevel::Normal;
        last_decision_ = make_decision(configured_slots, base_draft_n_max);
        return last_decision_;
    }

    const double soft_c = std::max(1.0, cfg_.thermal_soft_c);
    const double hard_c = std::max(soft_c, cfg_.thermal_hard_c);
    const double hyst_c = std::clamp(cfg_.thermal_hysteresis_c, 0.0, soft_c);

    const double v_soft = std::clamp(cfg_.vram_soft_ratio, 0.0, 1.0);
    const double v_hard = std::clamp(cfg_.vram_hard_ratio, v_soft, 1.0);
    const double v_rec  = std::clamp(cfg_.vram_recover_ratio, 0.0, v_soft);

    const bool temp_crit = last_reading_.temp_available && (last_reading_.max_temp_c >= hard_c);
    const bool vram_crit = last_reading_.vram_available && (last_reading_.vram_pressure_ratio >= v_hard);
    const bool temp_warm = last_reading_.temp_available && (last_reading_.max_temp_c >= soft_c);
    const bool vram_warm = last_reading_.vram_available && (last_reading_.vram_pressure_ratio >= v_soft);

    const bool temp_cool = !last_reading_.temp_available || (last_reading_.max_temp_c < (soft_c - hyst_c));
    const bool vram_cool = !last_reading_.vram_available || (last_reading_.vram_pressure_ratio < v_rec);

    if (temp_crit || vram_crit) {
        level_ = ThrottleLevel::Critical;
    } else if (level_ == ThrottleLevel::Critical) {
        if (temp_cool && vram_cool) {
            level_ = ThrottleLevel::Normal;
        } else {
            const bool temp_below_crit = !last_reading_.temp_available ||
                                         (last_reading_.max_temp_c < (hard_c - hyst_c));
            const bool vram_below_soft = !last_reading_.vram_available ||
                                         (last_reading_.vram_pressure_ratio < v_soft);
            if (temp_below_crit && vram_below_soft) {
                level_ = ThrottleLevel::Warm;
            }
        }
    } else if (temp_warm || vram_warm) {
        level_ = ThrottleLevel::Warm;
    } else if (level_ == ThrottleLevel::Warm) {
        if (temp_cool && vram_cool) {
            level_ = ThrottleLevel::Normal;
        }
    } else {
        level_ = ThrottleLevel::Normal;
    }

    last_decision_ = make_decision(configured_slots, base_draft_n_max);
    return last_decision_;
}

HealthDecision SystemHealthGuard::evaluate(
    uint32_t configured_slots,
    uint32_t base_draft_n_max,
    bool force_poll) {
    if (!cfg_.enabled) {
        level_         = ThrottleLevel::Normal;
        last_decision_ = make_decision(configured_slots, base_draft_n_max);
        return last_decision_;
    }

    const int64_t now_ns  = clock_->steady_ns();
    const int64_t poll_ns = static_cast<int64_t>(cfg_.poll_interval_ms) * 1'000'000LL;
    if (has_polled_ && !force_poll && poll_ns > 0 && (now_ns - last_poll_ns_) < poll_ns) {
        last_decision_ = make_decision(configured_slots, base_draft_n_max);
        return last_decision_;
    }

    last_poll_ns_ = now_ns;
    has_polled_   = true;

    auto res = sensor_->read();
    if (!res.ok()) {
        ++sensor_errors_;
        last_decision_ = make_decision(configured_slots, base_draft_n_max);
        return last_decision_;
    }
    return apply_reading(res.value(), configured_slots, base_draft_n_max);
}

} // namespace valinor::core
