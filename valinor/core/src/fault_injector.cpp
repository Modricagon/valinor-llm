#include "valinor/core/fault_injector.hpp"

#include <limits>
#include <utility>

namespace valinor::core {

FaultInjector& FaultInjector::instance() noexcept {
    static FaultInjector inst;
    return inst;
}

void FaultInjector::inject_once(std::string_view name, Status err) {
    inject_after(name, 0, 1, std::move(err));
}

void FaultInjector::inject_after(std::string_view name, uint32_t skip_count, uint32_t fail_count, Status err) {
    if (err.ok()) {
        err = Status::Error(ErrorCode::InjectedFault, std::string("injected fault: ") + std::string(name));
    }
    std::lock_guard<std::mutex> lock(mu_);
    Rule r;
    r.skip_remaining = skip_count;
    r.fail_remaining = fail_count;
    r.triggers       = 0;
    r.error          = std::move(err);
    rules_[std::string(name)] = std::move(r);
    active_count_.store(static_cast<uint32_t>(rules_.size()), std::memory_order_release);
}

void FaultInjector::inject_always(std::string_view name, Status err) {
    inject_after(name, 0, std::numeric_limits<uint32_t>::max(), std::move(err));
}

void FaultInjector::clear(std::string_view name) {
    std::lock_guard<std::mutex> lock(mu_);
    rules_.erase(std::string(name));
    active_count_.store(static_cast<uint32_t>(rules_.size()), std::memory_order_release);
}

void FaultInjector::clear_all() {
    std::lock_guard<std::mutex> lock(mu_);
    rules_.clear();
    active_count_.store(0, std::memory_order_release);
}

Status FaultInjector::check(std::string_view name) {
    if (!has_active_faults()) {
        return Status::Ok();
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = rules_.find(std::string(name));
    if (it == rules_.end()) {
        return Status::Ok();
    }
    Rule& rule = it->second;
    if (rule.skip_remaining > 0) {
        --rule.skip_remaining;
        return Status::Ok();
    }
    if (rule.fail_remaining == 0) {
        return Status::Ok();
    }
    if (rule.fail_remaining != std::numeric_limits<uint32_t>::max()) {
        --rule.fail_remaining;
    }
    ++rule.triggers;
    return rule.error;
}

uint32_t FaultInjector::trigger_count(std::string_view name) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = rules_.find(std::string(name));
    return it == rules_.end() ? 0 : it->second.triggers;
}

ScopedFault::ScopedFault(std::string_view name, Status err, bool always, uint32_t skip_count, uint32_t fail_count)
    : name_(name), active_(true) {
    if (always) {
        FaultInjector::instance().inject_always(name_, std::move(err));
    } else {
        FaultInjector::instance().inject_after(name_, skip_count, fail_count, std::move(err));
    }
}

ScopedFault::~ScopedFault() {
    if (active_) {
        FaultInjector::instance().clear(name_);
    }
}

ScopedFault::ScopedFault(ScopedFault&& other) noexcept
    : name_(std::move(other.name_)), active_(other.active_) {
    other.active_ = false;
}

ScopedFault& ScopedFault::operator=(ScopedFault&& other) noexcept {
    if (this != &other) {
        if (active_) {
            FaultInjector::instance().clear(name_);
        }
        name_         = std::move(other.name_);
        active_       = other.active_;
        other.active_ = false;
    }
    return *this;
}

} // namespace valinor::core
