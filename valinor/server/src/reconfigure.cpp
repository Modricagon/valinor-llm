#include "valinor/server/reconfigure.hpp"

#include <cmath>
#include <mutex>

namespace valinor::server {

namespace {

bool is_valid_reasoning_effort(const std::string& v) noexcept {
    return v == "low" || v == "medium" || v == "high" || v == "xhigh";
}

} // namespace

RuntimeConfigStore::RuntimeConfigStore(RuntimeConfigSnapshot initial)
    : cfg_(std::move(initial)) {}

RuntimeConfigSnapshot RuntimeConfigStore::snapshot() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return cfg_;
}

void RuntimeConfigStore::reset(RuntimeConfigSnapshot next) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    cfg_ = std::move(next);
}

bool RuntimeConfigStore::dev_reconfigure_enabled() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return cfg_.dev_reconfigure_enabled;
}

void RuntimeConfigStore::set_dev_reconfigure_enabled(bool enabled) noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    cfg_.dev_reconfigure_enabled = enabled;
}

void RuntimeConfigStore::set_loop_count_silent(uint32_t loop_count) noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    cfg_.loop_count = (loop_count > 0u) ? loop_count : 1u;
}

nlohmann::json RuntimeConfigStore::to_json() const {
    const auto s = snapshot();
    nlohmann::json env_j = nlohmann::json::object();
    for (const auto& [k, v] : s.env_overrides) {
        env_j[k] = v;
    }
    return nlohmann::json{
        {"enabled",            s.dev_reconfigure_enabled},
        {"generation",         s.generation},
        {"no_graphs",          s.no_graphs},
        {"reasoning_effort",   s.reasoning_effort},
        {"reasoning_budget",   s.reasoning_budget},
        {"default_temp",       s.default_temp},
        {"default_top_p",      s.default_top_p},
        {"default_top_k",      s.default_top_k},
        {"default_min_p",      s.default_min_p},
        {"draft_n_max",        s.draft_n_max},
        {"tree_alpha",         s.tree_alpha},
        {"tree_min_p",         s.tree_min_p},
        {"decode_deadline_ms",     s.decode_deadline_ms},
        {"loop_count",             s.loop_count},
        {"idle_unload_sec",        s.idle_unload_sec},
        {"auto_reload_on_request", s.auto_reload_on_request},
        {"enable_prompt_cache",    s.enable_prompt_cache},
        {"profile_roofline",       s.profile_roofline},
        {"env",                std::move(env_j)},
    };
}

core::Result<ReconfigureActions> RuntimeConfigStore::apply_json(const nlohmann::json& body) {
    if (!body.is_object()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "reconfigure body must be a JSON object");
    }

    std::unique_lock<std::shared_mutex> lk(mu_);
    if (!cfg_.dev_reconfigure_enabled) {
        return core::Status::Error(
            core::ErrorCode::PermissionDenied,
            "feature_disabled: enable with --enable-dev-reconfigure or VALINOR_DEV_RECONFIGURE=1");
    }

    RuntimeConfigSnapshot next = cfg_;
    ReconfigureActions    act{};

    if (body.contains("no_graphs")) {
        if (!body["no_graphs"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "no_graphs must be boolean");
        }
        const bool v = body["no_graphs"].get<bool>();
        if (v != next.no_graphs) {
            act.graphs_toggled = true;
            next.no_graphs     = v;
        }
    }
    if (body.contains("reasoning_effort")) {
        if (!body["reasoning_effort"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "reasoning_effort must be string");
        }
        const std::string v = body["reasoning_effort"].get<std::string>();
        if (!is_valid_reasoning_effort(v)) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "reasoning_effort must be one of: low, medium, high, xhigh");
        }
        next.reasoning_effort = v;
    }
    if (body.contains("reasoning_budget")) {
        if (!body["reasoning_budget"].is_number_integer() || body["reasoning_budget"].get<int64_t>() < 0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "reasoning_budget must be >= 0 integer");
        }
        next.reasoning_budget = static_cast<uint32_t>(body["reasoning_budget"].get<int64_t>());
    }
    if (body.contains("default_temp")) {
        if (!body["default_temp"].is_number()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "default_temp must be numeric");
        }
        const float v = body["default_temp"].get<float>();
        if (!(v >= 0.0f)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "default_temp must be >= 0");
        }
        next.default_temp = v;
    }
    if (body.contains("default_top_p")) {
        if (!body["default_top_p"].is_number()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "default_top_p must be numeric");
        }
        const float v = body["default_top_p"].get<float>();
        if (!(v > 0.0f && v <= 1.0f)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "default_top_p must be in (0, 1]");
        }
        next.default_top_p = v;
    }
    if (body.contains("default_top_k")) {
        if (!body["default_top_k"].is_number_integer() || body["default_top_k"].get<int64_t>() < 0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "default_top_k must be >= 0 integer");
        }
        next.default_top_k = static_cast<int32_t>(body["default_top_k"].get<int64_t>());
    }
    if (body.contains("default_min_p")) {
        if (!body["default_min_p"].is_number()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "default_min_p must be numeric");
        }
        const float v = body["default_min_p"].get<float>();
        if (!(v >= 0.0f && v <= 1.0f)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "default_min_p must be in [0, 1]");
        }
        next.default_min_p = v;
    }
    if (body.contains("draft_n_max")) {
        if (!body["draft_n_max"].is_number_integer()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "draft_n_max must be integer");
        }
        const int64_t v = body["draft_n_max"].get<int64_t>();
        if (v < 1 || v > 15) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "draft_n_max must be in [1, 15]");
        }
        if (static_cast<uint32_t>(v) != next.draft_n_max) {
            act.tree_config_changed = true;
            next.draft_n_max        = static_cast<uint32_t>(v);
        }
    }
    if (body.contains("tree_alpha")) {
        if (!body["tree_alpha"].is_number()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "tree_alpha must be numeric");
        }
        const float v = body["tree_alpha"].get<float>();
        if (!(v > 0.0f && v <= 1.0f)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "tree_alpha must be in (0, 1]");
        }
        if (v != next.tree_alpha) {
            act.tree_config_changed = true;
            next.tree_alpha         = v;
        }
    }
    if (body.contains("tree_min_p")) {
        if (!body["tree_min_p"].is_number()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "tree_min_p must be numeric");
        }
        const float v = body["tree_min_p"].get<float>();
        if (!(v >= 0.0f && v <= 1.0f)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "tree_min_p must be in [0, 1]");
        }
        if (v != next.tree_min_p) {
            act.tree_config_changed = true;
            next.tree_min_p         = v;
        }
    }
    if (body.contains("decode_deadline_ms")) {
        if (!body["decode_deadline_ms"].is_number_integer() || body["decode_deadline_ms"].get<int64_t>() < 0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "decode_deadline_ms must be >= 0 integer");
        }
        next.decode_deadline_ms = static_cast<uint32_t>(body["decode_deadline_ms"].get<int64_t>());
    }
    if (body.contains("loop_count")) {
        if (!body["loop_count"].is_number_integer() || body["loop_count"].get<int64_t>() < 1) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop_count must be >= 1 integer");
        }
        const uint32_t v = static_cast<uint32_t>(body["loop_count"].get<int64_t>());
        if (v != next.loop_count) {
            act.loop_count_changed = true;
            next.loop_count        = v;
        }
    }
    if (body.contains("idle_unload_sec")) {
        if (!body["idle_unload_sec"].is_number_integer() || body["idle_unload_sec"].get<int64_t>() < 0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "idle_unload_sec must be >= 0 integer");
        }
        const uint32_t v = static_cast<uint32_t>(body["idle_unload_sec"].get<int64_t>());
        if (v != next.idle_unload_sec) {
            act.idle_unload_changed = true;
            next.idle_unload_sec    = v;
        }
    }
    if (body.contains("auto_reload_on_request")) {
        if (!body["auto_reload_on_request"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "auto_reload_on_request must be boolean");
        }
        const bool v = body["auto_reload_on_request"].get<bool>();
        if (v != next.auto_reload_on_request) {
            act.idle_unload_changed     = true;
            next.auto_reload_on_request = v;
        }
    }
    if (body.contains("enable_prompt_cache")) {
        if (!body["enable_prompt_cache"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "enable_prompt_cache must be boolean");
        }
        next.enable_prompt_cache = body["enable_prompt_cache"].get<bool>();
    }
    if (body.contains("profile_roofline")) {
        if (!body["profile_roofline"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "profile_roofline must be boolean");
        }
        const bool v = body["profile_roofline"].get<bool>();
        if (v != next.profile_roofline) {
            act.profile_roofline_changed = true;
            next.profile_roofline        = v;
        }
    }
    if (body.contains("env")) {
        if (!body["env"].is_object()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "env must be a JSON object");
        }
        for (auto it = body["env"].begin(); it != body["env"].end(); ++it) {
            const std::string& k = it.key();
            const auto&        v = it.value();
            if (v.is_null()) {
                next.env_overrides.erase(k);
            } else if (v.is_string()) {
                next.env_overrides[k] = v.get<std::string>();
            } else if (v.is_boolean()) {
                next.env_overrides[k] = v.get<bool>() ? "1" : "0";
            } else if (v.is_number_integer()) {
                next.env_overrides[k] = std::to_string(v.get<int64_t>());
            } else {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "env[" + k + "] must be string, integer, boolean, or null");
            }
        }
    }

    auto read_action_flag = [&](const char* key, bool& dst) -> core::Status {
        if (body.contains(key)) {
            if (!body[key].is_boolean()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, std::string(key) + " must be boolean");
            }
            dst = body[key].get<bool>();
        }
        return core::Status::Ok();
    };
    if (auto st = read_action_flag("reset_graphs", act.reset_graphs); !st.ok()) return st;
    if (auto st = read_action_flag("clear_kv", act.clear_kv); !st.ok()) return st;
    if (auto st = read_action_flag("clear_prompt_cache", act.clear_prompt_cache); !st.ok()) return st;
    if (auto st = read_action_flag("reset_metrics", act.reset_metrics); !st.ok()) return st;

    next.generation = cfg_.generation + 1u;
    cfg_            = std::move(next);
    return act;
}

} // namespace valinor::server
