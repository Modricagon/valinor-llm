#pragma once

#include "valinor/core/result.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <shared_mutex>
#include <string>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Live Runtime Configuration & /dev/reconfigure Control Contract (ADR-0007, ADR-0009)
//   - Opt-in via --enable-dev-reconfigure or VALINOR_DEV_RECONFIGURE=1 (403 when off)
//   - Thread-safe atomic/epoch snapshot reads & validated live JSON mutations
//   - Signals runner actions (reset_graphs, clear_kv, clear_prompt_cache, reset_metrics)
// ---------------------------------------------------------------------------

struct RuntimeConfigSnapshot {
    bool        dev_reconfigure_enabled   = false;
    uint64_t    generation                = 0u;
    bool        no_graphs                 = false;
    std::string reasoning                 = "auto"; // "auto" | "on" | "off"
    std::string reasoning_preserve        = "auto"; // "auto" | "on" | "off"
    std::string reasoning_effort          = "high"; // "none" | "minimal" | "low" | "medium" | "high" | "xhigh"
    int32_t     reasoning_budget          = -1;     // -1 = unrestricted, 0 = immediate end, > 0 = max thinking tokens
    float       default_temp              = 0.7f;
    float       default_top_p             = 0.9f;
    int32_t     default_top_k             = 40;
    float       default_min_p             = 0.05f;
    float       default_repeat_penalty    = 1.0f;
    int32_t     default_repeat_last_n     = 64;
    float       default_presence_penalty  = 0.0f;
    float       default_frequency_penalty = 0.0f;
    float       default_dry_multiplier    = 0.0f;
    float       default_xtc_probability   = 0.0f;
    float       default_typical_p         = 1.0f;
    int64_t     default_seed              = -1;     // -1 = random per request, >= 0 = deterministic
    uint32_t    draft_n_max               = 15u;    // [0, 15] (0 pauses drafting live)
    float       tree_alpha                = 0.7f;
    float       tree_min_p                = 0.02f;
    uint32_t    decode_deadline_ms        = 0u;
    uint32_t    loop_count                = 1u;
    uint32_t    idle_unload_sec           = 0u;
    bool        auto_reload_on_request    = true;
    bool        enable_prompt_cache       = true;
    bool        profile_roofline          = false;
    bool        disable_fusion            = false;
    bool        dense_f16                 = false;
    bool        wres_fuse                 = true;
    bool        moe_shadow_patch          = false;
    std::map<std::string, std::string> env_overrides;
};

struct ReconfigureActions {
    bool reset_graphs             = false;
    bool clear_kv                 = false;
    bool clear_prompt_cache       = false;
    bool reset_metrics            = false;
    bool graphs_toggled           = false;
    bool loop_count_changed       = false;
    bool idle_unload_changed      = false;
    bool tree_config_changed      = false;
    bool profile_roofline_changed = false;
    bool kernel_toggles_changed   = false;
};

class RuntimeConfigStore {
public:
    explicit RuntimeConfigStore(RuntimeConfigSnapshot initial = {});

    [[nodiscard]] RuntimeConfigSnapshot snapshot() const;
    void                                reset(RuntimeConfigSnapshot next);
    [[nodiscard]] bool                  dev_reconfigure_enabled() const noexcept;
    void                                set_dev_reconfigure_enabled(bool enabled) noexcept;
    void                                set_loop_count_silent(uint32_t loop_count) noexcept;

    [[nodiscard]] nlohmann::json to_json() const;

    [[nodiscard]] core::Result<ReconfigureActions> apply_json(const nlohmann::json& body);

private:
    mutable std::shared_mutex mu_;
    RuntimeConfigSnapshot     cfg_{};
};

} // namespace valinor::server
