#pragma once

#include "valinor/core/hw_probe.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/server/protocol.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Clean-Room Zone 1 Monitor Telemetry & History Store (ADR-0002, ADR-0007)
//   Backs Classic Valinor Web UI routes:
//     - GET /api/snapshot (?history=1) & GET /api/stream (SSE init/snapshot)
//     - GET /api/requests (?limit=N&before=T)
//     - GET /api/summary
//     - GET /api/stats (?range=24h|7d|30d|90d|1y|all)
//     - GET/POST /api/settings
// ---------------------------------------------------------------------------

struct MonitorClientInfo {
    std::string ip;
    std::string via;
    std::string site;
    std::string country;
};

struct CompletedRequestRecord {
    int64_t           pid               = 0;
    std::string       task_id;
    double            t_start           = 0.0;
    double            t_end             = 0.0;
    std::string       model;
    uint32_t          prompt_total      = 0u;
    uint32_t          reused            = 0u;
    uint32_t          prompt_n          = 0u; // True uncached prompt tokens only
    double            prompt_ms         = 0.0;
    bool              has_prompt_timing = false;
    uint32_t          gen_n             = 0u;
    double            gen_ms            = 0.0;
    bool              has_gen_timing    = false;
    uint64_t          draft_generated      = 0u; // Proposed draft tokens (excluding anchor/bonus)
    uint64_t          draft_accepted       = 0u; // Accepted draft tokens (<= draft_generated)
    uint64_t          draft_steps          = 0u; // Speculative verification steps
    uint64_t          draft_emitted_tokens = 0u; // Total emitted tokens across speculative steps (incl. bonus)
    uint64_t          expert_hits       = 0u;
    uint64_t          expert_probes     = 0u;
    uint32_t          n_tokens          = 0u;
    uint32_t          vision_images     = 0u;
    bool              truncated         = false;
    bool              cancelled         = false;
    std::string       api_key_name;
    std::string       finish_reason;
    MonitorClientInfo client{};
};

struct MonitorSettings {
    double                             stream_busy_s   = 0.25;
    double                             stream_idle_s   = 1.0;
    double                             hardware_s      = 1.0;
    int                                live_window_min = 10;
    int                                log_rows        = 12;
    int                                retention_days  = 90;
    bool                               hardware        = true;
    std::string                        disk_path;
    bool                               resolve_dns     = true;
    std::map<std::string, std::string> client_names;
    std::vector<std::string>           proxies;
};

struct MonitorStoreConfig {
    std::filesystem::path     data_dir; // Empty => in-memory only; non-empty => JSONL + settings.json persistence
    int64_t                   pid                    = 0;
    std::string               build_info             = "valinor-native";
    const core::IClock*       clock                  = nullptr;
    const core::IHwProbe*     hw_probe               = nullptr;
    const core::IEnvProvider* env                    = nullptr;
    size_t                    max_in_memory_requests = 4096u;
};

class MonitorStore {
public:
    explicit MonitorStore(MonitorStoreConfig cfg = {});

    // Records a completed or cancelled request into memory (and optional JSONL log).
    void record_request(CompletedRequestRecord rec);

    // Advances the 1 Hz prefill/decode rate history ring and refreshes hardware snapshot if due.
    void tick_sample(const ServerMetricsSnapshot& snap);

    // Attributes client IP cleanly, honoring trusted reverse-proxy headers only for configured proxies.
    [[nodiscard]] MonitorClientInfo resolve_client(
        std::string_view remote_addr,
        std::string_view cf_connecting_ip = {},
        std::string_view x_forwarded_for  = {},
        std::string_view x_real_ip        = {},
        std::string_view host_hdr         = {},
        std::string_view country_hdr      = {}) const;

    // Builds unified /api/snapshot JSON (Classic Web UI schema + all Valinor Native fields).
    [[nodiscard]] nlohmann::json build_snapshot(
        const ServerMetricsSnapshot& snap,
        bool include_history = false);

    // Classic Monitor REST query builders
    [[nodiscard]] nlohmann::json get_requests(int limit = 50, double before = -1.0) const;
    [[nodiscard]] nlohmann::json get_summary() const;
    [[nodiscard]] nlohmann::json get_stats(std::string_view range = "7d") const;
    [[nodiscard]] nlohmann::json get_settings(const ServerMetricsSnapshot& snap) const;

    // Validates, applies live, and optionally persists MonitorSettings updates.
    [[nodiscard]] core::Result<nlohmann::json> update_settings(
        const nlohmann::json& changes,
        const ServerMetricsSnapshot& snap);

    [[nodiscard]] double   stream_interval_sec(bool busy) const noexcept;
    [[nodiscard]] uint32_t live_window_seconds() const noexcept;
    [[nodiscard]] bool     disk_persistence_enabled() const noexcept { return disk_enabled_; }
    [[nodiscard]] int64_t  pid() const noexcept { return pid_; }

private:
    struct DailyRollup {
        std::string day_key;
        std::string client_ip;
        int64_t     requests        = 0;
        int64_t     cancelled       = 0;
        int64_t     truncated       = 0;
        int64_t     prompt_total    = 0;
        int64_t     reused          = 0;
        int64_t     prompt_n        = 0;
        double      prompt_ms       = 0.0;
        int64_t     big_prompt_n    = 0;
        double      big_prompt_ms   = 0.0;
        int64_t     gen_n           = 0;
        int64_t     gen_timed_n     = 0;
        double      gen_ms          = 0.0;
        int64_t     draft_generated = 0;
        int64_t     draft_accepted  = 0;
        int64_t     expert_hits     = 0;
        int64_t     expert_probes   = 0;
        double      busy_s          = 0.0;
        double      t_first         = 0.0;
        double      t_last          = 0.0;

        void accumulate(const CompletedRequestRecord& r) noexcept;
        void merge(const DailyRollup& other) noexcept;
        [[nodiscard]] nlohmann::json to_stats_json() const;
    };

    [[nodiscard]] double      now_unix_s() const noexcept;
    [[nodiscard]] std::string lookup_client_name_locked(const std::string& ip) const;
    [[nodiscard]] nlohmann::json record_to_json_locked(const CompletedRequestRecord& r) const;
    [[nodiscard]] nlohmann::json compute_summary_locked(int64_t filter_pid) const;
    [[nodiscard]] nlohmann::json build_settings_payload_locked(const ServerMetricsSnapshot& snap) const;
    [[nodiscard]] nlohmann::json build_hardware_json_locked(const ServerMetricsSnapshot& snap) const;

    void advance_history_locked(double now_s, const ServerMetricsSnapshot& snap);
    void refresh_hw_if_due(double now_s);
    void resize_window_locked(uint32_t new_window_s);
    void prune_old_locked(double now_s);
    void load_from_disk_locked();
    void append_record_disk_locked(const CompletedRequestRecord& r) const;
    void save_settings_disk_locked() const;

    MonitorStoreConfig cfg_{};
    bool               disk_enabled_ = false;
    std::filesystem::path requests_file_;
    std::filesystem::path settings_file_;
    int64_t            pid_          = 0;
    double             server_since_ = 0.0;

    mutable std::mutex                      mu_;
    MonitorSettings                         settings_{};
    uint32_t                                window_s_      = 600u;
    uint64_t                                hist_seq_      = 0u;
    uint64_t                                hist_rev_      = 0u;
    int64_t                                 last_hist_sec_ = 0;
    std::deque<double>                      hist_prefill_;
    std::deque<double>                      hist_decode_;
    double                                  pending_prefill_pulse_ = 0.0;
    double                                  last_hw_poll_s_ = -1.0;
    bool                                    hw_probe_in_flight_ = false;
    core::HardwareSnapshot                  last_hw_{};
    std::deque<CompletedRequestRecord>      requests_;
    std::map<std::string, DailyRollup>      rollups_;
};

} // namespace valinor::server
