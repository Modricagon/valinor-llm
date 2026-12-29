#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/monitor_store.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Multi-Protocol Valinor HTTP/SSE Server (ADR-0007, ADR-0009)
//   Endpoints:
//     OpenAI:    GET /v1/models, POST /v1/completions, POST /v1/chat/completions
//     Anthropic: POST /v1/messages
//     Responses: POST /v1/responses
//     Control:   GET /health, GET /metrics, GET /api/snapshot,
//                GET /dev/reconfigure, POST /dev/reconfigure
// ---------------------------------------------------------------------------

struct HttpServerConfig {
    std::string host          = "127.0.0.1";
    int         port          = 9931; // 0 => bind to ephemeral port
    uint32_t    http_threads  = 32u;  // Handles 16+ simultaneous SSE streams cleanly
    bool        enable_webui  = true; // Embedded zero-npm valinor/monitor/ UI (opt-out via --no-webui)
};

class ValinorHttpServer {
public:
    ValinorHttpServer(
        HttpServerConfig cfg,
        ServerScheduler* scheduler,
        RuntimeConfigStore* runtime_config,
        ApiKeyStore* api_keys = nullptr,
        const core::IClock* clock = nullptr,
        MonitorStore* monitor_store = nullptr);

    ~ValinorHttpServer();

    ValinorHttpServer(const ValinorHttpServer&) = delete;
    ValinorHttpServer& operator=(const ValinorHttpServer&) = delete;

    // Binds the TCP listening socket (resolves ephemeral port when cfg.port == 0).
    [[nodiscard]] core::Result<int> bind();

    // Starts the HTTP accept loop in a background thread (calls bind() if needed).
    [[nodiscard]] core::Result<int> start_async();

    // Runs the HTTP accept loop blocking on the current thread (calls bind() if needed).
    [[nodiscard]] core::Status run_blocking();

    // Cleanly stops the HTTP server and joins the listener thread if running async.
    void stop();

    [[nodiscard]] int  bound_port() const noexcept { return bound_port_; }
    [[nodiscard]] bool is_running() const noexcept;

private:
    struct Impl;
    void register_routes();

    HttpServerConfig      cfg_{};
    ServerScheduler*      scheduler_      = nullptr;
    RuntimeConfigStore*   runtime_config_ = nullptr;
    ApiKeyStore*          api_keys_       = nullptr;
    const core::IClock*   clock_          = nullptr;
    MonitorStore*         monitor_store_  = nullptr;
    int                   bound_port_     = -1;
    std::unique_ptr<Impl> impl_;
};

} // namespace valinor::server
