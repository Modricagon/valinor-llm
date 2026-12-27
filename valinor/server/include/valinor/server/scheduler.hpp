#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/output_parser.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Slot-Indexed ServerScheduler (ADR-0007, TSan-Clean)
//   - SlotContext[] array (S = 1 active slot in M1, ready for M1B --parallel N)
//   - FIFO queue + dedicated worker thread (single-owner GPU execution = 0 data races)
//   - Per-request atomic cancellation (immediate abort on SSE client disconnect)
//   - O(1) Radix prefix reuse across turns, XGrammar GPU bitmasks, live /dev/reconfigure
// ---------------------------------------------------------------------------

struct StreamEvent {
    enum class Kind : uint8_t {
        Delta     = 0,
        Completed = 1,
        Error     = 2,
    };

    Kind            kind = Kind::Delta;
    OutputDelta     delta{};
    InferenceResult result{};
    core::Status    error = core::Status::Ok();
};

class JobHandle {
public:
    struct Channel {
        std::string             request_id;
        std::mutex              mu;
        std::condition_variable cv;
        std::deque<StreamEvent> events;
        bool                    closed = false;
        std::atomic<bool>       cancelled{false};
    };

    explicit JobHandle(std::shared_ptr<Channel> ch) noexcept : ch_(std::move(ch)) {}

    [[nodiscard]] const std::string& request_id() const noexcept {
        static const std::string kEmpty;
        return ch_ ? ch_->request_id : kEmpty;
    }

    // Pops next StreamEvent, blocking until available. Returns false once channel closes empty.
    [[nodiscard]] bool pop_event(StreamEvent& out);

    // Blocks until completion for non-streaming requests.
    [[nodiscard]] core::Result<InferenceResult> wait_for_result();

    // Immediately signals the scheduler to abort this request cleanly.
    void cancel() noexcept;

    [[nodiscard]] bool is_cancelled() const noexcept {
        return ch_ && ch_->cancelled.load(std::memory_order_acquire);
    }

private:
    std::shared_ptr<Channel> ch_;
};

struct SchedulerConfig {
    std::string model_id;
    uint32_t    num_slots              = 1u; // S = 1 in M1
    bool        enable_grammar_cache   = true;
    ParserFormat forced_parser_format  = ParserFormat::Plain;
    bool        auto_detect_parser     = true;
};

class ServerScheduler {
public:
    ServerScheduler(
        SchedulerConfig cfg,
        std::unique_ptr<engine::IModelRunner> runner,
        std::unique_ptr<engine::IDrafter> drafter,
        engine::vocab::Tokenizer tokenizer,
        ChatTemplateEngine chat_template,
        RuntimeConfigStore* runtime_config,
        const core::IClock* clock = nullptr);

    ~ServerScheduler();

    ServerScheduler(const ServerScheduler&) = delete;
    ServerScheduler& operator=(const ServerScheduler&) = delete;

    void start();
    void stop();

    [[nodiscard]] JobHandle submit(InferenceRequest req);

    // Synchronously applies /dev/reconfigure runner mutations on the worker thread (TSan-clean).
    [[nodiscard]] core::Status apply_reconfigure(const ReconfigureActions& actions);

    [[nodiscard]] bool is_busy() const noexcept;

    [[nodiscard]] ServerMetricsSnapshot metrics_snapshot() const;

    [[nodiscard]] std::string model_id() const { return cfg_.model_id; }
    [[nodiscard]] std::string architecture() const;
    [[nodiscard]] uint32_t    max_ctx() const noexcept;
    [[nodiscard]] uint32_t    world_size() const noexcept;

private:
    struct SlotContext {
        uint32_t    slot_id          = 0u;
        uint32_t    seq_id           = 0u;
        SlotPhase   phase            = SlotPhase::Idle;
        std::string request_id;
        std::string api_key_name;
        uint32_t    prompt_tokens    = 0u;
        uint32_t    prompt_processed = 0u;
        uint32_t    generated_tokens = 0u;
        double      prompt_tok_per_s = 0.0;
        double      decode_tok_per_s = 0.0;
        double      spec_tok_per_upd = 0.0;
        bool        has_vision       = false;
    };

    struct QueuedJob {
        InferenceRequest                   req;
        std::shared_ptr<JobHandle::Channel> ch;
    };

    struct ControlOp {
        ReconfigureActions      actions{};
        std::mutex              done_mu;
        std::condition_variable done_cv;
        bool                    done   = false;
        core::Status            status = core::Status::Ok();
    };

    void worker_loop();
    void execute_control(ControlOp& op);
    void execute_job(SlotContext& slot, QueuedJob& job);
    void push_event(const std::shared_ptr<JobHandle::Channel>& ch, StreamEvent ev, bool close_after);
    void update_slot_snapshot(const SlotContext& slot);
    void refresh_cached_telemetry();

    SchedulerConfig                           cfg_{};
    std::unique_ptr<engine::IModelRunner>     runner_;
    std::unique_ptr<engine::IDrafter>         drafter_;
    engine::vocab::Tokenizer                  tokenizer_;
    ChatTemplateEngine                        chat_template_;
    engine::spec::GrammarCompilerCache        grammar_cache_;
    RuntimeConfigStore*                       runtime_config_ = nullptr;
    const core::IClock*                       clock_          = nullptr;
    ParserFormat                              parser_format_  = ParserFormat::Plain;

    std::vector<SlotContext>                  slots_;
    mutable std::mutex                        queue_mu_;
    std::condition_variable                   queue_cv_;
    std::deque<QueuedJob>                     job_queue_;
    std::deque<std::shared_ptr<ControlOp>>    control_queue_;
    bool                                      running_        = false;
    bool                                      stop_requested_ = false;
    std::atomic<bool>                         active_job_{false};
    std::thread                               worker_;

    // Metrics & live slot snapshot (protected by state_mu_)
    mutable std::mutex                        state_mu_;
    std::vector<SlotSnapshot>                 slot_snapshots_;
    engine::RunnerTelemetry                   cached_tel_{};
    uint64_t                                  requests_total_         = 0u;
    uint64_t                                  prompt_tokens_total_    = 0u;
    uint64_t                                  generated_tokens_total_ = 0u;
    uint64_t                                  ephemeral_cache_hints_  = 0u;
    uint64_t                                  spec_steps_offset_      = 0u;
    uint64_t                                  spec_accepted_offset_   = 0u;
    std::atomic<uint64_t>                     next_req_seq_{1u};
};

} // namespace valinor::server
