#include "valinor/server/scheduler.hpp"

#include "valinor/engine/models/muse_glimmer.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace valinor::server {

namespace {

std::string make_request_id(ApiProtocol proto, uint64_t seq) {
    switch (proto) {
        case ApiProtocol::OpenAiCompletions:     return "cmpl-valinor-" + std::to_string(seq);
        case ApiProtocol::OpenAiChatCompletions: return "chatcmpl-valinor-" + std::to_string(seq);
        case ApiProtocol::AnthropicMessages:     return "msg_valinor_" + std::to_string(seq);
        case ApiProtocol::OpenAiResponses:       return "resp_valinor_" + std::to_string(seq);
    }
    return "req-valinor-" + std::to_string(seq);
}

int64_t now_steady_ns(const core::IClock* clk) {
    if (clk != nullptr) {
        return clk->steady_ns();
    }
    core::RealClock rc;
    return rc.steady_ns();
}

int64_t now_epoch_sec(const core::IClock* clk) {
    if (clk != nullptr) {
        return clk->system_epoch_ns() / 1'000'000'000LL;
    }
    core::RealClock rc;
    return rc.system_epoch_ns() / 1'000'000'000LL;
}

} // namespace

// ---------------------------------------------------------------------------
// JobHandle
// ---------------------------------------------------------------------------
bool JobHandle::pop_event(StreamEvent& out) {
    if (!ch_) {
        return false;
    }
    std::unique_lock<std::mutex> lk(ch_->mu);
    ch_->cv.wait(lk, [&]() { return !ch_->events.empty() || ch_->closed; });
    if (ch_->events.empty()) {
        return false;
    }
    out = std::move(ch_->events.front());
    ch_->events.pop_front();
    return true;
}

core::Result<InferenceResult> JobHandle::wait_for_result() {
    StreamEvent ev{};
    while (pop_event(ev)) {
        if (ev.kind == StreamEvent::Kind::Completed) {
            return std::move(ev.result);
        }
        if (ev.kind == StreamEvent::Kind::Error) {
            return ev.error;
        }
    }
    return core::Status::Error(core::ErrorCode::InternalError, "request channel closed before completion");
}

void JobHandle::cancel() noexcept {
    if (!ch_) {
        return;
    }
    ch_->cancelled.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(ch_->mu);
    ch_->cv.notify_all();
}

// ---------------------------------------------------------------------------
// ServerScheduler
// ---------------------------------------------------------------------------
ServerScheduler::ServerScheduler(
    SchedulerConfig cfg,
    std::unique_ptr<engine::IModelRunner> runner,
    std::unique_ptr<engine::IDrafter> drafter,
    engine::vocab::Tokenizer tokenizer,
    ChatTemplateEngine chat_template,
    RuntimeConfigStore* runtime_config,
    const core::IClock* clock)
    : cfg_(std::move(cfg)),
      runner_(std::move(runner)),
      drafter_(std::move(drafter)),
      tokenizer_(std::move(tokenizer)),
      chat_template_(std::move(chat_template)),
      runtime_config_(runtime_config),
      clock_(clock) {
    if (cfg_.model_id.empty() && runner_) {
        cfg_.model_id = runner_->spec().model_name;
    }
    if (cfg_.model_id.empty()) {
        cfg_.model_id = "valinor-model";
    }
    parser_format_ = cfg_.auto_detect_parser
                         ? chat_template_.recommended_parser_format()
                         : cfg_.forced_parser_format;

    const uint32_t n_slots = std::max<uint32_t>(1u, cfg_.num_slots);
    slots_.resize(n_slots);
    slot_snapshots_.resize(n_slots);
    for (uint32_t i = 0u; i < n_slots; ++i) {
        slots_[i].slot_id          = i;
        slots_[i].seq_id           = i + 1u;
        slot_snapshots_[i].slot_id = i;
    }

    if (runner_) {
        if (drafter_) {
            runner_->set_drafter(drafter_.get());
        }
        if (runtime_config_ != nullptr) {
            const auto rc = runtime_config_->snapshot();
            runner_->set_graphs_enabled(!rc.no_graphs);
            if (drafter_) {
                drafter_->set_graphs_enabled(!rc.no_graphs);
            }
            engine::TreeConfig tcfg{};
            tcfg.alpha     = rc.tree_alpha;
            tcfg.min_p     = rc.tree_min_p;
            tcfg.max_nodes = std::clamp<uint32_t>(rc.draft_n_max, 1u, engine::DraftTree::kMaxNodes);
            tcfg.pad_to    = engine::DraftTree::kMaxNodes;
            runner_->set_tree_config(tcfg);
            runner_->set_profile_roofline(rc.profile_roofline);
        }
    }

    if (cfg_.enable_grammar_cache && tokenizer_.valid()) {
        const auto vkind = tokenizer_.uses_gpt2_byte_encoding()
                               ? engine::spec::GrammarVocabKind::ByteLevel
                               : engine::spec::GrammarVocabKind::Raw;
        auto gc = engine::spec::GrammarCompilerCache::create(
            tokenizer_.raw_vocab(), vkind, tokenizer_.eog_token_ids(false), 2);
        if (gc.ok()) {
            grammar_cache_ = std::move(gc.value());
        }
    }
    refresh_cached_telemetry();
}

ServerScheduler::~ServerScheduler() {
    stop();
}

void ServerScheduler::start() {
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (running_) {
        return;
    }
    stop_requested_ = false;
    running_        = true;
    worker_         = std::thread([this]() { worker_loop(); });
}

void ServerScheduler::stop() {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (!running_) {
            return;
        }
        stop_requested_ = true;
        // Cancel any queued jobs cleanly
        for (auto& j : job_queue_) {
            j.ch->cancelled.store(true, std::memory_order_release);
            push_event(
                j.ch,
                StreamEvent{StreamEvent::Kind::Error, {}, {},
                            core::Status::Error(core::ErrorCode::InternalError, "server shutting down")},
                true);
        }
        job_queue_.clear();
    }
    queue_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        running_ = false;
    }
}

JobHandle ServerScheduler::submit(InferenceRequest req) {
    if (req.request_id.empty()) {
        const uint64_t seq = next_req_seq_.fetch_add(1u, std::memory_order_relaxed);
        req.request_id = make_request_id(req.protocol, seq);
    }
    auto ch = std::make_shared<JobHandle::Channel>();
    ch->request_id = req.request_id;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (!running_ || stop_requested_) {
            push_event(
                ch,
                StreamEvent{StreamEvent::Kind::Error, {}, {},
                            core::Status::Error(core::ErrorCode::InternalError, "scheduler is not running")},
                true);
            return JobHandle(std::move(ch));
        }
        job_queue_.push_back(QueuedJob{std::move(req), ch});
    }
    queue_cv_.notify_one();
    return JobHandle(std::move(ch));
}

core::Status ServerScheduler::apply_reconfigure(const ReconfigureActions& actions) {
    auto op = std::make_shared<ControlOp>();
    op->actions = actions;

    bool is_running = false;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        is_running = running_ && !stop_requested_;
        if (is_running) {
            control_queue_.push_back(op);
        }
    }

    if (!is_running) {
        execute_control(*op);
        return op->status;
    }

    queue_cv_.notify_one();
    std::unique_lock<std::mutex> dlk(op->done_mu);
    op->done_cv.wait(dlk, [&]() { return op->done; });
    return op->status;
}

bool ServerScheduler::is_busy() const noexcept {
    if (active_job_.load(std::memory_order_acquire)) {
        return true;
    }
    std::lock_guard<std::mutex> lk(queue_mu_);
    return !job_queue_.empty();
}

void ServerScheduler::push_event(
    const std::shared_ptr<JobHandle::Channel>& ch,
    StreamEvent ev,
    bool close_after) {
    std::lock_guard<std::mutex> lk(ch->mu);
    ch->events.push_back(std::move(ev));
    if (close_after) {
        ch->closed = true;
    }
    ch->cv.notify_all();
}

void ServerScheduler::update_slot_snapshot(const SlotContext& slot) {
    std::lock_guard<std::mutex> lk(state_mu_);
    if (slot.slot_id < slot_snapshots_.size()) {
        auto& snap            = slot_snapshots_[slot.slot_id];
        snap.slot_id          = slot.slot_id;
        snap.phase            = slot.phase;
        snap.request_id       = slot.request_id;
        snap.api_key_name     = slot.api_key_name;
        snap.prompt_tokens    = slot.prompt_tokens;
        snap.prompt_processed = slot.prompt_processed;
        snap.generated_tokens = slot.generated_tokens;
        snap.prompt_tok_per_s = slot.prompt_tok_per_s;
        snap.decode_tok_per_s = slot.decode_tok_per_s;
        snap.spec_tok_per_upd = slot.spec_tok_per_upd;
        snap.has_vision       = slot.has_vision;
    }
}

void ServerScheduler::refresh_cached_telemetry() {
    if (!runner_) {
        return;
    }
    const auto tel = runner_->telemetry();
    std::lock_guard<std::mutex> lk(state_mu_);
    cached_tel_ = tel;
}

void ServerScheduler::execute_control(ControlOp& op) {
    core::Status st = core::Status::Ok();
    const auto rc = (runtime_config_ != nullptr) ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};

    if (runner_) {
        if (op.actions.graphs_toggled) {
            runner_->set_graphs_enabled(!rc.no_graphs);
            if (drafter_) {
                drafter_->set_graphs_enabled(!rc.no_graphs);
            }
        }
        if (op.actions.reset_graphs) {
            runner_->reset_graphs();
            if (drafter_) {
                drafter_->reset_graphs();
            }
        }
        if (op.actions.clear_kv) {
            runner_->clear_kv();
            if (drafter_) {
                drafter_->reset_state();
            }
        } else if (op.actions.clear_prompt_cache) {
            runner_->clear_prefix_cache();
        }
        if (op.actions.tree_config_changed) {
            engine::TreeConfig tcfg{};
            tcfg.alpha     = rc.tree_alpha;
            tcfg.min_p     = rc.tree_min_p;
            tcfg.max_nodes = std::clamp<uint32_t>(rc.draft_n_max, 1u, engine::DraftTree::kMaxNodes);
            tcfg.pad_to    = engine::DraftTree::kMaxNodes;
            runner_->set_tree_config(tcfg);
        }
        if (op.actions.loop_count_changed) {
            st = runner_->set_loop_count(rc.loop_count);
        }
        if (op.actions.profile_roofline_changed) {
            runner_->set_profile_roofline(rc.profile_roofline);
        }
    }

    if (op.actions.reset_metrics) {
        if (runner_) {
            runner_->reset_roofline_profile();
        }
        const auto tel = runner_ ? runner_->telemetry() : engine::RunnerTelemetry{};
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_tel_             = tel;
        requests_total_         = 0u;
        prompt_tokens_total_    = 0u;
        generated_tokens_total_ = 0u;
        ephemeral_cache_hints_  = 0u;
        spec_steps_offset_      = tel.spec_steps;
        spec_accepted_offset_   = tel.spec_accepted_tokens;
    } else {
        refresh_cached_telemetry();
    }

    {
        std::lock_guard<std::mutex> dlk(op.done_mu);
        op.status = std::move(st);
        op.done   = true;
    }
    op.done_cv.notify_all();
}

void ServerScheduler::worker_loop() {
    while (true) {
        std::shared_ptr<ControlOp> ctrl;
        QueuedJob                  job;
        bool                       has_job = false;

        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [&]() {
                return stop_requested_ || !control_queue_.empty() || !job_queue_.empty();
            });
            if (!control_queue_.empty()) {
                ctrl = std::move(control_queue_.front());
                control_queue_.pop_front();
            } else if (!job_queue_.empty()) {
                job = std::move(job_queue_.front());
                job_queue_.pop_front();
                has_job = true;
            } else if (stop_requested_) {
                break;
            }
        }

        if (ctrl) {
            execute_control(*ctrl);
            continue;
        }
        if (has_job) {
            active_job_.store(true, std::memory_order_release);
            execute_job(slots_[0], job);
            active_job_.store(false, std::memory_order_release);
        }
    }
}

void ServerScheduler::execute_job(SlotContext& slot, QueuedJob& job) {
    if (job.ch->cancelled.load(std::memory_order_acquire)) {
        push_event(
            job.ch,
            StreamEvent{StreamEvent::Kind::Error, {}, {},
                        core::Status::Error(core::ErrorCode::InternalError, "request cancelled before start")},
            true);
        return;
    }
    if (!runner_) {
        push_event(
            job.ch,
            StreamEvent{StreamEvent::Kind::Error, {}, {},
                        core::Status::Error(core::ErrorCode::InternalError, "no model runner loaded")},
            true);
        return;
    }

    const auto rc_snap = (runtime_config_ != nullptr) ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};
    const auto& req    = job.req;

    // 1. Render chat prompt (if chat) & tokenize
    std::vector<int32_t> prompt_tokens;
    if (req.is_chat) {
        auto rendered = chat_template_.render(req.chat_input);
        if (!rendered.ok()) {
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, rendered.status()}, true);
            return;
        }
        auto tok_res = tokenizer_.encode_prompt(rendered.value(), true);
        if (!tok_res.ok()) {
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, tok_res.status()}, true);
            return;
        }
        prompt_tokens = std::move(tok_res.value());
    } else if (!req.raw_prompt_tokens.empty()) {
        prompt_tokens = req.raw_prompt_tokens;
    } else {
        auto tok_res = tokenizer_.encode_prompt(req.raw_prompt, true);
        if (!tok_res.ok()) {
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, tok_res.status()}, true);
            return;
        }
        prompt_tokens = std::move(tok_res.value());
    }

    if (prompt_tokens.empty()) {
        const int32_t fallback_tok = (tokenizer_.bos_token_id() >= 0) ? tokenizer_.bos_token_id() : 0;
        prompt_tokens.push_back(fallback_tok);
    }

    const uint32_t max_ctx_limit = runner_->spec().max_ctx;
    if (max_ctx_limit > 0u && prompt_tokens.size() >= max_ctx_limit) {
        push_event(
            job.ch,
            StreamEvent{StreamEvent::Kind::Error, {}, {},
                        core::Status::Error(
                            core::ErrorCode::InvalidArgument,
                            "prompt length (" + std::to_string(prompt_tokens.size()) +
                            ") exceeds context limit (" + std::to_string(max_ctx_limit) + ")")},
            true);
        return;
    }

    // Clamp max_tokens to remaining context window
    const uint32_t max_allowed_gen =
        (max_ctx_limit > prompt_tokens.size())
            ? static_cast<uint32_t>(max_ctx_limit - prompt_tokens.size())
            : 1u;
    const uint32_t effective_max_tokens = std::min<uint32_t>(req.max_tokens, max_allowed_gen);

    // 2. Optional per-request loop_count override (restored automatically before notifying completion!)
    bool restored_loop = false;
    struct ScopeGuard {
        std::function<void()> fn;
        void run_now() {
            if (fn) {
                auto f = std::move(fn);
                fn = nullptr;
                f();
            }
        }
        ~ScopeGuard() { run_now(); }
    };
    ScopeGuard loop_guard{[&]() {
        if (restored_loop && runner_) {
            (void)runner_->set_loop_count(rc_snap.loop_count);
        }
    }};
    if (req.loop_count_override.has_value() && *req.loop_count_override != rc_snap.loop_count) {
        if (auto st = runner_->set_loop_count(*req.loop_count_override); !st.ok()) {
            loop_guard.run_now();
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, st}, true);
            return;
        }
        restored_loop = true;
    }

    // 3. Optional XGrammar matcher compiled/cached once per schema (RAII detached before notifying completion!)
    std::unique_ptr<engine::spec::GrammarMatcher> matcher;
    auto* muse = dynamic_cast<engine::models::MuseGlimmerRunner*>(runner_.get());
    ScopeGuard grammar_guard{[&]() {
        if (muse != nullptr) {
            muse->set_grammar_matcher(nullptr);
        }
    }};
    if (req.grammar_spec.has_value()) {
        if (!grammar_cache_.valid()) {
            grammar_guard.run_now();
            loop_guard.run_now();
            push_event(
                job.ch,
                StreamEvent{StreamEvent::Kind::Error, {}, {},
                            core::Status::Error(core::ErrorCode::InternalError, "XGrammar cache not initialized")},
                true);
            return;
        }
        auto m_res = grammar_cache_.create_matcher(*req.grammar_spec, false);
        if (!m_res.ok()) {
            grammar_guard.run_now();
            loop_guard.run_now();
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, m_res.status()}, true);
            return;
        }
        matcher = std::make_unique<engine::spec::GrammarMatcher>(std::move(m_res.value()));
        if (muse != nullptr) {
            muse->set_grammar_matcher(matcher.get());
        }
    }

    // 4. Mark slot active (Prefill) & prepare detokenizer + streaming parser
    slot.phase            = SlotPhase::Prefill;
    slot.request_id       = req.request_id;
    slot.api_key_name     = req.api_key_name;
    slot.prompt_tokens    = static_cast<uint32_t>(prompt_tokens.size());
    slot.prompt_processed = 0u;
    slot.generated_tokens = 0u;
    slot.prompt_tok_per_s = 0.0;
    slot.decode_tok_per_s = 0.0;
    slot.has_vision       = req.has_vision_inputs;
    update_slot_snapshot(slot);

    ScopeGuard slot_cleanup{[&]() {
        if (runner_) {
            runner_->free_seq(slot.seq_id);
        }
        slot.phase            = SlotPhase::Idle;
        slot.request_id.clear();
        slot.api_key_name.clear();
        slot.prompt_tokens    = 0u;
        slot.prompt_processed = 0u;
        slot.generated_tokens = 0u;
        slot.has_vision       = false;
        update_slot_snapshot(slot);
    }};

    // For grammar-constrained outputs or raw completions, use Plain pass-through parser.
    OutputParserConfig pcfg{};
    pcfg.format                  = (req.is_chat && !req.grammar_spec.has_value()) ? parser_format_ : ParserFormat::Plain;
    pcfg.reasoning_budget_tokens = req.reasoning_budget_tokens;
    StreamingOutputParser               parser(pcfg);
    engine::vocab::StreamingDetokenizer detok(&tokenizer_);

    InferenceResult final_res{};
    final_res.request_id    = req.request_id;
    final_res.model         = req.model.empty() ? cfg_.model_id : req.model;
    final_res.created_unix  = now_epoch_sec(clock_);
    final_res.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

    const int64_t t_start_ns   = now_steady_ns(clock_);
    int64_t       t_first_ns   = 0;
    bool          hit_stop_seq = false;
    bool          hit_eog      = false;
    std::string   stop_pending;

    bool has_non_empty_stop = false;
    for (const auto& s : req.stop_sequences) {
        if (!s.empty()) {
            has_non_empty_stop = true;
            break;
        }
    }

    auto dispatch_deltas = [&](std::vector<OutputDelta>&& deltas) {
        for (auto& d : deltas) {
            if (d.kind == DeltaKind::Content) {
                final_res.content.append(d.text);
            } else if (d.kind == DeltaKind::Reasoning) {
                final_res.reasoning_content.append(d.text);
            } else if (d.kind == DeltaKind::ToolCall) {
                final_res.tool_calls.push_back(d.tool_call);
            }
            if (req.stream && !job.ch->cancelled.load(std::memory_order_acquire)) {
                push_event(job.ch, StreamEvent{StreamEvent::Kind::Delta, std::move(d), {}, core::Status::Ok()}, false);
            }
        }
    };

    // M5: Exact multi-token stop_sequences holdback buffer.
    // Holds back any trailing suffix of `stop_pending` that matches a proper prefix of
    // any configured stop sequence so partial stop tokens are NEVER leaked to SSE clients.
    auto feed_with_stop_holdback = [&](std::string_view piece, bool is_final_flush) {
        if (!has_non_empty_stop) {
            if (!piece.empty()) {
                dispatch_deltas(parser.feed(piece));
            }
            return;
        }
        if (!piece.empty()) {
            stop_pending.append(piece.data(), piece.size());
        }
        if (stop_pending.empty()) {
            return;
        }

        size_t earliest_match = std::string::npos;
        for (const auto& stop : req.stop_sequences) {
            if (stop.empty()) {
                continue;
            }
            const size_t pos = stop_pending.find(stop);
            if (pos != std::string::npos && (earliest_match == std::string::npos || pos < earliest_match)) {
                earliest_match = pos;
            }
        }
        if (earliest_match != std::string::npos) {
            hit_stop_seq = true;
            if (earliest_match > 0u) {
                dispatch_deltas(parser.feed(std::string_view(stop_pending.data(), earliest_match)));
            }
            stop_pending.clear();
            return;
        }

        if (is_final_flush) {
            dispatch_deltas(parser.feed(stop_pending));
            stop_pending.clear();
            return;
        }

        size_t holdback = 0u;
        for (const auto& stop : req.stop_sequences) {
            if (stop.size() <= 1u) {
                continue;
            }
            const size_t max_k = std::min(stop_pending.size(), stop.size() - 1u);
            for (size_t k = max_k; k > holdback; --k) {
                if (stop_pending.compare(stop_pending.size() - k, k, stop, 0u, k) == 0) {
                    holdback = k;
                    break;
                }
            }
        }
        const size_t safe_len = stop_pending.size() - holdback;
        if (safe_len > 0u) {
            dispatch_deltas(parser.feed(std::string_view(stop_pending.data(), safe_len)));
            stop_pending.erase(0u, safe_len);
        }
    };

    auto handle_token = [&](int32_t tok_id, const engine::spec::CpuSampleResult* cpu_detail) -> bool {
        if (job.ch->cancelled.load(std::memory_order_acquire)) {
            return false;
        }
        const int64_t now_ns = now_steady_ns(clock_);
        if (t_first_ns == 0) {
            t_first_ns            = now_ns;
            slot.phase            = SlotPhase::Decode;
            slot.prompt_processed = slot.prompt_tokens;
            final_res.prompt_ms   = static_cast<double>(t_first_ns - t_start_ns) / 1e6;
            if (final_res.prompt_ms > 0.0) {
                slot.prompt_tok_per_s = static_cast<double>(slot.prompt_tokens) * 1000.0 / final_res.prompt_ms;
            }
        }

        if (tokenizer_.is_eog(tok_id, false)) {
            hit_eog = true;
            return false;
        }

        ++final_res.completion_tokens;
        slot.generated_tokens = final_res.completion_tokens;

        if (cpu_detail != nullptr) {
            TokenLogprobEntry lpe{};
            lpe.token    = tokenizer_.decode_token_bytes(tok_id, false);
            lpe.token_id = tok_id;
            lpe.logprob  = cpu_detail->chosen_logprob;
            for (const auto& alt : cpu_detail->top_logprobs) {
                lpe.top_alternatives.emplace_back(tokenizer_.decode_token_bytes(alt.token_id, false), alt.logprob);
            }
            final_res.logprobs.push_back(std::move(lpe));
        }

        const bool skip_special = (pcfg.format == ParserFormat::Plain);
        std::string piece       = detok.push_token(tok_id, skip_special);
        (void)parser.note_token_generated();

        if (!piece.empty()) {
            feed_with_stop_holdback(piece, false);
        }

        const double dec_ms = static_cast<double>(now_ns - t_first_ns) / 1e6;
        if (dec_ms > 0.0 && final_res.completion_tokens > 0u) {
            slot.decode_tok_per_s = static_cast<double>(final_res.completion_tokens) * 1000.0 / dec_ms;
        }
        if ((final_res.completion_tokens & 3u) == 1u) {
            update_slot_snapshot(slot);
        }

        return !hit_stop_seq;
    };

    // 5. Execute via MuseGlimmerRunner::generate (full GPU/spec/XGrammar/CPU-fallback) or generic IModelRunner
    bool stopped_on_grammar = false;
    bool stopped_on_eos     = false;

    if (muse != nullptr) {
        engine::models::MuseGlimmerRunner::GenerateOptions gopts{};
        gopts.seq_id           = slot.seq_id;
        gopts.prompt_tokens    = prompt_tokens;
        gopts.max_tokens       = effective_max_tokens;
        gopts.sampling         = req.sampling;
        gopts.use_prefix_cache = true;
        gopts.stop_on_eos      = true;
        gopts.is_stop_token    = [&](int32_t tid) { return tokenizer_.is_eog(tid, false); };
        gopts.on_token         = handle_token;

        auto gr = muse->generate(gopts);
        if (!gr.ok()) {
            slot_cleanup.run_now();
            grammar_guard.run_now();
            loop_guard.run_now();
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, gr.status()}, true);
            return;
        }
        final_res.prefix_cached_tokens = gr.value().prefix_matched_tokens;
        stopped_on_grammar             = gr.value().stopped_on_grammar;
        stopped_on_eos                 = gr.value().stopped_on_eos || hit_eog;
    } else {
        // Generic IModelRunner path (used by CPU mock runners & Zone 1/4 CPU server tests)
        const bool has_grammar      = (matcher != nullptr && matcher->valid());
        const bool use_cpu_fallback = req.sampling.requires_cpu_fallback();
        std::vector<uint32_t> mask_buf;
        std::span<const uint32_t> pre_mask;

        if (has_grammar && !matcher->is_terminated()) {
            mask_buf.assign(matcher->bitmask_words(), 0xFFFFFFFFu);
            auto fm = matcher->fill_next_token_bitmask(mask_buf);
            if (!fm.ok()) {
                slot_cleanup.run_now();
                grammar_guard.run_now();
                loop_guard.run_now();
                push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, fm.status()}, true);
                return;
            }
            pre_mask = mask_buf;
        }

        if (drafter_) {
            drafter_->reset_state();
            (void)drafter_->observe_prompt(prompt_tokens);
        }

        engine::ForwardRequest pre{};
        pre.seq_id           = slot.seq_id;
        pre.tokens           = prompt_tokens;
        pre.sampling         = req.sampling.base;
        pre.use_prefix_cache = true;
        pre.grammar_bitmask  = pre_mask;
        pre.history_tokens   = prompt_tokens;
        auto pre_res         = runner_->prefill(pre);
        if (!pre_res.ok()) {
            slot_cleanup.run_now();
            grammar_guard.run_now();
            loop_guard.run_now();
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, pre_res.status()}, true);
            return;
        }
        final_res.prefix_cached_tokens = pre_res.value().prefix_matched_tokens;

        std::vector<int32_t> full_history(prompt_tokens.begin(), prompt_tokens.end());

        auto sample_cpu_if_requested = [&](int32_t runner_tok, uint64_t rng_ctr, std::span<const uint32_t> gmask,
                                           std::optional<engine::spec::CpuSampleResult>& out_detail) -> int32_t {
            out_detail.reset();
            if (!use_cpu_fallback) {
                return runner_tok;
            }
            auto lg = runner_->get_last_logits_f32();
            if (!lg.ok() || lg.value().empty()) {
                return runner_tok;
            }
            auto ext             = req.sampling;
            ext.base.rng_counter = rng_ctr;
            auto sr              = engine::spec::CpuFallbackSampler::sample(lg.value(), ext, full_history, gmask);
            if (!sr.ok()) {
                return runner_tok;
            }
            out_detail = std::move(sr.value());
            return out_detail->token_id;
        };

        if (effective_max_tokens > 0u) {
            std::optional<engine::spec::CpuSampleResult> detail;
            int32_t cur_tok = sample_cpu_if_requested(
                pre_res.value().next_token, req.sampling.base.rng_counter, pre_mask, detail);
            full_history.push_back(cur_tok);
            bool keep_going = handle_token(cur_tok, detail ? &(*detail) : nullptr);

            if (keep_going && has_grammar && !matcher->is_terminated()) {
                auto acc = matcher->accept_token(cur_tok);
                if (!acc.ok()) {
                    slot_cleanup.run_now();
                    grammar_guard.run_now();
                    loop_guard.run_now();
                    push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, acc.status()}, true);
                    return;
                }
                if (matcher->is_terminated()) {
                    stopped_on_grammar = true;
                    keep_going         = false;
                }
            }
            if (keep_going && drafter_ && !use_cpu_fallback) {
                const int32_t s0 = 0;
                (void)drafter_->commit_accepted(
                    std::span<const int32_t>(&cur_tok, 1u),
                    std::span<const int32_t>(&s0, 1u));
            }

            engine::TreeConfig tcfg{};
            tcfg.alpha     = rc_snap.tree_alpha;
            tcfg.min_p     = rc_snap.tree_min_p;
            tcfg.max_nodes = std::clamp<uint32_t>(rc_snap.draft_n_max, 1u, engine::DraftTree::kMaxNodes);
            tcfg.pad_to    = engine::DraftTree::kMaxNodes;
            const engine::runtime::HipStream dummy_stream{};

            uint64_t step = 1u;
            while (keep_going && final_res.completion_tokens < effective_max_tokens) {
                engine::SamplingConfig step_samp = req.sampling.base;
                step_samp.rng_counter            = req.sampling.base.rng_counter + step++;

                bool used_spec = false;
                if (drafter_ && !use_cpu_fallback) {
                    engine::DraftTree tree{};
                    if (drafter_->propose_tree(dummy_stream, cur_tok, nullptr, tcfg, tree).ok() &&
                        tree.n_nodes > 1u) {
                        used_spec = true;
                        std::span<const uint32_t> tree_mask;
                        if (has_grammar && !matcher->is_terminated()) {
                            mask_buf.assign(static_cast<size_t>(tree.pad_to) * matcher->bitmask_words(), 0xFFFFFFFFu);
                            if (matcher->fill_draft_tree_bitmasks(tree, mask_buf).ok()) {
                                tree_mask = mask_buf;
                            }
                        }
                        auto vr = runner_->verify_tree_with_constraints(
                            slot.seq_id, tree, step_samp, false, tree_mask, full_history);
                        if (!vr.ok()) {
                            slot_cleanup.run_now();
                            grammar_guard.run_now();
                            loop_guard.run_now();
                            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, vr.status()}, true);
                            return;
                        }
                        const auto& vout = vr.value();
                        uint32_t committed = 0u;
                        for (uint32_t ai = 0u; ai < vout.accepted_count && final_res.completion_tokens < effective_max_tokens; ++ai) {
                            cur_tok = vout.accepted_tokens[ai];
                            full_history.push_back(cur_tok);
                            ++committed;
                            keep_going = handle_token(cur_tok, nullptr);
                            if (has_grammar && !matcher->is_terminated()) {
                                auto acc = matcher->accept_token(cur_tok);
                                if (!acc.ok()) {
                                    slot_cleanup.run_now();
                                    grammar_guard.run_now();
                                    loop_guard.run_now();
                                    push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, acc.status()}, true);
                                    return;
                                }
                                if (matcher->is_terminated()) {
                                    stopped_on_grammar = true;
                                    keep_going         = false;
                                }
                            }
                            if (!keep_going) {
                                break;
                            }
                        }
                        if (committed > 0u) {
                            (void)drafter_->commit_accepted(
                                std::span<const int32_t>(vout.accepted_tokens.data(), committed),
                                std::span<const int32_t>(vout.accepted_slots.data(), committed));
                        }
                    }
                }

                if (!used_spec) {
                    std::span<const uint32_t> step_mask;
                    if (has_grammar && !matcher->is_terminated()) {
                        mask_buf.assign(matcher->bitmask_words(), 0xFFFFFFFFu);
                        auto fm = matcher->fill_next_token_bitmask(mask_buf);
                        if (!fm.ok()) {
                            slot_cleanup.run_now();
                            grammar_guard.run_now();
                            loop_guard.run_now();
                            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, fm.status()}, true);
                            return;
                        }
                        step_mask = mask_buf;
                    }
                    engine::ForwardRequest dec{};
                    dec.seq_id           = slot.seq_id;
                    dec.tokens           = std::span<const int32_t>(&cur_tok, 1u);
                    dec.sampling         = step_samp;
                    dec.use_prefix_cache = true;
                    dec.grammar_bitmask  = step_mask;
                    dec.history_tokens   = full_history;
                    auto dr              = runner_->decode_step(dec);
                    if (!dr.ok()) {
                        slot_cleanup.run_now();
                        grammar_guard.run_now();
                        loop_guard.run_now();
                        push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, dr.status()}, true);
                        return;
                    }
                    cur_tok = sample_cpu_if_requested(dr.value().next_token, step_samp.rng_counter, step_mask, detail);
                    full_history.push_back(cur_tok);
                    keep_going = handle_token(cur_tok, detail ? &(*detail) : nullptr);
                    if (keep_going && has_grammar && !matcher->is_terminated()) {
                        auto acc = matcher->accept_token(cur_tok);
                        if (!acc.ok()) {
                            slot_cleanup.run_now();
                            grammar_guard.run_now();
                            loop_guard.run_now();
                            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, acc.status()}, true);
                            return;
                        }
                        if (matcher->is_terminated()) {
                            stopped_on_grammar = true;
                            keep_going         = false;
                        }
                    }
                    if (keep_going && drafter_ && !use_cpu_fallback) {
                        const int32_t s0 = 0;
                        (void)drafter_->commit_accepted(
                            std::span<const int32_t>(&cur_tok, 1u),
                            std::span<const int32_t>(&s0, 1u));
                    }
                }
            }
            stopped_on_eos = hit_eog;
        }
    }

    // Flush trailing UTF-8, stop-sequence holdback, & parser buffers
    if (!job.ch->cancelled.load(std::memory_order_acquire)) {
        const std::string tail = detok.flush();
        if (!hit_stop_seq) {
            feed_with_stop_holdback(tail, true);
        }
        dispatch_deltas(parser.finish());
    }

    const int64_t t_end_ns = now_steady_ns(clock_);
    if (t_first_ns == 0) {
        final_res.prompt_ms    = static_cast<double>(t_end_ns - t_start_ns) / 1e6;
        final_res.predicted_ms = 0.0;
    } else {
        final_res.predicted_ms = static_cast<double>(t_end_ns - t_first_ns) / 1e6;
    }

    if (!final_res.tool_calls.empty()) {
        final_res.finish_reason = "tool_calls";
    } else if (stopped_on_eos || stopped_on_grammar || hit_stop_seq) {
        final_res.finish_reason = "stop";
    } else if (final_res.completion_tokens >= effective_max_tokens && effective_max_tokens > 0u) {
        final_res.finish_reason = "length";
    } else {
        final_res.finish_reason = "stop";
    }

    // Update Prometheus counters cleanly
    {
        const auto tel = runner_->telemetry();
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_tel_ = tel;
        ++requests_total_;
        prompt_tokens_total_    += final_res.prompt_tokens;
        generated_tokens_total_ += final_res.completion_tokens;
        if (req.has_ephemeral_cache_hint) {
            ++ephemeral_cache_hints_;
        }
        if (!slot_snapshots_.empty()) {
            slot_snapshots_[slot.slot_id].spec_tok_per_upd = tel.spec_tok_per_update();
        }
    }

    // Restore per-request runner/slot state BEFORE signaling Completed so callers
    // waking on the terminal event observe a strict happens-before release edge.
    slot_cleanup.run_now();
    grammar_guard.run_now();
    loop_guard.run_now();
    push_event(job.ch, StreamEvent{StreamEvent::Kind::Completed, {}, std::move(final_res), core::Status::Ok()}, true);
}

ServerMetricsSnapshot ServerScheduler::metrics_snapshot() const {
    ServerMetricsSnapshot m{};
    m.model_id     = cfg_.model_id;
    m.architecture = architecture();
    m.world_size   = world_size();

    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        m.queued_requests = job_queue_.size();
    }
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        m.requests_total         = requests_total_;
        m.prompt_tokens_total    = prompt_tokens_total_;
        m.generated_tokens_total = generated_tokens_total_;
        m.ephemeral_cache_hints  = ephemeral_cache_hints_;
        m.slots                  = slot_snapshots_;

        const auto& tel = cached_tel_;
        m.spec_steps_total = (tel.spec_steps >= spec_steps_offset_)
                                 ? (tel.spec_steps - spec_steps_offset_)
                                 : tel.spec_steps;
        m.spec_accepted_tokens_total = (tel.spec_accepted_tokens >= spec_accepted_offset_)
                                           ? (tel.spec_accepted_tokens - spec_accepted_offset_)
                                           : tel.spec_accepted_tokens;
        m.kv_blocks_used         = tel.kv_blocks_used;
        m.kv_blocks_total        = tel.kv_blocks_total;
        m.prompt_cache_hits      = tel.prompt_cache_hits;
        m.prompt_cache_entries   = tel.prompt_cache_entries;
        m.prompt_cache_evictions = tel.prompt_cache_evictions;
        for (const auto& rv : tel.rank_vram) {
            m.vram_used_bytes  += rv.total_vram_used_bytes;
            m.vram_total_bytes += rv.total_vram_capacity_bytes;
        }
    }
    if (runner_) {
        m.roofline_profile = runner_->roofline_snapshot();
    }
    return m;
}

std::string ServerScheduler::architecture() const {
    return runner_ ? runner_->spec().architecture : std::string("unknown");
}

uint32_t ServerScheduler::max_ctx() const noexcept {
    return runner_ ? runner_->spec().max_ctx : 0u;
}

uint32_t ServerScheduler::world_size() const noexcept {
    return runner_ ? runner_->world_size() : 1u;
}

} // namespace valinor::server
