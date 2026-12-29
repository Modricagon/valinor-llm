#include "launcher-assets.h"
#include "launcher-core.h"
#include "platform-dialogs.h"
#include "updater.h"
#include "webview-host.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <shellapi.h>
#endif

using json = nlohmann::json;

namespace {

static std::atomic<bool> g_sig_exit{ false };

static void handle_signal(int) {
    g_sig_exit.store(true);
}

static void send_json(httplib::Response & res, const json & j, int status = 200) {
    res.status = status;
    res.set_header("Cache-Control", "no-store");
    res.set_content(j.dump(), "application/json; charset=utf-8");
}

static json parse_body_or_empty(const httplib::Request & req) {
    if (req.body.empty()) return json::object();
    try {
        json j = json::parse(req.body);
        return j.is_object() ? j : json::object();
    } catch (...) {
        return json::object();
    }
}

static void register_routes(httplib::Server & svr, ValinorLauncherCore & core) {
    // Embedded static web UI assets
    svr.Get(R"(^/(|index\.html|style\.css|app\.js|tooltips\.js|favicon\.svg)$)",
        [](const httplib::Request & req, httplib::Response & res) {
            const auto * a = valinor_launcher_find_asset(req.path.c_str());
            if (!a) {
                res.status = 404;
                res.set_content("Not found", "text/plain");
                return;
            }
            res.set_header("Cache-Control", "no-store");
            res.set_content(reinterpret_cast<const char *>(a->data), a->size, a->content_type);
        });

    // Core State & Telemetry
    svr.Get("/api/state",         [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_full_state_json()); });
    svr.Get("/api/telemetry",     [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_telemetry_json()); });
    svr.Get("/api/vram-estimate", [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_vram_estimate_json()); });
    svr.Get("/api/cli",           [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_cli_preview_json()); });
    svr.Get("/api/models",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_models_json()); });
    svr.Get("/api/profiles",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_profiles_json()); });
    svr.Get("/api/api-keys",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_api_keys_json()); });
    svr.Get("/api/settings",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_settings_json()); });
    svr.Get("/api/update",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_update_json()); });

    svr.Get("/api/logs", [&](const httplib::Request & req, httplib::Response & res) {
        uint64_t since = 0;
        if (req.has_param("since")) {
            since = std::strtoull(req.get_param_value("since").c_str(), nullptr, 10);
        }
        send_json(res, core.get_logs_json(since));
    });

    svr.Post("/api/logs/clear", [&](const httplib::Request &, httplib::Response & res) {
        core.clear_logs();
        send_json(res, { { "ok", true } });
    });

    // Config & Profiles
    svr.Post("/api/config", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        json patch = b.contains("patch") && b["patch"].is_object() ? b["patch"] : b;
        bool recompute = b.value("recompute", true);
        bool overwrite = b.value("overwrite_safe", false);
        json st = core.update_config(patch, recompute, overwrite);
        send_json(res, { { "ok", true }, { "state", st }, { "models", core.get_models_json() } });
    });

    svr.Post("/api/reset-defaults", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, { { "ok", true }, { "state", core.reset_safe_defaults() } });
    });

    svr.Post("/api/copy-cli", [&](const httplib::Request &, httplib::Response & res) {
        json cli = core.get_cli_preview_json();
        bool ok = valinor_copy_to_clipboard(cli.value("cli", ""));
        send_json(res, { { "ok", ok }, { "cli", cli.value("cli", "") } });
    });

    svr.Post("/api/models/rescan", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, { { "ok", true }, { "models", core.rescan_local_models() } });
    });

    svr.Post("/api/profiles/save", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.save_profile(b.value("name", "")));
    });
    svr.Post("/api/profiles/load", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.load_profile(b.value("name", "")));
    });
    svr.Post("/api/profiles/delete", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.delete_profile(b.value("name", "")));
    });

    // Managed Named API Keys
    svr.Post("/api/api-keys/generate", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, core.generate_api_key_json());
    });
    svr.Post("/api/api-keys/settings", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.set_api_keys_require_auth(b.value("require_auth", false)));
    });
    svr.Post("/api/api-keys/add", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.add_api_key(b.value("name", ""), b.value("key", "")));
    });
    svr.Post("/api/api-keys/update", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.update_api_key(b.value("id", ""), b));
    });
    svr.Post("/api/api-keys/delete", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.delete_api_key(b.value("id", "")));
    });
    svr.Post("/api/api-keys/copy", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        json sec = core.get_api_key_secret(b.value("id", ""));
        if (!sec.value("ok", false)) {
            send_json(res, sec);
            return;
        }
        bool copied = valinor_copy_to_clipboard(sec.value("key", ""));
        send_json(res, {
            { "ok", true },
            { "copied_native", copied },
            { "name", sec.value("name", "") },
            { "key", sec.value("key", "") },
        });
    });

    svr.Post("/api/settings", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, { { "ok", true }, { "settings", core.update_settings(b) }, { "state", core.get_full_state_json() } });
    });

    // Native OS Dialogs & URL launcher
    svr.Post("/api/dialog/file", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string p = valinor_dialog_open_file(b.value("title", "Select File"), b.value("filter", "gguf"), b.value("initial_dir", ""));
        send_json(res, { { "ok", !p.empty() }, { "path", p }, { "has_gui", valinor_has_gui_display() } });
    });

    svr.Post("/api/dialog/folder", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string p = valinor_dialog_open_folder(b.value("title", "Select Folder"), b.value("initial_dir", ""));
        send_json(res, { { "ok", !p.empty() }, { "path", p }, { "has_gui", valinor_has_gui_display() } });
    });

    svr.Post("/api/open-url", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string url = b.value("url", "");
        bool ok = (!url.empty() && (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0))
            ? valinor_open_url(url) : false;
        send_json(res, { { "ok", ok } });
    });

    // Server Control & Hot Reload
    svr.Post("/api/server/start",      [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.start_server()); });
    svr.Post("/api/server/stop",       [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.stop_server()); });
    svr.Post("/api/server/restart",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.restart_server()); });
    svr.Post("/api/server/hot-reload", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.trigger_hot_reload(b.value("clear_kv", false), b.value("clear_prompt_cache", false)));
    });

    // ROCm Management
    svr.Post("/api/rocm/set", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.set_rocm_dir(b.value("dir", "")));
    });
    svr.Post("/api/rocm/recheck", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, core.recheck_rocm());
    });
    svr.Post("/api/rocm/download", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.start_therock_download(b.value("gpu_family", "")));
    });

    // Self-Updater & Rollback
    svr.Post("/api/update/check",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.check_for_updates_now()); });
    svr.Post("/api/update/apply",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.start_apply_update()); });
    svr.Post("/api/update/rollback", [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.trigger_rollback()); });
}

static int run_launcher_main(const std::vector<std::string> & args) {
    bool headless         = false;
    bool open_browser     = false;
    bool simulate_no_rocm = false;
    bool self_test        = false;
    bool cli_version      = false;
    bool cli_check_update = false;
    bool cli_update       = false;
    bool cli_rollback     = false;
    std::string ui_host   = "127.0.0.1";
    int         ui_port   = 0; // 0 = ephemeral guaranteed-free port
    std::string test_model;

    for (size_t i = 1; i < args.size(); ++i) {
        const std::string & a = args[i];
        if (a == "--headless" || a == "--web")              headless = true;
        else if (a == "--open-browser")                     open_browser = true;
        else if (a == "--simulate-no-rocm")                 simulate_no_rocm = true;
        else if (a == "--self-test")                        self_test = true;
        else if (a == "--version" || a == "-v")             cli_version = true;
        else if (a == "--check-update")                     cli_check_update = true;
        else if (a == "--update")                           cli_update = true;
        else if (a == "--rollback")                         cli_rollback = true;
        else if ((a == "--ui-host" || a == "--bind") && i + 1 < args.size()) ui_host = args[++i];
        else if (a == "--ui-port" && i + 1 < args.size())   ui_port = std::atoi(args[++i].c_str());
        else if (a == "--model" && i + 1 < args.size())     test_model = args[++i];
        else if (a == "--help" || a == "-h") {
            std::printf(
                "Valinor Launcher (%s, built %s)\n"
                "Usage: valinor-launcher [options]\n"
                "  --headless              Run web UI server without native desktop window\n"
                "  --ui-host <ip>          Bind UI server address (default: 127.0.0.1)\n"
                "  --ui-port <port>        Bind UI server port (default: auto/ephemeral)\n"
                "  --open-browser          Open default browser in headless mode\n"
                "  --version               Print build version and commit SHA\n"
                "  --check-update          Check GitHub Releases for a newer version\n"
                "  --update                Download, verify SHA-256, and apply update\n"
                "  --rollback              Roll back to previous installed version\n"
                "  --simulate-no-rocm      Test ROCm-not-found UI banner & downloader\n"
                "  --self-test             Run non-interactive API & probe verification\n",
                valinor_build_git_short_sha().c_str(), valinor_build_date().c_str());
            return 0;
        }
    }

    if (cli_version) {
        std::printf("valinor-launcher commit=%s built=%s platform=%s\n",
            valinor_build_git_sha().c_str(),
            valinor_build_date().c_str(),
            valinor_platform_asset_key().c_str());
        return 0;
    }

    if (cli_check_update || cli_update || cli_rollback) {
        ValinorLauncherCore core;
        core.init(simulate_no_rocm);
        if (cli_rollback) {
            auto r = core.trigger_rollback();
            std::printf("%s\n", r.dump(2).c_str());
            return r.value("ok", false) ? 0 : 1;
        }
        auto chk = core.check_for_updates_now();
        if (cli_check_update) {
            std::printf("%s\n", chk.dump(2).c_str());
            return 0;
        }
        if (!chk["info"].value("update_available", false)) {
            std::string err_msg = chk["info"].value("error", "");
            if (!err_msg.empty()) {
                std::fprintf(stderr, "[update] Check failed: %s\n", err_msg.c_str());
                return 1;
            }
            std::string tag = chk["info"].value("remote_tag", "");
            if (!tag.empty()) {
                std::printf("Already up to date (%s · %s).\n", tag.c_str(), valinor_build_git_short_sha().c_str());
            } else {
                std::printf("Already up to date (%s).\n", valinor_build_git_short_sha().c_str());
            }
            return 0;
        }
        bool should_exit = false;
        std::string err;
        ValinorUpdateInfo uinfo = valinor_check_for_update(
            chk["info"].value("repo", "chaples55/valinor-llm"));
        bool ok = valinor_download_and_apply_update(
            uinfo,
            [](const ValinorUpdateState & st) {
                std::fprintf(stderr, "[update] %s: %s\n", st.phase.c_str(), st.message.c_str());
            },
            nullptr,
            nullptr,
            should_exit,
            err);
        if (!ok) {
            std::fprintf(stderr, "[update] FAILED: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    ValinorLauncherCore core;
    core.init(simulate_no_rocm);

    httplib::Server svr;
    register_routes(svr, core);

    int bound_port = ui_port;
    if (bound_port == 0) {
        bound_port = svr.bind_to_any_port(ui_host);
    } else {
        if (!svr.bind_to_port(ui_host, bound_port)) {
            bound_port = svr.bind_to_any_port(ui_host);
        }
    }
    if (bound_port <= 0) {
        std::fprintf(stderr, "[valinor-launcher] Failed to bind local UI HTTP server on %s\n", ui_host.c_str());
        return 1;
    }

    std::thread http_thread([&svr]() {
        svr.listen_after_bind();
    });

    std::string url_host = (ui_host == "0.0.0.0" || ui_host == "::") ? "127.0.0.1" : ui_host;
    std::string ui_url = "http://" + url_host + ":" + std::to_string(bound_port) + "/";

    if (self_test) {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        if (!test_model.empty()) {
            core.update_config({ { "model_path", test_model } }, true, true);
        }
        httplib::Client cli(url_host, bound_port);
        auto r_html  = cli.Get("/");
        auto r_state = cli.Get("/api/state");
        auto r_telem = cli.Get("/api/telemetry");
        auto r_vram  = cli.Get("/api/vram-estimate");
        auto r_cli   = cli.Get("/api/cli");
        auto r_keys  = cli.Get("/api/api-keys");
        auto r_sets  = cli.Get("/api/settings");
        auto r_upd   = cli.Get("/api/update");
        bool upd_schema_pass = false;
        if (r_sets && r_sets->status == 200 && r_upd && r_upd->status == 200) {
            try {
                json sj = json::parse(r_sets->body);
                json uj = json::parse(r_upd->body);
                upd_schema_pass = !sj.contains("update_channel") &&
                                  uj.contains("info") && uj["info"].is_object() &&
                                  !uj["info"].contains("channel");
            } catch (...) {}
        }
        std::string ak_report;
        bool ak_pass = ValinorLauncherCore::run_api_keys_self_test(ak_report);
        // Verify vision-request detection in ValinorLogState (live + completed + text-only)
        bool vis_pass = false;
        {
            ValinorLogState ls;
            ls.reset_for_start();
            ls.feed_line("slot launch_slot_: id  0 | task 10 | processing task, is_child = 0, vision_images = 2", "12:00:01");
            const bool live_ok = ls.is_live_vision && ls.live_vision_images == 2 &&
                                 ls.active_requests.size() == 1 &&
                                 ls.active_requests[0].task_id == 10 &&
                                 ls.active_requests[0].phase == "prefill" &&
                                 ls.active_requests[0].has_vision &&
                                 ls.active_requests[0].vision_images == 2;
            ls.feed_line("slot print_timing: id  0 | task 10 | prompt processing, n_tokens =    128, progress = 0.50, t =   0.10 s / 1280.00 tokens per second", "12:00:01");
            const bool prefill_hb_ok = ls.active_requests.size() == 1 &&
                                       ls.active_requests[0].phase == "prefill" &&
                                       ls.active_requests[0].prompt_tokens == 128 &&
                                       ls.active_requests[0].pp_tps > 1200.0;
            ls.feed_line("slot print_timing: id  0 | task 10 | n_gen =     25, tg =  98.50 t/s, tg_3s = 101.20 t/s", "12:00:02");
            const bool decode_hb_ok = ls.active_requests.size() == 1 &&
                                      ls.active_requests[0].phase == "decode" &&
                                      ls.active_requests[0].gen_tokens == 25 &&
                                      ls.active_requests[0].tg_tps > 100.0;
            ls.feed_line("slot print_timing: id  0 | task 10 | prompt eval time =     120.00 ms /   256 tokens (    0.47 ms per token,  2133.33 tokens per second)", "12:00:02");
            ls.feed_line("slot print_timing: id  0 | task 10 |        eval time =     500.00 ms /    50 tokens (   10.00 ms per token,   100.00 tokens per second)", "12:00:02");
            ls.feed_line("slot print_timing: id  0 | task 10 |       total time =     620.00 ms /   306 tokens", "12:00:02");
            ls.feed_line("slot print_timing: id  0 | task 10 |    vision images =          2", "12:00:02");
            ls.feed_line("slot      release: id  0 | task 10 | stop processing: n_past = 306, truncated = 0", "12:00:02");
            const bool cleared_ok = !ls.is_live_vision && ls.live_vision_images == 0 && ls.active_requests.empty();
            ls.feed_line("slot launch_slot_: id  0 | task 11 | processing task, is_child = 0", "12:00:05");
            const bool text_live_ok = !ls.is_live_vision && ls.live_vision_images == 0 &&
                                      ls.active_requests.size() == 1 &&
                                      ls.active_requests[0].task_id == 11;
            ls.feed_line("slot print_timing: id  0 | task 11 | prompt eval time =      40.00 ms /    64 tokens (    0.62 ms per token,  1600.00 tokens per second)", "12:00:06");
            ls.feed_line("slot print_timing: id  0 | task 11 |        eval time =     200.00 ms /    20 tokens (   10.00 ms per token,   100.00 tokens per second)", "12:00:06");
            ls.feed_line("slot print_timing: id  0 | task 11 |       total time =     240.00 ms /    84 tokens", "12:00:06");
            ls.feed_line("slot      release: id  0 | task 11 | stop processing: n_past = 84, truncated = 0", "12:00:06");
            vis_pass = live_ok && prefill_hb_ok && decode_hb_ok && cleared_ok && text_live_ok &&
                       ls.active_requests.empty() &&
                       ls.recent_requests.size() == 2 &&
                       !ls.recent_requests[0].has_vision && ls.recent_requests[0].vision_images == 0 &&
                       ls.recent_requests[1].has_vision && ls.recent_requests[1].vision_images == 2;
            // Verify allocated arena log parsing (Windows Direct I/O + Linux formats)
            ls.feed_line("[moe-cache] CUDA0 arena (Win Direct I/O): 512 slots (24576 MiB committed, 16384 MiB pinned of 24576 asked, 64000 MiB hold every expert) in 1.20 s: 512 x 48 KiB", "12:00:07");
            const bool win_arena_ok = ls.has_arena_info && ls.arena_alloc_mib == 24576 && ls.arena_pinned_mib == 16384 && ls.arena_slots == 512;
            ls.feed_line("[moe-cache] CUDA0 arena: 600 slots (18000 MiB of 18000 asked, 64000 MiB hold every expert) registered in 0.90 s: 600 x 30 KiB", "12:00:08");
            const bool lin_arena_ok = ls.has_arena_info && ls.arena_alloc_mib == 18000 && ls.arena_pinned_mib == 18000 && ls.arena_slots == 600;
            ls.feed_line("0.10.422.954 I [mem] gpu ROCm0: free 1186 MiB, kv 776 MiB, pool 2321/5869 experts (11687 MiB), arena 9000/18000 MiB, hit 28.0% of 25576 probes", "12:00:09");
            const bool mem_arena_ok = ls.arena_used_mib == 9000 && ls.arena_alloc_mib == 18000;
            ls.feed_line("[valinor-auto] plan: single-GPU (ROCm0), host=WIN_PAGE_CACHE (margin 3584 MiB), ple=disk [user]", "12:00:10");
            const bool mode_ok = ls.host_moe_mode == "WIN_PAGE_CACHE";
            vis_pass = vis_pass && win_arena_ok && lin_arena_ok && mem_arena_ok && mode_ok;
        }
        // Verify updater UTC timestamp parsing & anti-downgrade version comparison (Issue #4)
        bool upd_cmp_pass = false;
        {
            int64_t t_z = 0, t_plus = 0, t_space = 0, t_tz = 0, t_frac = 0, t_date = 0, t_leap = 0, t_bad = 0, t_self = 0;
            const bool parse_ok =
                valinor_parse_utc_timestamp("2026-12-29T17:10:00Z", t_z) && (t_z == 1798564200LL) &&
                valinor_parse_utc_timestamp("2026-12-29T17:10:00+00:00", t_plus) && (t_plus == t_z) &&
                valinor_parse_utc_timestamp("2026-12-29 17:10:00", t_space) && (t_space == t_z) &&
                valinor_parse_utc_timestamp("2026-12-29T12:10:00-05:00", t_tz) && (t_tz == t_z) &&
                valinor_parse_utc_timestamp("2026-12-29T17:10:00.987Z", t_frac) && (t_frac == t_z) &&
                valinor_parse_utc_timestamp("2026-12-29", t_date) && (t_date == 1798502400LL) &&
                valinor_parse_utc_timestamp("2024-02-29T00:00:00Z", t_leap) &&
                !valinor_parse_utc_timestamp("2026-02-29T00:00:00Z", t_bad) &&
                !valinor_parse_utc_timestamp("", t_bad) &&
                !valinor_parse_utc_timestamp("unknown", t_bad) &&
                !valinor_parse_utc_timestamp("2026-13-01T00:00:00Z", t_bad) &&
                !valinor_parse_utc_timestamp("2026-12-29T25:00:00Z", t_bad) &&
                valinor_parse_utc_timestamp(valinor_build_date(), t_self) && (t_self > 1700000000LL);

            const bool cmp_ok =
                // Older remote release with different SHA -> NEVER offer downgrade
                !valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-29T19:00:00Z", "deadbeef00000000", "2026-12-28T12:00:00Z") &&
                // Equal timestamp with different SHA -> false
                !valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-29T19:00:00Z", "deadbeef00000000", "2026-12-29T19:00:00+00:00") &&
                // Newer remote release with different SHA -> true
                valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-29T19:00:00Z", "feedface99999999", "2026-12-30T01:00:00Z") &&
                // Same commit SHA (exact, short prefix either way, case-insensitive) -> false
                !valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-28T00:00:00Z", "0BC5BC2CB1111111", "2026-12-30T00:00:00Z") &&
                !valinor_is_remote_release_newer("0bc5bc2cb", "2026-12-28T00:00:00Z", "0bc5bc2cb1111111", "2026-12-30T00:00:00Z") &&
                !valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-28T00:00:00Z", "0bc5bc2cb", "2026-12-30T00:00:00Z") &&
                // Empty remote commit -> false
                !valinor_is_remote_release_newer("0bc5bc2cb", "2026-12-28T00:00:00Z", "", "2026-12-30T00:00:00Z") &&
                // Unparseable/empty timestamp fallback with different SHA -> true
                valinor_is_remote_release_newer("0bc5bc2cb", "unknown", "deadbeef0", "2026-12-28T12:00:00Z") &&
                valinor_is_remote_release_newer("0bc5bc2cb", "2026-12-29T19:00:00Z", "deadbeef0", "") &&
                // Unknown local commit still respects newer local build timestamp
                !valinor_is_remote_release_newer("unknown", "2026-12-29T19:00:00Z", "deadbeef0", "2026-12-28T12:00:00Z");

            upd_cmp_pass = parse_ok && cmp_ok;
        }

        // Verify /health + /api/snapshot + log-parser LOADING -> READY transitions (Issue #2)
        bool readiness_pass = false;
        {
            const bool host_norm_ok =
                valinor_normalize_probe_host("") == "127.0.0.1" &&
                valinor_normalize_probe_host("0.0.0.0") == "127.0.0.1" &&
                valinor_normalize_probe_host("::") == "127.0.0.1" &&
                valinor_normalize_probe_host("[::]") == "127.0.0.1" &&
                valinor_normalize_probe_host("127.0.0.1") == "127.0.0.1" &&
                valinor_normalize_probe_host("192.168.1.42") == "192.168.1.42";

            // 1. Silent stdout -> /health HTTP 200 transitions LOADING -> READY and normalizes 0.0.0.0
            ValinorLogState h_ls;
            h_ls.reset_for_start();
            std::string h_eng;
            bool h_loaded = false;
            const bool h1_ok = valinor_apply_health_json(
                json { { "status", "ok" }, { "engine", "valinor-native" }, { "model_loaded", true } },
                "0.0.0.0", 18480, h_ls, h_eng, h_loaded) &&
                h_ls.phase == ValinorServerPhase::READY &&
                h_ls.listening_url == "http://127.0.0.1:18480" &&
                h_eng == "valinor-native" && h_loaded;

            // 2. Standby /health (model_loaded: false) stays LOADING
            ValinorLogState sb_ls;
            sb_ls.reset_for_start();
            std::string sb_eng;
            bool sb_loaded = false;
            const bool h2_ok = !valinor_apply_health_json(
                json { { "status", "ok" }, { "engine", "valinor-native" }, { "model_loaded", false } },
                "127.0.0.1", 18480, sb_ls, sb_eng, sb_loaded) &&
                sb_ls.phase == ValinorServerPhase::LOADING &&
                sb_eng == "valinor-native" && !sb_loaded;

            // 3. Classic /health {"status":"ok"} (no model_loaded field) transitions LOADING -> READY
            ValinorLogState cl_ls;
            cl_ls.reset_for_start();
            std::string cl_eng;
            bool cl_loaded = false;
            const bool h3_ok = valinor_apply_health_json(
                json { { "status", "ok" } },
                "::", 9931, cl_ls, cl_eng, cl_loaded) &&
                cl_ls.phase == ValinorServerPhase::READY &&
                cl_ls.listening_url == "http://127.0.0.1:9931" &&
                cl_eng == "classic" && cl_loaded;

            // 4. Ongoing DECODING is NOT clobbered back to READY by periodic /health probe
            h_ls.phase = ValinorServerPhase::DECODING;
            const bool h4_ok = valinor_apply_health_json(
                json { { "status", "ok" }, { "engine", "valinor-native" }, { "model_loaded", true } },
                "127.0.0.1", 18480, h_ls, h_eng, h_loaded) &&
                h_ls.phase == ValinorServerPhase::DECODING;

            // 5. Unified /api/snapshot with BOTH "slots" (Native) and "active_slots" (Classic) + model_loaded: true
            ValinorLogState sn_ls;
            sn_ls.reset_for_start();
            std::string sn_eng;
            int sn_loop = 1;
            bool sn_loaded = false;
            const json unified_idle = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "loop_count", 2 },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
            };
            const bool s1_ok = valinor_apply_snapshot_json(unified_idle, "0.0.0.0", 18480, sn_ls, sn_eng, sn_loop, sn_loaded) &&
                sn_ls.phase == ValinorServerPhase::READY &&
                sn_ls.listening_url == "http://127.0.0.1:18480" &&
                sn_eng == "valinor-native" && sn_loop == 2 && sn_loaded;

            const json unified_pre = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "prefill" }, { "prompt_tok_per_s", 1500.0 }, { "prompt_processed", 512 }, { "prompt_progress", 0.5 } } }) },
                { "active_slots", json::array({ { { "slot", 0 }, { "phase", "prefill" } } }) },
            };
            const bool s2_ok = valinor_apply_snapshot_json(unified_pre, "127.0.0.1", 18480, sn_ls, sn_eng, sn_loop, sn_loaded) &&
                sn_ls.phase == ValinorServerPhase::PREFILLING && sn_ls.is_live_pp && sn_ls.live_prompt_tokens == 512;

            const json unified_dec = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "decode" }, { "decode_tok_per_s", 88.5 }, { "generated_tokens", 42 } } }) },
                { "active_slots", json::array({ { { "slot", 0 }, { "phase", "decode" } } }) },
            };
            const bool s3_ok = valinor_apply_snapshot_json(unified_dec, "127.0.0.1", 18480, sn_ls, sn_eng, sn_loop, sn_loaded) &&
                sn_ls.phase == ValinorServerPhase::DECODING && sn_ls.is_live_tg && sn_ls.live_gen_tokens == 42;

            const bool s4_ok = valinor_apply_snapshot_json(unified_idle, "127.0.0.1", 18480, sn_ls, sn_eng, sn_loop, sn_loaded) &&
                sn_ls.phase == ValinorServerPhase::READY && !sn_ls.is_live_tg && !sn_ls.is_live_pp;

            // 6. Log parser checks for valinor-server listening, model loaded, and error lines
            ValinorLogState lp1;
            lp1.reset_for_start();
            lp1.feed_line("[valinor-server] engine=valinor-native state=loaded listening=http://0.0.0.0:18480", "12:00:00");
            const bool lp1_ok = lp1.phase == ValinorServerPhase::READY &&
                                lp1.detected_engine == "valinor-native" &&
                                lp1.listening_url == "http://127.0.0.1:18480";

            ValinorLogState lp2;
            lp2.reset_for_start();
            lp2.feed_line("[valinor-server] model loaded in 1.42 s", "12:00:01");
            const bool lp2_ok = lp2.phase == ValinorServerPhase::READY;

            ValinorLogState lp3;
            lp3.reset_for_start();
            lp3.feed_line("[valinor-server] model load failed: OutOfMemory allocating KV cache", "12:00:02");
            const bool lp3_err1 = lp3.phase == ValinorServerPhase::LOADING && lp3.last_error.find("OutOfMemory") != std::string::npos;
            lp3.feed_line("[valinor-server] failed to bind 127.0.0.1:18480", "12:00:03");
            const bool lp3_err2 = lp3.last_error.find("failed to bind") != std::string::npos;

            readiness_pass = host_norm_ok && h1_ok && h2_ok && h3_ok && h4_ok &&
                             s1_ok && s2_ok && s3_ok && s4_ok &&
                             lp1_ok && lp2_ok && lp3_err1 && lp3_err2;
        }

        // Verify Issue #1 & #2A: mmproj_lazy_gpu default "auto" + cache_disk_mib default 16384 + Native CLI args
        bool native_cfg_pass = false;
        {
            LauncherConfig def_cfg;
            const bool def_ok = (def_cfg.mmproj_lazy_gpu == "auto") && (def_cfg.cache_disk_mib == 16384);

            // JSON round-trip + missing key preserves 16384 default + invalid mmproj_lazy_gpu resets to auto
            json jdef = launcher_config_to_json(def_cfg);
            const bool ser_ok = jdef.value("cache_disk_mib", -1) == 16384 &&
                                jdef.value("mmproj_lazy_gpu", "") == "auto";
            LauncherConfig c_miss;
            launcher_config_apply_patch(c_miss, json { { "n_ctx", 32768 }, { "mmproj_lazy_gpu", "invalid_val" } });
            const bool miss_ok = (c_miss.cache_disk_mib == 16384) && (c_miss.mmproj_lazy_gpu == "auto");

            LauncherConfig c_8g;
            launcher_config_apply_patch(c_8g, json { { "cache_disk_mib", 8192 }, { "mmproj_lazy_gpu", "on" } });
            const bool rt_ok = (c_8g.cache_disk_mib == 8192) && (c_8g.mmproj_lazy_gpu == "on");

            auto has_arg = [](const std::vector<std::string> & v, const std::string & flag) {
                for (const auto & a : v) if (a == flag) return true;
                return false;
            };
            auto has_arg_pair = [](const std::vector<std::string> & v, const std::string & flag, const std::string & val) {
                for (size_t i = 0; i + 1 < v.size(); ++i) {
                    if (v[i] == flag && v[i + 1] == val) return true;
                }
                return false;
            };

            // Case A: default/auto mmproj_lazy_gpu + default 16384 cache_disk_mib -> NEVER emits --no-mmproj-lazy-gpu
            LauncherConfig ca;
            ca.model_path  = "muse.gguf";
            ca.mmproj_path = "mmproj.gguf";
            std::vector<std::string> args_a;
            std::vector<std::pair<std::string, std::string>> env_a;
            valinor_append_native_launch_args(ca, true, "keys.txt", false, "", args_a, env_a);
            const bool cli_a_ok = has_arg_pair(args_a, "--mmproj", "mmproj.gguf") &&
                                  !has_arg(args_a, "--no-mmproj-lazy-gpu") &&
                                  has_arg_pair(args_a, "--cache-disk", "16384") &&
                                  !has_arg(args_a, "--no-cache-disk");

            // Case B: mmproj_lazy_gpu="on" + cache_disk_mib=8192
            LauncherConfig cb = ca;
            cb.mmproj_lazy_gpu = "on";
            cb.cache_disk_mib  = 8192;
            std::vector<std::string> args_b;
            std::vector<std::pair<std::string, std::string>> env_b;
            valinor_append_native_launch_args(cb, false, "keys.txt", false, "", args_b, env_b);
            const bool cli_b_ok = has_arg(args_b, "--mmproj-lazy-gpu") &&
                                  !has_arg(args_b, "--no-mmproj-lazy-gpu") &&
                                  has_arg_pair(args_b, "--cache-disk", "8192") &&
                                  !has_arg(args_b, "--no-cache-disk");

            // Case C: mmproj_lazy_gpu="off" + cache_disk_mib=0
            LauncherConfig cc = ca;
            cc.mmproj_lazy_gpu = "off";
            cc.cache_disk_mib  = 0;
            std::vector<std::string> args_c;
            std::vector<std::pair<std::string, std::string>> env_c;
            valinor_append_native_launch_args(cc, false, "keys.txt", false, "", args_c, env_c);
            const bool cli_c_ok = has_arg(args_c, "--no-mmproj-lazy-gpu") &&
                                  !has_arg(args_c, "--mmproj-lazy-gpu") &&
                                  has_arg(args_c, "--no-cache-disk") &&
                                  !has_arg(args_c, "--cache-disk");

            native_cfg_pass = def_ok && ser_ok && miss_ok && rt_ok && cli_a_ok && cli_b_ok && cli_c_ok;
        }

        // Verify Issues #3, #4, #5: Native snapshot prefill/decode/last/active_slots/draft clamping & /api/requests
        bool native_telem_pass = false;
        {
            // 1. Prefill snapshot -> updates current_pp_tps + populates active_requests with vision
            ValinorLogState nt_ls;
            nt_ls.reset_for_start();
            std::string nt_eng;
            int nt_loop = 1;
            bool nt_loaded = false;
            const json snap_pre = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ {
                    { "slot_id", 0 }, { "state", "prefill" },
                    { "prompt_tok_per_s", 1840.5 }, { "prompt_processed", 256 },
                    { "prompt_progress", 0.5 }, { "vision", true }
                } }) },
                { "active_slots", json::array({ {
                    { "slot", 0 }, { "task", "req-7" }, { "phase", "prefill" },
                    { "t_start", 1798564200.0 }, { "elapsed_s", 0.25 },
                    { "cached", 0 }, { "new_total", 512 }, { "new_done", 256 }, { "new_done_est", 256 },
                    { "prefill_rate", 1840.5 }, { "prefill_rate_measured", true },
                    { "decoded", 0 }, { "decode_rate", nullptr },
                    { "has_vision", true }, { "vision_images", 2 }
                } }) },
                { "last", nullptr },
            };
            const bool p1_ok = valinor_apply_snapshot_json(snap_pre, "127.0.0.1", 18480, nt_ls, nt_eng, nt_loop, nt_loaded) &&
                               nt_ls.current_pp_tps > 1800.0 &&
                               nt_ls.active_requests.size() == 1 &&
                               nt_ls.active_requests[0].phase == "prefill" &&
                               nt_ls.active_requests[0].prompt_tokens == 256 &&
                               nt_ls.active_requests[0].prompt_total == 512 &&
                               nt_ls.active_requests[0].has_vision &&
                               nt_ls.active_requests[0].vision_images == 2;

            // 2. Fresh state seeing ONLY decode snapshot -> still picks up prompt_tok_per_s!
            ValinorLogState dec_ls;
            dec_ls.reset_for_start();
            std::string dec_eng;
            int dec_loop = 1;
            bool dec_loaded = false;
            const json snap_dec = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ {
                    { "slot_id", 0 }, { "state", "decode" },
                    { "prompt_tok_per_s", 2150.0 }, { "decode_tok_per_s", 118.4 },
                    { "generated_tokens", 64 }
                } }) },
                { "active_slots", json::array({ {
                    { "slot", 0 }, { "task", 12 }, { "phase", "decode" },
                    { "t_start", 1798564201.0 }, { "elapsed_s", 0.8 },
                    { "new_total", 1024 }, { "new_done", 1024 },
                    { "prefill_rate", 2150.0 }, { "prefill_rate_measured", true },
                    { "decoded", 64 }, { "decode_rate", 118.4 },
                    { "has_vision", false }, { "vision_images", 0 }
                } }) },
            };
            const bool p2_ok = valinor_apply_snapshot_json(snap_dec, "127.0.0.1", 18480, dec_ls, dec_eng, dec_loop, dec_loaded) &&
                               dec_ls.phase == ValinorServerPhase::DECODING &&
                               dec_ls.current_pp_tps > 2100.0 &&
                               dec_ls.current_tg_tps > 118.0 &&
                               dec_ls.active_requests.size() == 1 &&
                               dec_ls.active_requests[0].phase == "decode" &&
                               dec_ls.active_requests[0].gen_tokens == 64;

            // 3. Idle snapshot with last.prefill_tps + draft stats (and clamping >1.0 to 100.0%)
            ValinorLogState idle_ls;
            idle_ls.reset_for_start();
            std::string idle_eng;
            int idle_loop = 1;
            bool idle_loaded = false;
            const json snap_idle_last = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
                { "last", {
                    { "task", 15 },
                    { "prefill_tps", 1925.4 },
                    { "decode_tps", 104.2 },
                    { "draft_generated", 40 },
                    { "draft_accepted", 29 },
                    { "draft_acceptance", 0.725 },
                    { "draft_mean_len", 3.9 },
                } },
            };
            const bool p3_ok = valinor_apply_snapshot_json(snap_idle_last, "127.0.0.1", 18480, idle_ls, idle_eng, idle_loop, idle_loaded) &&
                               idle_ls.phase == ValinorServerPhase::READY &&
                               idle_ls.active_requests.empty() &&
                               idle_ls.current_pp_tps > 1925.0 &&
                               idle_ls.current_tg_tps > 104.0 &&
                               idle_ls.has_draft_stats &&
                               idle_ls.last_draft_acc_pct > 72.4 && idle_ls.last_draft_acc_pct < 72.6 &&
                               idle_ls.last_draft_mean_len > 3.85 && idle_ls.last_draft_mean_len < 3.95;

            // 4. Out-of-range draft_acceptance (> 1.0) MUST clamp to 100.0%, and null fields MUST NOT throw
            ValinorLogState clamp_ls;
            clamp_ls.reset_for_start();
            std::string clamp_eng;
            int clamp_loop = 1;
            bool clamp_loaded = false;
            const json snap_clamp = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
                { "last", {
                    { "prefill_tps", nullptr },
                    { "decode_tps", nullptr },
                    { "draft_generated", 10 },
                    { "draft_accepted", 18 },
                    { "draft_acceptance", 1.85 },
                    { "draft_mean_len", nullptr },
                } },
                { "metrics", {
                    { "spec", { { "acceptance", 1.85 }, { "mean_len", 2.8 } } },
                } },
            };
            const bool p4_ok = valinor_apply_snapshot_json(snap_clamp, "127.0.0.1", 18480, clamp_ls, clamp_eng, clamp_loop, clamp_loaded) &&
                               clamp_ls.has_draft_stats &&
                               clamp_ls.last_draft_acc_pct >= 99.9 && clamp_ls.last_draft_acc_pct <= 100.0 &&
                               clamp_ls.last_draft_mean_len > 2.75 && clamp_ls.last_draft_mean_len < 2.85;

            // 5. valinor_apply_requests_json converts Native /api/requests JSON cleanly
            ValinorLogState req_ls;
            req_ls.reset_for_start();
            const json reqs_arr = json::array({
                {
                    { "task", 22 },
                    { "t_start", 1798564210.0 },
                    { "t_end", 1798564211.25 },
                    { "prompt_total", 1024 },
                    { "prompt_n", 768 },
                    { "prompt_ms", 400.0 },
                    { "prefill_tps", 1920.0 },
                    { "gen_n", 85 },
                    { "gen_ms", 850.0 },
                    { "decode_tps", 100.0 },
                    { "draft_generated", 30 },
                    { "draft_accepted", 42 },
                    { "draft_acceptance", 1.4 },
                    { "draft_mean_len", 4.1 },
                    { "has_vision", true },
                    { "vision_images", 2 },
                },
                {
                    { "task", 21 },
                    { "t_start", 1798564200.0 },
                    { "t_end", 1798564200.5 },
                    { "prompt_total", 512 },
                    { "prompt_n", 0 },
                    { "prompt_ms", nullptr },
                    { "prefill_tps", nullptr },
                    { "gen_n", 25 },
                    { "gen_ms", 250.0 },
                    { "decode_tps", 100.0 },
                    { "draft_generated", 0 },
                    { "draft_accepted", 0 },
                    { "draft_acceptance", nullptr },
                    { "has_vision", false },
                    { "vision_images", 0 },
                },
            });
            const bool p5_ok = valinor_apply_requests_json(reqs_arr, req_ls) &&
                               req_ls.recent_requests.size() == 2 &&
                               req_ls.recent_requests[0].prompt_tokens == 768 &&
                               req_ls.recent_requests[0].pp_tps > 1919.0 &&
                               req_ls.recent_requests[0].gen_tokens == 85 &&
                               req_ls.recent_requests[0].tg_tps > 99.0 &&
                               req_ls.recent_requests[0].has_draft &&
                               req_ls.recent_requests[0].draft_acc_pct <= 100.0 &&
                               req_ls.recent_requests[0].draft_acc_pct >= 99.9 &&
                               req_ls.recent_requests[0].draft_mean_len > 4.05 &&
                               req_ls.recent_requests[0].has_vision &&
                               req_ls.recent_requests[0].vision_images == 2 &&
                               req_ls.recent_requests[0].total_ms > 1249.0 &&
                               req_ls.recent_requests[1].prompt_tokens == 512 &&
                               !req_ls.recent_requests[1].has_draft &&
                               req_ls.recent_requests[1].pp_tps == 0.0;

            native_telem_pass = p1_ok && p2_ok && p3_ok && p4_ok && p5_ok;
        }

        // Verify Issue #2B: Native dry-run JSON parsing into ValinorVramEstimate (full + ranks[0] fallback + reject)
        bool vram_est_pass = false;
        {
            ValinorVramEstimate e1;
            const json dry_full = {
                { "supported", true },
                { "reject_reason", "" },
                { "world_size", 1 },
                { "host_arena_mode", "WIN_PAGE_CACHE" },
                { "host_embed", true },
                { "host_stream_ffn_layers", 4 },
                { "mmproj_lazy_gpu", true },
                { "planned_static_weights_mib", 12300 },
                { "planned_state_kv_mib", 1200 },
                { "planned_scratch_mib", 256 },
                { "planned_dynamic_pool_mib", 1100 },
                { "planned_vision_extra_mib", 0 },
                { "planned_total_vram_mib", 14856 },
                { "planned_vram_budget_mib", 15400 },
                { "planned_vram_total_mib", 16304 },
                { "vram_fits", true },
            };
            const bool e1_ok = valinor_parse_native_dry_run_vram_estimate(dry_full, true, e1) &&
                               e1.available && e1.fits &&
                               e1.weights_mib == 12300 && e1.kv_mib == 1200 &&
                               e1.scratch_mib == 256 && e1.dynamic_mib == 1100 &&
                               e1.vision_mib == 0 && e1.total_vram_mib == 14856 &&
                               e1.budget_vram_mib == 15400 && e1.gpu_total_mib == 16304 &&
                               e1.host_stream_ffn_layers == 4 && e1.host_embed;

            ValinorVramEstimate e2;
            const json dry_fb = {
                { "supported", true },
                { "world_size", 2 },
                { "planned_static_weights_mib", 8000 },
                { "planned_state_kv_mib", 1500 },
                { "planned_scratch_mib", 300 },
                { "planned_dynamic_pool_mib", 900 },
                { "ranks", json::array({ {
                    { "rank", 0 }, { "vram_total_mib", 20464 }, { "vram_free_mib", 19800 }, { "vram_budget_mib", 19500 }
                } }) },
            };
            const bool e2_ok = valinor_parse_native_dry_run_vram_estimate(dry_fb, false, e2) &&
                               e2.available && e2.fits && e2.world_size == 2 &&
                               e2.total_vram_mib == 10700 && e2.budget_vram_mib == 19500 &&
                               e2.gpu_total_mib == 20464;

            ValinorVramEstimate e3;
            const json dry_over = {
                { "supported", false },
                { "reject_reason", "Model exceeds available VRAM budget" },
                { "planned_static_weights_mib", 18000 },
                { "planned_total_vram_mib", 19200 },
                { "planned_vram_budget_mib", 15400 },
                { "vram_fits", false },
            };
            const bool e3_ok = valinor_parse_native_dry_run_vram_estimate(dry_over, false, e3) &&
                               e3.available && !e3.fits &&
                               e3.summary == "Model exceeds available VRAM budget";

            bool vram_ep_ok = false;
            if (r_vram && r_vram->status == 200) {
                try {
                    json vj = json::parse(r_vram->body);
                    vram_ep_ok = vj.is_object() && vj.contains("available") && vj.contains("fits") && vj.contains("total_vram_mib");
                } catch (...) {}
            }

            vram_est_pass = e1_ok && e2_ok && e3_ok && vram_ep_ok;
        }

        // Live loopback mock HTTP server test exercising real telemetry_loop() with ZERO stdout logs
        std::string live_probe_report;
        bool live_probe_pass = false;
        {
            httplib::Server mock_srv;
            std::atomic<int> mock_stage{ 0 };
            std::atomic<int> mock_health_hits{ 0 };
            mock_srv.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
                mock_health_hits.fetch_add(1);
                if (mock_stage.load() == 0) {
                    send_json(res, { { "status", "loading" }, { "engine", "valinor-native" }, { "model_loaded", false } }, 503);
                } else {
                    send_json(res, { { "status", "ok" }, { "engine", "valinor-native" }, { "model_loaded", true } }, 200);
                }
            });
            mock_srv.Get("/api/snapshot", [&](const httplib::Request &, httplib::Response & res) {
                const int st = mock_stage.load();
                if (st == 2) {
                    send_json(res, {
                        { "engine", "valinor-native" },
                        { "model_loaded", true },
                        { "loop_count", 2 },
                        { "slots", json::array({ { { "slot_id", 0 }, { "state", "decode" }, { "prompt_tok_per_s", 1750.0 }, { "decode_tok_per_s", 111.5 }, { "generated_tokens", 37 } } }) },
                        { "active_slots", json::array({ { { "slot", 0 }, { "task", 7 }, { "phase", "decode" }, { "new_total", 256 }, { "new_done", 256 }, { "prefill_rate", 1750.0 }, { "decoded", 37 }, { "decode_rate", 111.5 } } }) },
                    }, 200);
                } else {
                    send_json(res, {
                        { "engine", "valinor-native" },
                        { "model_loaded", st >= 1 },
                        { "loop_count", 2 },
                        { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                        { "active_slots", json::array() },
                        { "last", st >= 3 ? json { { "task", 7 }, { "t_end", 1798564222.0 }, { "prefill_tps", 1750.0 }, { "decode_tps", 111.5 }, { "draft_generated", 20 }, { "draft_accepted", 15 }, { "draft_acceptance", 0.75 }, { "draft_mean_len", 3.5 } } : json(nullptr) },
                    }, 200);
                }
            });
            mock_srv.Get("/api/requests", [&](const httplib::Request &, httplib::Response & res) {
                const int st = mock_stage.load();
                if (st >= 3) {
                    send_json(res, json::array({ {
                        { "task", 7 }, { "t_start", 1798564220.0 }, { "t_end", 1798564222.0 },
                        { "prompt_total", 256 }, { "prompt_n", 256 }, { "prompt_ms", 146.3 }, { "prefill_tps", 1750.0 },
                        { "gen_n", 37 }, { "gen_ms", 331.8 }, { "decode_tps", 111.5 },
                        { "draft_generated", 20 }, { "draft_accepted", 15 }, { "draft_acceptance", 0.75 }, { "draft_mean_len", 3.5 },
                        { "has_vision", false }, { "vision_images", 0 },
                    } }), 200);
                } else {
                    send_json(res, json::array(), 200);
                }
            });
            const int mock_port = mock_srv.bind_to_any_port("127.0.0.1");
            if (mock_port > 0) {
                std::thread mock_thread([&mock_srv]() { mock_srv.listen_after_bind(); });
                live_probe_pass = ValinorLauncherCore::run_health_probe_self_test(
                    mock_port, mock_stage, mock_health_hits, live_probe_report);
                mock_srv.stop();
                if (mock_thread.joinable()) mock_thread.join();
            } else {
                live_probe_report = "FAIL(bind)";
            }
        }

        bool pass = r_html && r_html->status == 200 &&
                    r_state && r_state->status == 200 &&
                    r_telem && r_telem->status == 200 &&
                    r_vram && r_vram->status == 200 &&
                    r_cli && r_cli->status == 200 &&
                    r_keys && r_keys->status == 200 &&
                    upd_schema_pass && upd_cmp_pass && readiness_pass && live_probe_pass &&
                    native_cfg_pass && native_telem_pass && vram_est_pass &&
                    ak_pass && vis_pass;
        std::printf("SELF-TEST %s | url=%s | html=%d bytes | api_keys=%s | vision_log=%s | updater_schema=%s | updater_cmp=%s | readiness=%s | live_health_probe=%s | native_cfg=%s | native_telem=%s | vram_est=%s | state=%s\n",
            pass ? "PASS" : "FAIL",
            ui_url.c_str(),
            r_html ? (int) r_html->body.size() : -1,
            ak_report.c_str(),
            vis_pass ? "PASS" : "FAIL",
            upd_schema_pass ? "PASS" : "FAIL",
            upd_cmp_pass ? "PASS" : "FAIL",
            readiness_pass ? "PASS" : "FAIL",
            live_probe_report.c_str(),
            native_cfg_pass ? "PASS" : "FAIL",
            native_telem_pass ? "PASS" : "FAIL",
            vram_est_pass ? "PASS" : "FAIL",
            r_state ? r_state->body.substr(0, 320).c_str() : "ERR");
        svr.stop();
        if (http_thread.joinable()) http_thread.join();
        core.shutdown();
        return pass ? 0 : 1;
    }

    std::atomic<bool> combined_exit{ false };
    std::thread watch_exit([&]() {
        while (!combined_exit.load()) {
            if (g_sig_exit.load() || core.should_exit()) {
                combined_exit.store(true);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    ValinorWindowOptions wopts;
    wopts.title                    = "Valinor Launcher";
    wopts.url                      = ui_url;
    wopts.width                    = 1048; // minimum logical CSS viewport width for 2-column layout (> 1040px)
    wopts.height                   = 880;
    wopts.min_width                = 980;
    wopts.min_height               = 640;
    wopts.headless                 = headless;
    wopts.open_browser_if_headless = open_browser;

    int rc = valinor_run_webview_window(wopts, combined_exit);
    combined_exit.store(true);
    if (watch_exit.joinable()) watch_exit.join();

    svr.stop();
    if (http_thread.joinable()) http_thread.join();
    core.shutdown();
    return rc;
}

} // namespace

#if defined(_WIN32)
static bool bind_redirected_std_stream(DWORD std_id, int target_fd, FILE * stream) {
    HANDLE h = GetStdHandle(std_id);
    if (!h || h == INVALID_HANDLE_VALUE) {
        return false;
    }
    const DWORD ft = GetFileType(h);
    if (ft != FILE_TYPE_PIPE && ft != FILE_TYPE_DISK) {
        return false;
    }
    HANDLE dup_h = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &dup_h, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
        return false;
    }
    int os_fd = _open_osfhandle(reinterpret_cast<intptr_t>(dup_h), _O_TEXT);
    if (os_fd < 0) {
        CloseHandle(dup_h);
        return false;
    }
    FILE * fp = nullptr;
    if (freopen_s(&fp, "NUL", "w", stream) != 0) {
        _close(os_fd);
        return false;
    }
    if (_dup2(os_fd, target_fd) != 0) {
        _close(os_fd);
        return false;
    }
    _close(os_fd);
    std::setvbuf(stream, nullptr, _IONBF, 0);
    return true;
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR * wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    if (wargv) {
        for (int i = 0; i < argc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(n > 1 ? (size_t) (n - 1) : 0, '\0');
            if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
            args.push_back(std::move(s));
        }
        LocalFree(wargv);
    }
    // Bind redirected pipes/files first, or attach parent console when invoked with CLI flags
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--self-test" || args[i] == "--version" || args[i] == "-v" ||
            args[i] == "--check-update" || args[i] == "--update" || args[i] == "--rollback" ||
            args[i] == "--headless" || args[i] == "--help" || args[i] == "-h") {
            const bool out_redir = bind_redirected_std_stream(STD_OUTPUT_HANDLE, 1, stdout);
            const bool err_redir = bind_redirected_std_stream(STD_ERROR_HANDLE, 2, stderr);
            if ((!out_redir || !err_redir) && AttachConsole(ATTACH_PARENT_PROCESS)) {
                FILE * fp = nullptr;
                if (!out_redir) freopen_s(&fp, "CONOUT$", "w", stdout);
                if (!err_redir) freopen_s(&fp, "CONOUT$", "w", stderr);
            }
            break;
        }
    }
    return run_launcher_main(args);
}
#else
int main(int argc, char ** argv) {
    std::vector<std::string> args;
    args.reserve((size_t) argc);
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    return run_launcher_main(args);
}
#endif
