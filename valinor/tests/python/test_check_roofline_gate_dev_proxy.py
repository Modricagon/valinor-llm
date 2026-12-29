#!/usr/bin/env python3
"""Unit tests for check_roofline_gate.py --dev-proxy mode & Tier 1/2/3 provenance separation.

Runs completely offline in < 2s using only Python 3 standard library.
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple


SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_roofline_gate as crg  # noqa: E402


def _make_synthetic_dev_proxy_json(
    path: pathlib.Path,
    *,
    decode_tps: float = 193.0,
    step_ms: float = 35.5,
    ttft_ms: float = 128.0,
    prefill_by_depth: Optional[Dict[int, float]] = None,
    cached_tokens_phase1: int = 0,
    cached_tokens_phase2: int = 0,
    phase4_passed: bool = True,
    phase4_skipped: bool = False,
    phase4_subcheck_fail: Optional[str] = None,
    wddm_spill_mib: Optional[float] = 0.0,
    peak_local_mib: float = 15330.0,
    dxgi_budget_mib: float = 15419.46,
    os_vram_passed: Optional[bool] = None,
    schema_version: Any = 1,
    provenance_tier: Any = "tier2_dev_proxy",
    unique_nonce: bool = True,
    tamper_summary_decode: Optional[float] = None,
    concurrency_n: int = 0,
    concurrency_agg_tps: Optional[float] = None,
    world_size: int = 1,
) -> None:
    if prefill_by_depth is None:
        prefill_by_depth = {
            1656: 2840.0,
            6024: 2800.0,
            11984: 2720.0,
            23648: 2580.0,
        }

    ctok = 192
    total_decode_ms = (ctok - 1) * 1000.0 / decode_tps
    n_bursts = max(8, int(round(total_decode_ms / step_ms)))
    burst_gap = total_decode_ms / n_bursts
    raw_gaps: List[float] = []
    collapsed_gaps: List[float] = []
    for _ in range(n_bursts):
        raw_gaps.append(burst_gap - 0.04)
        raw_gaps.extend([0.01, 0.01, 0.01, 0.01])
        collapsed_gaps.append(burst_gap)

    ss: Dict[str, List[Dict[str, Any]]] = {}
    for cat in crg.DEFAULT_BB_WEIGHTS:
        ptok = 220
        client_pp = ptok / (ttft_ms / 1000.0)
        rec = {
            "ok": True,
            "http_status": 200,
            "error": None,
            "category": cat,
            "prompt_id": f"{cat}-0",
            "ttft_ms": ttft_ms,
            "wall_ms": ttft_ms + total_decode_ms,
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "cached_tokens": cached_tokens_phase1,
            "update_gaps_ms": raw_gaps,
            "collapsed_gaps_ms": collapsed_gaps,
            "update_p50_ms": burst_gap,
            "update_p99_ms": burst_gap,
            "tokens_per_update": ctok / float(n_bursts + 1),
            "decode_tps": decode_tps,
            "client_pp_tps": client_pp,
            "server_pp_tps": client_pp,
            "pp_tps": client_pp,
        }
        ss[cat] = [rec]

    prefill_list: List[Dict[str, Any]] = []
    summary_prefill: Dict[str, float] = {}
    bucket_map = [
        (3000, "2k", 2000, "prefill_2k_tps"),
        (9000, "8k", 8000, "prefill_8k_tps"),
        (18000, "16k", 16000, "prefill_16k_tps"),
        (36000, "32k", 32000, "prefill_32k_tps"),
    ]
    for depth, pp_tps in prefill_by_depth.items():
        label, bucket, skey = "32k", 32000, "prefill_32k_tps"
        for cap, lbl, bkt, sk in bucket_map:
            if depth <= cap:
                label, bucket, skey = lbl, bkt, sk
                break
        t_ms = depth * 1000.0 / pp_tps
        prefill_list.append(
            {
                "label": label,
                "summary_key": skey,
                "target_depth": depth,
                "bucket_depth": bucket,
                "skipped": False,
                "runs": 2,
                "prompt_tokens": [depth, depth],
                "ttft_ms": [t_ms, t_ms],
                "pp_tps": [pp_tps, pp_tps],
                "server_prompt_per_second": [pp_tps, pp_tps],
                "client_pp_tps": [pp_tps, pp_tps],
                "pp_tps_median": pp_tps,
                "cached_tokens": [cached_tokens_phase2, cached_tokens_phase2],
                "cold_cache_violations": 2 if cached_tokens_phase2 > 0 else 0,
            }
        )
        summary_prefill[skey] = pp_tps

    p4_checks: Dict[str, Dict[str, Any]] = {
        "turn1_cold_prefix": {"passed": True, "http_status": 200},
        "turn2_warm_prefix_cache": {"passed": True, "http_status": 200, "cached_tokens": 5800},
        "turn3a_ancestor_subprefix": {"passed": True, "http_status": 200},
        "turn3b_continuation_prefix": {"passed": True, "http_status": 200},
        "turn3c_divergent_prefix": {"passed": True, "http_status": 200},
        "turn4_unlimited_max_tokens": {"passed": True, "http_status": 200, "completion_tokens": 340, "finish_reason": "stop"},
    }
    if phase4_subcheck_fail and phase4_subcheck_fail in p4_checks:
        p4_checks[phase4_subcheck_fail]["passed"] = False
        p4_checks[phase4_subcheck_fail]["detail"] = f"injected failure on {phase4_subcheck_fail}"

    vram_ok = (
        os_vram_passed
        if os_vram_passed is not None
        else ((wddm_spill_mib is None or wddm_spill_mib <= 0.1) and (peak_local_mib < dxgi_budget_mib))
    )

    cold_viol = (len(ss) if cached_tokens_phase1 > 0 else 0) + (
        2 * len(prefill_list) if cached_tokens_phase2 > 0 else 0
    )

    summary_blk: Dict[str, Any] = {
        "weighted_decode_tps": tamper_summary_decode if tamper_summary_decode is not None else decode_tps,
        "update_p50_ms": burst_gap,
        "update_p99_ms": burst_gap,
        "cold_ttft_p50_ms": ttft_ms,
        "warm_ttft_p50_ms": 180.0,
        "wddm_shared_spill_mib": wddm_spill_mib,
        "peak_local_mib": peak_local_mib,
        "dxgi_local_budget_mib": dxgi_budget_mib,
        "cold_cache_violations": cold_viol,
        "phase4_passed": phase4_passed and (phase4_subcheck_fail is None) and (not phase4_skipped),
        **summary_prefill,
    }

    p3_blk: Dict[str, Any]
    if concurrency_n > 0 and concurrency_agg_tps is not None:
        p3_blk = {
            "skipped": False,
            "concurrency": concurrency_n,
            "ok_streams": concurrency_n,
            "failed_streams": 0,
            "aggregate_decode_tps": concurrency_agg_tps,
        }
    else:
        p3_blk = {"skipped": True, "reason": "--no-concurrency", "concurrency": 0, "ok_streams": 0, "failed_streams": 0}

    doc: Dict[str, Any] = {
        "schema_version": schema_version,
        "provenance_tier": provenance_tier,
        "tool": "valinor_dev_server_bench",
        "verdict": "PASS" if (phase4_passed and vram_ok and cold_viol == 0) else "FAIL",
        "exit_code": 0 if (phase4_passed and vram_ok and cold_viol == 0) else 1,
        "config": {
            "unique_nonce": unique_nonce,
            "burst_threshold_ms": 2.0,
            "weights": crg.DEFAULT_BB_WEIGHTS,
        },
        "phase0_preflight": {
            "health": {"status": "ok", "model_loaded": True, "world_size": world_size},
            "autopilot_consistency": {"checked": True, "passed": True, "mismatches": []},
        },
        "summary": summary_blk,
        "single_stream": ss,
        "prefill": prefill_list,
        "phase3_concurrency": p3_blk,
        "phase4_guards": {
            "skipped": phase4_skipped,
            "passed": phase4_passed and (phase4_subcheck_fail is None),
            "checks": {} if phase4_skipped else p4_checks,
        },
        "os_vram_telemetry": {
            "wddm_shared_spill_mib": wddm_spill_mib,
            "peak_local_mib": peak_local_mib,
            "dxgi_local_budget_mib": dxgi_budget_mib,
            "passed": vram_ok,
            "detail": f"wddm_shared_spill={wddm_spill_mib} MiB; peak_local={peak_local_mib} / budget={dxgi_budget_mib} MiB",
        },
        "failures": [],
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _make_synthetic_tier1_json(
    path: pathlib.Path,
    *,
    world_size: int = 1,
    update_p50_ms: float = 28.5,
    weighted_decode_tok_s: float = 210.0,
    calibrated_read_gbps: float = 775.56,
    calibrated_pcie_h2d_gbps: float = 51.61,
    offloaded_layers: int = 0,
    in_engine_h2d_gbps: Optional[float] = None,
    fc_bytes_per_step: int = 124_600_320,
    prefill_2k: float = 1460.0,
) -> None:
    total_updates = 42
    per_layer_bytes = 224_280_576
    doc: Dict[str, Any] = {
        "architecture": "muse-glimmer",
        "world_size": world_size,
        "bench_wall_ms": 18500.0,
        "calibrated_read_gbps": calibrated_read_gbps,
        "calibrated_pcie_h2d_gbps": calibrated_pcie_h2d_gbps,
        "summary": {
            "weighted_decode_tok_s": weighted_decode_tok_s,
            "update_p50_ms": update_p50_ms,
            "update_p99_ms": update_p50_ms + 2.0,
            "mean_ttft_ms": 110.0,
            "total_updates": total_updates,
        },
        "prefill": [
            {"prompt_tokens": 1656, "prefill_tok_s": prefill_2k, "elapsed_ms": 1656000.0 / prefill_2k},
        ],
    }
    if offloaded_layers > 0 or in_engine_h2d_gbps is not None:
        h2d_val = in_engine_h2d_gbps if in_engine_h2d_gbps is not None else 50.0
        ffn_bytes = offloaded_layers * per_layer_bytes * total_updates
        fc_bytes = fc_bytes_per_step * total_updates if fc_bytes_per_step > 0 else 0
        doc["in_engine_h2d_transfer_gbps"] = h2d_val
        doc["in_engine_h2d"] = {
            "transfers": (offloaded_layers + (1 if fc_bytes > 0 else 0)) * total_updates,
            "ffn_transfers": offloaded_layers * total_updates,
            "fc_transfers": total_updates if fc_bytes > 0 else 0,
            "ffn_bytes": ffn_bytes,
            "fc_bytes": fc_bytes,
            "total_bytes": ffn_bytes + fc_bytes,
            "in_engine_h2d_transfer_gbps": h2d_val,
        }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


class TestCheckRooflineGateDevProxy(unittest.TestCase):
    def _run_cli(self, argv: List[str]) -> Tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = crg.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_standard_mode_rejects_tier2_dev_proxy_json(self) -> None:
        """Standard Tier 3 mode MUST reject a Tier 2 dev-proxy JSON (strict separation)."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_win = p / "tier2_win.json"
            out_json = p / "report_std.json"
            _make_synthetic_dev_proxy_json(t2_win)

            rc, _, _ = self._run_cli(
                [
                    "--preset", "muse-g1c",
                    "--bb-win-1x", str(t2_win),
                    "--json-out", str(out_json),
                ]
            )
            self.assertEqual(rc, 1)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["provenance_tier"], "tier3_official_betterbench")
            failed = {c["name"] for c in rep["checks"] if not c["passed"]}
            self.assertIn("win_1x.tier3_provenance", failed)
            self.assertIn("win_1x.bb_version", failed)

    def test_dev_proxy_rejects_tier3_betterbench_json(self) -> None:
        """--dev-proxy mode MUST reject a Tier 3 BetterBench JSON lacking tier2 provenance/schema."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            bb_win = p / "bb_win.json"
            crg._make_synthetic_bb_json(
                bb_win, 158.0, 35.5, 145.0, {2000: 2740.0, 8000: 2620.0, 16000: 2520.0, 32000: 2350.0}
            )
            rc, rep = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(bb_win)})
            self.assertEqual(rc, 1)
            self.assertEqual(rep["provenance_tier"], "tier2_dev_proxy")
            failed = {c["name"] for c in rep["checks"] if not c["passed"]}
            self.assertIn("win_1x.dev_proxy_provenance", failed)

    def test_dev_proxy_single_rig_and_full_3_topology_pass(self) -> None:
        """--dev-proxy supports single-rig partial runs AND full 3-topology + Tier 1 runs cleanly."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_win = p / "t2_win.json"
            t1_win = p / "t1_win.json"
            t2_l1 = p / "t2_l1.json"
            t1_l1 = p / "t1_l1.json"
            t2_l2 = p / "t2_l2.json"
            t1_l2 = p / "t1_l2.json"
            ttft_probe = p / "ttft_probe.json"
            out_json = p / "dev_proxy_report.json"

            _make_synthetic_dev_proxy_json(
                t2_win,
                decode_tps=193.0,
                step_ms=35.5,
                ttft_ms=130.0,
                prefill_by_depth={1656: 2840.0, 6024: 2800.0, 11984: 2720.0, 23648: 2580.0},
                wddm_spill_mib=0.0,
                peak_local_mib=15331.24,
                dxgi_budget_mib=15419.46,
            )
            _make_synthetic_tier1_json(
                t1_win,
                world_size=1,
                update_p50_ms=35.97,
                weighted_decode_tok_s=250.6,
                calibrated_read_gbps=622.22,
                calibrated_pcie_h2d_gbps=51.61,
                offloaded_layers=6,
                in_engine_h2d_gbps=50.27,
                prefill_2k=2620.0,
            )
            _make_synthetic_dev_proxy_json(
                t2_l1,
                decode_tps=218.0,
                step_ms=29.8,
                ttft_ms=185.0,
                prefill_by_depth={1656: 1445.0, 6024: 1405.0, 11984: 1380.0, 23648: 1340.0},
                wddm_spill_mib=None,
                peak_local_mib=18200.0,
                dxgi_budget_mib=20464.0,
            )
            _make_synthetic_tier1_json(
                t1_l1,
                world_size=1,
                update_p50_ms=28.50,
                weighted_decode_tok_s=225.0,
                calibrated_read_gbps=775.56,
                calibrated_pcie_h2d_gbps=14.10,
                offloaded_layers=0,
                prefill_2k=1450.0,
            )
            _make_synthetic_dev_proxy_json(
                t2_l2,
                decode_tps=325.0,
                step_ms=19.9,
                ttft_ms=110.0,
                prefill_by_depth={1656: 2450.0, 6024: 2410.0, 11984: 2355.0, 23648: 2275.0},
                wddm_spill_mib=None,
                peak_local_mib=10200.0,
                dxgi_budget_mib=20464.0,
                concurrency_n=8,
                concurrency_agg_tps=372.0,
                world_size=2,
            )
            _make_synthetic_tier1_json(
                t1_l2,
                world_size=2,
                update_p50_ms=18.80,
                weighted_decode_tok_s=340.0,
                calibrated_read_gbps=1525.61,
                calibrated_pcie_h2d_gbps=14.10,
                offloaded_layers=0,
                prefill_2k=2470.0,
            )
            ttft_probe.write_text(
                json.dumps({"linux_1x": {"ttft_p50_ms": 100.5}, "linux_2x": {"ttft_p50_ms": 65.0}}),
                encoding="utf-8",
            )

            # 1. Partial single-rig Windows run (no --win-perfmon, extracts WDDM from os_vram_telemetry!)
            rc_w, rep_w = crg.run_gate(
                {"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_win), "tier1_win": str(t1_win)}
            )
            self.assertEqual(rc_w, 0, f"Single-rig Win dev-proxy failed: {[c for c in rep_w['checks'] if not c['passed']]}")
            self.assertEqual(rep_w["provenance_tier"], "tier2_dev_proxy")
            self.assertEqual(rep_w["roofline"]["win_1x_dense_host_stream"]["wddm_shared_spill_mib"], 0.0)
            self.assertEqual(rep_w["roofline"]["win_1x_dense_host_stream"]["offloaded_ffn_layers"], 6)

            # 2. Full 3-topology CLI run with --bb-linux-2x-tp & --tier1-* flags
            rc_all, _, _ = self._run_cli(
                [
                    "--preset", "muse-g1c",
                    "--dev-proxy",
                    "--bb-win-1x", str(t2_win),
                    "--tier1-win", str(t1_win),
                    "--bb-linux-1x", str(t2_l1),
                    "--tier1-linux-1x", str(t1_l1),
                    "--bb-linux-2x-tp", str(t2_l2),
                    "--tier1-linux-2x-tp", str(t1_l2),
                    "--ttft-probe-json", str(ttft_probe),
                    "--json-out", str(out_json),
                ]
            )
            self.assertEqual(rc_all, 0)
            rep_all = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep_all["provenance_tier"], "tier2_dev_proxy")
            self.assertEqual(rep_all["verdict"], "PASS")
            self.assertEqual(rep_all["failed_checks"], 0)
            self.assertGreaterEqual(rep_all["roofline"]["linux_1x_decode_read_pct"], 75.0)
            self.assertGreaterEqual(rep_all["roofline"]["win_1x_dense_host_stream"]["pcie_eff_pct"], 80.0)
            self.assertIn("tier1", rep_all)
            self.assertEqual(rep_all["metrics"]["linux_2x"]["np8_tps"], 372.0)

    def test_dev_proxy_fails_on_wddm_spill_and_dxgi_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_spill = p / "t2_spill.json"
            _make_synthetic_dev_proxy_json(t2_spill, wddm_spill_mib=14.2)
            rc, rep = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_spill)})
            self.assertEqual(rc, 1)
            failed = {c["name"] for c in rep["checks"] if not c["passed"]}
            self.assertIn("win_1x.wddm_shared_spill", failed)
            self.assertIn("win_1x.os_vram_telemetry", failed)

            t2_over = p / "t2_over_budget.json"
            _make_synthetic_dev_proxy_json(t2_over, wddm_spill_mib=0.0, peak_local_mib=15500.0, dxgi_budget_mib=15419.46)
            rc2, rep2 = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_over)})
            self.assertEqual(rc2, 1)
            failed2 = {c["name"] for c in rep2["checks"] if not c["passed"]}
            self.assertIn("win_1x.dxgi_local_budget", failed2)

    def test_dev_proxy_fails_on_phase4_guard_failure_or_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_p4_fail = p / "t2_p4_fail.json"
            _make_synthetic_dev_proxy_json(t2_p4_fail, phase4_passed=False, phase4_subcheck_fail="turn4_unlimited_max_tokens")
            rc, rep = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_p4_fail)})
            self.assertEqual(rc, 1)
            failed = {c["name"] for c in rep["checks"] if not c["passed"]}
            self.assertIn("win_1x.phase4_swa_cache_protocol", failed)

            t2_p4_skip = p / "t2_p4_skip.json"
            _make_synthetic_dev_proxy_json(t2_p4_skip, phase4_skipped=True)
            rc2, rep2 = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_p4_skip)})
            self.assertEqual(rc2, 1)
            failed2 = {c["name"] for c in rep2["checks"] if not c["passed"]}
            self.assertIn("win_1x.phase4_swa_cache_protocol", failed2)

    def test_dev_proxy_fails_on_cold_cache_violation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_c1 = p / "t2_c1.json"
            _make_synthetic_dev_proxy_json(t2_c1, cached_tokens_phase1=64)
            rc1, rep1 = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_c1)})
            self.assertEqual(rc1, 1)
            self.assertIn("win_1x.cold_cache_hygiene", {c["name"] for c in rep1["checks"] if not c["passed"]})

            t2_c2 = p / "t2_c2.json"
            _make_synthetic_dev_proxy_json(t2_c2, cached_tokens_phase2=256)
            rc2, rep2 = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_c2)})
            self.assertEqual(rc2, 1)
            self.assertIn("win_1x.cold_cache_hygiene", {c["name"] for c in rep2["checks"] if not c["passed"]})

    def test_dev_proxy_fails_on_prefill_regression_and_roofline_floors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)

            # 1. Prefill > 2% regression vs self/legacy (on Linux 2x TP: 1820 < 1889.44 legacy -2%)
            t2_pf_reg = p / "t2_pf_reg.json"
            _make_synthetic_dev_proxy_json(
                t2_pf_reg,
                decode_tps=310.0,
                step_ms=19.9,
                ttft_ms=65.0,
                prefill_by_depth={1656: 1820.0, 6024: 2400.0, 11984: 2350.0, 23648: 2270.0},
                wddm_spill_mib=None,
                world_size=2,
            )
            rc_pf, rep_pf = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_linux_2x": str(t2_pf_reg)})
            self.assertEqual(rc_pf, 1)
            failed_pf = {c["name"] for c in rep_pf["checks"] if not c["passed"]}
            self.assertIn("legacy.linux_2x.prefill_2k", failed_pf)
            self.assertIn("target.linux_2x.prefill_2k", failed_pf)

            # 2. Windows update_p50_ms slowdown -> fails win_1x.dense_host_stream_roofline (< 80% PCIe floor!)
            t2_win_slow = p / "t2_win_slow.json"
            t1_win_ok = p / "t1_win_ok.json"
            _make_synthetic_dev_proxy_json(t2_win_slow, step_ms=39.0)  # 28.49 / 39.0 = 73.0% < 80%
            _make_synthetic_tier1_json(
                t1_win_ok,
                update_p50_ms=39.0,
                calibrated_read_gbps=622.22,
                calibrated_pcie_h2d_gbps=51.61,
                offloaded_layers=6,
                in_engine_h2d_gbps=50.0,
            )
            rc_ws, rep_ws = crg.run_gate(
                {"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_win_slow), "tier1_win": str(t1_win_ok)}
            )
            self.assertEqual(rc_ws, 1)
            self.assertIn("win_1x.dense_host_stream_roofline", {c["name"] for c in rep_ws["checks"] if not c["passed"]})

            # 3. Linux 1x slow engine update_p50_ms -> fails linux_1x.roofline_decode_vram_read (< 75% read floor!)
            t2_l1_ok = p / "t2_l1_ok.json"
            t1_l1_slow = p / "t1_l1_slow.json"
            _make_synthetic_dev_proxy_json(
                t2_l1_ok,
                decode_tps=205.0,
                step_ms=29.8,
                ttft_ms=100.0,
                prefill_by_depth={1656: 1440.0, 6024: 1400.0, 11984: 1380.0, 23648: 1340.0},
                wddm_spill_mib=None,
            )
            _make_synthetic_tier1_json(t1_l1_slow, update_p50_ms=31.0, calibrated_read_gbps=775.56)
            rc_l1, rep_l1 = crg.run_gate(
                {"preset": "muse-g1c", "dev_proxy": True, "bb_linux_1x": str(t2_l1_ok), "tier1_linux_1x": str(t1_l1_slow)}
            )
            self.assertEqual(rc_l1, 1)
            self.assertIn("linux_1x.roofline_decode_vram_read", {c["name"] for c in rep_l1["checks"] if not c["passed"]})

            # 4. Low in-engine H2D transfer BW (< 80% of calibrated PCIe) -> fails win_1x.h2d_transfer_bw_floor
            t2_win_ok = p / "t2_win_ok.json"
            t1_win_low_h2d = p / "t1_win_low_h2d.json"
            _make_synthetic_dev_proxy_json(t2_win_ok, step_ms=35.5)
            _make_synthetic_tier1_json(
                t1_win_low_h2d,
                update_p50_ms=35.5,
                calibrated_read_gbps=622.22,
                calibrated_pcie_h2d_gbps=51.61,
                offloaded_layers=6,
                in_engine_h2d_gbps=35.0,
            )
            rc_h2d, rep_h2d = crg.run_gate(
                {"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_win_ok), "tier1_win": str(t1_win_low_h2d)}
            )
            self.assertEqual(rc_h2d, 1)
            self.assertIn("win_1x.h2d_transfer_bw_floor", {c["name"] for c in rep_h2d["checks"] if not c["passed"]})

            # 5. Tampered summary in Tier 2 JSON -> fails metric_recomputation_consistency
            t2_tamp = p / "t2_tamp.json"
            _make_synthetic_dev_proxy_json(t2_tamp, decode_tps=193.0, tamper_summary_decode=280.0)
            rc_tm, rep_tm = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_tamp)})
            self.assertEqual(rc_tm, 1)
            self.assertIn("win_1x.metric_recomputation_consistency", {c["name"] for c in rep_tm["checks"] if not c["passed"]})


if __name__ == "__main__":
    unittest.main()
