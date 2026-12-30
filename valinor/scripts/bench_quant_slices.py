#!/usr/bin/env python3
"""Valinor Native 36-Slice Roofline Scorecard Runner (Rules A, B, C).

Runs `valinor-engine --bench-slice` across all 36 2-layer Muse-Glimmer slices
(33 pure Tier-A quants + 3 real mixed-quant recipes) and emits the complete
36-Row Roofline Scorecard grouped by Archetypes A/B/C/D/E (Plan 2 §2 & §4):

  - Rule A: Extracts pure transformer `layer_gemm_ms` (excluding `embed` and
    `lm_head`), `eff_read_gbps`, `% calibrated BW`, `eff_tflops`, `% of Q4_K`,
    and `projected_52L_step_ms = 26 * 2L_layer_total_ms + 2L_outer_ms`.
  - Rule B: Optional `--l2-flush-mb <N>` MALL eviction + automatic MALL cache
    residency artifact flag whenever `eff_read_gbps > 1.05 * calibrated_bw`.
  - Rule C: Warmup + 40 timed decode steps (`T=1` & `T=16`), 6 prefill passes
    (`T=512`), GPU SCLK/temp telemetry when available, and Green/Yellow/Red
    classification against Plan 2 §4 archetype targets.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


ARCHETYPE_MAP: Dict[str, Tuple[str, str]] = {
    # A. Native Float
    "BF16": ("A", "Native Float"),
    "F16": ("A", "Native Float"),
    "FP8": ("A", "Native Float"),
    # B. Clean Power-of-2
    "Q8_0": ("B", "Clean Power-of-2"),
    "Q4_0": ("B", "Clean Power-of-2"),
    "Q4_1": ("B", "Clean Power-of-2"),
    "Q5_0": ("B", "Clean Power-of-2"),
    "Q5_1": ("B", "Clean Power-of-2"),
    "Q4_K": ("B", "Clean Power-of-2"),
    "MXFP4": ("B", "Clean Power-of-2"),
    "NVFP4": ("B", "Clean Power-of-2"),
    "Q2_0": ("B", "Clean Power-of-2"),
    "IQ4_NL": ("B", "Clean Power-of-2"),
    "IQ4_XS": ("B", "Clean Power-of-2"),
    # C. Split-Bit K / Extended IQ
    "Q2_K": ("C", "Split-Bit K / Extended IQ"),
    "Q3_K": ("C", "Split-Bit K / Extended IQ"),
    "Q5_K": ("C", "Split-Bit K / Extended IQ"),
    "Q6_K": ("C", "Split-Bit K / Extended IQ"),
    "IQ3_K": ("C", "Split-Bit K / Extended IQ"),
    "IQ3_KS": ("C", "Split-Bit K / Extended IQ"),
    "IQ4_K": ("C", "Split-Bit K / Extended IQ"),
    "IQ4_KS": ("C", "Split-Bit K / Extended IQ"),
    "IQ5_K": ("C", "Split-Bit K / Extended IQ"),
    "IQ6_K": ("C", "Split-Bit K / Extended IQ"),
    # D. Codebook IQs
    "IQ1_S": ("D", "Codebook IQs"),
    "IQ1_M": ("D", "Codebook IQs"),
    "IQ2_XXS": ("D", "Codebook IQs"),
    "IQ2_XS": ("D", "Codebook IQs"),
    "IQ2_S": ("D", "Codebook IQs"),
    "IQ2_M": ("D", "Codebook IQs"),
    "IQ3_XXS": ("D", "Codebook IQs"),
    "IQ3_XS": ("D", "Codebook IQs"),
    "IQ3_S": ("D", "Codebook IQs"),
    # E. Mixed-Quant Recipes
    "MIX-ORA25": ("E", "Mixed-Quant Recipes"),
    "MIX-GSQ-IQ3S": ("E", "Mixed-Quant Recipes"),
    "MIX-UD-Q4K-XL": ("E", "Mixed-Quant Recipes"),
}

# Exact per-tensor parameter weights for one Muse-Glimmer transformer layer (for weighted mixed-quant reference):
# hidden=6656, q_dim=4096 (or 8192 for 32*256), kv_dim=512 (2*256), ffn=19968.
# Exact relative shares: Q(32*256=8192), K(2*256=512), V(2*256=512), Gate(8192), O(8192), FFN_Gate(19968), FFN_Up(19968), FFN_Down(19968).
MUSE_LAYER_PARAM_WEIGHTS: Dict[str, float] = {
    "attn_q.weight": 8192.0,
    "attn_k.weight": 512.0,
    "attn_v.weight": 512.0,
    "attn_gate.weight": 8192.0,
    "attn_output.weight": 8192.0,
    "ffn_gate.weight": 19968.0,
    "ffn_up.weight": 19968.0,
    "ffn_down.weight": 19968.0,
}


def make_engine_env() -> Dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        local_app = env.get("LOCALAPPDATA", "")
        rocm_bin = pathlib.Path(local_app) / "Valinor" / "rocm-10.2" / "bin"
        if rocm_bin.is_dir():
            env["PATH"] = str(rocm_bin) + os.pathsep + env.get("PATH", "")
    return env


def resolve_default_engine_bin(repo_valinor_dir: pathlib.Path) -> pathlib.Path:
    exe = "valinor-engine.exe" if sys.platform == "win32" else "valinor-engine"
    candidates = [
        repo_valinor_dir.parent / "build-standalone" / "engine" / exe,
        repo_valinor_dir / "build" / "engine" / exe,
        repo_valinor_dir.parent / "build" / "engine" / exe,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def sample_gpu_clocks_and_temp() -> Tuple[Optional[float], Optional[float]]:
    """Best-effort stdlib reader for GPU SCLK (MHz) and junction temp (C)."""
    if sys.platform.startswith("linux"):
        sclk_mhz: Optional[float] = None
        temp_c: Optional[float] = None
        for card_dir in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
            sclk_p = pathlib.Path(card_dir) / "pp_dpm_sclk"
            if sclk_p.is_file():
                try:
                    for ln in sclk_p.read_text(encoding="utf-8", errors="replace").splitlines():
                        if "*" in ln:
                            m = re.search(r"(\d+)\s*Mhz", ln, re.IGNORECASE)
                            if m:
                                sclk_mhz = float(m.group(1))
                                break
                except OSError:
                    pass
            for tf in sorted(glob.glob(os.path.join(card_dir, "hwmon", "hwmon*", "temp*_input"))):
                try:
                    c = int(pathlib.Path(tf).read_text(encoding="utf-8").strip()) / 1000.0
                    if 0.0 < c < 150.0:
                        temp_c = max(temp_c or 0.0, c)
                except (OSError, ValueError):
                    pass
            if sclk_mhz is not None or temp_c is not None:
                break
        return sclk_mhz, temp_c

    # Windows / generic: probe amd-smi or rocm-smi if available on PATH
    for tool in ("amd-smi", "rocm-smi"):
        exe = shutil.which(tool)
        if not exe:
            continue
        try:
            proc = subprocess.run([exe, "metric", "--clock", "--temperature", "--json"], capture_output=True, text=True, timeout=3.0, check=False)
            if proc.returncode == 0 and proc.stdout.strip().startswith(("{", "[")):
                data = json.loads(proc.stdout)
                entry = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else {})
                clk = entry.get("clock", {}).get("gfx_0", {}).get("clk", {}).get("value")
                tmp = entry.get("temperature", {}).get("hotspot", {}).get("value") or entry.get("temperature", {}).get("edge", {}).get("value")
                return (float(clk) if clk is not None else None, float(tmp) if tmp is not None else None)
        except Exception:
            pass
    return None, None


def get_archetype(quant_name: str, is_mixed: bool) -> Tuple[str, str]:
    if is_mixed:
        return ("E", "Mixed-Quant Recipes")
    return ARCHETYPE_MAP.get(quant_name.upper(), ("C", "Split-Bit K / Extended IQ"))


def evaluate_scorecard_row(
    row: Dict[str, Any],
    q4k_row: Optional[Dict[str, Any]],
    pure_by_name: Dict[str, Dict[str, Any]],
    is_gfx12: bool,
) -> None:
    """Apply Plan 2 §4 Archetype A/B/C/D/E Green / Yellow / Red grading."""
    arch_code = row["archetype_code"]
    qname = row["quant_name"]
    t16_bw_pct = float(row["t16_bw_pct"])
    t16_gemm_ms = float(row["t16_layer_gemm_ms"])
    t512_tflops = float(row["t512_eff_tflops"])

    q4k_t16_ms = float(q4k_row["t16_layer_gemm_ms"]) if q4k_row else 0.0
    q4k_tflops = float(q4k_row["t512_eff_tflops"]) if q4k_row else 0.0
    pct_q4k_tflops = (t512_tflops / q4k_tflops * 100.0) if q4k_tflops > 0.0 else 0.0
    row["t512_pct_of_q4k"] = round(pct_q4k_tflops, 2)
    row["t16_vs_q4k_ratio"] = round(t16_gemm_ms / q4k_t16_ms, 4) if q4k_t16_ms > 0.0 else 0.0

    reasons: List[str] = []
    status = "GREEN"

    def worsen(new_s: str, reason: str) -> None:
        nonlocal status
        reasons.append(reason)
        if new_s == "RED":
            status = "RED"
        elif new_s == "YELLOW" and status == "GREEN":
            status = "YELLOW"

    if row.get("t16_mall_artifact") or row.get("t1_mall_artifact"):
        reasons.append("MALL_ARTIFACT (>105% cal BW)")

    if arch_code == "A":
        # Native Float: Decode >= 80% BW; Prefill >= 100% Q4_K (FP8 >= 110% on gfx12)
        if t16_bw_pct < 70.0:
            worsen("RED", f"T16 BW {t16_bw_pct:.1f}% < 70% (target >=80%)")
        elif t16_bw_pct < 80.0:
            worsen("YELLOW", f"T16 BW {t16_bw_pct:.1f}% < 80%")
        pref_tgt = 110.0 if (qname.upper() == "FP8" and is_gfx12) else 100.0
        if q4k_tflops > 0.0:
            if pct_q4k_tflops < pref_tgt - 15.0:
                worsen("RED", f"Prefill {pct_q4k_tflops:.1f}% Q4_K < {pref_tgt - 15.0:.0f}% (target >={pref_tgt:.0f}%)")
            elif pct_q4k_tflops < pref_tgt:
                worsen("YELLOW", f"Prefill {pct_q4k_tflops:.1f}% Q4_K < {pref_tgt:.0f}%")

    elif arch_code == "B":
        # Clean Power-of-2: Decode >= 75% BW; Prefill >= 85% Q4_K
        if t16_bw_pct < 65.0:
            worsen("RED", f"T16 BW {t16_bw_pct:.1f}% < 65% (target >=75%)")
        elif t16_bw_pct < 75.0:
            worsen("YELLOW", f"T16 BW {t16_bw_pct:.1f}% < 75%")
        if q4k_tflops > 0.0:
            if pct_q4k_tflops < 75.0:
                worsen("RED", f"Prefill {pct_q4k_tflops:.1f}% Q4_K < 75% (target >=85%)")
            elif pct_q4k_tflops < 85.0:
                worsen("YELLOW", f"Prefill {pct_q4k_tflops:.1f}% Q4_K < 85%")

    elif arch_code == "C":
        # Split-Bit K / Extended IQ: Decode >= 70% BW; Prefill >= 80% Q4_K; <4.5bpw faster than Q4_K
        if t16_bw_pct < 60.0:
            worsen("RED", f"T16 BW {t16_bw_pct:.1f}% < 60% (target >=70%)")
        elif t16_bw_pct < 70.0:
            worsen("YELLOW", f"T16 BW {t16_bw_pct:.1f}% < 70%")
        if q4k_tflops > 0.0:
            if pct_q4k_tflops < 75.0:
                worsen("RED", f"Prefill {pct_q4k_tflops:.1f}% Q4_K < 75% (target >=80%)")
            elif pct_q4k_tflops < 80.0:
                worsen("YELLOW", f"Prefill {pct_q4k_tflops:.1f}% Q4_K < 80%")
        if row["bpw"] < 4.5 and q4k_t16_ms > 0.0 and t16_gemm_ms > q4k_t16_ms * 1.10:
            worsen("RED", f"Lower-BPW T16 {t16_gemm_ms:.3f}ms > 1.10x Q4_K ({q4k_t16_ms:.3f}ms)")

    elif arch_code == "D":
        # Codebook IQs: Decode >= 55% BW AND T16 ms <= 1.10 * Q4_K; Prefill >= 75% Q4_K
        if t16_bw_pct < 45.0:
            worsen("RED", f"T16 BW {t16_bw_pct:.1f}% < 45% (target >=55%)")
        elif t16_bw_pct < 55.0:
            worsen("YELLOW", f"T16 BW {t16_bw_pct:.1f}% < 55%")
        if q4k_t16_ms > 0.0:
            if t16_gemm_ms > q4k_t16_ms * 1.10:
                worsen("RED", f"Monotonicity fail: T16 {t16_gemm_ms:.3f}ms > 1.10x Q4_K ({q4k_t16_ms:.3f}ms)")
            elif t16_gemm_ms > q4k_t16_ms:
                worsen("YELLOW", f"T16 {t16_gemm_ms:.3f}ms > 1.00x Q4_K ({q4k_t16_ms:.3f}ms, within +10%)")
        if q4k_tflops > 0.0:
            if pct_q4k_tflops < 65.0:
                worsen("RED", f"Prefill {pct_q4k_tflops:.1f}% Q4_K < 65% (target >=75%)")
            elif pct_q4k_tflops < 75.0:
                worsen("YELLOW", f"Prefill {pct_q4k_tflops:.1f}% Q4_K < 75%")

    elif arch_code == "E":
        # Mixed-Quant Recipes: within <= +12% of parameter-weighted average of pure constituent slices
        recipe: Dict[str, str] = row.get("recipe") or {}
        w_sum = 0.0
        ref_t16_ms = 0.0
        ref_t512_ms = 0.0
        for tname, tq in recipe.items():
            pw = MUSE_LAYER_PARAM_WEIGHTS.get(tname, 1.0)
            pr = pure_by_name.get(tq.upper())
            if pr is not None:
                w_sum += pw
                ref_t16_ms += pw * float(pr["t16_layer_gemm_ms"])
                ref_t512_ms += pw * float(pr["t512_layer_gemm_ms"])
        if w_sum > 0.0:
            ref_t16_ms /= w_sum
            ref_t512_ms /= w_sum
            ovh_t16 = ((t16_gemm_ms - ref_t16_ms) / ref_t16_ms) * 100.0 if ref_t16_ms > 0.0 else 0.0
            ovh_t512 = ((float(row["t512_layer_gemm_ms"]) - ref_t512_ms) / ref_t512_ms) * 100.0 if ref_t512_ms > 0.0 else 0.0
            row["mixed_ref_t16_ms"] = round(ref_t16_ms, 4)
            row["mixed_t16_overhead_pct"] = round(ovh_t16, 2)
            row["mixed_ref_t512_ms"] = round(ref_t512_ms, 4)
            row["mixed_t512_overhead_pct"] = round(ovh_t512, 2)
            if ovh_t16 > 12.0:
                worsen("RED", f"Mixed T16 overhead +{ovh_t16:.1f}% > +12%")
            elif ovh_t16 > 8.0:
                worsen("YELLOW", f"Mixed T16 overhead +{ovh_t16:.1f}% (>+8%)")
            if ovh_t512 > 12.0:
                worsen("RED", f"Mixed T512 overhead +{ovh_t512:.1f}% > +12%")
            elif ovh_t512 > 8.0:
                worsen("YELLOW", f"Mixed T512 overhead +{ovh_t512:.1f}% (>+8%)")

    row["status"] = status
    row["reasons"] = reasons


def format_scorecard_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Valinor Native 36-Row Quant-Slice Roofline Scorecard\n")
    lines.append(f"- **Hardware:** `{report['hardware_label']}` (`{report['gcn_arch_name']}`)")
    lines.append(f"- **Calibrated Sustained Read BW:** **`{report['calibrated_read_gbps']:.2f} GB/s`** (512 MiB Read-Only)")
    lines.append(f"- **L2/MALL Flush:** `{report['l2_flush_mb']} MiB` | **Slices Benchmarked:** `{len(report['rows'])}` | **Wall Time:** `{report['wall_s']:.1f}s`")
    counts = report["status_counts"]
    lines.append(
        f"- **Scorecard Summary:** **GREEN `{counts['GREEN']}`** | **YELLOW `{counts['YELLOW']}`** | **RED `{counts['RED']}`**\n"
    )

    arch_groups = [
        ("A", "Archetype A — Native Float (Target: T16 >= 80% BW, Prefill >= 100% / FP8 >= 110% Q4_K)"),
        ("B", "Archetype B — Clean Power-of-2 (Target: T16 >= 75% BW, Prefill >= 85% Q4_K)"),
        ("C", "Archetype C — Split-Bit K / Extended IQ (Target: T16 >= 70% BW, Prefill >= 80% Q4_K)"),
        ("D", "Archetype D — Codebook IQs (Target: T16 >= 55% BW & <= 1.10x Q4_K ms, Prefill >= 75% Q4_K)"),
        ("E", "Archetype E — Mixed-Quant Recipes (Target: <= +12% overhead vs weighted constituent average)"),
    ]

    for code, title in arch_groups:
        grows = [r for r in report["rows"] if r["archetype_code"] == code]
        if not grows:
            continue
        lines.append(f"## {title}\n")
        if code == "E":
            lines.append(
                "| Quant | BPW | T=1 GEMM (ms) | T=1 BW% | T=16 GEMM (ms) | T=16 GB/s | T=16 BW% | Mix T16 Ovh | T=512 TFLOPS | Mix T512 Ovh | Proj 52L (ms) | Status | Notes |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|")
            for r in sorted(grows, key=lambda x: x["bpw"], reverse=True):
                ov16 = f"{r['mixed_t16_overhead_pct']:+.1f}%" if r.get("mixed_t16_overhead_pct") is not None else "—"
                ov512 = f"{r['mixed_t512_overhead_pct']:+.1f}%" if r.get("mixed_t512_overhead_pct") is not None else "—"
                notes = "; ".join(r.get("reasons", [])) or "—"
                lines.append(
                    f"| `{r['quant_name']}` | {r['bpw']:.3f} | {r['t1_layer_gemm_ms']:.3f} | {r['t1_bw_pct']:.1f}% | "
                    f"{r['t16_layer_gemm_ms']:.3f} | {r['t16_eff_read_gbps']:.1f} | {r['t16_bw_pct']:.1f}% | {ov16} | "
                    f"{r['t512_eff_tflops']:.1f} | {ov512} | {r['t16_projected_52L_step_ms']:.2f} | **{r['status']}** | {notes} |"
                )
        else:
            lines.append(
                "| Quant | BPW | T=1 GEMM (ms) | T=1 BW% | T=16 GEMM (ms) | T=16 GB/s | T=16 BW% | T=512 GEMM (ms) | T=512 TFLOPS | %Q4K | Proj 52L (ms) | Status | Notes |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|")
            for r in sorted(grows, key=lambda x: x["bpw"], reverse=True):
                notes = "; ".join(r.get("reasons", [])) or "—"
                lines.append(
                    f"| `{r['quant_name']}` | {r['bpw']:.3f} | {r['t1_layer_gemm_ms']:.3f} | {r['t1_bw_pct']:.1f}% | "
                    f"{r['t16_layer_gemm_ms']:.3f} | {r['t16_eff_read_gbps']:.1f} | {r['t16_bw_pct']:.1f}% | "
                    f"{r['t512_layer_gemm_ms']:.3f} | {r['t512_eff_tflops']:.1f} | {r['t512_pct_of_q4k']:.1f}% | "
                    f"{r['t16_projected_52L_step_ms']:.2f} | **{r['status']}** | {notes} |"
                )
        lines.append("")

    outliers = [r for r in report["rows"] if r["status"] in ("RED", "YELLOW")]
    if outliers:
        lines.append("## Outliers Ranked for Surgical Tuning (RED first, then YELLOW)\n")
        for r in sorted(outliers, key=lambda x: (0 if x["status"] == "RED" else 1, x["t16_bw_pct"])):
            lines.append(
                f"- **{r['status']}** `{r['quant_name']}` (Archetype {r['archetype_code']}, {r['bpw']:.3f} bpw): "
                f"T16={r['t16_layer_gemm_ms']:.3f}ms ({r['t16_bw_pct']:.1f}% BW), "
                f"Prefill={r['t512_eff_tflops']:.1f} TFLOPS ({r['t512_pct_of_q4k']:.1f}% Q4_K) — {'; '.join(r['reasons'])}"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    valinor_dir = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Valinor Native 36-Row Quant-Slice Roofline Scorecard Runner")
    default_slice_dir = os.environ.get("VALINOR_QUANT_SLICE_DIR")
    parser.add_argument(
        "--slice-dir",
        type=pathlib.Path,
        default=pathlib.Path(default_slice_dir) if default_slice_dir else None,
        help="Directory containing quant-slice GGUFs and manifest.json (or set VALINOR_QUANT_SLICE_DIR)",
    )
    parser.add_argument("--engine-bin", type=pathlib.Path, default=resolve_default_engine_bin(valinor_dir))
    parser.add_argument("--only", type=str, default="", help="Optional CSV of quant names to benchmark")
    parser.add_argument("--l2-flush-mb", type=int, default=0, help="Rule B MALL flush MiB between decode iterations (0=off)")
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--tp", type=int, default=0, help="Optional physical --tp N")
    parser.add_argument("--json", dest="json_out", type=pathlib.Path, default=None)
    parser.add_argument("--markdown", dest="md_out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    t0_all = time.perf_counter()
    if args.slice_dir is None:
        print(
            "[bench_quant_slices] ERROR: --slice-dir is required (or set VALINOR_QUANT_SLICE_DIR)",
            file=sys.stderr,
        )
        return 2
    manifest_path = args.slice_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"[bench_quant_slices] ERROR: manifest.json not found at {manifest_path}", file=sys.stderr)
        return 2
    if not args.engine_bin.is_file():
        print(f"[bench_quant_slices] ERROR: engine binary not found at {args.engine_bin}", file=sys.stderr)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_slices: List[Dict[str, Any]] = list(manifest.get("slices", []))
    only_set = {x.strip().upper() for x in args.only.split(",") if x.strip()} if args.only else set()
    selected = [s for s in all_slices if (not only_set) or (str(s["quant_name"]).upper() in only_set)]
    if not selected:
        print("[bench_quant_slices] ERROR: no slices selected", file=sys.stderr)
        return 2

    env = make_engine_env()

    # Step 0: Calibrate sustained 512 MiB Read-Only VRAM BW once via --hw-cal
    with tempfile.TemporaryDirectory(prefix="valinor_qslice_bench_") as tmp_s:
        tmp_dir = pathlib.Path(tmp_s)
        hwcal_json = tmp_dir / "hw_cal.json"
        hw_proc = subprocess.run(
            [str(args.engine_bin), "--hw-cal", "--hw-cal-json", str(hwcal_json)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if hw_proc.returncode != 0 or not hwcal_json.is_file():
            print(f"[bench_quant_slices] ERROR: --hw-cal failed:\n{hw_proc.stderr}", file=sys.stderr)
            return 1
        hw_data = json.loads(hwcal_json.read_text(encoding="utf-8"))
        gpus = hw_data.get("gpus", [])
        if args.tp >= 2 and len(gpus) >= args.tp:
            cal_read_gbps = sum(float(g["read_only_512_mib_gbps"]) for g in gpus[: args.tp])
            hw_label = f"{args.tp}x {gpus[0]['name']}"
            gcn_arch = str(gpus[0].get("gcn_arch_name", "unknown"))
        elif gpus:
            cal_read_gbps = float(gpus[0]["read_only_512_mib_gbps"])
            hw_label = f"1x {gpus[0]['name']}"
            gcn_arch = str(gpus[0].get("gcn_arch_name", "unknown"))
        else:
            cal_read_gbps = float(hw_data.get("read_only_512_mib_gbps", 0.0))
            hw_label = "1x AMD GPU"
            gcn_arch = "unknown"

        is_gfx12 = gcn_arch.lower().startswith("gfx12")
        print(f"[bench_quant_slices] Calibrated Read BW = {cal_read_gbps:.2f} GB/s ({hw_label}, {gcn_arch}) | slices={len(selected)}")

        rows: List[Dict[str, Any]] = []
        baseline_sclk: Optional[float] = None

        for idx, entry in enumerate(selected):
            qname = str(entry["quant_name"])
            fname = str(entry["filename"])
            bpw = float(entry["bpw"])
            is_mixed = bool(entry.get("is_mixed", False))
            fpath = args.slice_dir / fname
            safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", qname)
            out_json = tmp_dir / f"slice_{safe_tag}.json"

            print(f"[{idx + 1}/{len(selected)}] Benchmarking {qname} ({bpw:.3f} bpw)...", flush=True)
            cmd = [
                str(args.engine_bin),
                "-m", str(fpath),
                "--valinor-auto", "off",
                "-c", str(args.ctx),
                "-ub", "512",
                "--bench-slice",
                "--calibrated-read-gbps", f"{cal_read_gbps:.4f}",
                "--l2-flush-mb", str(args.l2_flush_mb),
                "--bench-json", str(out_json),
            ]
            if args.tp >= 2:
                cmd += ["--tp", str(args.tp)]

            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
            sclk_mhz, temp_c = sample_gpu_clocks_and_temp()
            if sclk_mhz is not None and baseline_sclk is None:
                baseline_sclk = sclk_mhz
            sclk_drop_flag = (
                sclk_mhz is not None
                and baseline_sclk is not None
                and baseline_sclk > 0.0
                and sclk_mhz < 0.95 * baseline_sclk
            )

            if proc.returncode != 0 or not out_json.is_file():
                print(f"[bench_quant_slices] WARN: {qname} failed (rc={proc.returncode}): {proc.stderr.strip()[-200:]}", file=sys.stderr)
                continue

            sd = json.loads(out_json.read_text(encoding="utf-8"))
            d1 = sd["decode_t1"]
            d16 = sd["decode_t16"]
            p512 = sd["prefill_t512"]
            arch_code, arch_name = get_archetype(qname, is_mixed)

            row: Dict[str, Any] = {
                "quant_name": qname,
                "filename": fname,
                "bpw": bpw,
                "is_mixed": is_mixed,
                "recipe": entry.get("recipe"),
                "archetype_code": arch_code,
                "archetype_name": arch_name,
                "load_ms": sd.get("load_ms", 0.0),
                "all_fp8_w_scales_finite": sd.get("all_fp8_w_scales_finite", True),
                "layer_weight_bytes": sd.get("layer_weight_bytes", entry.get("layer_weight_bytes", 0)),
                "active_weight_bytes": sd.get("active_weight_bytes", 0),
                "layer_params": sd.get("layer_params", 0),
                "t1_step_p50_ms": d1["step_p50_ms"],
                "t1_layer_gemm_ms": d1["layer_gemm_ms"],
                "t1_layer_total_ms": d1["layer_total_ms"],
                "t1_outer_ms": d1["outer_ms"],
                "t1_eff_read_gbps": d1["eff_read_gbps"],
                "t1_bw_pct": d1["bw_pct"],
                "t1_projected_52L_step_ms": d1["projected_52L_step_ms"],
                "t1_mall_artifact": d1["mall_artifact_flag"],
                "t16_step_p50_ms": d16["step_p50_ms"],
                "t16_layer_gemm_ms": d16["layer_gemm_ms"],
                "t16_layer_total_ms": d16["layer_total_ms"],
                "t16_outer_ms": d16["outer_ms"],
                "t16_eff_read_gbps": d16["eff_read_gbps"],
                "t16_bw_pct": d16["bw_pct"],
                "t16_projected_52L_step_ms": d16["projected_52L_step_ms"],
                "t16_mall_artifact": d16["mall_artifact_flag"],
                "t512_elapsed_p50_ms": p512["elapsed_p50_ms"],
                "t512_prefill_tok_s": p512["prefill_tok_s"],
                "t512_layer_gemm_ms": p512["layer_gemm_ms"],
                "t512_layer_total_ms": p512["layer_total_ms"],
                "t512_outer_ms": p512["outer_ms"],
                "t512_eff_tflops": p512["eff_tflops"],
                "t512_pct_of_q4k": 0.0,
                "sclk_mhz": sclk_mhz,
                "temp_c": temp_c,
                "sclk_drop_flag": sclk_drop_flag,
                "status": "GREEN",
                "reasons": [],
            }
            if sclk_drop_flag:
                row["reasons"].append(f"SCLK drop ({sclk_mhz:.0f} vs {baseline_sclk:.0f} MHz)")
            rows.append(row)

    pure_by_name = {r["quant_name"].upper(): r for r in rows if not r["is_mixed"]}
    q4k_row = pure_by_name.get("Q4_K")
    for r in rows:
        evaluate_scorecard_row(r, q4k_row, pure_by_name, is_gfx12)

    status_counts = {
        "GREEN": sum(1 for r in rows if r["status"] == "GREEN"),
        "YELLOW": sum(1 for r in rows if r["status"] == "YELLOW"),
        "RED": sum(1 for r in rows if r["status"] == "RED"),
    }

    report: Dict[str, Any] = {
        "tool": "valinor_bench_quant_slices",
        "schema_version": 1,
        "slice_dir": str(args.slice_dir),
        "engine_bin": str(args.engine_bin),
        "hardware_label": hw_label,
        "gcn_arch_name": gcn_arch,
        "is_gfx12": is_gfx12,
        "calibrated_read_gbps": round(cal_read_gbps, 3),
        "l2_flush_mb": args.l2_flush_mb,
        "wall_s": round(time.perf_counter() - t0_all, 2),
        "status_counts": status_counts,
        "rows": rows,
    }

    md_text = format_scorecard_markdown(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
