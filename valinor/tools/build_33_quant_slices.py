#!/usr/bin/env python3
"""
build_33_quant_slices.py — Build, splice, validate, and manifest all 36 Muse-Glimmer-1.5-30B
2-layer full-width quant slices (33 pure active Tier-A quants + 3 mixed-quant recipes).

Reuses slice_gguf.py's GGUF header parser/serializer (stdlib-only Python 3).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import slice_gguf as sg  # noqa: E402

# Canonical wire IDs + metadata (authoritative: valinor/core/include/valinor/core/gguf.hpp)
BUCKET1_LLAMA_QUANTIZE: List[Tuple[str, int, str, bool]] = [
    # (quant_name, wire_id, llama_quantize_ftype_arg, use_imatrix)
    ("BF16",    30, "BF16",    False),  # Master reference slice (already exists)
    ("F16",     1,  "F16",     False),
    ("Q8_0",    8,  "Q8_0",    False),
    ("Q6_K",    14, "Q6_K",    False),
    ("Q5_1",    7,  "Q5_1",    False),
    ("Q5_K",    13, "Q5_K_M",  False),  # --pure forces pure Q5_K (verified in llama-quant.cpp)
    ("Q5_0",    6,  "Q5_0",    False),
    ("Q4_1",    3,  "Q4_1",    False),
    ("Q4_K",    12, "Q4_K_M",  False),  # --pure forces pure Q4_K
    ("Q4_0",    2,  "Q4_0",    False),
    ("IQ4_NL",  20, "IQ4_NL",  True),
    ("IQ4_XS",  23, "IQ4_XS",  True),
    ("MXFP4",   39, "MXFP4_MOE", False),  # --pure forces pure MXFP4 (check fallback below)
    ("Q3_K",    11, "Q3_K_M",  True),   # --pure forces pure Q3_K
    ("IQ3_S",   21, "IQ3_S",   True),
    ("IQ3_XXS", 18, "IQ3_XXS", True),
    ("Q2_K",    10, "Q2_K",    True),
    ("IQ2_S",   22, "IQ2_S",   True),
    ("IQ2_XS",  17, "IQ2_XS",  True),
    ("IQ2_XXS", 16, "IQ2_XXS", True),
    ("IQ1_M",   29, "IQ1_M",   True),
    ("IQ1_S",   19, "IQ1_S",   True),
]

BUCKET2_3_VALINOR_QUANTIZE: List[Tuple[str, int]] = [
    ("FP8",    49),
    ("NVFP4",  40),
    ("Q2_0",   42),
    ("IQ6_K",  47),
    ("IQ5_K",  46),
    ("IQ4_K",  45),
    ("IQ4_KS", 48),
    ("IQ3_K",  43),
    ("IQ3_KS", 44),
    ("IQ3_XS", 51),
    ("IQ2_M",  50),
]

MIXED_RECIPES: List[Tuple[str, str, Dict[str, str]]] = [
    (
        "muse-2L-MIX-Ora25.gguf",
        "MIX-Ora25",
        {
            "attn_q.weight": "IQ3_S",
            "attn_k.weight": "IQ4_XS",
            "attn_v.weight": "Q5_K",
            "attn_gate.weight": "IQ2_XXS",
            "attn_output.weight": "IQ3_XXS",
            "ffn_gate.weight": "IQ2_XXS",
            "ffn_up.weight": "IQ3_S",
            "ffn_down.weight": "IQ1_M",
        },
    ),
    (
        "muse-2L-MIX-GSQ-IQ3S.gguf",
        "MIX-GSQ-IQ3S",
        {
            "attn_q.weight": "Q8_0",
            "attn_k.weight": "IQ3_S",
            "attn_v.weight": "Q8_0",
            "attn_gate.weight": "IQ3_XXS",
            "attn_output.weight": "IQ3_S",
            "ffn_gate.weight": "IQ3_S",
            "ffn_up.weight": "IQ3_XXS",
            "ffn_down.weight": "Q3_K",
        },
    ),
    (
        "muse-2L-MIX-UD-Q4K-XL.gguf",
        "MIX-UD-Q4K-XL",
        {
            "attn_q.weight": "Q4_K",
            "attn_k.weight": "Q8_0",
            "attn_v.weight": "Q8_0",
            "attn_gate.weight": "Q4_K",
            "attn_output.weight": "Q5_K",
            "ffn_gate.weight": "Q4_K",
            "ffn_up.weight": "Q6_K",
            "ffn_down.weight": "Q5_K",
        },
    ),
]

WIRE_TO_NAME: Dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16",
    39: "MXFP4", 40: "NVFP4", 42: "Q2_0", 43: "IQ3_K", 44: "IQ3_KS",
    45: "IQ4_K", 46: "IQ5_K", 47: "IQ6_K", 48: "IQ4_KS", 49: "FP8",
    50: "IQ2_M", 51: "IQ3_XS",
}
NAME_TO_WIRE: Dict[str, int] = {v: k for k, v in WIRE_TO_NAME.items()}


def read_local_header(path: Path) -> sg.GgufHeader:
    with open(path, "rb") as f:
        buf = f.read(64 * 1024 * 1024)
    return sg.parse_gguf_header(buf)


def fp16_bits_is_finite(bits: int) -> bool:
    return (bits & 0x7C00) != 0x7C00


def f32_bytes_is_finite(b: bytes) -> bool:
    val = struct.unpack("<f", b)[0]
    return math.isfinite(val)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def patch_general_name(kvs: List[sg.KvEntry], new_name: str) -> List[sg.KvEntry]:
    out = []
    for kv in kvs:
        if kv.key == "general.name" and kv.vtype == 8:
            out.append(sg.KvEntry(kv.key, 8, sg.encode_string(new_name)))
        else:
            out.append(kv)
    return out


def make_env_with_dlls(llama_bin_dir: Path, rocm_site_packages: Optional[Path]) -> Dict[str, str]:
    env = os.environ.copy()
    extras = [str(llama_bin_dir)]
    if rocm_site_packages and rocm_site_packages.exists():
        for sub in ("_rocm_sdk_core/bin", "_rocm_sdk_devel/bin", "_rocm_sdk_libraries/bin"):
            p = rocm_site_packages / sub
            if p.exists():
                extras.append(str(p))
    env["PATH"] = ";".join(extras) + ";" + env.get("PATH", "")
    return env


def run_llama_quantize_one(
    qname: str,
    ftype_arg: str,
    use_imatrix: bool,
    src_bf16: Path,
    out_dir: Path,
    imatrix_path: Path,
    llama_quantize_exe: Path,
    env: Dict[str, str],
    threads: int,
) -> Tuple[str, bool, str, float]:
    out_path = out_dir / f"muse-2L-{qname}.gguf"
    if qname == "BF16":
        return qname, out_path.exists(), "master reference", 0.0
    if out_path.exists() and out_path.stat().st_size > 100_000_000:
        return qname, True, "already exists", 0.0

    tmp_path = out_path.with_suffix(".gguf.part")
    cmd = [str(llama_quantize_exe)]
    if qname == "F16":
        cmd += ["--token-embedding-type", "F16", "--output-tensor-type", "F16"]
    else:
        cmd += ["--pure", "--token-embedding-type", "Q4_K", "--output-tensor-type", "Q4_K"]
        if qname == "IQ2_S":
            # Upstream llama.cpp maps LLAMA_FTYPE_MOSTLY_IQ2_S default_type -> GGML_TYPE_IQ2_XS;
            # override all blk.* matrices explicitly so wire ID is strictly 22 (IQ2_S).
            cmd += ["--tensor-type", r"^blk\..*\.weight$=iq2_s"]
        if use_imatrix and imatrix_path.exists():
            cmd += ["--imatrix", str(imatrix_path)]
    cmd += [str(src_bf16), str(tmp_path), ftype_arg, str(threads)]

    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        return qname, False, (proc.stderr or proc.stdout)[-800:], dt
    os.replace(tmp_path, out_path)
    return qname, True, f"ok ({dt:.1f}s)", dt


def run_valinor_quantize_one(
    qname: str,
    src_bf16: Path,
    outer_ref: Path,
    out_dir: Path,
    valinor_quantize_exe: Path,
    threads: int,
) -> Tuple[str, bool, str, Optional[float], float]:
    out_path = out_dir / f"muse-2L-{qname}.gguf"
    tmp_path = out_path.with_suffix(".gguf.part")
    if out_path.exists() and out_path.stat().st_size > 100_000_000:
        return qname, True, "already exists", None, 0.0
    cmd = [
        str(valinor_quantize_exe),
        "-i", str(src_bf16),
        "-o", str(tmp_path),
        "-t", qname,
        "--outer-from", str(outer_ref),
        "--threads", str(threads),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        return qname, False, (proc.stderr or proc.stdout)[-800:], None, dt
    os.replace(tmp_path, out_path)
    m = re.search(r"min_cos=([0-9.]+)", proc.stdout)
    min_cos = float(m.group(1)) if m else None
    return qname, True, f"ok min_cos={min_cos} ({dt:.1f}s)", min_cos, dt


def assemble_mixed_slice(
    filename: str,
    label: str,
    recipe: Dict[str, str],
    out_dir: Path,
    outer_ref: Path,
    bf16_ref: Path,
) -> Path:
    out_path = out_dir / filename
    base_hdr = read_local_header(outer_ref)
    needed_quants = sorted(set(recipe.values()))
    donor_hdrs: Dict[str, sg.GgufHeader] = {}
    donor_paths: Dict[str, Path] = {}
    for q in needed_quants:
        p = out_dir / f"muse-2L-{q}.gguf"
        donor_paths[q] = p
        donor_hdrs[q] = read_local_header(p)

    bf16_hdr = read_local_header(bf16_ref)

    # Plan destination tensors matching base_hdr ordering
    dst_tensors: List[sg.TensorEntry] = []
    sources: List[Tuple[Path, int, int]] = []  # (path, abs_offset, nbytes)
    cur_off = 0
    for bt in base_hdr.tensors:
        if bt.name.startswith("blk.") and bt.name.endswith(".weight") and len(bt.dims) == 2:
            suffix = bt.name.split(".", 2)[2]
            if suffix not in recipe:
                raise ValueError(f"Mixed recipe {label} missing suffix {suffix}")
            dq = recipe[suffix]
            dh = donor_hdrs[dq]
            dt_src = next(t for t in dh.tensors if t.name == bt.name)
            src_path = donor_paths[dq]
            src_abs = dh.data_offset + dt_src.offset
            src_qtype = dt_src.qtype
        elif bt.name in ("token_embd.weight", "output.weight"):
            dt_src = bt
            src_path = outer_ref
            src_abs = base_hdr.data_offset + bt.offset
            src_qtype = bt.qtype
        else:
            dt_src = next(t for t in bf16_hdr.tensors if t.name == bt.name)
            src_path = bf16_ref
            src_abs = bf16_hdr.data_offset + dt_src.offset
            src_qtype = dt_src.qtype

        cur_off = sg.align_up(cur_off, base_hdr.alignment)
        dst_t = sg.TensorEntry(bt.name, list(bt.dims), src_qtype, cur_off)
        nb = dst_t.nbytes
        dst_tensors.append(dst_t)
        sources.append((src_path, src_abs, nb))
        cur_off += nb

    kvs = patch_general_name(base_hdr.kvs, f"Muse-Glimmer-1.5-30B-2L-Slice-{label}")
    hdr_bytes = sg.serialize_gguf_header(base_hdr.version, base_hdr.alignment, kvs, dst_tensors)
    tmp_path = out_path.with_suffix(".gguf.part")
    with open(tmp_path, "wb") as wf:
        wf.write(hdr_bytes)
        for dst_t, (sp, soff, nb) in zip(dst_tensors, sources):
            wf.seek(len(hdr_bytes) + dst_t.offset)
            with open(sp, "rb") as rf:
                rf.seek(soff)
                rem = nb
                while rem > 0:
                    chunk = rf.read(min(16 * 1024 * 1024, rem))
                    if not chunk:
                        raise EOFError(f"Short read splicing {dst_t.name} from {sp}")
                    wf.write(chunk)
                    rem -= len(chunk)
    os.replace(tmp_path, out_path)
    return out_path


def verify_scale_headers_and_wire_ids(
    path: Path,
    expected_wire_id: Optional[int],
    recipe: Optional[Dict[str, str]],
) -> dict:
    hdr = read_local_header(path)
    bc_kv = hdr.get_kv("muse-glimmer.block_count")
    if not bc_kv:
        raise AssertionError(f"{path.name}: missing muse-glimmer.block_count")
    bc = struct.unpack("<I", bc_kv.raw_value)[0]
    if bc != 2:
        raise AssertionError(f"{path.name}: block_count={bc}, expected 2")

    swp_kv = hdr.get_kv("muse-glimmer.attention.sliding_window_pattern")
    if not swp_kv:
        raise AssertionError(f"{path.name}: missing sliding_window_pattern")
    swp = sg.decode_kv_bool_array(swp_kv)
    if swp != [True, False]:
        raise AssertionError(f"{path.name}: sliding_window_pattern={swp}, expected [True, False]")

    layer_weight_bytes = 0
    layer_elems = 0
    outer_qtypes = {}
    qkvg_qtypes = set()
    ffn_gate_q = set()
    ffn_up_q = set()
    bad_scales = 0

    with open(path, "rb") as rf:
        for t in hdr.tensors:
            if t.name in ("token_embd.weight", "output.weight"):
                outer_qtypes[t.name] = WIRE_TO_NAME.get(t.qtype, str(t.qtype))
            if t.name.startswith("blk.") and t.name.endswith(".weight") and len(t.dims) == 2:
                suffix = t.name.split(".", 2)[2]
                layer_weight_bytes += t.nbytes
                layer_elems += t.dims[0] * t.dims[1]
                if expected_wire_id is not None and t.qtype != expected_wire_id:
                    raise AssertionError(
                        f"{path.name}: {t.name} has wire_id={t.qtype} "
                        f"({WIRE_TO_NAME.get(t.qtype)}), expected {expected_wire_id} ({WIRE_TO_NAME.get(expected_wire_id)})"
                    )
                if recipe is not None:
                    exp_id = NAME_TO_WIRE[recipe[suffix]]
                    if t.qtype != exp_id:
                        raise AssertionError(f"{path.name}: {t.name} got {t.qtype}, expected {exp_id}")
                    if suffix in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight"):
                        qkvg_qtypes.add(t.qtype)
                    if suffix == "ffn_gate.weight":
                        ffn_gate_q.add(t.qtype)
                    if suffix == "ffn_up.weight":
                        ffn_up_q.add(t.qtype)

                # Sample up to 64 blocks evenly across the tensor to verify finite/non-degenerate scales
                qk, bsz = sg.QUANT_GEOM[t.qtype]
                n_total_blocks = t.nbytes // bsz
                step = max(1, n_total_blocks // 64)
                abs_base = hdr.data_offset + t.offset
                for bi in range(0, n_total_blocks, step):
                    rf.seek(abs_base + bi * bsz)
                    blk = rf.read(bsz)
                    if t.qtype == 48:  # IQ4_KS: float32 d at offset 0
                        if not f32_bytes_is_finite(blk[0:4]):
                            bad_scales += 1
                    elif t.qtype == 49:  # FP8: no NaN code 0x7F / 0xFF
                        if any((b & 0x7F) == 0x7F for b in blk):
                            bad_scales += 1
                    elif t.qtype == 40:  # NVFP4: 4 x UE4M3 scales != 0x7F
                        if any((b & 0x7F) == 0x7F for b in blk[0:4]):
                            bad_scales += 1
                    elif t.qtype == 39:  # MXFP4: E8M0 scale != 0xFF
                        if blk[0] == 0xFF:
                            bad_scales += 1
                    elif t.qtype == 14:  # Q6_K: f16 d at offset 208
                        if not fp16_bits_is_finite(struct.unpack_from("<H", blk, 208)[0]):
                            bad_scales += 1
                    elif t.qtype == 10:  # Q2_K: f16 d, dmin at offset 80, 82
                        if not fp16_bits_is_finite(struct.unpack_from("<H", blk, 80)[0]):
                            bad_scales += 1
                        if not fp16_bits_is_finite(struct.unpack_from("<H", blk, 82)[0]):
                            bad_scales += 1
                    elif t.qtype == 11:  # Q3_K: f16 d at offset 108
                        if not fp16_bits_is_finite(struct.unpack_from("<H", blk, 108)[0]):
                            bad_scales += 1
                    elif t.qtype == 29:  # IQ1_M: packed d_bits in sc[0..3] at offset 48..55
                        sc0, sc1, sc2, sc3 = struct.unpack_from("<4H", blk, 48)
                        d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000)
                        if not fp16_bits_is_finite(d_bits):
                            bad_scales += 1
                    elif t.qtype in (12, 13):  # Q4_K, Q5_K: f16 d, dmin at offset 0, 2
                        if not fp16_bits_is_finite(struct.unpack_from("<H", blk, 0)[0]):
                            bad_scales += 1
                        if not fp16_bits_is_finite(struct.unpack_from("<H", blk, 2)[0]):
                            bad_scales += 1
                    elif t.qtype in (1, 30):  # F16 / BF16
                        pass
                    else:  # All other blocks start with f16 d at offset 0
                        if bsz >= 2 and not fp16_bits_is_finite(struct.unpack_from("<H", blk, 0)[0]):
                            bad_scales += 1

    if recipe is not None:
        if len(qkvg_qtypes) < 2:
            raise AssertionError(f"{path.name}: expected >= 2 distinct QKVG quants, got {qkvg_qtypes}")
        expected_qkvg = {NAME_TO_WIRE[recipe[k]] for k in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight")}
        if qkvg_qtypes != expected_qkvg:
            raise AssertionError(f"{path.name}: QKVG qtypes {qkvg_qtypes} != expected {expected_qkvg}")
        if ffn_gate_q == ffn_up_q:
            raise AssertionError(f"{path.name}: ffn_gate and ffn_up must differ in mixed recipe")
    if bad_scales > 0:
        raise AssertionError(f"{path.name}: detected {bad_scales} non-finite/NaN scale samples!")

    bpw = (8.0 * layer_weight_bytes / layer_elems) if layer_elems else 0.0
    return {
        "layer_weight_bytes": layer_weight_bytes,
        "layer_elems": layer_elems,
        "bpw": round(bpw, 4),
        "outer_quants": outer_qtypes,
        "total_file_bytes": path.stat().st_size,
    }


def smoke_dry_run_engine(engine_exe: Path, model_path: Path) -> Tuple[bool, float, str]:
    t0 = time.monotonic()
    proc = subprocess.run(
        [str(engine_exe), "--valinor-auto-dry-run", "--json", "-m", str(model_path)],
        capture_output=True, text=True, timeout=60,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    if proc.returncode != 0:
        return False, round(dt_ms, 1), (proc.stderr or proc.stdout)[-400:]
    return True, round(dt_ms, 1), "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=r"D:\Models\quant-slices-muse-2L")
    ap.add_argument("--llama-bin", default=r"C:\Users\Chris\Documents\GitHub\valinor-llm\build-win-hip\bin")
    ap.add_argument("--rocm-site", default=r"C:\Users\Chris\StrataBuild\q4lite\saatvik-viniak-Strata-8edd104\.rocm-win\Lib\site-packages")
    ap.add_argument("--valinor-quantize", default=r"C:\Users\Chris\Documents\GitHub\valinor-native-wt\build-slice-quantize\valinor-slice-quantize.exe")
    ap.add_argument("--valinor-engine", default=r"C:\Users\Chris\Documents\GitHub\valinor-native-wt\build-standalone\engine\valinor-engine.exe")
    ap.add_argument("--imatrix", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-job", type=int, default=8)
    ap.add_argument("--skip-sha256", action="store_true")
    ap.add_argument("--only-verify", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    src_bf16 = out_dir / "muse-2L-BF16.gguf"
    if not src_bf16.exists():
        print(f"ERROR: Missing master BF16 slice {src_bf16}", file=sys.stderr)
        return 1

    imatrix_path = Path(args.imatrix) if args.imatrix else (out_dir / "muse-2L.imatrix.gguf")
    llama_bin = Path(args.llama_bin)
    llama_quantize_exe = llama_bin / "llama-quantize.exe"
    valinor_quantize_exe = Path(args.valinor_quantize)
    valinor_engine_exe = Path(args.valinor_engine)
    env = make_env_with_dlls(llama_bin, Path(args.rocm_site) if args.rocm_site else None)

    min_cos_by_quant: Dict[str, Optional[float]] = {}
    errors: List[str] = []

    if not args.only_verify:
        # Step A: Ensure Q4_K exists first (used as --outer-from reference for Buckets 2, 3, 4)
        print("=== Bucket 1 (22 standard quants via llama-quantize --pure) ===", flush=True)
        q4k_res = run_llama_quantize_one(
            "Q4_K", "Q4_K_M", False, src_bf16, out_dir, imatrix_path, llama_quantize_exe, env, args.threads_per_job * 2
        )
        print(f"  [{q4k_res[0]:8s}] ok={q4k_res[1]} {q4k_res[2]}", flush=True)
        if not q4k_res[1]:
            print("FATAL: Q4_K baseline failed!", file=sys.stderr)
            return 1

        # Run remaining Bucket 1 in parallel
        rem_b1 = [x for x in BUCKET1_LLAMA_QUANTIZE if x[0] not in ("BF16", "Q4_K")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(
                    run_llama_quantize_one,
                    q, ft, im, src_bf16, out_dir, imatrix_path, llama_quantize_exe, env, args.threads_per_job
                ): q
                for q, _, ft, im in rem_b1
            }
            for fut in concurrent.futures.as_completed(futs):
                qn, ok, msg, dt = fut.result()
                print(f"  [{qn:8s}] ok={ok} {msg}", flush=True)
                if not ok:
                    errors.append(f"B1:{qn}: {msg}")

        # Step B: Bucket 2 + Bucket 3 via clean-room valinor-slice-quantize
        print("=== Buckets 2 & 3 (11 quants via valinor-slice-quantize) ===", flush=True)
        outer_ref = out_dir / "muse-2L-Q4_K.gguf"
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(
                    run_valinor_quantize_one,
                    q, src_bf16, outer_ref, out_dir, valinor_quantize_exe, args.threads_per_job
                ): q
                for q, _ in BUCKET2_3_VALINOR_QUANTIZE
            }
            for fut in concurrent.futures.as_completed(futs):
                qn, ok, msg, mcos, dt = fut.result()
                min_cos_by_quant[qn] = mcos
                print(f"  [{qn:8s}] ok={ok} {msg}", flush=True)
                if not ok:
                    errors.append(f"B23:{qn}: {msg}")

        if errors:
            print("ERRORS during quantization:", file=sys.stderr)
            for e in errors:
                print("  " + e, file=sys.stderr)
            return 1

        # Step C: Bucket 4 mixed recipes
        print("=== Bucket 4 (3 mixed-quant recipes) ===", flush=True)
        for fn, label, recipe in MIXED_RECIPES:
            p = assemble_mixed_slice(fn, label, recipe, out_dir, outer_ref, src_bf16)
            print(f"  [{label:14s}] assembled {p.name} ({p.stat().st_size / (1024**3):.2f} GiB)", flush=True)

    # Step D: Full Verification Gate + manifest.json
    print("=== Verification Gate & Manifest ===", flush=True)
    entries = []
    all_specs: List[Tuple[str, str, Optional[int], bool, Optional[Dict[str, str]]]] = []
    for q, wid, _, _ in BUCKET1_LLAMA_QUANTIZE:
        all_specs.append((f"muse-2L-{q}.gguf", q, wid, False, None))
    for q, wid in BUCKET2_3_VALINOR_QUANTIZE:
        all_specs.append((f"muse-2L-{q}.gguf", q, wid, False, None))
    for fn, label, recipe in MIXED_RECIPES:
        all_specs.append((fn, label, None, True, recipe))

    for fn, qname, wid, is_mixed, recipe in all_specs:
        p = out_dir / fn
        if not p.exists():
            errors.append(f"MISSING: {fn}")
            continue
        try:
            audit = verify_scale_headers_and_wire_ids(p, wid, recipe)
            dry_ok, dry_ms, dry_msg = smoke_dry_run_engine(valinor_engine_exe, p)
            if not dry_ok:
                errors.append(f"DRY_RUN_FAIL: {fn}: {dry_msg}")
            digest = "" if args.skip_sha256 else sha256_file(p)
            entry = {
                "filename": fn,
                "quant_name": qname,
                "wire_id": wid,
                "is_mixed": is_mixed,
                "bpw": audit["bpw"],
                "layer_weight_bytes": audit["layer_weight_bytes"],
                "total_file_bytes": audit["total_file_bytes"],
                "outer_quants": audit["outer_quants"],
                "sha256": digest,
                "source_fidelity": "true-bf16-ggml-org",
                "roundtrip_cosine_min": min_cos_by_quant.get(qname),
                "smoke_dry_run_ok": dry_ok,
                "smoke_load_ms": dry_ms,
            }
            if recipe:
                entry["recipe"] = recipe
            entries.append(entry)
            print(
                f"  PASS {fn:30s} wid={str(wid):>4s} bpw={audit['bpw']:5.2f} "
                f"size={audit['total_file_bytes']/(1024**3):.2f}GiB dry={dry_ms:5.1f}ms",
                flush=True,
            )
        except Exception as e:
            errors.append(f"VERIFY_FAIL: {fn}: {e}")
            print(f"  FAIL {fn:30s} {e}", flush=True)

    manifest = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_model": "ggml-org/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-BF16.gguf",
        "source_fidelity": "true-bf16-ggml-org",
        "layers_extracted": [0, 3],
        "sliding_window_pattern": [True, False],
        "output_dir": str(out_dir),
        "total_slices": len(entries),
        "total_bytes": sum(e["total_file_bytes"] for e in entries),
        "slices": entries,
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"Wrote {manifest_path}: {len(entries)}/36 slices, "
        f"{manifest['total_bytes']/(1024**3):.2f} GiB total, errors={len(errors)}",
        flush=True,
    )
    if errors:
        for e in errors:
            print("ERROR:", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
