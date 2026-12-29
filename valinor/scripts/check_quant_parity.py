#!/usr/bin/env python3
"""WP-H3 Equal-Citizenship Quant Performance & Anti-Quant-Hack Gate (Mandate #4).

Stdlib-only Python 3 static auditor verifying that ALL 33 active Tier-A quants
receive first-class optimization coverage across all 5 GPU performance fast paths
and that zero unwaived single-quant speed hacks exist:

  1. HasNonTemporalDecode (`load_header_nt` + `load_chunk32_nt`) across all 33 traits.
  2. gfx12 native OCP FP8 WMMA prefill (`is_gfx12_native_prefill_quant`, universal
     `Gfx12Fp8Codec<Trait, false>`, and unconditional `make_trait_ops<Trait>` wiring).
  3. Grouped multi-matrix QKVG & 2-pass split SwiGLU dispatch (asserting ZERO
     33-way `switch` mixed-quant megakernel invocations exist).
  4. Fused BAR1 peer-push epilogues (`can_fuse_gemm_peer_push_*` quant-agnostic
     and wired unconditionally for all 33 traits).
  5. Fused `m_turn -> x_fp8` prefill norm path enabled on BOTH homogeneous AND
     mixed-quant layers in `muse_glimmer.cpp`.
  6. Binary Anti-Quant-Hack Rule: flags (`exit 1`) any `if (quant == QuantId::...)`
     or partial `switch` guard accelerating < 100% of applicable Tier-A quants
     unless explicitly justified in `ALLOWED_HW_INTRINSIC_EXCEPTIONS`.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import pathlib
import re
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Set, Tuple


EXPECTED_TIER_A_QUANTS: Tuple[str, ...] = (
    "Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16", "F16",
    "Q2_K", "Q3_K", "Q2_0", "Q4_0", "Q5_0", "MXFP4", "NVFP4", "FP8",
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
    "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_K", "IQ3_KS",
    "IQ4_NL", "IQ4_XS", "IQ4_K", "IQ4_KS", "IQ5_K", "IQ6_K",
    "Q4_1", "Q5_1", "IQ1_S", "IQ1_M",
)

EXPECTED_TIER_A_SET: Set[str] = set(EXPECTED_TIER_A_QUANTS)

SOURCE_EXTENSIONS: Set[str] = {".h", ".hpp", ".c", ".cc", ".cpp", ".cuh", ".hip"}

# Pure format-definition / 33-way codec / reference files whose per-quant codec
# switches implement the mathematical bit-layout of each format (not speed hacks).
CODEC_REGISTRY_FILES: Set[str] = {
    "engine/src/kernels/weight_tensor.cpp",
    "engine/src/kernels/quant_repack.cpp",
    "engine/src/kernels/reference_cpu.cpp",
    "engine/src/kernels/quants/all_traits.cuh",
}

# Small, explicitly audited hardware-intrinsic exception table.
# Every entry MUST have a physical hardware/format justification and NEVER leave
# any block quant (IQ*, Q2_K..Q6_K, Q4_0..Q8_0, MXFP4, NVFP4) on a slow path.
@dataclasses.dataclass(frozen=True)
class HwIntrinsicException:
    rel_path: str
    quant_id: str
    context_regex: str
    justification: str


ALLOWED_HW_INTRINSIC_EXCEPTIONS: Tuple[HwIntrinsicException, ...] = (
    HwIntrinsicException(
        rel_path="engine/src/kernels/gfx12_fp8_prefill.cuh",
        quant_id="FP8",
        context_regex=r"Trait::kQuantId\s*==\s*QuantId::FP8",
        justification=(
            "Native hardware OCP FP8 E4M3FN weights already reside in FP8 domain "
            "and skip dynamic weight pre-scaling (w_scale = 1.0f)."
        ),
    ),
    HwIntrinsicException(
        rel_path="engine/src/models/muse_glimmer.cpp",
        quant_id="F16",
        context_regex=r"(?:return\s+kernels::QuantId::F16|is_quant_compiled\s*\(\s*kernels::QuantId::F16\s*\))",
        justification=(
            "Lossless native IEEE FP16 fallback strictly for sub-block column slices "
            "when asymmetric TP cuts inside a 256-element superblock."
        ),
    ),
)

# Regexes
QUANT_ID_REF_RE = re.compile(r"\b(?:kernels::)?QuantId::([A-Za-z0-9_]+)\b")
STRUCT_TRAIT_RE = re.compile(
    r"\b(?:template\s*<[^>]+>\s*)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^{]*)?\{"
)
USING_TRAIT_ALIAS_RE = re.compile(
    r"\busing\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*<\s*(?:kernels::)?QuantId::([A-Za-z0-9_]+)\s*>\s*;"
)
SWITCH_HEAD_RE = re.compile(r"\bswitch\s*\(([^)]*)\)\s*\{")
MEGA_KERNEL_CALL_RE = re.compile(
    r"\b(?:dispatch_quant_void|dispatch_quant_f32|k_swiglu_mixed[A-Za-z0-9_]*|k_qkvg_mixed[A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\("
)


@dataclasses.dataclass(frozen=True)
class ParityViolation:
    location: str
    kind: str
    detail: str


@dataclasses.dataclass
class QuantCapabilityRow:
    quant: str
    trait_file: str = ""
    has_load_header_nt: bool = False
    has_load_chunk32_nt: bool = False
    has_nt_decode: bool = False
    gfx12_fp8_enabled: bool = False
    gfx12_fp8_mode: str = "missing"
    grouped_qkvg_split_swiglu: bool = False
    fused_peer_push: bool = False
    fused_mturn_fp8: bool = False


@dataclasses.dataclass
class ParityReport:
    root: str
    quants_expected: int
    quants_found: int
    matrix: Dict[str, QuantCapabilityRow]
    violations: List[ParityViolation]
    files_scanned: int

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


def strip_cxx_comments_preserve_lines(source: str) -> str:
    """Strip C/C++ // and /* ... */ comments while preserving string literals and exact line numbers."""
    out: List[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        if ch == "R" and i + 1 < n and source[i + 1] == '"':
            lp = source.find("(", i + 2)
            if lp != -1:
                delim = source[i + 2 : lp]
                if len(delim) <= 16 and not any(c in delim for c in " \t\r\n\\()"):
                    end_marker = ")" + delim + '"'
                    end_pos = source.find(end_marker, lp + 1)
                    if end_pos != -1:
                        end_idx = end_pos + len(end_marker)
                        out.append(source[i:end_idx])
                        i = end_idx
                        continue
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(source[start:i])
            continue
        if ch == "'":
            start = i
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == "'":
                    i += 1
                    break
                i += 1
            out.append(source[start:i])
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _offset_to_line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _extract_brace_block(text: str, open_brace_idx: int) -> Optional[str]:
    """Extract balanced `{ ... }` starting at `open_brace_idx` (inclusive)."""
    if open_brace_idx < 0 or open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    for i in range(open_brace_idx, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx : i + 1]
    return None


def _extract_function_body(clean_text: str, fn_name: str) -> Optional[Tuple[str, int]]:
    """Find a C++ function/lambda definition by name and return (body_with_braces, start_offset)."""
    # Match either `ret fn_name(...) ... {` or `auto fn_name = [&](...) ... {`
    pat = re.compile(
        r"(?:\b" + re.escape(fn_name) + r"\s*\([^)]*\)[^{;]*\{|\b" + re.escape(fn_name) + r"\s*=\s*\[[^\]]*\]\s*\([^)]*\)[^{;]*\{)",
        re.DOTALL,
    )
    m = pat.search(clean_text)
    if not m:
        return None
    brace_idx = m.end() - 1
    body = _extract_brace_block(clean_text, brace_idx)
    if body is None:
        return None
    return body, m.start()


def _parse_trait_structs(quants_dir: pathlib.Path, valinor_root: pathlib.Path) -> Tuple[
    Dict[str, Dict[str, object]],
    Dict[str, Dict[str, object]],
    int,
]:
    """Parse all trait_*.cuh files, resolving both concrete structs and template base aliases."""
    by_struct: Dict[str, Dict[str, object]] = {}
    by_quant: Dict[str, Dict[str, object]] = {}
    aliases: List[Tuple[str, str, str, str]] = []  # (alias_name, base_name, quant_id, rel_path)
    files_scanned = 0

    for path in sorted(quants_dir.glob("trait_*.cuh")):
        files_scanned += 1
        rel = path.relative_to(valinor_root).as_posix()
        clean = strip_cxx_comments_preserve_lines(path.read_text(encoding="utf-8", errors="replace"))

        for m in STRUCT_TRAIT_RE.finditer(clean):
            sname = m.group(1)
            body = _extract_brace_block(clean, m.end() - 1)
            if body is None:
                continue
            has_hdr_nt = bool(re.search(r"\bload_header_nt\s*\(", body))
            has_chk_nt = bool(re.search(r"\bload_chunk32_nt\s*\(", body))
            has_native_fp8 = bool(
                re.search(r"\bkSupportsGfx12Fp8\s*=\s*true\b", body)
            )
            qid_m = re.search(r"\bkQuantId\s*=\s*(?:kernels::)?QuantId::([A-Za-z0-9_]+)\b", body)
            info: Dict[str, object] = {
                "struct_name": sname,
                "rel_path": rel,
                "has_load_header_nt": has_hdr_nt,
                "has_load_chunk32_nt": has_chk_nt,
                "has_native_fp8": has_native_fp8,
                "quant_id": qid_m.group(1) if qid_m else None,
            }
            by_struct[sname] = info
            if qid_m and qid_m.group(1) in EXPECTED_TIER_A_SET:
                by_quant[qid_m.group(1)] = info

        for am in USING_TRAIT_ALIAS_RE.finditer(clean):
            aliases.append((am.group(1), am.group(2), am.group(3), rel))

    for alias_name, base_name, qid, rel in aliases:
        base_info = by_struct.get(base_name)
        if base_info is not None and qid in EXPECTED_TIER_A_SET:
            by_quant[qid] = {
                "struct_name": alias_name,
                "rel_path": rel,
                "has_load_header_nt": bool(base_info["has_load_header_nt"]),
                "has_load_chunk32_nt": bool(base_info["has_load_chunk32_nt"]),
                "has_native_fp8": bool(base_info["has_native_fp8"]),
                "quant_id": qid,
            }

    return by_quant, by_struct, files_scanned


def _parse_tier_a_list_from_header(weight_tensor_hpp: pathlib.Path) -> Optional[Set[str]]:
    if not weight_tensor_hpp.is_file():
        return None
    clean = strip_cxx_comments_preserve_lines(weight_tensor_hpp.read_text(encoding="utf-8", errors="replace"))
    m = re.search(r"kAllTierAQuantIds\s*=\s*\{([^}]*)\}", clean, re.DOTALL)
    if not m:
        return None
    found = set(QUANT_ID_REF_RE.findall(m.group(1)))
    found.discard("Unknown")
    return found


def _is_allowed_hw_exception(rel_path: str, qid: str, line_text: str) -> bool:
    if qid == "Unknown":
        return True
    for exc in ALLOWED_HW_INTRINSIC_EXCEPTIONS:
        if exc.rel_path == rel_path and exc.quant_id == qid:
            if re.search(exc.context_regex, line_text):
                return True
    return False


def _audit_quant_guards_in_file(
    rel_path: str,
    clean_text: str,
    expected_quants: Set[str],
) -> List[ParityViolation]:
    """Scan a kernel/model file for partial switch or if(quant == QuantId::...) speed hacks."""
    violations: List[ParityViolation] = []

    # 1. Inspect every `switch (...) { ... }` block that references `case QuantId::`
    switch_spans: List[Tuple[int, int]] = []
    for sm in SWITCH_HEAD_RE.finditer(clean_text):
        body = _extract_brace_block(clean_text, sm.end() - 1)
        if body is None:
            continue
        cases = set(re.findall(r"\bcase\s+(?:kernels::)?QuantId::([A-Za-z0-9_]+)\s*:", body))
        if not cases:
            continue
        span_start = sm.start()
        span_end = sm.end() - 1 + len(body)
        switch_spans.append((span_start, span_end))
        active_cases = cases - {"Unknown"}
        missing = sorted(expected_quants - active_cases)
        if missing:
            line_no = _offset_to_line(clean_text, span_start)
            violations.append(
                ParityViolation(
                    location=f"{rel_path}:{line_no}",
                    kind="PARTIAL_QUANT_SWITCH",
                    detail=(
                        f"switch on QuantId covers only {len(active_cases)}/{len(expected_quants)} "
                        f"active Tier-A quants (missing {missing[:6]}"
                        f"{'...' if len(missing) > 6 else ''})"
                    ),
                )
            )

    def in_switch(offset: int) -> bool:
        return any(lo <= offset < hi for lo, hi in switch_spans)

    # 2. Inspect every non-switch `QuantId::<Q>` occurrence (catches `if (w.quant == QuantId::Q4_K)` hacks)
    lines = clean_text.splitlines()
    line_starts: List[int] = []
    cursor = 0
    for ln in clean_text.splitlines(keepends=True):
        line_starts.append(cursor)
        cursor += len(ln)

    for qm in QUANT_ID_REF_RE.finditer(clean_text):
        if in_switch(qm.start()):
            continue
        qid = qm.group(1)
        line_no = _offset_to_line(clean_text, qm.start())
        line_text = lines[line_no - 1] if 1 <= line_no <= len(lines) else ""
        if _is_allowed_hw_exception(rel_path, qid, line_text):
            continue
        violations.append(
            ParityViolation(
                location=f"{rel_path}:{line_no}",
                kind="QUANT_HACK_GUARD",
                detail=(
                    f"unwaived quant-specific reference 'QuantId::{qid}' outside 33-quant "
                    f"dispatch table or ALLOWED_HW_INTRINSIC_EXCEPTIONS: {line_text.strip()}"
                ),
            )
        )

    return violations


def audit_quant_parity(valinor_root: pathlib.Path) -> ParityReport:
    """Audit the entire Valinor Native engine tree and return the 33-Quant Capability Matrix + violations."""
    root = valinor_root.resolve()
    violations: List[ParityViolation] = []
    files_scanned = 0

    # 0. Determine authoritative 33-quant list (cross-check against weight_tensor.hpp if present)
    wt_hpp = root / "engine" / "include" / "valinor" / "engine" / "kernels" / "weight_tensor.hpp"
    header_quants = _parse_tier_a_list_from_header(wt_hpp)
    if header_quants is not None:
        files_scanned += 1
        if header_quants != EXPECTED_TIER_A_SET:
            missing_hdr = sorted(EXPECTED_TIER_A_SET - header_quants)
            extra_hdr = sorted(header_quants - EXPECTED_TIER_A_SET)
            violations.append(
                ParityViolation(
                    location=wt_hpp.relative_to(root).as_posix(),
                    kind="TIER_A_REGISTRY_DRIFT",
                    detail=f"kAllTierAQuantIds mismatch: missing={missing_hdr}, extra={extra_hdr}",
                )
            )

    matrix: Dict[str, QuantCapabilityRow] = {
        q: QuantCapabilityRow(quant=q) for q in EXPECTED_TIER_A_QUANTS
    }

    kernels_dir = root / "engine" / "src" / "kernels"
    quants_dir = kernels_dir / "quants"
    models_dir = root / "engine" / "src" / "models"

    if not kernels_dir.is_dir():
        violations.append(
            ParityViolation(
                location="engine/src/kernels",
                kind="MISSING_DIRECTORY",
                detail="engine/src/kernels directory not found",
            )
        )
        return ParityReport(str(root), len(EXPECTED_TIER_A_QUANTS), 0, matrix, violations, files_scanned)

    # -----------------------------------------------------------------------
    # Path 1: HasNonTemporalDecode (`load_header_nt` + `load_chunk32_nt`) on all 33 traits
    # -----------------------------------------------------------------------
    trait_by_quant, _, trait_files = _parse_trait_structs(quants_dir, root) if quants_dir.is_dir() else ({}, {}, 0)
    files_scanned += trait_files

    gemm_engine_path = kernels_dir / "gemm_engine.cuh"
    gemm_engine_clean = ""
    if gemm_engine_path.is_file():
        files_scanned += 1
        gemm_engine_clean = strip_cxx_comments_preserve_lines(
            gemm_engine_path.read_text(encoding="utf-8", errors="replace")
        )
        if not re.search(r"\bconcept\s+HasNonTemporalDecode\b", gemm_engine_clean):
            violations.append(
                ParityViolation(
                    location="engine/src/kernels/gemm_engine.cuh",
                    kind="MISSING_NT_CONCEPT",
                    detail="HasNonTemporalDecode concept not found in gemm_engine.cuh",
                )
            )
    else:
        violations.append(
            ParityViolation(
                location="engine/src/kernels/gemm_engine.cuh",
                kind="MISSING_FILE",
                detail="gemm_engine.cuh not found",
            )
        )

    for q in EXPECTED_TIER_A_QUANTS:
        row = matrix[q]
        info = trait_by_quant.get(q)
        if info is None:
            violations.append(
                ParityViolation(
                    location="engine/src/kernels/quants",
                    kind="MISSING_QUANT_TRAIT",
                    detail=f"Tier-A quant '{q}' has no matching trait_*.cuh definition",
                )
            )
            continue
        row.trait_file = str(info["rel_path"])
        row.has_load_header_nt = bool(info["has_load_header_nt"])
        row.has_load_chunk32_nt = bool(info["has_load_chunk32_nt"])
        row.has_nt_decode = row.has_load_header_nt and row.has_load_chunk32_nt
        if not row.has_nt_decode:
            missing_fns = []
            if not row.has_load_header_nt:
                missing_fns.append("load_header_nt")
            if not row.has_load_chunk32_nt:
                missing_fns.append("load_chunk32_nt")
            violations.append(
                ParityViolation(
                    location=row.trait_file,
                    kind="MISSING_NT_DECODE",
                    detail=f"Quant '{q}' missing HasNonTemporalDecode method(s): {', '.join(missing_fns)}",
                )
            )

    # -----------------------------------------------------------------------
    # Path 2: gfx12 native OCP FP8 WMMA prefill across all 33 quants
    # -----------------------------------------------------------------------
    gemm_dispatch_path = kernels_dir / "gemm_dispatch.cpp"
    gemm_dispatch_clean = ""
    if gemm_dispatch_path.is_file():
        files_scanned += 1
        gemm_dispatch_clean = strip_cxx_comments_preserve_lines(
            gemm_dispatch_path.read_text(encoding="utf-8", errors="replace")
        )
    else:
        violations.append(
            ParityViolation(
                location="engine/src/kernels/gemm_dispatch.cpp",
                kind="MISSING_FILE",
                detail="gemm_dispatch.cpp not found",
            )
        )

    gfx12_fp8_path = kernels_dir / "gfx12_fp8_prefill.cuh"
    gfx12_fp8_clean = ""
    universal_fp8_codec_ok = False
    if gfx12_fp8_path.is_file():
        files_scanned += 1
        gfx12_fp8_clean = strip_cxx_comments_preserve_lines(
            gfx12_fp8_path.read_text(encoding="utf-8", errors="replace")
        )
        universal_fp8_codec_ok = bool(
            re.search(r"struct\s+Gfx12Fp8Codec\s*<\s*Trait\s*,\s*false\s*>", gfx12_fp8_clean)
            and re.search(r"Trait::decode_16_f32\s*\(", gfx12_fp8_clean)
        )
        if not universal_fp8_codec_ok:
            violations.append(
                ParityViolation(
                    location="engine/src/kernels/gfx12_fp8_prefill.cuh",
                    kind="MISSING_UNIVERSAL_FP8_CODEC",
                    detail="Universal Gfx12Fp8Codec<Trait, false> fallback missing in gfx12_fp8_prefill.cuh",
                )
            )
    else:
        violations.append(
            ParityViolation(
                location="engine/src/kernels/gfx12_fp8_prefill.cuh",
                kind="MISSING_FILE",
                detail="gfx12_fp8_prefill.cuh not found",
            )
        )

    # Check make_trait_ops<Trait>() binds ALL 4 gfx12 FP8 hooks + BOTH peer-push hooks unconditionally
    ops_fp8_wired = False
    ops_peer_wired = False
    if gemm_engine_clean:
        mto = _extract_function_body(gemm_engine_clean, "make_trait_ops")
        if mto is None:
            violations.append(
                ParityViolation(
                    location="engine/src/kernels/gemm_engine.cuh",
                    kind="MISSING_MAKE_TRAIT_OPS",
                    detail="make_trait_ops<Trait>() not found in gemm_engine.cuh",
                )
            )
        else:
            mto_body, mto_off = mto
            mto_line = _offset_to_line(gemm_engine_clean, mto_off)
            fp8_hooks = (
                "gemm_f32_gfx12_fp8",
                "gemm_f16_gfx12_fp8",
                "swiglu_f16_gfx12_fp8",
                "qkvg_f16_gfx12_fp8",
            )
            missing_fp8_hooks = [h for h in fp8_hooks if h not in mto_body]
            fp8_gated = bool(re.search(r"if\s+constexpr\s*\([^)]*has_gfx12_fp8", mto_body))
            if missing_fp8_hooks or fp8_gated:
                violations.append(
                    ParityViolation(
                        location=f"engine/src/kernels/gemm_engine.cuh:{mto_line}",
                        kind="INCOMPLETE_GFX12_FP8",
                        detail=(
                            f"make_trait_ops must bind all 4 gfx12 FP8 hooks unconditionally for all 33 traits "
                            f"(missing={missing_fp8_hooks}, gated={fp8_gated})"
                        ),
                    )
                )
            else:
                ops_fp8_wired = True

            peer_hooks = ("gemm_f32_peer_f16", "gemm_f32_peer_q8")
            missing_peer_hooks = [h for h in peer_hooks if h not in mto_body]
            if missing_peer_hooks:
                violations.append(
                    ParityViolation(
                        location=f"engine/src/kernels/gemm_engine.cuh:{mto_line}",
                        kind="MISSING_PEER_PUSH_HOOKS",
                        detail=f"make_trait_ops missing peer-push epilogue hook(s): {missing_peer_hooks}",
                    )
                )
            else:
                ops_peer_wired = True

    # Check is_gfx12_native_prefill_quant() in gemm_dispatch.cpp covers all 33 quants
    fp8_dispatch_all_ok = False
    if gemm_dispatch_clean:
        fn_fp8 = _extract_function_body(gemm_dispatch_clean, "is_gfx12_native_prefill_quant")
        if fn_fp8 is None:
            violations.append(
                ParityViolation(
                    location="engine/src/kernels/gemm_dispatch.cpp",
                    kind="INCOMPLETE_GFX12_FP8",
                    detail="is_gfx12_native_prefill_quant() not found in gemm_dispatch.cpp",
                )
            )
        else:
            fp8_body, fp8_off = fn_fp8
            fp8_line = _offset_to_line(gemm_dispatch_clean, fp8_off)
            if re.search(r"\b(?:is_implemented_quant|is_valid_quant_id)\s*\(\s*quant\s*\)", fp8_body):
                fp8_dispatch_all_ok = True
            else:
                q_listed = set(QUANT_ID_REF_RE.findall(fp8_body)) - {"Unknown"}
                if EXPECTED_TIER_A_SET.issubset(q_listed):
                    fp8_dispatch_all_ok = True
                else:
                    violations.append(
                        ParityViolation(
                            location=f"engine/src/kernels/gemm_dispatch.cpp:{fp8_line}",
                            kind="INCOMPLETE_GFX12_FP8",
                            detail=(
                                f"is_gfx12_native_prefill_quant() does not enable all 33 active Tier-A quants "
                                f"(explicitly matched {len(q_listed)}/33)"
                            ),
                        )
                    )

    for q in EXPECTED_TIER_A_QUANTS:
        row = matrix[q]
        info = trait_by_quant.get(q)
        native = bool(info["has_native_fp8"]) if info else False
        if universal_fp8_codec_ok and ops_fp8_wired and fp8_dispatch_all_ok:
            row.gfx12_fp8_enabled = True
            row.gfx12_fp8_mode = "native_pipelined" if native else "universal_codec"
        elif native and ops_fp8_wired:
            row.gfx12_fp8_enabled = True
            row.gfx12_fp8_mode = "native_only_partial"
        else:
            row.gfx12_fp8_enabled = False
            row.gfx12_fp8_mode = "disabled"

    # -----------------------------------------------------------------------
    # Path 3: Grouped QKVG & 2-Pass Split SwiGLU (ZERO 33-way switch megakernels!)
    # -----------------------------------------------------------------------
    grouped_qkvg_ok = False
    split_swiglu_ok = False
    if gemm_dispatch_clean:
        fn_multi = _extract_function_body(gemm_dispatch_clean, "gemm_multi_f16_in_f16_out")
        if fn_multi is not None:
            multi_body, _ = fn_multi
            grouped_qkvg_ok = bool(
                "QuantGroup" in multi_body
                and "ops->qkvg_f16" in multi_body
                and "ops->gemm_f16" in multi_body
            )
        if not grouped_qkvg_ok:
            violations.append(
                ParityViolation(
                    location="engine/src/kernels/gemm_dispatch.cpp",
                    kind="MISSING_GROUPED_QKVG",
                    detail="gemm_multi_f16_in_f16_out missing grouped per-quant QKVG dispatch (QuantGroup)",
                )
            )

        fn_swi = _extract_function_body(gemm_dispatch_clean, "gemm_swiglu_f16_in_f16_out")
        if fn_swi is not None:
            swi_body, _ = fn_swi
            split_swiglu_ok = bool(
                "ops_g" in swi_body and "ops_u" in swi_body and "gemm_f16" in swi_body
            )
        if not split_swiglu_ok:
            violations.append(
                ParityViolation(
                    location="engine/src/kernels/gemm_dispatch.cpp",
                    kind="MISSING_SPLIT_SWIGLU",
                    detail="gemm_swiglu_f16_in_f16_out missing 2-pass specialized mixed-quant SwiGLU dispatch",
                )
            )

    # Scan ALL kernel files for any 33-way switch megakernel invocations!
    megakernel_found = False
    for path in sorted(kernels_dir.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_EXTENSIONS:
            continue
        rel = path.relative_to(root).as_posix()
        if rel == "engine/src/kernels/quants/all_traits.cuh":
            continue
        clean = strip_cxx_comments_preserve_lines(path.read_text(encoding="utf-8", errors="replace"))
        for mm in MEGA_KERNEL_CALL_RE.finditer(clean):
            megakernel_found = True
            line_no = _offset_to_line(clean, mm.start())
            violations.append(
                ParityViolation(
                    location=f"{rel}:{line_no}",
                    kind="SWITCH_MEGAKERNEL",
                    detail=f"33-way switch mixed-quant megakernel call forbidden: '{mm.group(0).strip()}'",
                )
            )

    for q in EXPECTED_TIER_A_QUANTS:
        matrix[q].grouped_qkvg_split_swiglu = (
            grouped_qkvg_ok and split_swiglu_ok and not megakernel_found
        )

    # -----------------------------------------------------------------------
    # Path 4: Fused BAR1 peer-push epilogues (`can_fuse_gemm_peer_push_*`)
    # -----------------------------------------------------------------------
    peer_predicates = (
        "can_fuse_gemm_peer_push_f16",
        "can_fuse_gemm_prefill_peer_push_f16",
        "can_fuse_gemm_peer_push_q8",
        "can_fuse_gemm_prefill_128_peer_push_q8",
    )
    peer_preds_ok = True
    if gemm_dispatch_clean:
        for pred in peer_predicates:
            res = _extract_function_body(gemm_dispatch_clean, pred)
            if res is None:
                peer_preds_ok = False
                violations.append(
                    ParityViolation(
                        location="engine/src/kernels/gemm_dispatch.cpp",
                        kind="MISSING_PEER_PUSH_PREDICATE",
                        detail=f"Peer-push predicate '{pred}' not found in gemm_dispatch.cpp",
                    )
                )
                continue
            pbody, poff = res
            qrefs = set(QUANT_ID_REF_RE.findall(pbody)) - {"Unknown"}
            if qrefs:
                peer_preds_ok = False
                pline = _offset_to_line(gemm_dispatch_clean, poff)
                violations.append(
                    ParityViolation(
                        location=f"engine/src/kernels/gemm_dispatch.cpp:{pline}",
                        kind="PEER_PUSH_QUANT_FILTER",
                        detail=f"{pred}() filters by QuantId ({sorted(qrefs)}); must be quant-agnostic",
                    )
                )
    else:
        peer_preds_ok = False

    for q in EXPECTED_TIER_A_QUANTS:
        matrix[q].fused_peer_push = ops_peer_wired and peer_preds_ok

    # -----------------------------------------------------------------------
    # Path 5: Fused `m_turn -> x_fp8` prefill norm on homogeneous AND mixed layers
    # -----------------------------------------------------------------------
    muse_path = models_dir / "muse_glimmer.cpp"
    mturn_fp8_ok = False
    if muse_path.is_file():
        files_scanned += 1
        muse_clean = strip_cxx_comments_preserve_lines(
            muse_path.read_text(encoding="utf-8", errors="replace")
        )
        # Check ALL occurrences of can_fuse_qkvg_fp8 and can_fuse_swiglu_fp8 in muse_glimmer.cpp
        qkvg_matches = list(re.finditer(r"\bcan_fuse_qkvg_fp8\s*=\s*\[[^\]]*\]\s*\([^)]*\)[^{;]*\{", muse_clean))
        swiglu_matches = list(re.finditer(r"\bcan_fuse_swiglu_fp8\s*=\s*\[[^\]]*\]\s*\([^)]*\)[^{;]*\{", muse_clean))
        if not qkvg_matches or not swiglu_matches:
            violations.append(
                ParityViolation(
                    location="engine/src/models/muse_glimmer.cpp",
                    kind="MISSING_MTURN_FP8_PATH",
                    detail=(
                        f"Missing fused m_turn->x_fp8 helpers in muse_glimmer.cpp "
                        f"(can_fuse_qkvg_fp8={len(qkvg_matches)}, can_fuse_swiglu_fp8={len(swiglu_matches)})"
                    ),
                )
            )
        else:
            all_ok = True
            for label, mlist in (("can_fuse_qkvg_fp8", qkvg_matches), ("can_fuse_swiglu_fp8", swiglu_matches)):
                for m in mlist:
                    body = _extract_brace_block(muse_clean, m.end() - 1)
                    if body is None:
                        continue
                    line_no = _offset_to_line(muse_clean, m.start())
                    if "is_gfx12_native_prefill_quant" not in body:
                        all_ok = False
                        violations.append(
                            ParityViolation(
                                location=f"engine/src/models/muse_glimmer.cpp:{line_no}",
                                kind="MTURN_FP8_MISSING_CHECK",
                                detail=f"{label} does not query is_gfx12_native_prefill_quant()",
                            )
                        )
                    # Reject homogeneous-only restriction (e.g. `W_gate.quant == W_up.quant` or `W_q.quant == W_k.quant`)
                    if re.search(r"\.quant\s*==\s*[A-Za-z0-9_.>]+\.quant\b", body):
                        all_ok = False
                        violations.append(
                            ParityViolation(
                                location=f"engine/src/models/muse_glimmer.cpp:{line_no}",
                                kind="MIXED_QUANT_MTURN_BLOCKED",
                                detail=(
                                    f"{label} enforces homogeneous quant equality (.quant == .quant), "
                                    f"blocking mixed-quant layers from fused m_turn->x_fp8!"
                                ),
                            )
                        )
            mturn_fp8_ok = all_ok
    else:
        violations.append(
            ParityViolation(
                location="engine/src/models/muse_glimmer.cpp",
                kind="MISSING_FILE",
                detail="muse_glimmer.cpp not found",
            )
        )

    for q in EXPECTED_TIER_A_QUANTS:
        matrix[q].fused_mturn_fp8 = mturn_fp8_ok and matrix[q].gfx12_fp8_enabled

    # -----------------------------------------------------------------------
    # Binary Anti-Quant-Hack Audit across engine/src/kernels/ & engine/src/models/
    # -----------------------------------------------------------------------
    audited_dirs = [d for d in (kernels_dir, models_dir) if d.is_dir()]
    already_counted = {
        gemm_engine_path.resolve(),
        gemm_dispatch_path.resolve(),
        gfx12_fp8_path.resolve(),
        muse_path.resolve(),
    }
    for base_dir in audited_dirs:
        for path in sorted(base_dir.rglob("*")):
            if not path.is_file() or path.suffix not in SOURCE_EXTENSIONS:
                continue
            rel = path.relative_to(root).as_posix()
            # Skip per-quant trait headers & .hip TU wrappers and pure codec tables
            if rel in CODEC_REGISTRY_FILES:
                continue
            if rel.startswith("engine/src/kernels/quants/"):
                continue
            if path.resolve() not in already_counted:
                files_scanned += 1
            clean = strip_cxx_comments_preserve_lines(
                path.read_text(encoding="utf-8", errors="replace")
            )
            violations.extend(_audit_quant_guards_in_file(rel, clean, EXPECTED_TIER_A_SET))

    return ParityReport(
        root=str(root),
        quants_expected=len(EXPECTED_TIER_A_QUANTS),
        quants_found=len(trait_by_quant),
        matrix=matrix,
        violations=violations,
        files_scanned=files_scanned,
    )


def format_matrix_summary(report: ParityReport) -> str:
    lines: List[str] = []
    nt_cnt = sum(1 for r in report.matrix.values() if r.has_nt_decode)
    fp8_cnt = sum(1 for r in report.matrix.values() if r.gfx12_fp8_enabled)
    fp8_nat = sum(1 for r in report.matrix.values() if r.gfx12_fp8_mode == "native_pipelined")
    grp_cnt = sum(1 for r in report.matrix.values() if r.grouped_qkvg_split_swiglu)
    peer_cnt = sum(1 for r in report.matrix.values() if r.fused_peer_push)
    mturn_cnt = sum(1 for r in report.matrix.values() if r.fused_mturn_fp8)
    n = report.quants_expected
    lines.append(
        f"33-Quant Capability Matrix ({report.quants_found}/{n} traits found, "
        f"{report.files_scanned} files audited):"
    )
    lines.append(f"  1. HasNonTemporalDecode (NT loads) : {nt_cnt}/{n}")
    lines.append(f"  2. gfx12 OCP FP8 WMMA Prefill      : {fp8_cnt}/{n} ({fp8_nat} native pipelined + {fp8_cnt - fp8_nat} universal codec)")
    lines.append(f"  3. Grouped QKVG + Split SwiGLU     : {grp_cnt}/{n} (0 switch megakernels)")
    lines.append(f"  4. Fused BAR1 Peer-Push Epilogues  : {peer_cnt}/{n}")
    lines.append(f"  5. Fused m_turn -> x_fp8 (Hom+Mix) : {mturn_cnt}/{n}")
    return "\n".join(lines)


def report_to_json(report: ParityReport) -> Dict[str, object]:
    return {
        "root": report.root,
        "passed": report.passed,
        "quants_expected": report.quants_expected,
        "quants_found": report.quants_found,
        "files_scanned": report.files_scanned,
        "allowed_hw_intrinsic_exceptions": [
            dataclasses.asdict(e) for e in ALLOWED_HW_INTRINSIC_EXCEPTIONS
        ],
        "matrix": {k: dataclasses.asdict(v) for k, v in report.matrix.items()},
        "violations": [dataclasses.asdict(v) for v in report.violations],
    }


def _build_synthetic_clean_tree(root: pathlib.Path) -> None:
    """Create a complete minimal 33-quant synthetic valinor/ tree for --selftest."""
    quants_dir = root / "engine" / "src" / "kernels" / "quants"
    models_dir = root / "engine" / "src" / "models"
    hdr_dir = root / "engine" / "include" / "valinor" / "engine" / "kernels"
    quants_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    hdr_dir.mkdir(parents=True, exist_ok=True)

    # weight_tensor.hpp
    ids_str = ", ".join(f"QuantId::{q}" for q in EXPECTED_TIER_A_QUANTS)
    (hdr_dir / "weight_tensor.hpp").write_text(
        f"inline constexpr std::array<QuantId, 33> kAllTierAQuantIds = {{ {ids_str} }};\n",
        encoding="utf-8",
    )

    # 32 concrete traits + 1 template-alias trait (IQ3_XS -> TraitIQ3KSBase)
    for q in EXPECTED_TIER_A_QUANTS:
        fname = f"trait_{q.lower()}.cuh"
        if q == "IQ3_KS":
            (quants_dir / fname).write_text(
                "template <QuantId kId> struct TraitIQ3KSBase {\n"
                "  static constexpr QuantId kQuantId = kId;\n"
                "  TileHeader load_header_nt(const uint8_t* p, uint32_t l);\n"
                "  Chunk32 load_chunk32_nt(const uint8_t* p, const TileHeader& h, uint32_t l, uint32_t sb);\n"
                "};\n"
                "using TraitIQ3KS = TraitIQ3KSBase<QuantId::IQ3_KS>;\n",
                encoding="utf-8",
            )
        elif q == "IQ3_XS":
            (quants_dir / fname).write_text(
                '#include "trait_iq3_ks.cuh"\n'
                "using TraitIQ3XS = TraitIQ3KSBase<QuantId::IQ3_XS>;\n",
                encoding="utf-8",
            )
        else:
            fp8_line = "  static constexpr bool kSupportsGfx12Fp8 = true;\n" if q in {"Q4_K", "Q8_0", "MXFP4", "FP8"} else ""
            (quants_dir / fname).write_text(
                f"struct Trait_{q} {{\n"
                f"  static constexpr QuantId kQuantId = QuantId::{q};\n"
                f"{fp8_line}"
                f"  TileHeader load_header_nt(const uint8_t* p, uint32_t l);\n"
                f"  Chunk32 load_chunk32_nt(const uint8_t* p, const TileHeader& h, uint32_t l, uint32_t sb);\n"
                f"}};\n",
                encoding="utf-8",
            )

    # gemm_engine.cuh
    (root / "engine" / "src" / "kernels" / "gemm_engine.cuh").write_text(
        "template <typename Trait> concept HasNonTemporalDecode = requires { Trait::load_header_nt; Trait::load_chunk32_nt; };\n"
        "template <typename Trait> const QuantKernelOps* make_trait_ops() noexcept {\n"
        "  ops.gemm_f32_peer_f16 = &launch_peer_f16<Trait>;\n"
        "  ops.gemm_f32_peer_q8 = &launch_peer_q8<Trait>;\n"
        "  ops.gemm_f32_gfx12_fp8 = &launch_fp8_f32<Trait>;\n"
        "  ops.gemm_f16_gfx12_fp8 = &launch_fp8_f16<Trait>;\n"
        "  ops.swiglu_f16_gfx12_fp8 = &launch_fp8_swiglu<Trait>;\n"
        "  ops.qkvg_f16_gfx12_fp8 = &launch_fp8_qkvg<Trait>;\n"
        "  return &ops;\n"
        "}\n",
        encoding="utf-8",
    )

    # gfx12_fp8_prefill.cuh (including allowed FP8 unity-scale exception)
    (root / "engine" / "src" / "kernels" / "gfx12_fp8_prefill.cuh").write_text(
        "template <typename Trait> struct Gfx12Fp8Codec<Trait, false> {\n"
        "  void decode_16() { Trait::decode_16_f32(tp, hdr, rl, c, wf); }\n"
        "};\n"
        "void launch() { const float w_scale = (Trait::kQuantId == QuantId::FP8) ? 1.0f : W.fp8_w_scale; }\n",
        encoding="utf-8",
    )

    # gemm_dispatch.cpp (all 33 cases in find_quant_ops + universal FP8 + grouped QKVG + split SwiGLU + peer push)
    cases = "\n".join(f"    case QuantId::{q}: return get_{q.lower()}();" for q in EXPECTED_TIER_A_QUANTS)
    (root / "engine" / "src" / "kernels" / "gemm_dispatch.cpp").write_text(
        "const QuantKernelOps* find_quant_ops(QuantId quant) noexcept {\n"
        "  switch (quant) {\n"
        f"{cases}\n"
        "    default: return nullptr;\n"
        "  }\n"
        "}\n"
        "bool is_gfx12_native_prefill_quant(QuantId quant) noexcept { return is_implemented_quant(quant); }\n"
        "bool can_fuse_gemm_peer_push_f16(uint32_t N, uint32_t K, uint32_t T, bool acc, uint32_t sk) noexcept { return !acc && T <= 16; }\n"
        "bool can_fuse_gemm_prefill_peer_push_f16(uint32_t N, uint32_t K, uint32_t T, bool acc) noexcept { return !acc && T <= 64; }\n"
        "bool can_fuse_gemm_peer_push_q8(uint32_t N, uint32_t K, uint32_t T, bool acc) noexcept { return !acc && T > 128; }\n"
        "bool can_fuse_gemm_prefill_128_peer_push_q8(uint32_t N, uint32_t K, uint32_t T, bool acc) noexcept { return !acc && T > 64; }\n"
        "Status gemm_swiglu_f16_in_f16_out() {\n"
        "  const auto* ops_g = find_quant_ops(W_gate.quant);\n"
        "  const auto* ops_u = find_quant_ops(W_up.quant);\n"
        "  ops_g->gemm_f16(); ops_u->gemm_f16();\n"
        "}\n"
        "Status gemm_multi_f16_in_f16_out() {\n"
        "  struct QuantGroup { QuantId quant = QuantId::Unknown; };\n"
        "  ops->gemm_f16(); ops->qkvg_f16();\n"
        "}\n",
        encoding="utf-8",
    )

    # muse_glimmer.cpp (both homogeneous & mixed layers allowed into fused m_turn -> x_fp8)
    (models_dir / "muse_glimmer.cpp").write_text(
        "void run() {\n"
        "  auto can_fuse_qkvg_fp8 = [&](size_t s) noexcept -> bool {\n"
        "    return is_gfx12_native_prefill_quant(aw.W_q.quant) && is_gfx12_native_prefill_quant(aw.W_k.quant);\n"
        "  };\n"
        "  auto can_fuse_swiglu_fp8 = [&](size_t s) noexcept -> bool {\n"
        "    return is_gfx12_native_prefill_quant(fw.W_gate.quant) && is_gfx12_native_prefill_quant(fw.W_up.quant);\n"
        "  };\n"
        "}\n",
        encoding="utf-8",
    )


def run_selftest() -> int:
    def run_cli_quiet(args: Sequence[str]) -> int:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            return main(args)

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _build_synthetic_clean_tree(root)

        # 1. Clean synthetic 33-quant tree MUST PASS (exit 0)
        rep = audit_quant_parity(root)
        assert rep.passed, f"Expected clean synthetic tree to pass, got: {rep.violations}"
        assert run_cli_quiet(["--root", str(root)]) == 0, "Expected CLI exit 0 on clean tree"

        # 2. Inject `if (w.quant == QuantId::Q4_K)` fast-path hack -> MUST FAIL (exit 1)
        gd = root / "engine" / "src" / "kernels" / "gemm_dispatch.cpp"
        orig_gd = gd.read_text(encoding="utf-8")
        gd.write_text(
            orig_gd + "\nvoid fast_hack(const WeightTensor& w) { if (w.quant == QuantId::Q4_K) { /* hack */ } }\n",
            encoding="utf-8",
        )
        rep_hack = audit_quant_parity(root)
        assert not rep_hack.passed, "Expected Q4_K hack to fail"
        assert any(v.kind == "QUANT_HACK_GUARD" for v in rep_hack.violations), f"Wrong violation: {rep_hack.violations}"
        assert run_cli_quiet(["--root", str(root)]) == 1, "Expected CLI exit 1 on Q4_K hack"
        gd.write_text(orig_gd, encoding="utf-8")

        # 3. Remove HasNonTemporalDecode from trait_iq2_xs.cuh -> MUST FAIL (exit 1)
        iq2xs = root / "engine" / "src" / "kernels" / "quants" / "trait_iq2_xs.cuh"
        orig_iq2xs = iq2xs.read_text(encoding="utf-8")
        iq2xs.write_text(
            "struct Trait_IQ2_XS { static constexpr QuantId kQuantId = QuantId::IQ2_XS; };\n",
            encoding="utf-8",
        )
        rep_nt = audit_quant_parity(root)
        assert not rep_nt.passed, "Expected missing NT decode trait to fail"
        assert any(v.kind == "MISSING_NT_DECODE" for v in rep_nt.violations), f"Wrong violation: {rep_nt.violations}"
        assert run_cli_quiet(["--root", str(root)]) == 1, "Expected CLI exit 1 on missing NT decode"
        iq2xs.write_text(orig_iq2xs, encoding="utf-8")

        # 4. Restrict is_gfx12_native_prefill_quant to Q4_K only -> MUST FAIL (exit 1)
        gd.write_text(
            orig_gd.replace(
                "return is_implemented_quant(quant);",
                "return quant == QuantId::Q4_K;",
            ),
            encoding="utf-8",
        )
        rep_fp8 = audit_quant_parity(root)
        assert not rep_fp8.passed, "Expected partial gfx12 FP8 quant list to fail"
        assert any(v.kind == "INCOMPLETE_GFX12_FP8" for v in rep_fp8.violations), f"Wrong violation: {rep_fp8.violations}"
        assert run_cli_quiet(["--root", str(root)]) == 1, "Expected CLI exit 1 on partial gfx12 FP8"
        gd.write_text(orig_gd, encoding="utf-8")

        # 5. Block mixed-quant layers from fused m_turn -> x_fp8 -> MUST FAIL (exit 1)
        mg = root / "engine" / "src" / "models" / "muse_glimmer.cpp"
        orig_mg = mg.read_text(encoding="utf-8")
        mg.write_text(
            orig_mg.replace(
                "return is_gfx12_native_prefill_quant(fw.W_gate.quant) && is_gfx12_native_prefill_quant(fw.W_up.quant);",
                "return fw.W_gate.quant == fw.W_up.quant && is_gfx12_native_prefill_quant(fw.W_gate.quant);",
            ),
            encoding="utf-8",
        )
        rep_mix = audit_quant_parity(root)
        assert not rep_mix.passed, "Expected mixed-quant m_turn block to fail"
        assert any(v.kind == "MIXED_QUANT_MTURN_BLOCKED" for v in rep_mix.violations), f"Wrong violation: {rep_mix.violations}"
        assert run_cli_quiet(["--root", str(root)]) == 1, "Expected CLI exit 1 on mixed-quant m_turn block"
        mg.write_text(orig_mg, encoding="utf-8")

        # 6. Inject 33-way switch megakernel call -> MUST FAIL (exit 1)
        ge = root / "engine" / "src" / "kernels" / "gemm_engine.cuh"
        orig_ge = ge.read_text(encoding="utf-8")
        ge.write_text(orig_ge + "\nvoid bad_mixed() { dispatch_quant_void(q, fn); }\n", encoding="utf-8")
        rep_mega = audit_quant_parity(root)
        assert not rep_mega.passed, "Expected 33-way switch megakernel call to fail"
        assert any(v.kind == "SWITCH_MEGAKERNEL" for v in rep_mega.violations), f"Wrong violation: {rep_mega.violations}"
        assert run_cli_quiet(["--root", str(root)]) == 1, "Expected CLI exit 1 on switch megakernel"
        ge.write_text(orig_ge, encoding="utf-8")

        # 7. Verify clean tree passes again after restoration
        assert run_cli_quiet(["--root", str(root)]) == 0, "Expected CLI exit 0 after restoring clean tree"

    print("[check_quant_parity] self-test PASS (clean tree PASS + 5/5 injected violations caught)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Valinor WP-H3 Equal-Citizenship 33-Quant Parity & Anti-Hack Auditor (Mandate #4)"
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to valinor/ root directory",
    )
    parser.add_argument(
        "--json",
        type=pathlib.Path,
        default=None,
        help="Optional path to write full 33-quant capability matrix JSON",
    )
    parser.add_argument(
        "--selftest",
        "--self-test",
        dest="selftest",
        action="store_true",
        help="Run built-in unit self-test verifying PASS on clean tree and exit 1 on injected violations",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    report = audit_quant_parity(args.root)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report_to_json(report), indent=2) + "\n", encoding="utf-8")

    print(format_matrix_summary(report))
    if not report.passed:
        print(
            f"[check_quant_parity] FAIL ({len(report.violations)} violation(s) under {report.root}):",
            file=sys.stderr,
        )
        for v in report.violations:
            print(f"  - {v.location} [{v.kind}]: {v.detail}", file=sys.stderr)
        return 1

    print(
        f"[check_quant_parity] PASS ({report.quants_found}/{report.quants_expected} active Tier-A quants "
        f"verified across all 5 fast paths, 0 unwaived quant hacks)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
