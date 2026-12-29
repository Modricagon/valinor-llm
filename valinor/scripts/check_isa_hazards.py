#!/usr/bin/env python3
"""ADR-0011 §7 Automated ISA Hazard Verifier (VALUTransUseHazard Ban).

Enforces the GFX11/GFX12 transcendental hazard safety policy across Valinor Native:
  1. Tier-1 / Tier-2 HIP & C++ Inline-ASM Scanner:
     Scans all .hip, .cuh, .cpp, .hpp, .h, .cc files under --root (stripping
     C/C++ // and /* ... */ comments while preserving string/raw-string literals
     and exact line numbers), extracts inline assembly blocks (asm / __asm__ /
     asm volatile / __asm__ __volatile__), and FAILS with exact file:line if
     ANY inline assembly block invokes a transcendental instruction (v_exp_*,
     v_rcp_*, v_rsq_*, v_log_*, v_sqrt_*, v_sin_*, v_cos_*).
  2. Tier-3 Assembly (.s / .S) Safety & Kill-Switch Scanner:
     - Tracks VGPR definitions from transcendental instructions and FAILS if a
       dependent non-transcendental VALU consumer executes without an explicit
       GFX11/GFX12 hazard wait (s_waitcnt_depctr, s_delay_alu TRANS32_DEP_*,
       or s_wait_alu) before reusing the destination VGPR.
     - Verifies every Tier-3 .s/.S kernel has a referenced Tier-1 fallback /
       kill switch in the C++/HIP codebase.
  3. Optional Compiled Object / Disassembly Verification (--disasm):
     Unbundles .hsaco / ELF / PE fat binaries and inspects llvm-objdump -d
     disassembly on GFX11/GFX12 targets to verify zero unguarded
     transcendental-to-VALU consumer hazards in shipped binaries.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest.mock
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple


CXX_HIP_EXTENSIONS: Set[str] = {
    ".hip",
    ".cuh",
    ".cpp",
    ".hpp",
    ".h",
    ".cc",
}

ASM_EXTENSIONS: Set[str] = {
    ".s",
    ".S",
}

EXCLUDED_DIRS: Set[str] = {
    "third_party",
    "_deps",
    ".git",
    "__pycache__",
}

# Complete ADR-0011 §7 banned inline transcendental mnemonics (GFX11/GFX12).
TRANSCENDENTAL_OPS: Tuple[str, ...] = (
    "v_exp_f32",
    "v_exp_f16",
    "v_rcp_f32",
    "v_rcp_f16",
    "v_rcp_f64",
    "v_rcp_iflag_f32",
    "v_rsq_f32",
    "v_rsq_f16",
    "v_rsq_f64",
    "v_log_f32",
    "v_log_f16",
    "v_sqrt_f32",
    "v_sqrt_f16",
    "v_sqrt_f64",
    "v_sin_f32",
    "v_cos_f32",
    "v_sin_f16",
    "v_cos_f16",
)

TRANSCENDENTAL_SET: Set[str] = set(TRANSCENDENTAL_OPS)

TRANS_MNEMONIC_RE = re.compile(
    r"\b(" + "|".join(TRANSCENDENTAL_OPS) + r")(?:_e32|_e64|_dpp|_sdwa)?\b",
    re.IGNORECASE,
)

ASM_KEYWORD_RE = re.compile(r"\b(?:__asm__|__asm|asm)\b")

ASM_QUALIFIER_RE = re.compile(
    r"(?:volatile|__volatile__|inline|__inline__|goto|__goto__)\b"
)

DEFINE_RE = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?(?:\s+(.*))?$"
)
IDENT_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
TRANS_DELAY_DEP_RE = re.compile(r"TRANS32_DEP(?:_(\d+))?", re.IGNORECASE)

VGPR_RE = re.compile(r"\bv(\d+)(?:\.[lh])?\b|\bv\[(\d+):(\d+)\]")
INST_RE = re.compile(r"^\s*([a-zA-Z0-9_.]+)(?:\s+(.*))?$")

TIER3_FALLBACK_MARKER_RE = re.compile(
    r"VALINOR_TIER3_FALLBACK\s*:\s*([A-Za-z0-9_.:-]+)"
)
AMDHSA_KERNEL_RE = re.compile(r"^\s*\.amdhsa_kernel\s+([A-Za-z0-9_.$@]+)")
GLOBL_SYMBOL_RE = re.compile(r"^\s*\.(?:globl|global)\s+([A-Za-z0-9_.$@]+)")

KILL_SWITCH_HINT_RE = re.compile(
    r"(?:fallback|kill_?switch|tier1|tier_?1|disable|enable_tier3|use_tier3|"
    r"no_tier3|VALINOR_NO_TIER3|VALINOR_DISABLE_TIER3|VALINOR_TIER3)",
    re.IGNORECASE,
)

BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
CCOB_MAGIC = b"CCOB"


@dataclasses.dataclass(frozen=True)
class HazardFinding:
    location: str
    kind: str
    detail: str


def is_excluded_dir(name: str) -> bool:
    return name in EXCLUDED_DIRS or name.startswith("build")


def iter_files_by_ext(root: pathlib.Path, extensions: Set[str]) -> Iterable[pathlib.Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(is_excluded_dir(part) for part in rel_parts[:-1]):
            continue
        if path.suffix in extensions:
            yield path


def strip_cxx_comments_preserve_lines(source: str) -> str:
    """Strip C/C++ // and /* ... */ comments while preserving string literals and newlines.

    Handles standard string/char literals with backslash escapes and C++11 raw
    string literals R"delim(...)delim" so comment tokens inside strings remain
    intact and exact 1-based line numbers are preserved throughout.
    """
    out: List[str] = []
    n = len(source)
    i = 0

    while i < n:
        ch = source[i]

        # Line comment: // ... \n
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Block comment: /* ... */ (preserve internal newlines)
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

        # C++ raw string literal: (u8|u|U|L)?R"delim(...)delim"
        if ch == "R" and i + 1 < n and source[i + 1] == '"':
            # Check not preceded by identifier character (other than encoding prefix)
            prev_ok = True
            if i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_"):
                # Allow L, u, U, u8 prefixes
                if source[i - 1] in ("L", "u", "U") and (
                    i == 1 or not (source[i - 2].isalnum() or source[i - 2] == "_")
                ):
                    prev_ok = True
                elif i >= 2 and source[i - 2 : i] == "u8" and (
                    i == 2 or not (source[i - 3].isalnum() or source[i - 3] == "_")
                ):
                    prev_ok = True
                else:
                    prev_ok = False
            if prev_ok:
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

        # Normal double-quoted string literal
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

        # Character literal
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


def collect_macro_definitions(stripped_source: str) -> Dict[str, List[str]]:
    """Collect preprocessor #define NAME ... bodies (preserving multiline \\ continuations)."""
    macros: Dict[str, List[str]] = {}
    lines = stripped_source.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        # Join backslash-continued preprocessor lines
        if line.lstrip().startswith("#"):
            parts = [line]
            while parts[-1].rstrip().endswith("\\") and i + 1 < n:
                parts[-1] = parts[-1].rstrip()[:-1]
                i += 1
                parts.append(lines[i])
            joined = " ".join(parts)
            m = DEFINE_RE.match(joined)
            if m:
                name = m.group(1)
                body = (m.group(3) or "").strip()
                macros.setdefault(name, []).append(body)
        i += 1
    return macros


def _match_string_literal_prefix(text: str, pos: int) -> Optional[Tuple[int, bool]]:
    """If text[pos:] begins a C++ string literal (normal or raw), return (quote_or_R_pos, is_raw)."""
    n = len(text)
    if pos >= n:
        return None
    # Check encoding prefixes: u8, u, U, L
    p = pos
    if text[p : p + 2] == "u8" and p + 2 < n and text[p + 2] in ('"', "R"):
        p += 2
    elif text[p] in ("u", "U", "L") and p + 1 < n and text[p + 1] in ('"', "R"):
        p += 1
    if p < n and text[p] == "R" and p + 1 < n and text[p + 1] == '"':
        return p, True
    if p < n and text[p] == '"':
        return p, False
    return None


def _extract_asm_template_tokens(
    block_text: str, base_offset: int
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str, Optional[str]]]]:
    """Extract string literals and unquoted macro references from an asm(...) template.

    Stops at the first unquoted ':' (start of output/input operand constraints) so
    only the assembly template itself is checked.
    Returns:
      - fragments: [(offset_in_file, decoded_string_content), ...]
      - macro_refs: [(offset_in_file, ident_name, optional_call_args_str), ...]
    """
    fragments: List[Tuple[int, str]] = []
    macro_refs: List[Tuple[int, str, Optional[str]]] = []
    n = len(block_text)
    i = 0

    while i < n:
        ch = block_text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        # Backslash line continuation inside a #define wrapping asm(...)
        if ch == "\\" and i + 1 < n and block_text[i + 1] in "\r\n":
            i += 2
            continue
        if ch == ":":
            break

        lit = _match_string_literal_prefix(block_text, i)
        if lit is not None:
            lit_pos, is_raw = lit
            if is_raw:
                lp = block_text.find("(", lit_pos + 2)
                if lp != -1:
                    delim = block_text[lit_pos + 2 : lp]
                    if len(delim) <= 16 and not any(c in delim for c in " \t\r\n\\()"):
                        end_marker = ")" + delim + '"'
                        end_pos = block_text.find(end_marker, lp + 1)
                        if end_pos != -1:
                            fragments.append((base_offset + lp + 1, block_text[lp + 1 : end_pos]))
                            i = end_pos + len(end_marker)
                            continue
            else:
                content_start = lit_pos + 1
                i = content_start
                chars: List[str] = []
                while i < n:
                    if block_text[i] == "\\" and i + 1 < n:
                        esc = block_text[i + 1]
                        if esc == "n":
                            chars.append("\n")
                        elif esc == "t":
                            chars.append("\t")
                        else:
                            chars.append(esc)
                        i += 2
                        continue
                    if block_text[i] == '"':
                        i += 1
                        break
                    chars.append(block_text[i])
                    i += 1
                fragments.append((base_offset + content_start, "".join(chars)))
                continue

        # Unquoted identifier token inside asm(...) template -> preprocessor macro reference!
        if ch.isalpha() or ch == "_":
            m_id = IDENT_TOKEN_RE.match(block_text, i)
            if m_id:
                ident = m_id.group(0)
                ident_start = i
                i = m_id.end()
                # Capture optional function-like macro invocation arguments: MACRO(...)
                arg_text: Optional[str] = None
                k = i
                while k < n and block_text[k] in " \t\r\n":
                    k += 1
                if k < n and block_text[k] == "(":
                    depth = 1
                    arg_start = k + 1
                    k += 1
                    while k < n and depth > 0:
                        c = block_text[k]
                        if c == '"':
                            k += 1
                            while k < n:
                                if block_text[k] == "\\" and k + 1 < n:
                                    k += 2
                                    continue
                                if block_text[k] == '"':
                                    k += 1
                                    break
                                k += 1
                            continue
                        if c == "'":
                            k += 1
                            while k < n:
                                if block_text[k] == "\\" and k + 1 < n:
                                    k += 2
                                    continue
                                if block_text[k] == "'":
                                    k += 1
                                    break
                                k += 1
                            continue
                        if c == "(":
                            depth += 1
                        elif c == ")":
                            depth -= 1
                            if depth == 0:
                                arg_text = block_text[arg_start:k]
                                k += 1
                                break
                        k += 1
                    i = k
                macro_refs.append((base_offset + ident_start, ident, arg_text))
                continue

        i += 1

    return fragments, macro_refs


def _extract_asm_template_strings(block_text: str, base_offset: int) -> List[Tuple[int, str]]:
    """Backwards-compatible wrapper returning only literal template string fragments."""
    fragments, _ = _extract_asm_template_tokens(block_text, base_offset)
    return fragments


def _expand_asm_macro_ref(
    ident: str,
    arg_text: Optional[str],
    ref_offset: int,
    macros: Dict[str, List[str]],
    depth: int = 0,
    visiting: FrozenSet[str] = frozenset(),
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """Expand a macro reference inside an asm(...) template.

    Returns (expanded_string_fragments, unverifiable_macro_errors).
    """
    fragments: List[Tuple[int, str]] = []
    errors: List[Tuple[int, str]] = []

    if ident in visiting or depth > 16:
        errors.append((ref_offset, f"cyclic or excessively deep macro '{ident}' in inline asm template"))
        return fragments, errors

    bodies = macros.get(ident)
    if not bodies:
        errors.append(
            (
                ref_offset,
                f"unresolvable macro identifier '{ident}' inside inline asm template "
                f"(ADR-0011 §7 prohibits opaque/unverifiable inline asm macros)",
            )
        )
        return fragments, errors

    # Check function-like macro call arguments (catches e.g. STR(v_exp_f32) or EMIT("v_exp_f32"))
    if arg_text:
        arg_frags, arg_macros = _extract_asm_template_tokens(arg_text, ref_offset)
        fragments.extend(arg_frags)
        if TRANS_MNEMONIC_RE.search(arg_text):
            fragments.append((ref_offset, arg_text))
        for sub_off, sub_id, sub_args in arg_macros:
            if TRANS_MNEMONIC_RE.search(sub_id):
                fragments.append((ref_offset, sub_id))
            elif sub_id in macros:
                sf, se = _expand_asm_macro_ref(sub_id, sub_args, ref_offset, macros, depth + 1, visiting | {ident})
                fragments.extend(sf)
                errors.extend(se)

    for body in bodies:
        if not body:
            continue
        # Detect token-pasting / stringification smuggling (e.g. v_exp ## _f32 or #op)
        pasted = re.sub(r"\s*##\s*", "", body)
        if TRANS_MNEMONIC_RE.search(pasted):
            fragments.append((ref_offset, pasted))
            continue

        body_frags, body_macros = _extract_asm_template_tokens(body, ref_offset)
        for _, ftxt in body_frags:
            fragments.append((ref_offset, ftxt))

        has_preproc_op = ("#" in body)
        for _, sub_id, sub_args in body_macros:
            if TRANS_MNEMONIC_RE.search(sub_id):
                fragments.append((ref_offset, sub_id))
            elif sub_id in macros:
                sf, se = _expand_asm_macro_ref(sub_id, sub_args, ref_offset, macros, depth + 1, visiting | {ident})
                fragments.extend(sf)
                errors.extend(se)
            elif has_preproc_op and arg_text is not None:
                # Macro parameter referenced in stringification/pasting; already scanned arg_text above,
                # but if we cannot prove the full pasted result safe, fail closed.
                errors.append(
                    (
                        ref_offset,
                        f"unverifiable preprocessor token-paste/stringification macro '{ident}' "
                        f"referencing '{sub_id}' in inline asm template",
                    )
                )
            else:
                errors.append(
                    (
                        ref_offset,
                        f"macro '{ident}' expands to unresolvable identifier '{sub_id}' "
                        f"inside inline asm template",
                    )
                )

    return fragments, errors


def _strip_asm_string_comments(asm_text: str) -> str:
    """Strip // and /* ... */ comments embedded inside an inline assembly template."""
    out: List[str] = []
    n = len(asm_text)
    i = 0
    while i < n:
        if asm_text[i] == "/" and i + 1 < n and asm_text[i + 1] == "/":
            i += 2
            while i < n and asm_text[i] != "\n":
                i += 1
            continue
        if asm_text[i] == "/" and i + 1 < n and asm_text[i + 1] == "*":
            i += 2
            while i < n:
                if asm_text[i] == "*" and i + 1 < n and asm_text[i + 1] == "/":
                    i += 2
                    break
                if asm_text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(asm_text[i])
        i += 1
    return "".join(out)


def extract_inline_asm_blocks(stripped_source: str) -> List[Tuple[int, str]]:
    """Return list of (open_paren_offset + 1, inner_block_text) for every inline asm(...) block.

    Ignores 'asm' occurrences inside string or char literals and skips C++
    symbol-renaming attributes like `int foo asm("bar");`? No — `asm("...")`
    is extracted and checked; symbol renames never contain AMDGPU v_exp_* ops.
    """
    blocks: List[Tuple[int, str]] = []
    n = len(stripped_source)
    i = 0

    while i < n:
        ch = stripped_source[i]

        # Skip string literals so 'asm' inside a C++ string is never mistaken for inline asm
        if ch == "R" and i + 1 < n and stripped_source[i + 1] == '"':
            lp = stripped_source.find("(", i + 2)
            if lp != -1:
                delim = stripped_source[i + 2 : lp]
                if len(delim) <= 16 and not any(c in delim for c in " \t\r\n\\()"):
                    end_marker = ")" + delim + '"'
                    end_pos = stripped_source.find(end_marker, lp + 1)
                    if end_pos != -1:
                        i = end_pos + len(end_marker)
                        continue
        if ch == '"':
            i += 1
            while i < n:
                if stripped_source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if stripped_source[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'":
            i += 1
            while i < n:
                if stripped_source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if stripped_source[i] == "'":
                    i += 1
                    break
                i += 1
            continue

        # Check for asm / __asm / __asm__ keyword at identifier boundary
        if ch in ("a", "_"):
            m = ASM_KEYWORD_RE.match(stripped_source, i)
            if m and (i == 0 or not (stripped_source[i - 1].isalnum() or stripped_source[i - 1] == "_")):
                pos = m.end()
                # Skip optional qualifiers: volatile / __volatile__ / inline / goto
                while pos < n:
                    while pos < n and stripped_source[pos] in " \t\r\n":
                        pos += 1
                    qm = ASM_QUALIFIER_RE.match(stripped_source, pos)
                    if qm:
                        pos = qm.end()
                    else:
                        break
                while pos < n and stripped_source[pos] in " \t\r\n":
                    pos += 1

                if pos < n and stripped_source[pos] == "(":
                    body_start = pos + 1
                    depth = 1
                    j = body_start
                    while j < n and depth > 0:
                        c = stripped_source[j]
                        if c == "R" and j + 1 < n and stripped_source[j + 1] == '"':
                            lp = stripped_source.find("(", j + 2)
                            if lp != -1:
                                delim = stripped_source[j + 2 : lp]
                                end_marker = ")" + delim + '"'
                                ep = stripped_source.find(end_marker, lp + 1)
                                if ep != -1:
                                    j = ep + len(end_marker)
                                    continue
                        if c == '"':
                            j += 1
                            while j < n:
                                if stripped_source[j] == "\\" and j + 1 < n:
                                    j += 2
                                    continue
                                if stripped_source[j] == '"':
                                    j += 1
                                    break
                                j += 1
                            continue
                        if c == "'":
                            j += 1
                            while j < n:
                                if stripped_source[j] == "\\" and j + 1 < n:
                                    j += 2
                                    continue
                                if stripped_source[j] == "'":
                                    j += 1
                                    break
                                j += 1
                            continue
                        if c == "(":
                            depth += 1
                        elif c == ")":
                            depth -= 1
                            if depth == 0:
                                blocks.append((body_start, stripped_source[body_start:j]))
                                j += 1
                                break
                        j += 1
                    i = j
                    continue

        i += 1

    return blocks


def scan_cxx_hip_source(
    text: str,
    rel_path: str,
    extra_macros: Optional[Dict[str, List[str]]] = None,
) -> List[HazardFinding]:
    """Scan a single C++/HIP source file for forbidden inline transcendental ASM."""
    findings: List[HazardFinding] = []
    stripped = strip_cxx_comments_preserve_lines(text)

    # Merge file-local #define macros with optional cross-file corpus macros
    macros: Dict[str, List[str]] = {}
    if extra_macros:
        for k, v in extra_macros.items():
            macros[k] = list(v)
    local_macros = collect_macro_definitions(stripped)
    for k, v in local_macros.items():
        lst = macros.setdefault(k, [])
        for body in v:
            if body not in lst:
                lst.append(body)

    blocks = extract_inline_asm_blocks(stripped)

    for body_offset, body_text in blocks:
        literal_fragments, macro_refs = _extract_asm_template_tokens(body_text, body_offset)
        all_fragments: List[Tuple[int, str, bool]] = [(off, txt, True) for off, txt in literal_fragments]
        macro_errors: List[Tuple[int, str]] = []

        for ref_off, ident, arg_text in macro_refs:
            exp_frags, exp_errs = _expand_asm_macro_ref(ident, arg_text, ref_off, macros)
            for ef_off, ef_txt in exp_frags:
                all_fragments.append((ef_off, ef_txt, False))
            macro_errors.extend(exp_errs)

        block_trans_hits = 0
        combined_clean_parts: List[str] = []
        for frag_offset, frag_text, is_direct_literal in all_fragments:
            # Scan line-by-line within raw strings or single-line string fragments
            # so reported line numbers point directly at the offending instruction.
            clean_frag = _strip_asm_string_comments(frag_text)
            combined_clean_parts.append(clean_frag)
            frag_base_line = _offset_to_line(stripped, frag_offset)
            for m in TRANS_MNEMONIC_RE.finditer(clean_frag):
                # Map match offset inside raw multi-line fragment when applicable
                extra_lines = 0
                if is_direct_literal and "\n" in text[frag_offset : frag_offset + len(frag_text)]:
                    extra_lines = clean_frag.count("\n", 0, m.start())
                line_no = frag_base_line + extra_lines
                block_trans_hits += 1
                findings.append(
                    HazardFinding(
                        location=f"{rel_path}:{line_no}",
                        kind="INLINE_TRANS_ASM",
                        detail=(
                            f"forbidden inline transcendental '{m.group(0)}' inside asm block "
                            f"(ADR-0011 §7 VALUTransUseHazard ban; use LLVM/HIP intrinsics instead)"
                        ),
                    )
                )

        # Also catch split-literal / split-macro concatenation (e.g. "v_exp" "_f32" or A B)
        if block_trans_hits == 0 and len(combined_clean_parts) > 1:
            combined = "".join(combined_clean_parts)
            for m in TRANS_MNEMONIC_RE.finditer(combined):
                line_no = _offset_to_line(stripped, body_offset)
                block_trans_hits += 1
                findings.append(
                    HazardFinding(
                        location=f"{rel_path}:{line_no}",
                        kind="INLINE_TRANS_ASM",
                        detail=(
                            f"forbidden split-token inline transcendental '{m.group(0)}' inside asm block "
                            f"(ADR-0011 §7 VALUTransUseHazard ban; use LLVM/HIP intrinsics instead)"
                        ),
                    )
                )

        # Fail closed on any unresolved/unverifiable macro inside an inline asm template
        if block_trans_hits == 0:
            for err_off, err_msg in macro_errors:
                line_no = _offset_to_line(stripped, err_off)
                findings.append(
                    HazardFinding(
                        location=f"{rel_path}:{line_no}",
                        kind="UNVERIFIABLE_INLINE_ASM_MACRO",
                        detail=err_msg,
                    )
                )
    return findings


def _parse_vgpr_set(operand_text: str) -> Set[int]:
    regs: Set[int] = set()
    for m in VGPR_RE.finditer(operand_text):
        if m.group(1) is not None:
            regs.add(int(m.group(1)))
        else:
            lo = int(m.group(2))
            hi = int(m.group(3))
            if hi >= lo and (hi - lo) <= 64:
                regs.update(range(lo, hi + 1))
    return regs


def _base_mnemonic(op: str) -> str:
    low = op.lower()
    for suffix in ("_e32", "_e64", "_dpp", "_sdwa"):
        if low.endswith(suffix):
            return low[: -len(suffix)]
    return low


def _depctr_clears_va_vdst(operands: str) -> bool:
    low = operands.lower().strip()
    if not low:
        return True
    if "va_vdst(0)" in low or "depctr_va_vdst(0)" in low:
        return True
    m = re.search(r"0x([0-9a-f]+)", low)
    if m:
        val = int(m.group(1), 16)
        # In AMDGPU s_waitcnt_depctr / s_wait_alu encoding, va_vdst is bits [15:12].
        if ((val >> 12) & 0xF) == 0:
            return True
    return False


def _parse_delay_alu_offsets(operands: str) -> Tuple[Dict[int, int], Set[int]]:
    """Return (trans_dep_map {offset: min_dep_n}, valu_stall_offsets) 1-based after s_delay_alu."""
    skip_map = {
        "SAME": 0,
        "NEXT": 1,
        "SKIP_1": 2,
        "SKIP_2": 3,
        "SKIP_3": 4,
        "SKIP_4": 5,
    }
    trans_deps: Dict[int, int] = {}
    valu_offsets: Set[int] = set()

    def _record_trans(offset: int, dep_n: int) -> None:
        if offset not in trans_deps or dep_n < trans_deps[offset]:
            trans_deps[offset] = dep_n

    id0 = re.search(r"instid0\(([^)]+)\)", operands, re.IGNORECASE)
    id1 = re.search(r"instid1\(([^)]+)\)", operands, re.IGNORECASE)
    sk = re.search(r"instskip\(([^)]+)\)", operands, re.IGNORECASE)
    if id0:
        v0 = id0.group(1).upper()
        tm0 = TRANS_DELAY_DEP_RE.search(v0)
        if tm0:
            dep_n = max(1, int(tm0.group(1))) if tm0.group(1) else 1
            _record_trans(1, dep_n)
        elif "VALU_DEP_" in v0:
            valu_offsets.add(1)
    if id1:
        v1 = id1.group(1).upper()
        skip_key = sk.group(1).strip().upper() if sk else "SAME"
        off1 = 1 + skip_map.get(skip_key, 0)
        tm1 = TRANS_DELAY_DEP_RE.search(v1)
        if tm1:
            dep_n = max(1, int(tm1.group(1))) if tm1.group(1) else 1
            _record_trans(off1, dep_n)
        elif "VALU_DEP_" in v1:
            valu_offsets.add(off1)
    return trans_deps, valu_offsets


def _is_uncond_terminator(op: str) -> bool:
    """Return True iff op is an unconditional AMDGPU control-flow terminator (or post-endpgm padding)."""
    return (
        op == "s_branch"
        or op == "s_endpgm"
        or op.startswith("s_endpgm_")
        or op.startswith("s_setpc")
        or op.startswith("s_swappc")
        or op.startswith("s_rfe")
        or op == "s_trap"
        or op == "s_code_end"
    )


def _extract_valu_src_dst(code_line: str) -> Tuple[Set[int], Set[int]]:
    """Extract source and destination VGPR indices for a single (or :: dual-issue) instruction."""
    srcs: Set[int] = set()
    dsts: Set[int] = set()
    for sub in code_line.split("::"):
        sub_s = sub.strip()
        m = INST_RE.match(sub_s)
        if not m:
            continue
        op = m.group(1).lower()
        ops = (m.group(2) or "").strip()
        if not op.startswith("v_"):
            continue
        parts = [p.strip() for p in ops.split(",") if p.strip()]
        if not parts:
            continue
        if op.startswith(("v_cmp", "v_cmpx", "v_readfirstlane", "v_readlane")):
            for p in parts[1:]:
                srcs |= _parse_vgpr_set(p)
        elif op.startswith(("v_fmac", "v_fmaak", "v_fmamk", "v_mac", "v_dot", "v_wmma", "v_dual_fmac")):
            dsts |= _parse_vgpr_set(parts[0])
            for p in parts:
                srcs |= _parse_vgpr_set(p)
        else:
            dsts |= _parse_vgpr_set(parts[0])
            for p in parts[1:]:
                srcs |= _parse_vgpr_set(p)
    return srcs, dsts


def analyze_amdgpu_assembly(
    asm_text: str,
    source_label: str,
    arch: str = "gfx11",
    strict_tier3: bool = False,
) -> Tuple[List[HazardFinding], int]:
    """Analyze AMDGPU assembly or llvm-objdump disassembly for VALUTransUseHazard.

    Returns (findings, total_trans_count).

    Hardware semantics:
      - Tier-3 hand-written .s/.S (strict_tier3=True) & GFX11 (gfx1100/gfx11-generic):
        A TRANS op writing vD followed by a dependent non-TRANS VALU reading vD
        requires either an explicit wait (s_waitcnt_depctr va_vdst(0),
        s_wait_alu va_vdst(0), or s_delay_alu covering the consumer with
        TRANS32_DEP_*), OR >= 5 intervening non-SALU instructions (distance >= 6)
        or >= 2 intervening TRANS instructions.
      - GFX12 (gfx1201/gfx12-generic):
        Hardware interlocks resolve functional VALUTransUseHazard, while LLVM
        emits s_delay_alu TRANS32_DEP_* for immediate/close consumers (distance < 3
        without intervening VALU stall cycles). Flag any unguarded immediate
        (non_salu < 3, no VALU stall cycles, no TRANS32_DEP/wait_alu/depctr)
        consumer as a hazard.
    """
    is_gfx12 = ("gfx12" in arch.lower()) and not strict_tier3
    min_safe_non_salu = 5

    lines_iter = (
        strip_cxx_comments_preserve_lines(asm_text).splitlines()
        if strict_tier3
        else asm_text.splitlines()
    )
    findings: List[HazardFinding] = []
    trans_count = 0

    # pending[vgpr] = (trans_age, non_salu_age, total_age, stall_cycles, producer_line, producer_code, trans_seq, prod_inst_idx)
    pending: Dict[int, Tuple[int, int, int, int, int, str, int, int]] = {}
    delay_trans_offsets: Dict[int, int] = {}
    delay_valu_offsets: Set[int] = set()
    trans_seq = 0
    inst_idx = 0
    last_vmem_load_idx = -1
    prev_uncond_term = True
    cur_func = "<top>"

    for line_no, raw_line in enumerate(lines_iter, start=1):
        if not strict_tier3:
            raw_line = raw_line.split("//", 1)[0]
        # Support multiple ';' separated statements per line in GNU .s files
        for stmt in raw_line.split(";"):
            code = stmt.strip()
            if not code:
                continue

            # objdump function header or assembly label: ONLY reset pending state when
            # preceded by an unconditional control-flow terminator (fall-through labels
            # preserve pending TRANS hazards!).
            if code.endswith(":"):
                cur_func = code[:-1].strip()
                if prev_uncond_term:
                    pending.clear()
                    delay_trans_offsets.clear()
                    delay_valu_offsets.clear()
                    trans_seq = 0
                    last_vmem_load_idx = -1
                continue

            # Ignore assembler directives (.text, .amdhsa_*, .globl, etc.) without changing prev_uncond_term
            if code.startswith("."):
                continue

            m = INST_RE.match(code)
            if not m:
                continue
            op = m.group(1).lower()
            operands = (m.group(2) or "").strip()

            # s_delay_alu does not consume an execution slot in its own target offset count
            if op == "s_delay_alu":
                prev_uncond_term = False
                t_off, v_off = _parse_delay_alu_offsets(operands)
                for off, dep_n in t_off.items():
                    if off not in delay_trans_offsets or dep_n < delay_trans_offsets[off]:
                        delay_trans_offsets[off] = dep_n
                delay_valu_offsets |= v_off
                continue

            # Apply any s_delay_alu TRANS32_DEP_N / VALU_DEP_* targeting this instruction
            trans_dep_here = delay_trans_offsets.get(1)
            valu_stall_here = 1 in delay_valu_offsets
            delay_trans_offsets = {off - 1: dep for off, dep in delay_trans_offsets.items() if off > 1}
            delay_valu_offsets = {off - 1 for off in delay_valu_offsets if off > 1}
            if trans_dep_here is not None:
                # Strict FIFO aging: TRANS32_DEP_N drains ONLY pending TRANS producers whose
                # 1-based age from newest (trans_seq - prod_seq + 1) is >= N:
                #   DEP_1 -> drains all; DEP_2 -> keeps 1 newest; DEP_3 -> keeps 2 newest; DEP_4 -> keeps 3 newest.
                for r in list(pending.keys()):
                    prod_seq = pending[r][6]
                    age_from_newest = trans_seq - prod_seq + 1
                    if age_from_newest >= trans_dep_here:
                        pending.pop(r, None)
            if valu_stall_here and is_gfx12 and pending:
                for r in list(pending.keys()):
                    ta, nsa, tota, sc, pl, pc, pseq, pidx = pending[r]
                    pending[r] = (ta, nsa, tota, sc + 3, pl, pc, pseq, pidx)

            if op in ("s_waitcnt_depctr", "s_wait_alu"):
                prev_uncond_term = False
                inst_idx += 1
                if _depctr_clears_va_vdst(operands):
                    pending.clear()
                elif is_gfx12:
                    # Non-va_vdst wait (e.g. depctr_sa_sdst(0)) still advances wave time
                    for r in list(pending.keys()):
                        ta, nsa, tota, sc, pl, pc, pseq, pidx = pending[r]
                        pending[r] = (ta, nsa, tota + 1, sc + 1, pl, pc, pseq, pidx)
                continue

            if _is_uncond_terminator(op):
                pending.clear()
                delay_trans_offsets.clear()
                delay_valu_offsets.clear()
                trans_seq = 0
                last_vmem_load_idx = -1
                prev_uncond_term = True
                continue

            if op.startswith(("s_barrier", "s_wait_event")):
                pending.clear()
                delay_trans_offsets.clear()
                delay_valu_offsets.clear()
                last_vmem_load_idx = -1
                prev_uncond_term = False
                continue

            # Waiting on an active VMEM load issued STRICTLY AFTER a TRANS producer
            # (s_waitcnt vmcnt(0) on GFX11 or s_wait_loadcnt 0x0 on GFX12) stalls the wave
            # for full memory round-trip latency (>> 10-cycle TRANS32 latency), matching
            # LLVM GCNHazardRecognizer::fixVALUTransUseHazard. Loads issued BEFORE the TRANS
            # producer do NOT qualify (vmcnt may already be 0), and Tier-3 .s stays strict.
            if not strict_tier3 and (
                (op == "s_waitcnt" and re.search(r"\bvmcnt\(\s*0\s*\)", operands, re.IGNORECASE))
                or (is_gfx12 and op == "s_wait_loadcnt" and operands.strip().lower() in ("0", "0x0"))
            ):
                prev_uncond_term = False
                inst_idx += 1
                if last_vmem_load_idx >= 0:
                    for r in list(pending.keys()):
                        prod_iidx = pending[r][7]
                        if last_vmem_load_idx > prod_iidx:
                            pending.pop(r, None)
                    last_vmem_load_idx = -1
                continue

            prev_uncond_term = False
            inst_idx += 1
            if op.startswith(("global_load", "buffer_load", "flat_load", "scratch_load")):
                last_vmem_load_idx = inst_idx

            if op == "s_nop":
                try:
                    nop_cycles = int(operands.split()[0], 0) + 1
                except (ValueError, IndexError):
                    nop_cycles = 1
                for r in list(pending.keys()):
                    ta, nsa, tota, sc, pl, pc, pseq, pidx = pending[r]
                    if nsa + nop_cycles >= min_safe_non_salu:
                        pending.pop(r, None)
                    else:
                        pending[r] = (ta, nsa + nop_cycles, tota + nop_cycles, sc + nop_cycles, pl, pc, pseq, pidx)
                continue

            bop = _base_mnemonic(op)
            is_trans = bop in TRANSCENDENTAL_SET
            is_valu = op.startswith("v_")
            is_salu = op.startswith("s_")

            srcs, dsts = _extract_valu_src_dst(code)

            if is_valu and not is_trans:
                for reg in sorted(srcs):
                    if reg in pending:
                        ta, nsa, tota, sc, prod_line, prod_code, _, _ = pending[reg]
                        safe = (
                            (nsa >= min_safe_non_salu)
                            or (ta >= 2)
                            or (is_gfx12 and (tota + sc) >= 6)
                        )
                        if not safe:
                            findings.append(
                                HazardFinding(
                                    location=f"{source_label}:{line_no}",
                                    kind="VALU_TRANS_USE_HAZARD",
                                    detail=(
                                        f"[{arch} {cur_func}] unguarded TRANS->VALU read of v{reg}: "
                                        f"producer line {prod_line} '{prod_code}' -> consumer '{code}' "
                                        f"(non_salu_gap={nsa}, total_gap={tota}, trans_gap={ta}; missing "
                                        f"s_waitcnt_depctr / s_delay_alu TRANS32_DEP / s_wait_alu)"
                                    ),
                                )
                            )
                            # Report once per producer-register hazard chain
                            pending.pop(reg, None)

            # Advance pipeline counters for remaining pending TRANS writes
            for r in list(pending.keys()):
                ta, nsa, tota, sc, pl, pc, pseq, pidx = pending[r]
                new_ta = ta + (1 if is_trans else 0)
                new_nsa = nsa + (0 if is_salu else 1)
                new_tota = tota + 1
                if new_nsa >= min_safe_non_salu or new_ta >= 2 or (is_gfx12 and (new_tota + sc) >= 6):
                    pending.pop(r, None)
                else:
                    pending[r] = (new_ta, new_nsa, new_tota, sc, pl, pc, pseq, pidx)

            # Register overwrites clear old producer; new TRANS installs fresh producer
            if is_valu and not is_trans:
                for reg in dsts:
                    pending.pop(reg, None)
            elif is_trans:
                trans_count += 1
                trans_seq += 1
                for reg in dsts:
                    pending[reg] = (0, 0, 0, 0, line_no, code, trans_seq, inst_idx)

    return findings, trans_count


def audit_tier3_asm_files(root: pathlib.Path) -> Tuple[List[HazardFinding], int]:
    """Scan all Tier-3 .s/.S files under root for TRANS hazards AND Tier-1 kill switches."""
    asm_files = list(iter_files_by_ext(root, ASM_EXTENSIONS))
    if not asm_files:
        return [], 0

    # Pre-read C++/HIP source texts for Tier-1 kill-switch / fallback verification
    cxx_corpus: List[Tuple[str, str]] = []
    for p in iter_files_by_ext(root, CXX_HIP_EXTENSIONS):
        try:
            cxx_corpus.append((p.relative_to(root).as_posix(), p.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            continue

    findings: List[HazardFinding] = []
    for asm_path in asm_files:
        rel = asm_path.relative_to(root).as_posix()
        try:
            text = asm_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(HazardFinding(rel, "IO_ERROR", f"failed to read: {exc}"))
            continue

        # 1. Check transcendental hazard waits strictly on Tier-3 .s/.S
        asm_hazards, _ = analyze_amdgpu_assembly(
            text, source_label=rel, arch="gfx11/gfx12", strict_tier3=True
        )
        findings.extend(asm_hazards)

        # 2. Verify Tier-1 fallback / kill-switch reference in C++/HIP codebase
        kernels: List[str] = []
        for line in text.splitlines():
            km = AMDHSA_KERNEL_RE.match(line)
            if km:
                kernels.append(km.group(1))
        if not kernels:
            for line in text.splitlines():
                gm = GLOBL_SYMBOL_RE.match(line)
                if gm:
                    kernels.append(gm.group(1))
        if not kernels:
            kernels.append(asm_path.stem)

        markers = TIER3_FALLBACK_MARKER_RE.findall(text)
        has_verified_kill_switch = False

        # Method A: Explicit VALINOR_TIER3_FALLBACK: <symbol_or_flag> verified in C++/HIP
        for marker_sym in markers:
            if any(marker_sym in src_text for _, src_text in cxx_corpus):
                has_verified_kill_switch = True
                break

        # Method B: Every kernel symbol (or file stem) is referenced in a C++/HIP file
        # that also contains a kill-switch / Tier-1 fallback guard.
        if not has_verified_kill_switch:
            targets_to_find = set(kernels) | {asm_path.stem}
            for _, src_text in cxx_corpus:
                if any(tok in src_text for tok in targets_to_find) and KILL_SWITCH_HINT_RE.search(src_text):
                    has_verified_kill_switch = True
                    break

        if not has_verified_kill_switch:
            findings.append(
                HazardFinding(
                    location=rel,
                    kind="MISSING_TIER3_KILL_SWITCH",
                    detail=(
                        f"Tier-3 assembly kernels {kernels} have no verified Tier-1 fallback / "
                        f"kill-switch reference in C++/HIP source (add a runtime kill switch and/or "
                        f"'// VALINOR_TIER3_FALLBACK: <symbol>' verified in C++/HIP)"
                    ),
                )
            )

    return findings, len(asm_files)


def _parse_ccob_total_size(data: bytes, idx: int) -> Optional[int]:
    rem = len(data) - idx
    if rem < 12 or data[idx : idx + 4] != CCOB_MAGIC:
        return None
    version, method = struct.unpack_from("<HH", data, idx + 4)
    if version not in (1, 2, 3) or method not in (0, 1):
        return None
    if version == 1:
        uncomp_size = struct.unpack_from("<I", data, idx + 8)[0]
        return 0 if uncomp_size > 0 else None
    if rem < 32:
        return None
    total_size, uncomp_size = struct.unpack_from("<QQ", data, idx + 8)
    if total_size <= 32 or total_size > rem or uncomp_size == 0:
        return None
    return int(total_size)


def _find_bundle_spans(bundle_bytes: bytes) -> List[Tuple[int, int]]:
    raw_hits: List[Tuple[int, Optional[int]]] = []
    pos = 0
    n = len(bundle_bytes)
    while pos < n:
        idx_plain = bundle_bytes.find(BUNDLE_MAGIC, pos)
        idx_ccob = bundle_bytes.find(CCOB_MAGIC, pos)
        if idx_plain == -1 and idx_ccob == -1:
            break
        if idx_plain != -1 and (idx_ccob == -1 or idx_plain < idx_ccob):
            raw_hits.append((idx_plain, None))
            pos = idx_plain + len(BUNDLE_MAGIC)
        else:
            ccob_sz = _parse_ccob_total_size(bundle_bytes, idx_ccob)
            if ccob_sz is not None:
                raw_hits.append((idx_ccob, ccob_sz if ccob_sz > 0 else None))
                pos = idx_ccob + (ccob_sz if ccob_sz > 0 else len(CCOB_MAGIC))
            else:
                pos = idx_ccob + len(CCOB_MAGIC)

    spans: List[Tuple[int, int]] = []
    for i, (start, explicit_len) in enumerate(raw_hits):
        next_start = raw_hits[i + 1][0] if i + 1 < len(raw_hits) else n
        end = min(start + explicit_len, next_start) if explicit_len is not None else next_start
        if end > start:
            spans.append((start, end))
    return spans


def _find_llvm_tool(tool_name: str, objdump_path: Optional[pathlib.Path]) -> Optional[str]:
    if objdump_path is not None:
        base_dir = objdump_path.parent if objdump_path.is_file() else objdump_path
        for ext in ("", ".exe"):
            cand = base_dir / f"{tool_name}{ext}"
            if cand.is_file():
                return str(cand)
    return shutil.which(tool_name)


def audit_disassembly_binary(
    binary_path: pathlib.Path,
    llvm_objdump: Optional[pathlib.Path] = None,
) -> Tuple[List[HazardFinding], int, int]:
    """Audit compiled .hsaco or fat-binary executable via llvm-objdump -d.

    Returns (findings, code_objects_checked, total_trans_instructions).
    """
    if not binary_path.is_file():
        return [HazardFinding(str(binary_path), "IO_ERROR", "binary file not found")], 0, 0

    objdump_exe = (
        str(llvm_objdump)
        if (llvm_objdump is not None and llvm_objdump.is_file())
        else _find_llvm_tool("llvm-objdump", llvm_objdump)
    )
    if not objdump_exe:
        return [HazardFinding(str(binary_path), "TOOL_MISSING", "llvm-objdump not found")], 0, 0

    bundler_exe = _find_llvm_tool("clang-offload-bundler", pathlib.Path(objdump_exe))
    objcopy_exe = _find_llvm_tool("llvm-objcopy", pathlib.Path(objdump_exe))

    findings: List[HazardFinding] = []
    code_objects_checked = 0
    total_trans = 0

    # Case 1: Standalone AMDGPU .hsaco / .co code object (ELF, not offload bundle)
    raw_bytes = binary_path.read_bytes()
    if binary_path.suffix.lower() in {".hsaco", ".co"} and not (
        raw_bytes.startswith(BUNDLE_MAGIC) or raw_bytes.startswith(CCOB_MAGIC)
    ):
        proc = subprocess.run(
            [objdump_exe, "-d", str(binary_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return (
                [
                    HazardFinding(
                        location=str(binary_path),
                        kind="OBJDUMP_ERROR",
                        detail=(
                            f"llvm-objdump -d failed on standalone code object "
                            f"(rc={proc.returncode}): {proc.stderr.strip() or 'empty disassembly'}"
                        ),
                    )
                ],
                0,
                0,
            )
        arch = "gfx12" if "gfx12" in binary_path.name.lower() else "gfx11"
        h, tcnt = analyze_amdgpu_assembly(proc.stdout, str(binary_path), arch=arch, strict_tier3=False)
        findings.extend(h)
        return findings, 1, tcnt

    # Case 2: Bundled ELF / PE executable or archive containing .hip_fatbin / CCOB
    if not bundler_exe:
        return (
            [HazardFinding(str(binary_path), "TOOL_MISSING", "clang-offload-bundler not found alongside llvm-objdump")],
            0,
            0,
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        fatbin_bytes = raw_bytes
        if not (raw_bytes.startswith(BUNDLE_MAGIC) or raw_bytes.startswith(CCOB_MAGIC)):
            if objcopy_exe and binary_path.suffix.lower() not in {".a", ".lib"}:
                fb = tmp_dir / "fatbin.bin"
                dump = subprocess.run(
                    [objcopy_exe, f"--dump-section=.hip_fatbin={fb}", str(binary_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if dump.returncode == 0 and fb.is_file() and fb.stat().st_size > 0:
                    fatbin_bytes = fb.read_bytes()

        spans = _find_bundle_spans(fatbin_bytes)
        seen_hashes: Set[bytes] = set()
        unique_chunks: List[Tuple[int, bytes]] = []
        for idx, (s, e) in enumerate(spans):
            chunk = fatbin_bytes[s:e]
            digest = hashlib.blake2b(chunk, digest_size=16).digest()
            if digest not in seen_hashes:
                seen_hashes.add(digest)
                unique_chunks.append((idx, chunk))

        def inspect_chunk(item: Tuple[int, bytes]) -> Tuple[List[HazardFinding], int, int]:
            b_idx, chunk = item
            local_findings: List[HazardFinding] = []
            local_objs = 0
            local_trans = 0
            cpath = tmp_dir / f"bundle_{b_idx}.bin"
            cpath.write_bytes(chunk)
            ls = subprocess.run(
                [bundler_exe, "--list", "--type=o", f"--input={cpath}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if ls.returncode != 0:
                local_findings.append(
                    HazardFinding(
                        location=f"{binary_path.name}[bundle#{b_idx}]",
                        kind="BUNDLE_LIST_ERROR",
                        detail=(
                            f"clang-offload-bundler --list failed (rc={ls.returncode}): "
                            f"{ls.stderr.strip() or 'non-zero exit'}"
                        ),
                    )
                )
                return local_findings, local_objs, local_trans
            targets = [ln.strip() for ln in ls.stdout.splitlines() if "amdgcn" in ln]
            for t_idx, target in enumerate(targets):
                out_hs = tmp_dir / f"bundle_{b_idx}_{t_idx}.hsaco"
                unb = subprocess.run(
                    [
                        bundler_exe,
                        "--unbundle",
                        "--type=o",
                        f"--targets={target}",
                        f"--input={cpath}",
                        f"--output={out_hs}",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if unb.returncode != 0 or not out_hs.is_file() or out_hs.stat().st_size == 0:
                    out_sz = out_hs.stat().st_size if out_hs.is_file() else 0
                    local_findings.append(
                        HazardFinding(
                            location=f"{binary_path.name}[bundle#{b_idx}:{target}]",
                            kind="UNBUNDLE_ERROR",
                            detail=(
                                f"clang-offload-bundler --unbundle failed (rc={unb.returncode}, "
                                f"out_bytes={out_sz}): {unb.stderr.strip() or 'empty or missing output'}"
                            ),
                        )
                    )
                    continue
                od = subprocess.run(
                    [objdump_exe, "-d", str(out_hs)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if od.returncode != 0 or not od.stdout:
                    local_findings.append(
                        HazardFinding(
                            location=f"{binary_path.name}[bundle#{b_idx}:{target}]",
                            kind="OBJDUMP_ERROR",
                            detail=(
                                f"llvm-objdump -d failed (rc={od.returncode}): "
                                f"{od.stderr.strip() or 'empty disassembly'}"
                            ),
                        )
                    )
                    continue
                arch = target.split("--")[-1] if "--" in target else "gfx11"
                label = f"{binary_path.name}[bundle#{b_idx}:{arch}]"
                h, tcnt = analyze_amdgpu_assembly(od.stdout, label, arch=arch, strict_tier3=False)
                local_findings.extend(h)
                local_objs += 1
                local_trans += tcnt
            return local_findings, local_objs, local_trans

        max_workers = min(len(unique_chunks), max(1, min(8, os.cpu_count() or 4))) if unique_chunks else 1
        if max_workers <= 1:
            for item in unique_chunks:
                lf, lo, lt = inspect_chunk(item)
                findings.extend(lf)
                code_objects_checked += lo
                total_trans += lt
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                for lf, lo, lt in pool.map(inspect_chunk, unique_chunks):
                    findings.extend(lf)
                    code_objects_checked += lo
                    total_trans += lt

    return findings, code_objects_checked, total_trans


def audit_source_tree(root: pathlib.Path) -> Tuple[List[HazardFinding], int, int]:
    """Audit all C++/HIP and Tier-3 .s/.S files under root."""
    findings: List[HazardFinding] = []
    cxx_files: List[Tuple[str, str]] = []
    corpus_macros: Dict[str, List[str]] = {}
    for path in iter_files_by_ext(root, CXX_HIP_EXTENSIONS):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(HazardFinding(rel, "IO_ERROR", f"failed to read: {exc}"))
            continue
        cxx_files.append((rel, text))
        stripped = strip_cxx_comments_preserve_lines(text)
        for mname, mbodies in collect_macro_definitions(stripped).items():
            lst = corpus_macros.setdefault(mname, [])
            for b in mbodies:
                if b not in lst:
                    lst.append(b)

    for rel, text in cxx_files:
        findings.extend(scan_cxx_hip_source(text, rel, extra_macros=corpus_macros))

    tier3_findings, asm_count = audit_tier3_asm_files(root)
    findings.extend(tier3_findings)
    return findings, len(cxx_files), asm_count


def run_selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)

        # 1. Clean code using intrinsics + comments mentioning v_exp_f32 + safe wait asm -> PASS
        (root / "clean.hip").write_text(
            "// Native LLVM/OCML v_exp_f32 intrinsic (NOT opaque inline asm)\n"
            "/* Never use asm volatile(\"v_rcp_f32 v0, v1\") on gfx11! */\n"
            "#include <hip/hip_runtime.h>\n"
            "__device__ float good(float x) {\n"
            "    float a = __ocml_native_exp2_f32(x);\n"
            "    float b = __builtin_amdgcn_rcpf(a);\n"
            "    const char* doc = \"asm volatile(\\\"v_exp_f32 v0, v1\\\")\";\n"
            "    asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
            "    return b + (doc ? 0.0f : 1.0f);\n"
            "}\n",
            encoding="utf-8",
        )
        f_clean, cxx_n, asm_n = audit_source_tree(root)
        assert f_clean == [], f"Expected clean HIP file to PASS, got: {f_clean}"
        assert cxx_n == 1 and asm_n == 0

        # 2. Inline asm volatile("v_exp_f32 ...") and __asm__("v_rcp_f32 ...") -> FAIL
        (root / "bad_inline.hip").write_text(
            "__device__ float bad1(float x) {\n"
            "    float y;\n"
            "    asm volatile(\"v_exp_f32 %0, %1\" : \"=v\"(y) : \"v\"(x));\n"
            "    return y;\n"
            "}\n"
            "__device__ float bad2(float x) {\n"
            "    float y;\n"
            "    __asm__(\"v_rcp_f32_e32 %0, %1\" : \"=v\"(y) : \"v\"(x));\n"
            "    return y;\n"
            "}\n",
            encoding="utf-8",
        )
        f_bad, _, _ = audit_source_tree(root)
        assert len(f_bad) == 2, f"Expected 2 inline ASM violations, got: {f_bad}"
        assert f_bad[0].location == "bad_inline.hip:3", f"Wrong line: {f_bad[0]}"
        assert f_bad[1].location == "bad_inline.hip:8", f"Wrong line: {f_bad[1]}"
        (root / "bad_inline.hip").unlink()

        # 3. Multi-line asm volatile(...) with v_rsq_f32 -> FAIL
        (root / "bad_multiline.cuh").write_text(
            "__device__ float bad_multi(float x) {\n"
            "    float y;\n"
            "    asm volatile(\n"
            "        \"v_mov_b32 %0, %1\\n\\t\"\n"
            "        \"v_rsq_f32 %0, %0\\n\\t\"\n"
            "        : \"=v\"(y)\n"
            "        : \"v\"(x)\n"
            "    );\n"
            "    return y;\n"
            "}\n",
            encoding="utf-8",
        )
        f_multi, _, _ = audit_source_tree(root)
        assert len(f_multi) == 1, f"Expected 1 multi-line ASM violation, got: {f_multi}"
        assert f_multi[0].location == "bad_multiline.cuh:5", f"Wrong line: {f_multi[0]}"
        (root / "bad_multiline.cuh").unlink()

        # 4. Tier-3 .s with unguarded v_exp_f32 v0, v1 immediately followed by v_mul_f32 v2, v0, v3 -> FAIL
        (root / "dispatch.cpp").write_text(
            "// Runtime kill switch for tier3 kernel\n"
            "bool k_tier3_test_fallback_tier1 = false;\n"
            "void launch() { if (!k_tier3_test_fallback_tier1) { /* k_tier3_test */ } }\n",
            encoding="utf-8",
        )
        (root / "bad_tier3.s").write_text(
            "// VALINOR_TIER3_FALLBACK: k_tier3_test_fallback_tier1\n"
            ".amdhsa_kernel k_tier3_test\n"
            "k_tier3_test:\n"
            "    v_exp_f32_e32 v0, v1\n"
            "    v_mul_f32_e32 v2, v0, v3\n"
            "    s_endpgm\n",
            encoding="utf-8",
        )
        f_t3_bad, _, asm_n2 = audit_source_tree(root)
        assert asm_n2 == 1
        assert any(f.kind == "VALU_TRANS_USE_HAZARD" and f.location == "bad_tier3.s:5" for f in f_t3_bad), (
            f"Expected VALU_TRANS_USE_HAZARD at bad_tier3.s:5, got: {f_t3_bad}"
        )

        # 5. Tier-3 .s missing kill-switch reference -> FAIL
        (root / "bad_tier3.s").unlink()
        (root / "nokill_tier3.s").write_text(
            ".amdhsa_kernel k_unreferenced_orphan\n"
            "k_unreferenced_orphan:\n"
            "    v_exp_f32_e32 v0, v1\n"
            "    s_waitcnt_depctr depctr_va_vdst(0)\n"
            "    v_mul_f32_e32 v2, v0, v3\n"
            "    s_endpgm\n",
            encoding="utf-8",
        )
        f_nokill, _, _ = audit_source_tree(root)
        assert any(f.kind == "MISSING_TIER3_KILL_SWITCH" for f in f_nokill), (
            f"Expected MISSING_TIER3_KILL_SWITCH, got: {f_nokill}"
        )
        (root / "nokill_tier3.s").unlink()

        # 6. Tier-3 .s with explicit s_delay_alu TRANS32_DEP_1 & s_waitcnt_depctr + kill switch -> PASS
        (root / "good_tier3.s").write_text(
            "// VALINOR_TIER3_FALLBACK: k_tier3_test_fallback_tier1\n"
            ".amdhsa_kernel k_tier3_test\n"
            "k_tier3_test:\n"
            "    v_exp_f32_e32 v0, v1\n"
            "    s_delay_alu instid0(TRANS32_DEP_1)\n"
            "    v_mul_f32_e32 v2, v0, v3\n"
            "    v_rcp_f32_e32 v4, v2\n"
            "    s_waitcnt_depctr depctr_va_vdst(0)\n"
            "    v_fma_f32 v5, v4, v2, 1.0\n"
            "    s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)\n"
            "    v_log_f32_e32 v6, v5\n"
            "    v_add_f32_e32 v7, v6, v5\n"
            "    s_endpgm\n",
            encoding="utf-8",
        )
        f_t3_good, _, _ = audit_source_tree(root)
        assert f_t3_good == [], f"Expected guarded Tier-3 .s with kill switch to PASS, got: {f_t3_good}"

        # 7. Disassembly analyzer unit verification (GFX11 unguarded vs guarded)
        disasm_bad = (
            "0000000000001000 <k_bad_disasm>:\n"
            "\tv_exp_f32_e32 v4, v4 // 00001000: 7E084B04\n"
            "\tv_add_f32_e32 v5, v4, v6 // 00001004: 060A0D04\n"
            "\ts_endpgm\n"
        )
        h_dbad, t_dbad = analyze_amdgpu_assembly(disasm_bad, "test.hsaco", arch="gfx1100")
        assert t_dbad == 1 and len(h_dbad) == 1 and h_dbad[0].kind == "VALU_TRANS_USE_HAZARD"

        disasm_good = (
            "0000000000001000 <k_good_disasm>:\n"
            "\tv_exp_f32_e32 v4, v4 // 00001000: 7E084B04\n"
            "\ts_waitcnt_depctr depctr_va_vdst(0) // 00001004: BF880FBF\n"
            "\tv_add_f32_e32 v5, v4, v6 // 00001008: 060A0D04\n"
            "\ts_endpgm\n"
        )
        h_dgood, t_dgood = analyze_amdgpu_assembly(disasm_good, "test.hsaco", arch="gfx1100")
        assert t_dgood == 1 and h_dgood == []

        # 8. MED-3 T1: TRANS32_DEP_N strict FIFO aging (DEP_2 keeps newest pending, drains 2nd-newest)
        t1_bad = (
            "0000000000001000 <k_t1_bad>:\n"
            "\tv_exp_f32_e32 v1, v0\n"
            "\tv_exp_f32_e32 v2, v3\n"
            "\ts_delay_alu instid0(TRANS32_DEP_2)\n"
            "\tv_mul_f32_e32 v4, v2, v5\n"
            "\ts_endpgm\n"
        )
        h_t1_bad, t_t1_bad = analyze_amdgpu_assembly(t1_bad, "t1_bad.hsaco", arch="gfx1100")
        assert t_t1_bad == 2 and len(h_t1_bad) == 1 and h_t1_bad[0].kind == "VALU_TRANS_USE_HAZARD", (
            f"T1 failed: expected TRANS32_DEP_2 to catch newest v2 hazard, got {h_t1_bad}"
        )

        t1_good = (
            "0000000000001000 <k_t1_good>:\n"
            "\tv_exp_f32_e32 v1, v0\n"
            "\tv_exp_f32_e32 v2, v3\n"
            "\ts_delay_alu instid0(TRANS32_DEP_2)\n"
            "\tv_mul_f32_e32 v4, v1, v5\n"
            "\ts_endpgm\n"
        )
        h_t1_good, t_t1_good = analyze_amdgpu_assembly(t1_good, "t1_good.hsaco", arch="gfx1100")
        assert t_t1_good == 2 and h_t1_good == [], (
            f"T1 failed: expected TRANS32_DEP_2 to allow 2nd-newest v1, got {h_t1_good}"
        )

        t1_dep3_bad = (
            "0000000000001000 <k_t1_dep3_bad>:\n"
            "\tv_exp_f32_e32 v1, v0\n"
            "\tv_exp_f32_e32 v2, v3\n"
            "\tv_exp_f32_e32 v6, v7\n"
            "\ts_delay_alu instid0(TRANS32_DEP_3)\n"
            "\tv_mul_f32_e32 v4, v2, v5\n"
            "\ts_endpgm\n"
        )
        h_t1_d3, _ = analyze_amdgpu_assembly(t1_dep3_bad, "t1_d3.hsaco", arch="gfx1100")
        assert len(h_t1_d3) == 1 and h_t1_d3[0].kind == "VALU_TRANS_USE_HAZARD", (
            f"T1 failed: expected TRANS32_DEP_3 to keep 2nd-newest v2 pending, got {h_t1_d3}"
        )

        # 9. MED-3 T2: Fall-through basic-block labels preserve pending TRANS hazards;
        #    labels after unconditional terminators (s_branch/s_endpgm/s_setpc_b64/s_trap/s_rfe_b64) reset state.
        t2_fallthrough = (
            "0000000000001000 <k_t2_fallthrough>:\n"
            "\tv_exp_f32_e32 v1, v0\n"
            ".Lfallthrough:\n"
            "\tv_mul_f32_e32 v4, v1, v5\n"
            "\ts_endpgm\n"
        )
        h_t2_ft, t_t2_ft = analyze_amdgpu_assembly(t2_fallthrough, "t2_ft.hsaco", arch="gfx1100")
        assert t_t2_ft == 1 and len(h_t2_ft) == 1 and h_t2_ft[0].kind == "VALU_TRANS_USE_HAZARD", (
            f"T2 failed: expected fall-through label to preserve TRANS hazard, got {h_t2_ft}"
        )

        t2_uncond = (
            "0000000000001000 <k_t2_uncond>:\n"
            "\tv_exp_f32_e32 v1, v0\n"
            "\ts_branch .Ldone\n"
            ".Ltarget:\n"
            "\tv_mul_f32_e32 v4, v1, v5\n"
            "\ts_endpgm\n"
            "\ts_code_end\n"
            "0000000000001040 <k_next_fn>:\n"
            "\tv_mul_f32_e32 v4, v1, v5\n"
            "\ts_endpgm\n"
        )
        h_t2_ok, _ = analyze_amdgpu_assembly(t2_uncond, "t2_ok.hsaco", arch="gfx1100")
        assert h_t2_ok == [], f"T2 failed: label after unconditional terminator should clear state, got {h_t2_ok}"

        # 9b. VMEM wait ordering: load BEFORE TRANS + s_waitcnt vmcnt(0) MUST STILL FAIL;
        #     load STRICTLY AFTER TRANS + s_waitcnt vmcnt(0) PASSES (matching LLVM GCNHazardRecognizer).
        vmem_before_bad = (
            "0000000000001000 <k_vmem_before>:\n"
            "\tglobal_load_b32 v2, v[4:5], off\n"
            "\tv_exp_f32_e32 v1, v0\n"
            "\ts_waitcnt vmcnt(0)\n"
            "\tv_add_f32_e32 v3, v1, v2\n"
            "\ts_endpgm\n"
        )
        h_vb, _ = analyze_amdgpu_assembly(vmem_before_bad, "vb.hsaco", arch="gfx1100")
        assert len(h_vb) == 1 and h_vb[0].kind == "VALU_TRANS_USE_HAZARD", (
            f"VMEM load BEFORE TRANS must not clear hazard on s_waitcnt vmcnt(0): {h_vb}"
        )

        vmem_after_ok = (
            "0000000000001000 <k_vmem_after>:\n"
            "\tv_exp_f32_e32 v1, v0\n"
            "\tglobal_load_b32 v2, v[4:5], off\n"
            "\ts_waitcnt vmcnt(0)\n"
            "\tv_add_f32_e32 v3, v1, v2\n"
            "\ts_endpgm\n"
        )
        h_va, _ = analyze_amdgpu_assembly(vmem_after_ok, "va.hsaco", arch="gfx1100")
        assert h_va == [], f"VMEM load strictly AFTER TRANS + s_waitcnt vmcnt(0) should pass: {h_va}"

        # 10. MED-3 T6: Macro-indirected inline ASM (same-file, cross-header, unknown macro, safe macro)
        t6_same = (
            "#define MY_EXP \"v_exp_f32 %0, %1\"\n"
            "__device__ float f(float x) {\n"
            "    float y;\n"
            "    asm volatile(MY_EXP : \"=v\"(y) : \"v\"(x));\n"
            "    return y;\n"
            "}\n"
        )
        h_t6_same = scan_cxx_hip_source(t6_same, "t6_same.hip")
        assert len(h_t6_same) >= 1 and h_t6_same[0].kind == "INLINE_TRANS_ASM", (
            f"T6 failed: same-file macro inline ASM not caught: {h_t6_same}"
        )

        t6_dir = root / "t6_macro_tree"
        t6_dir.mkdir()
        (t6_dir / "macros.hpp").write_text("#define HDR_RCP \"v_rcp_f32 %0, %1\"\n", encoding="utf-8")
        (t6_dir / "caller.hip").write_text(
            "#include \"macros.hpp\"\n"
            "__device__ float g(float x) {\n"
            "    float y;\n"
            "    asm volatile(HDR_RCP : \"=v\"(y) : \"v\"(x));\n"
            "    return y;\n"
            "}\n",
            encoding="utf-8",
        )
        h_t6_hdr, _, _ = audit_source_tree(t6_dir)
        assert any(f.kind == "INLINE_TRANS_ASM" for f in h_t6_hdr), (
            f"T6 failed: cross-header macro inline ASM not caught: {h_t6_hdr}"
        )

        t6_unknown = (
            "__device__ void u() {\n"
            "    asm volatile(UNKNOWN_EXTERNAL_MACRO ::: \"memory\");\n"
            "}\n"
        )
        h_t6_unk = scan_cxx_hip_source(t6_unknown, "t6_unknown.hip")
        assert len(h_t6_unk) == 1 and h_t6_unk[0].kind == "UNVERIFIABLE_INLINE_ASM_MACRO", (
            f"T6 failed: unknown macro in asm() must emit UNVERIFIABLE_INLINE_ASM_MACRO, got {h_t6_unk}"
        )

        t6_safe = (
            "#define SAFE_WAIT \"s_waitcnt lgkmcnt(0)\"\n"
            "__device__ void ok_wait() {\n"
            "    asm volatile(SAFE_WAIT ::: \"memory\");\n"
            "}\n"
        )
        h_t6_safe = scan_cxx_hip_source(t6_safe, "t6_safe.hip")
        assert h_t6_safe == [], f"T6 failed: known safe macro should PASS, got {h_t6_safe}"

        # 11. MED-3 Partial bundle unbundle / objdump failure MUST hard-fail (never silently continue)
        fake_bin = root / "fake_fatbin.exe"
        fake_bin.write_bytes(
            BUNDLE_MAGIC + b"bundle_zero_payload" + BUNDLE_MAGIC + b"bundle_one_payload"
        )
        fake_tool_dir = root / "fake_llvm"
        fake_tool_dir.mkdir()
        fake_objdump = fake_tool_dir / "llvm-objdump"
        fake_bundler = fake_tool_dir / "clang-offload-bundler"
        fake_objdump.write_text("", encoding="utf-8")
        fake_bundler.write_text("", encoding="utf-8")

        def _make_mock_run(fail_stage: str):
            def _mock_run(cmd, capture_output=True, text=True, check=False):
                cmd_s = [str(c) for c in cmd]
                exe = pathlib.Path(cmd_s[0]).name
                if "clang-offload-bundler" in exe and "--list" in cmd_s:
                    return subprocess.CompletedProcess(
                        cmd_s, 0, stdout="hipv4-amdgcn-amd-amdhsa--gfx1100\n", stderr=""
                    )
                if "clang-offload-bundler" in exe and "--unbundle" in cmd_s:
                    in_arg = next(a for a in cmd_s if a.startswith("--input="))
                    out_arg = next(a for a in cmd_s if a.startswith("--output="))
                    if fail_stage == "unbundle" and "bundle_1.bin" in in_arg:
                        return subprocess.CompletedProcess(cmd_s, 1, stdout="", stderr="corrupt CCOB chunk")
                    pathlib.Path(out_arg.split("=", 1)[1]).write_bytes(b"\x7fELFdummy")
                    return subprocess.CompletedProcess(cmd_s, 0, stdout="", stderr="")
                if "llvm-objdump" in exe:
                    if fail_stage == "objdump" and "bundle_1_" in cmd_s[-1]:
                        return subprocess.CompletedProcess(cmd_s, 1, stdout="", stderr="truncated ELF")
                    return subprocess.CompletedProcess(cmd_s, 0, stdout=disasm_good, stderr="")
                return subprocess.CompletedProcess(cmd_s, 1, stdout="", stderr="unexpected command")
            return _mock_run

        with unittest.mock.patch.object(subprocess, "run", side_effect=_make_mock_run("unbundle")):
            f_unb, objs_unb, _ = audit_disassembly_binary(fake_bin, llvm_objdump=fake_objdump)
        assert objs_unb == 1 and any(f.kind == "UNBUNDLE_ERROR" for f in f_unb), (
            f"Partial unbundle failure must hard-fail with UNBUNDLE_ERROR, got objs={objs_unb}, findings={f_unb}"
        )

        with unittest.mock.patch.object(subprocess, "run", side_effect=_make_mock_run("objdump")):
            f_od, objs_od, _ = audit_disassembly_binary(fake_bin, llvm_objdump=fake_objdump)
        assert objs_od == 1 and any(f.kind == "OBJDUMP_ERROR" for f in f_od), (
            f"Partial objdump failure must hard-fail with OBJDUMP_ERROR, got objs={objs_od}, findings={f_od}"
        )

    print(
        "[check_isa_hazards] self-test PASS "
        "(clean intrinsics/comments, single/multi-line & macro inline ASM ban, "
        "Tier-3 .s hazards & kill-switch, disasm T1 TRANS32_DEP_N FIFO, T2 fall-through labels, "
        "T6 macro ASM, partial bundle hard-fail)"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Valinor ADR-0011 §7 ISA Hazard Verifier (VALUTransUseHazard Ban)"
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to valinor/ root directory (default: parent of scripts/)",
    )
    parser.add_argument(
        "--disasm",
        type=pathlib.Path,
        action="append",
        default=[],
        help="Optional compiled .hsaco / ELF / PE binary to verify via llvm-objdump -d",
    )
    parser.add_argument(
        "--llvm-objdump",
        type=pathlib.Path,
        default=None,
        help="Path to llvm-objdump binary (or directory containing LLVM tools)",
    )
    parser.add_argument(
        "--skip-source",
        action="store_true",
        help="Skip source tree scan (only run --disasm check)",
    )
    parser.add_argument(
        "--selftest",
        "--self-test",
        dest="selftest",
        action="store_true",
        help="Run built-in self-test suite",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    all_findings: List[HazardFinding] = []
    summary_parts: List[str] = []

    if not args.skip_source:
        root = args.root.resolve()
        src_findings, cxx_count, asm_count = audit_source_tree(root)
        all_findings.extend(src_findings)
        summary_parts.append(f"{cxx_count} C++/HIP files, {asm_count} Tier-3 .s/.S files")

    if args.disasm:
        total_objs = 0
        total_trans = 0
        for bin_path in args.disasm:
            df, objs, tcnt = audit_disassembly_binary(bin_path.resolve(), args.llvm_objdump)
            all_findings.extend(df)
            total_objs += objs
            total_trans += tcnt
        if total_objs == 0 and not any(
            f.kind in ("IO_ERROR", "TOOL_MISSING", "BUNDLE_LIST_ERROR", "UNBUNDLE_ERROR", "OBJDUMP_ERROR")
            for f in all_findings
        ):
            all_findings.append(
                HazardFinding(
                    location=",".join(str(p) for p in args.disasm),
                    kind="NO_CODE_OBJECTS",
                    detail="zero AMDGPU code objects extracted from --disasm inputs",
                )
            )
        summary_parts.append(f"{total_objs} code object(s), {total_trans} TRANS inst(s) verified")

    if all_findings:
        print(f"[check_isa_hazards] FAIL ({len(all_findings)} violation(s)):", file=sys.stderr)
        for item in all_findings:
            print(f"  - {item.location} [{item.kind}]: {item.detail}", file=sys.stderr)
        return 1

    print(f"[check_isa_hazards] PASS ({'; '.join(summary_parts)}; 0 ISA hazards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
