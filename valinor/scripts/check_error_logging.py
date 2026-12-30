#!/usr/bin/env python3
"""WP-H5 Structured Actionable Error-Logging Static Audit Gate (Mandate #6).

Stdlib-only static analyzer across `valinor/server/` and `valinor/engine/` that enforces
the Mandate #6 failure-mode logging contract:

  1. UNLOGGED_HTTP_5XX:
     Flags `set_json_response(..., 5xx, ...)`, `set_json_response(..., status_to_http_code(...), ...)`,
     and `res.status = 5xx;` calls in HTTP handlers that lack an accompanying flushed diagnostic /
     error log emission (`log_diag_error`, `log_diag_warn`, `emit_diagnostic`, `log_error`,
     `log_printf`, `log_message`, `std::cerr`, `fprintf(stderr`) in the enclosing error block.

  2. EMPTY_CATCH_BLOCK:
     Flags empty `catch (...) {}` or `catch (const std::exception&) {}` blocks that silently
     swallow errors (exempting only explicitly documented `// intentional:` or `/* intentional: */`
     cleanup comments).

  3. RAW_HIP_ERROR_CODE:
     Flags raw integer formatting of `hipError_t` values (`static_cast<int>(err)`,
     `(int)err`, `std::to_string(err)`, `fprintf(stderr, "...%d...", err)`, `std::cerr << err`,
     or direct `static_cast<int>(hipGetLastError())`) without symbolic `hipGetErrorName` /
     `hipGetErrorString`.

Usage:
  python check_error_logging.py --root <valinor_dir>
  python check_error_logging.py --selftest
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
import sys
import tempfile
from typing import Iterable, List, Optional, Sequence, Set, Tuple


SOURCE_EXTENSIONS: Set[str] = {
    ".h", ".hpp", ".hh", ".hxx",
    ".c", ".cc", ".cpp", ".cxx",
    ".hip", ".cuh",
}

EXCLUDED_DIRS: Set[str] = {
    "third_party",
    "_deps",
    ".git",
    "__pycache__",
    "tests",
    "scripts",
}

AUDITED_SUBDIRS: Tuple[str, ...] = ("core", "server", "engine")

# Diagnostic / flushed stderr emission markers recognized inside an error handler block.
LOG_EMISSION_RE = re.compile(
    r"\b(?:"
    r"log_diag_error|"
    r"log_diag_warn|"
    r"emit_diagnostic|"
    r"log_error|"
    r"log_printf|"
    r"log_message|"
    r"format_hip_diagnostic|"
    r"format_auth_failure"
    r")\s*\(|"
    r"\b(?:std::)?cerr\s*<<|"
    r"\b(?:std::)?fprintf\s*\(\s*stderr\b",
)

# `set_json_response(res, <status_expr>, ...)` call site.
SET_JSON_RESP_RE = re.compile(r"\bset_json_response\s*\(")

# `res.status = 5xx;` assignment.
RES_STATUS_5XX_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\.\s*status\s*=\s*(5\d\d)\s*;")

# `catch (...) {` header.
CATCH_HEADER_RE = re.compile(r"\bcatch\s*\([^)]*\)\s*\{")

# Explicit intentional empty-catch marker in raw comment text.
INTENTIONAL_CATCH_COMMENT_RE = re.compile(r"(?://|/\*)\s*intentional\s*:", re.IGNORECASE)

# Declarations of `hipError_t <name>` (local variable or function parameter).
HIP_ERR_DECL_RE = re.compile(
    r"\b(?:const\s+)?hipError_t\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)

# Direct HIP runtime call expressions returning hipError_t used inside casts/to_string.
DIRECT_HIP_CALL_PAT = (
    r"hip(?:GetLastError|PeekAtLastError|Malloc|Free|HostMalloc|HostFree|Memcpy|MemcpyAsync|"
    r"Memcpy2DAsync|Memset|MemsetAsync|StreamSynchronize|StreamQuery|StreamCreateWithFlags|"
    r"EventSynchronize|EventRecord|EventElapsedTime|GraphLaunch|GraphInstantiate|"
    r"ModuleLoad|ModuleLoadData|ModuleLaunchKernel|DeviceSynchronize|SetDevice|GetDevice|"
    r"GetDeviceCount|GetDeviceProperties|MemGetInfo)\s*\([^()]*\)"
)

DIRECT_RAW_HIP_RE = re.compile(
    r"(?:"
    r"static_cast\s*<\s*(?:unsigned\s+)?(?:int|long|int32_t|uint32_t|size_t)\s*>\s*\(\s*" + DIRECT_HIP_CALL_PAT + r"\s*\)|"
    r"std::to_string\s*\(\s*" + DIRECT_HIP_CALL_PAT + r"\s*\)|"
    r"\(\s*(?:unsigned\s+)?(?:int|long|int32_t|uint32_t)\s*\)\s*" + DIRECT_HIP_CALL_PAT +
    r")"
)

HIP_SYMBOLIC_RE = re.compile(r"\bhipGetError(?:Name|String)\s*\(")
HIP_GET_ERROR_STRING_RE = re.compile(r"\bhipGetErrorString\s*\(")
HIP_GET_ERROR_NAME_RE = re.compile(r"\bhipGetErrorName\s*\(")


@dataclasses.dataclass(frozen=True)
class LoggingViolation:
    location: str
    kind: str
    detail: str


def _offset_to_line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def strip_cxx_comments_and_strings(source: str) -> Tuple[str, str]:
    """Return (code_without_comments, structure_mask).

    - `code_without_comments`: replaces `//` and `/* ... */` comments with spaces while
      preserving string literals and exact 1-based line numbers / character offsets.
    - `structure_mask`: additionally replaces contents of string/char literals with spaces
      so brace/paren matching never gets fooled by `{`, `}`, `(`, `)` inside strings.
    """
    no_comments: List[str] = []
    mask: List[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            start = i
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            spaces = " " * (i - start)
            no_comments.append(spaces)
            mask.append(spaces)
            continue
        # Block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            no_comments.append("  ")
            mask.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    no_comments.append("  ")
                    mask.append("  ")
                    i += 2
                    break
                rep = "\n" if source[i] == "\n" else " "
                no_comments.append(rep)
                mask.append(rep)
                i += 1
            continue
        # Raw string literal R"delim(...)delim"
        if ch == "R" and i + 1 < n and source[i + 1] == '"':
            lp = source.find("(", i + 2)
            if lp != -1:
                delim = source[i + 2 : lp]
                if len(delim) <= 16 and not any(c in delim for c in " \t\r\n\\()"):
                    end_marker = ")" + delim + '"'
                    end_pos = source.find(end_marker, lp + 1)
                    if end_pos != -1:
                        end_idx = end_pos + len(end_marker)
                        lit = source[i:end_idx]
                        no_comments.append(lit)
                        mask.append("".join("\n" if c == "\n" else " " for c in lit))
                        i = end_idx
                        continue
        # Double-quoted string literal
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
            lit = source[start:i]
            no_comments.append(lit)
            mask.append('"' + "".join("\n" if c == "\n" else " " for c in lit[1:-1]) + ('"' if len(lit) > 1 else ""))
            continue
        # Single-quoted char literal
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
            lit = source[start:i]
            no_comments.append(lit)
            mask.append("'" + "".join("\n" if c == "\n" else " " for c in lit[1:-1]) + ("'" if len(lit) > 1 else ""))
            continue
        no_comments.append(ch)
        mask.append(ch)
        i += 1
    return "".join(no_comments), "".join(mask)


def find_matching_delim(mask: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close delimiter, or -1 if unmatched."""
    depth = 0
    n = len(mask)
    for i in range(open_idx, n):
        c = mask[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def find_enclosing_brace_span(mask: str, pos: int) -> Tuple[int, int]:
    """Return (open_brace_idx, close_brace_idx) of innermost `{ ... }` enclosing `pos`."""
    depth = 0
    open_idx = -1
    for i in range(pos - 1, -1, -1):
        c = mask[i]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth == 0:
                open_idx = i
                break
            depth -= 1
    if open_idx < 0:
        return (0, len(mask))
    close_idx = find_matching_delim(mask, open_idx, "{", "}")
    if close_idx < 0:
        close_idx = len(mask) - 1
    return (open_idx, close_idx + 1)


def split_top_level_args(arg_text: str, arg_mask: str) -> List[str]:
    """Split a call's argument list on top-level commas."""
    parts: List[str] = []
    depth_p = 0
    depth_b = 0
    depth_s = 0
    start = 0
    for idx, ch in enumerate(arg_mask):
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b -= 1
        elif ch == "[":
            depth_s += 1
        elif ch == "]":
            depth_s -= 1
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_s == 0:
            parts.append(arg_text[start:idx].strip())
            start = idx + 1
    parts.append(arg_text[start:].strip())
    return parts


def _is_function_signature(clean: str, match_start: int) -> bool:
    """Return True if `set_json_response(` is a declaration/definition rather than a call."""
    prefix = clean[max(0, match_start - 32) : match_start].rstrip()
    return bool(re.search(r"\b(?:void|bool|int|auto)\s*$", prefix))


def _status_arg_can_be_5xx(status_expr: str) -> Tuple[bool, str]:
    """Classify whether the 2nd arg to set_json_response can be an HTTP 5xx code."""
    s = status_expr.strip()
    if re.fullmatch(r"\d+", s):
        val = int(s)
        if 500 <= val <= 599:
            return True, f"HTTP {val}"
        return False, ""
    if "status_to_http_code" in s or re.fullmatch(r"(?:http_code|status_code|code|status)", s):
        return True, f"dynamic status '{s}' (may emit HTTP 5xx)"
    return False, ""


def _check_unlogged_http_5xx(
    clean: str,
    mask: str,
    rel_path: str,
) -> List[LoggingViolation]:
    violations: List[LoggingViolation] = []

    for m in SET_JSON_RESP_RE.finditer(mask):
        if _is_function_signature(clean, m.start()):
            continue
        open_p = m.end() - 1
        close_p = find_matching_delim(mask, open_p, "(", ")")
        if close_p < 0:
            continue
        args = split_top_level_args(clean[open_p + 1 : close_p], mask[open_p + 1 : close_p])
        if len(args) < 2:
            continue
        can_5xx, label = _status_arg_can_be_5xx(args[1])
        if not can_5xx:
            continue

        blk_start, blk_end = find_enclosing_brace_span(mask, m.start())
        blk_text = clean[blk_start:blk_end]
        if not LOG_EMISSION_RE.search(blk_text):
            line_no = _offset_to_line(clean, m.start())
            violations.append(
                LoggingViolation(
                    location=f"{rel_path}:{line_no}",
                    kind="UNLOGGED_HTTP_5XX",
                    detail=(
                        f"set_json_response(..., {args[1]}, ...) [{label}] has no flushed "
                        f"diagnostic/stderr error log in its enclosing error handler block"
                    ),
                )
            )

    for m in RES_STATUS_5XX_RE.finditer(mask):
        blk_start, blk_end = find_enclosing_brace_span(mask, m.start())
        blk_text = clean[blk_start:blk_end]
        if not LOG_EMISSION_RE.search(blk_text):
            line_no = _offset_to_line(clean, m.start())
            violations.append(
                LoggingViolation(
                    location=f"{rel_path}:{line_no}",
                    kind="UNLOGGED_HTTP_5XX",
                    detail=(
                        f"HTTP {m.group(1)} response assignment has no flushed diagnostic/stderr "
                        f"error log in its enclosing error handler block"
                    ),
                )
            )

    return violations


def _check_empty_catch_blocks(
    raw: str,
    clean: str,
    mask: str,
    rel_path: str,
) -> List[LoggingViolation]:
    violations: List[LoggingViolation] = []

    for m in CATCH_HEADER_RE.finditer(mask):
        open_b = m.end() - 1
        close_b = find_matching_delim(mask, open_b, "{", "}")
        if close_b < 0:
            continue
        raw_body = raw[open_b + 1 : close_b]
        clean_body = clean[open_b + 1 : close_b]

        # Remove harmless empty statements and `(void)ex;` casts when testing emptiness.
        stripped = re.sub(r"\(\s*void\s*\)\s*[A-Za-z_][A-Za-z0-9_]*\s*;", "", clean_body)
        stripped = re.sub(r"[\s;]+", "", stripped)
        if stripped:
            continue

        if INTENTIONAL_CATCH_COMMENT_RE.search(raw_body):
            continue

        line_no = _offset_to_line(raw, m.start())
        header_snippet = raw[m.start() : open_b + 1].strip()
        violations.append(
            LoggingViolation(
                location=f"{rel_path}:{line_no}",
                kind="EMPTY_CATCH_BLOCK",
                detail=(
                    f"silent empty catch block '{header_snippet} }}' swallows errors "
                    f"(log an actionable diagnostic, return core::Status, or document '// intentional: ...')"
                ),
            )
        )

    return violations


def _check_raw_hip_error_codes(
    clean: str,
    mask: str,
    rel_path: str,
) -> List[LoggingViolation]:
    violations: List[LoggingViolation] = []
    seen_lines: Set[int] = set()

    # 1. Direct casts / to_string on hipXxx() calls without hipGetErrorName/hipGetErrorString.
    for m in DIRECT_RAW_HIP_RE.finditer(clean):
        blk_start, blk_end = find_enclosing_brace_span(mask, m.start())
        blk_text = clean[blk_start:blk_end]
        if HIP_SYMBOLIC_RE.search(blk_text):
            continue
        line_no = _offset_to_line(clean, m.start())
        if line_no not in seen_lines:
            seen_lines.add(line_no)
            violations.append(
                LoggingViolation(
                    location=f"{rel_path}:{line_no}",
                    kind="RAW_HIP_ERROR_CODE",
                    detail=(
                        f"raw numeric hipError_t formatting '{m.group(0).strip()}' without "
                        f"hipGetErrorName() / hipGetErrorString()"
                    ),
                )
            )

    # 2. Named `hipError_t <var>` variables formatted as bare integers without symbolic lookup.
    for decl in HIP_ERR_DECL_RE.finditer(clean):
        var_name = decl.group(1)
        # Skip type aliases / struct fields / unused keywords
        if var_name in {"hipSuccess", "hipErrorUnknown"}:
            continue
        # Check if this is a function parameter: `(... hipError_t err ... ) [const/noexcept] {`
        # If so, scope strictly to THAT function body (even inside namespaces/classes).
        blk_start, blk_end = find_enclosing_brace_span(mask, decl.start())
        scan_start = decl.end()
        # Look forward for ')' before any ';' or '{'
        paren_close = mask.find(")", decl.end())
        semi_pos = mask.find(";", decl.end())
        brace_pos = mask.find("{", decl.end())
        if (
            paren_close != -1
            and (semi_pos == -1 or paren_close < semi_pos)
            and (brace_pos == -1 or paren_close < brace_pos)
        ):
            after_paren = mask[paren_close + 1 : paren_close + 64]
            m_fn_brace = re.match(r"\s*(?:const\b|noexcept(?:\s*\([^)]*\))?\b|override\b|final\b|\s)*\{", after_paren)
            if m_fn_brace:
                fn_open = paren_close + 1 + m_fn_brace.end() - 1
                fn_close = find_matching_delim(mask, fn_open, "{", "}")
                if fn_close != -1:
                    scan_start = fn_open
                    blk_end = fn_close + 1
        scope_text = clean[scan_start:blk_end]
        if not scope_text:
            continue

        esc = re.escape(var_name)
        raw_use_re = re.compile(
            rf"static_cast\s*<\s*(?:unsigned\s+)?(?:int|long|int32_t|uint32_t|size_t)\s*>\s*\(\s*{esc}\s*\)|"
            rf"\(\s*(?:unsigned\s+)?(?:int|long|int32_t|uint32_t)\s*\)\s*{esc}\b|"
            rf"\bstd::to_string\s*\(\s*{esc}\s*\)|"
            rf"\b(?:std::)?(?:f?printf|snprintf)\s*\([^;]*%[0-9.#+-]*(?:l|ll|h|hh)?[diuxX][^;]*,\s*{esc}\b|"
            rf"<<\s*{esc}\b"
        )
        sym_var_re = re.compile(rf"\bhipGetError(?:Name|String)\s*\(\s*{esc}\s*\)")

        for use_m in raw_use_re.finditer(scope_text):
            abs_pos = scan_start + use_m.start()
            inner_start, inner_end = find_enclosing_brace_span(mask, abs_pos)
            inner_text = clean[inner_start:inner_end]
            if sym_var_re.search(inner_text):
                continue
            line_no = _offset_to_line(clean, abs_pos)
            if line_no not in seen_lines:
                seen_lines.add(line_no)
                violations.append(
                    LoggingViolation(
                        location=f"{rel_path}:{line_no}",
                        kind="RAW_HIP_ERROR_CODE",
                        detail=(
                            f"raw numeric formatting of hipError_t '{var_name}' ('{use_m.group(0).strip()}') "
                            f"without hipGetErrorName({var_name}) / hipGetErrorString({var_name})"
                        ),
                    )
                )

    return violations


def _check_bare_hip_error_string(
    clean: str,
    mask: str,
    rel_path: str,
) -> List[LoggingViolation]:
    """Flag bare hipGetErrorString(err) calls lacking hipGetErrorName(...) in the same block (F-DIAG-01)."""
    violations: List[LoggingViolation] = []
    seen_lines: Set[int] = set()
    for m in HIP_GET_ERROR_STRING_RE.finditer(clean):
        blk_start, blk_end = find_enclosing_brace_span(mask, m.start())
        blk_text = clean[blk_start:blk_end]
        if HIP_GET_ERROR_NAME_RE.search(blk_text):
            continue
        line_no = _offset_to_line(clean, m.start())
        if line_no not in seen_lines:
            seen_lines.add(line_no)
            violations.append(
                LoggingViolation(
                    location=f"{rel_path}:{line_no}",
                    kind="BARE_HIP_ERROR_STRING",
                    detail=(
                        "bare hipGetErrorString(...) without hipGetErrorName(...) omits symbolic "
                        "'hipError*' name and GPU diagnostic context (use runtime::hip_error_status() / "
                        "format_hip_diagnostic() or pair with hipGetErrorName())"
                    ),
                )
            )
    return violations


def audit_source_text(text: str, rel_path: str) -> List[LoggingViolation]:
    clean, mask = strip_cxx_comments_and_strings(text)
    violations: List[LoggingViolation] = []
    violations.extend(_check_unlogged_http_5xx(clean, mask, rel_path))
    violations.extend(_check_empty_catch_blocks(text, clean, mask, rel_path))
    violations.extend(_check_raw_hip_error_codes(clean, mask, rel_path))
    violations.extend(_check_bare_hip_error_string(clean, mask, rel_path))
    return violations


def is_excluded_dir(name: str) -> bool:
    return name in EXCLUDED_DIRS or name.startswith("build")


def iter_audited_files(root: pathlib.Path) -> Iterable[pathlib.Path]:
    for sub in AUDITED_SUBDIRS:
        sub_dir = root / sub
        if not sub_dir.is_dir():
            continue
        for path in sorted(sub_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SOURCE_EXTENSIONS:
                continue
            rel_parts = path.relative_to(root).parts
            if any(is_excluded_dir(part) for part in rel_parts[:-1]):
                continue
            yield path


def audit_tree(root: pathlib.Path) -> Tuple[List[LoggingViolation], int]:
    violations: List[LoggingViolation] = []
    checked = 0
    for path in iter_audited_files(root):
        checked += 1
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            violations.append(LoggingViolation(rel, "READ_ERROR", str(exc)))
            continue
        violations.extend(audit_source_text(text, rel))
    return violations, checked


def run_selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "core" / "src").mkdir(parents=True)
        (root / "server" / "src").mkdir(parents=True)
        (root / "engine" / "src" / "runtime").mkdir(parents=True)

        # 1. Clean fixture (logged HTTP 500, logged catch, documented intentional catch, symbolic HIP error)
        clean_core = root / "core" / "src" / "clean_core.cpp"
        clean_core.write_text(
            "void probe_ok() {\n"
            "    try { work(); } catch (const std::exception& ex) {\n"
            "        core::log_diag_warn(\"core\", \"probe\", \"err\", ex.what(), \"Fix\");\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        clean_server = root / "server" / "src" / "http_clean.cpp"
        clean_server.write_text(
            "void handle(Response& res, Status st) {\n"
            "    if (!st.ok()) {\n"
            "        core::log_diag_error(\"server\", \"http\", \"fail\", st.to_string(), \"Fix it\");\n"
            "        set_json_response(res, 500, format_error_json(\"server_error\", st.message));\n"
            "        return;\n"
            "    }\n"
            "    try { parse(); } catch (const std::exception& ex) {\n"
            "        core::log_diag_warn(\"server\", \"http\", \"bad\", ex.what(), \"Fix\");\n"
            "    }\n"
            "    try { cleanup(); } catch (...) { /* intentional: noexcept destructor cleanup */ }\n"
            "    set_json_response(res, 200, ok_json());\n"
            "    set_json_response(res, 400, bad_json());\n"
            "}\n",
            encoding="utf-8",
        )
        clean_engine = root / "engine" / "src" / "runtime" / "hip_clean.cpp"
        clean_engine.write_text(
            "Status check_hip(hipError_t err) {\n"
            "    if (err != hipSuccess) {\n"
            "        const char* n = hipGetErrorName(err);\n"
            "        const char* s = hipGetErrorString(err);\n"
            "        return Status::Error(ErrorCode::InternalError, std::string(n) + \": \" + s);\n"
            "    }\n"
            "    return Status::Ok();\n"
            "}\n",
            encoding="utf-8",
        )
        v_clean, n_clean = audit_tree(root)
        assert v_clean == [], f"Expected clean fixture to pass, got: {v_clean}"
        assert n_clean == 3, f"Expected 3 files audited, got {n_clean}"
        assert main(["--root", str(root)]) == 0, "Expected CLI exit 0 on clean fixture"

        # 2. Violation 1: Unlogged HTTP 500 / dynamic 5xx / res.status = 503
        bad_http = root / "server" / "src" / "bad_http.cpp"
        bad_http.write_text(
            "void bad1(Response& res) {\n"
            "    set_json_response(res, 500, format_error_json(\"server_error\", \"boom\"));\n"
            "}\n"
            "void bad2(Response& res, Status st) {\n"
            "    set_json_response(res, status_to_http_code(st.code), format_error_json(\"err\", st.message));\n"
            "}\n"
            "void bad3(Response& res) {\n"
            "    res.status = 503;\n"
            "}\n",
            encoding="utf-8",
        )
        v1, _ = audit_tree(root)
        assert len(v1) == 3 and all(v.kind == "UNLOGGED_HTTP_5XX" for v in v1), (
            f"Expected 3 UNLOGGED_HTTP_5XX violations, got: {v1}"
        )
        assert main(["--root", str(root)]) == 1, "Expected exit 1 on unlogged HTTP 5xx"
        bad_http.unlink()

        # 3. Violation 2: Empty catch (...) {} and catch (const std::exception& e) { (void)e; }
        bad_catch = root / "server" / "src" / "bad_catch.cpp"
        bad_catch.write_text(
            "void silent() {\n"
            "    try { work(); } catch (...) {}\n"
            "    try { work2(); } catch (const std::exception& e) { (void)e; }\n"
            "}\n",
            encoding="utf-8",
        )
        v2, _ = audit_tree(root)
        assert len(v2) == 2 and all(v.kind == "EMPTY_CATCH_BLOCK" for v in v2), (
            f"Expected 2 EMPTY_CATCH_BLOCK violations, got: {v2}"
        )
        assert main(["--root", str(root)]) == 1, "Expected exit 1 on empty catch block"
        bad_catch.unlink()

        # 4. Violation 3: Raw numeric hipError_t formatting (cast, to_string, printf, stream, direct call)
        bad_hip = root / "engine" / "src" / "runtime" / "bad_hip.cpp"
        bad_hip.write_text(
            "namespace test_ns {\n"
            "void bad_hip_a() {\n"
            "    hipError_t err = hipMalloc(&p, 64);\n"
            "    std::string m = \"hip failed: \" + std::to_string(err);\n"
            "}\n"
            "void bad_hip_b(hipError_t herr) {\n"
            "    std::cerr << \"code=\" << static_cast<int>(herr) << \"\\n\";\n"
            "}\n"
            "void bad_hip_c() {\n"
            "    int c = static_cast<int>(hipGetLastError());\n"
            "    (void)c;\n"
            "}\n"
            "void bad_hip_d() {\n"
            "    hipError_t rc = hipStreamSynchronize(s);\n"
            "    fprintf(stderr, \"sync failed %d\\n\", rc);\n"
            "}\n"
            "void bad_hip_e(hipError_t e2) noexcept {\n"
            "    std::cerr << e2;\n"
            "}\n"
            "void unrelated_int_fn(int herr) {\n"
            "    std::string ok = std::to_string(herr);\n"
            "}\n"
            "} // namespace test_ns\n",
            encoding="utf-8",
        )
        v3, _ = audit_tree(root)
        assert len(v3) == 5 and all(v.kind == "RAW_HIP_ERROR_CODE" for v in v3), (
            f"Expected 5 RAW_HIP_ERROR_CODE violations (and 0 false positives on int herr), got: {v3}"
        )
        assert main(["--root", str(root)]) == 1, "Expected exit 1 on raw numeric hipError_t"
        bad_hip.unlink()

        # 5. Violation 4 (F-DIAG-01): Bare hipGetErrorString(err) without hipGetErrorName(err)
        bare_hip = root / "engine" / "src" / "runtime" / "bare_hip.cpp"
        bare_hip.write_text(
            "Status bad_bare(hipError_t err) {\n"
            "    if (err != hipSuccess) {\n"
            "        return Status::Error(ErrorCode::InternalError, hipGetErrorString(err));\n"
            "    }\n"
            "    return Status::Ok();\n"
            "}\n",
            encoding="utf-8",
        )
        v4, _ = audit_tree(root)
        assert len(v4) == 1 and v4[0].kind == "BARE_HIP_ERROR_STRING", (
            f"Expected 1 BARE_HIP_ERROR_STRING violation, got: {v4}"
        )
        assert main(["--root", str(root)]) == 1, "Expected exit 1 on bare hipGetErrorString"
        bare_hip.unlink()

        # 6. Violation 5 (F-DIAG-03): core/src/ is audited too (empty catch in core/src/ caught!)
        bad_core = root / "core" / "src" / "bad_core.cpp"
        bad_core.write_text("void f() { try { g(); } catch (...) {} }\n", encoding="utf-8")
        v5, _ = audit_tree(root)
        assert len(v5) == 1 and v5[0].kind == "EMPTY_CATCH_BLOCK", (
            f"Expected 1 EMPTY_CATCH_BLOCK violation in core/src, got: {v5}"
        )
        bad_core.unlink()

        assert main(["--root", str(root)]) == 0, "Expected exit 0 after removing injected violations"

    print("[check_error_logging] self-test PASS (clean + UNLOGGED_HTTP_5XX + EMPTY_CATCH_BLOCK + RAW_HIP_ERROR_CODE + BARE_HIP_ERROR_STRING + core/)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Valinor WP-H5 Error-Logging Contract Static Auditor (Mandate #6)"
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to valinor/ root directory",
    )
    parser.add_argument(
        "--selftest",
        "--self-test",
        dest="selftest",
        action="store_true",
        help="Run built-in synthetic self-test covering all 3 violation categories",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    root = args.root.resolve()
    violations, checked = audit_tree(root)
    if violations:
        print(
            f"[check_error_logging] FAIL ({len(violations)} violation(s) under {root}):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  - {v.location} [{v.kind}]: {v.detail}", file=sys.stderr)
        return 1

    print(f"[check_error_logging] PASS ({checked} core/server/engine files audited, 0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
