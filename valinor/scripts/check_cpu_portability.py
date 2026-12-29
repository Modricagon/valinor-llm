#!/usr/bin/env python3
"""WP-H1 Base-System & CPU Portability Gate (Mandate #2).

Verifies that Valinor Native remains 100% portable across ANY x86-64 (SSE4.2 /
x86-64-v2 baseline) or ARM64 host CPU, RAM tier, OS, and PCIe generation:

  1. CMake & Source Global ISA Audit:
     - Bans global `-march=native`, `-mtune=native`, `-mcpu=native`, `-mavx*`,
       `-mavx2`, `-mavx512*`, `-mfma`, `-mf16c`, `/arch:AVX*`, and non-portable
       x86-64-v3/v4/microarch flags in CMakeLists.txt / *.cmake files.
     - Allows future M3+ multi-ISA CPU kernels ONLY when explicitly isolated to
       per-file `set_source_files_properties(...)` on ISA-suffixed translation
       units (`*_avx2.cpp`, `*_avx512*.cpp`, `*_fma.cpp`, `*_neon.cpp`, `*_sve.cpp`)
       intended for runtime CPUID dispatch.
     - Flags unguarded AVX2/AVX-512 `#pragma` target directives in baseline C++ files.

  2. Optional Object / Disassembly ISA Leak Inspection (`--obj`, `--obj-dir`):
     - Disassembles baseline host object files (`.o` / `.obj`) via `llvm-objdump`
       and verifies zero AVX2/AVX-512/FMA instruction leakage (`ymm*`, `zmm*`,
       `{%k1..7}`, `vfmadd*`, `vfmsub*`, `vfnmadd*`, `vfnmsub*`, `vpbroadcast*`,
       `vperm2i128`, `vpdpbusd`, `vgather*`) into baseline / `*_sse42.*` objects.

  3. Hardcoded Test-Rig Host Assumptions Audit:
     - Strips C/C++ comments (`//`, `/* ... */`) and CMake `#` comments while
       preserving exact 1-based line numbers and string literals.
     - Flags hardcoded test-rig host paths (`C:\\Models`, `C:\\Users\\Chris`,
       `/root/`, `192.168.1.235`), hardcoded CPU model strings (`Ryzen`, `EPYC`,
       `Threadripper`, `Core i9`, etc.), and hardcoded PCIe Gen 5 bandwidth
       constants in production C++/CMake code (outside `tests/`, `scripts/`,
       and calibration fallback tables).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Iterable, List, Optional, Sequence, Set, Tuple


SOURCE_EXTENSIONS: Set[str] = {
    ".h", ".hpp", ".hh", ".hxx",
    ".c", ".cc", ".cpp", ".cxx",
    ".hip", ".cuh",
}

OBJECT_EXTENSIONS: Set[str] = {
    ".o", ".obj",
}

EXCLUDED_DIRS: Set[str] = {
    "third_party",
    "_deps",
    ".git",
    "__pycache__",
}

# Suffixed multi-ISA TUs permitted to carry per-file ISA flags behind runtime CPUID dispatch.
MULTI_ISA_TU_SUFFIX_RE = re.compile(
    r"(?:_avx2|_avx512[a-z0-9_]*|_fma|_neon|_sve[0-9]*)\.(?:c|cc|cpp|cxx|h|hpp|o|obj)$",
    re.IGNORECASE,
)

# Forbidden global ISA flags in CMake files.
FORBIDDEN_ISA_FLAG_RE = re.compile(
    r"(?:(?<=[\s\"'(;])|^)("
    r"-march=native|"
    r"-mtune=native|"
    r"-mcpu=native|"
    r"-march=x86-64-v[34]|"
    r"-march=(?:znver\d+|skylake(?:-avx512)?|icelake-[a-z]+|tigerlake|alderlake|raptorlake|sapphirerapids|emerald-rapids|graniterapids|haswell|broadwell|cannonlake|cascadelake|cooperlake)|"
    r"-mavx512[a-z0-9_-]*|"
    r"-mavx2\b|"
    r"-mavx\b|"
    r"-mfma\b|"
    r"-mf16c\b|"
    r"/arch:AVX(?:2|512)?\b"
    r")(?=$|[\s\"');,])",
    re.IGNORECASE,
)

# Match multi-line CMake set_source_files_properties(...) invocations.
SET_SOURCE_PROPS_RE = re.compile(
    r"set_source_files_properties\s*\((.*?)\)",
    re.DOTALL | re.IGNORECASE,
)

# Forbidden unguarded C++ pragma target forcing AVX2/AVX-512 in baseline files.
FORBIDDEN_CXX_PRAGMA_RE = re.compile(
    r"^\s*#\s*pragma\s+(?:GCC|clang)\s+target\s*\([^)]*(?:avx2|avx512|fma)",
    re.IGNORECASE,
)

# Disassembly AVX2/AVX-512/FMA leak patterns (x86-64 AT&T and Intel syntax).
DISASM_AVX_REG_RE = re.compile(r"\b(?:%[yz]mm\d+|[yz]mm\d+|\{%k[1-7]\})\b", re.IGNORECASE)
DISASM_AVX_OP_RE = re.compile(
    r"\b(?:vfmadd[0-9a-z]*|vfmsub[0-9a-z]*|vfnmadd[0-9a-z]*|vfnmsub[0-9a-z]*|"
    r"vpbroadcast[a-z0-9]*|vperm2i128|vperm2f128|vpdpbusd[s]?|vgather[a-z0-9]*|"
    r"kmov[bwdq])\b",
    re.IGNORECASE,
)
DISASM_X86_HINT_RE = re.compile(
    r"file format\s+(?:elf64-x86-64|coff-x86-64|mach-o 64-bit x86-64|pe-x86-64)",
    re.IGNORECASE,
)
# Third-party header-only runtime CPUID-dispatched SIMD helpers (e.g. nlohmann::json v3.12+
# internal vector_utf8_run_avx2 gated by __attribute__((target("avx2"))) + runtime CPUID).
DISASM_THIRDPARTY_CPUID_FN_RE = re.compile(
    r"(?:nlohmann|json_abi)[^\n]*(?:_avx2|_avx512)|(?:_avx2|_avx512)[^\n]*(?:nlohmann|json_abi)",
    re.IGNORECASE,
)

# Hardcoded test-rig host path / IP / CPU model / PCIe Gen 5 patterns (constructed cleanly
# so this script never triggers false positives if scanned itself).
HARDCODED_HOST_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "hardcoded Windows Models path",
        re.compile(r"[A-Za-z]:[/\\]{1,2}" + "Mod" + r"els(?:[/\\]|\"|'|$)", re.IGNORECASE),
    ),
    (
        "hardcoded user home path",
        re.compile(r"[A-Za-z]:[/\\]{1,2}Users[/\\]{1,2}" + "Chr" + r"is\b", re.IGNORECASE),
    ),
    (
        "hardcoded /root/ path",
        re.compile(r"(?:[\"'(\s]|^)/" + "ro" + r"ot/[A-Za-z0-9_.-]+"),
    ),
    (
        "hardcoded test-rig LAN IP",
        re.compile(r"\b192\.168\.1\." + r"235\b"),
    ),
]

HARDCODED_CPU_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("hardcoded CPU brand (AMD consumer)", re.compile(r"\b" + "Ryz" + r"en\b", re.IGNORECASE)),
    ("hardcoded CPU brand (AMD server)", re.compile(r"\b" + "EP" + r"YC\b", re.IGNORECASE)),
    ("hardcoded CPU brand (AMD HEDT)", re.compile(r"\b" + "Thread" + r"ripper\b", re.IGNORECASE)),
    ("hardcoded CPU brand (Intel Core)", re.compile(r"\b" + "Co" + r"re\s+(?:i[3579]|Ultra)\b", re.IGNORECASE)),
    ("hardcoded CPU brand (Intel Xeon)", re.compile(r"\b" + "Xe" + r"on\b", re.IGNORECASE)),
]

HARDCODED_PCIE5_RE = re.compile(
    r"(?:\b(?:k?PcieGen5|PCIE_GEN5|pcie_gen5)[A-Za-z0-9_]*\b|"
    r"(?:pcie|gen5|gen_5)[^\n;]{0,40}\b(?:63(?:\.0)?|64(?:\.0)?|56(?:\.0)?)\b)",
    re.IGNORECASE,
)

# Production files legitimately containing analytic hardware fallback tables (exempt from PCIe constant check).
CALIBRATION_FALLBACK_FILES: Set[str] = {
    "core/src/calibration.cpp",
    "core/src/hw_probe.cpp",
}


@dataclasses.dataclass(frozen=True)
class PortabilityViolation:
    location: str
    kind: str
    detail: str


def is_excluded_dir(name: str) -> bool:
    return name in EXCLUDED_DIRS or name.startswith("build")


def is_under_dir(rel_parts: Tuple[str, ...], top_dir: str) -> bool:
    return len(rel_parts) > 0 and rel_parts[0] == top_dir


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


def strip_cmake_comments_preserve_lines(source: str) -> str:
    """Strip CMake # line comments (outside double quotes) while preserving exact line numbers."""
    out_lines: List[str] = []
    for line in source.splitlines():
        in_quote = False
        escaped = False
        cut_idx = len(line)
        for idx, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_quote:
                escaped = True
                continue
            if ch == '"':
                in_quote = not in_quote
                continue
            if ch == "#" and not in_quote:
                cut_idx = idx
                break
        out_lines.append(line[:cut_idx])
    return "\n".join(out_lines)


def _offset_to_line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _find_allowed_per_file_isa_spans(cmake_clean: str) -> List[Tuple[int, int]]:
    """Return character spans inside `set_source_files_properties(...)` where EVERY listed
    source file is an explicitly ISA-suffixed translation unit (`*_avx2.cpp`, `*_avx512*.cpp`, etc.)."""
    allowed: List[Tuple[int, int]] = []
    for m in SET_SOURCE_PROPS_RE.finditer(cmake_clean):
        body = m.group(1)
        prop_match = re.search(r"\bPROPERTIES\b", body, re.IGNORECASE)
        if not prop_match:
            continue
        files_part = body[: prop_match.start()]
        # Tokenize file list (stripping quotes and variable wrappers if simple path)
        tokens = [tok.strip('"').strip("'") for tok in files_part.split() if tok.strip()]
        # Strip optional DIRECTORY / TARGET_DIRECTORY clauses if present
        file_tokens = [t for t in tokens if "." in pathlib.Path(t).name]
        if file_tokens and all(MULTI_ISA_TU_SUFFIX_RE.search(t) for t in file_tokens):
            allowed.append((m.start(), m.end()))
    return allowed


def audit_cmake_text(text: str, rel_path: str, check_hardcoded: bool = True) -> List[PortabilityViolation]:
    """Audit a single CMakeLists.txt or *.cmake file for ISA flags and hardcoded host paths."""
    violations: List[PortabilityViolation] = []
    clean = strip_cmake_comments_preserve_lines(text)
    allowed_spans = _find_allowed_per_file_isa_spans(clean)

    for m in FORBIDDEN_ISA_FLAG_RE.finditer(clean):
        pos = m.start(1)
        if any(lo <= pos < hi for lo, hi in allowed_spans):
            continue
        line_no = _offset_to_line(clean, pos)
        violations.append(
            PortabilityViolation(
                location=f"{rel_path}:{line_no}",
                kind="GLOBAL_ISA_FLAG",
                detail=(
                    f"forbidden global ISA flag '{m.group(1)}' breaks portable x86-64-v2/SSE4.2 & ARM64 builds "
                    f"(use per-file set_source_files_properties on *_avx2.cpp / *_avx512.cpp behind runtime CPUID dispatch)"
                ),
            )
        )

    if check_hardcoded:
        for line_no, line in enumerate(clean.splitlines(), start=1):
            for label, pat in HARDCODED_HOST_PATTERNS:
                if pat.search(line):
                    violations.append(
                        PortabilityViolation(
                            location=f"{rel_path}:{line_no}",
                            kind="HARDCODED_HOST_PATH",
                            detail=f"{label}: {line.strip()}",
                        )
                    )
    return violations


def audit_cxx_text(
    text: str,
    rel_path: str,
    is_test_file: bool = False,
) -> List[PortabilityViolation]:
    """Audit a C/C++/HIP source or header file for unguarded ISA pragmas and hardcoded host assumptions."""
    violations: List[PortabilityViolation] = []
    clean = strip_cxx_comments_preserve_lines(text)
    is_multi_isa_tu = bool(MULTI_ISA_TU_SUFFIX_RE.search(rel_path))

    for line_no, line in enumerate(clean.splitlines(), start=1):
        if not is_multi_isa_tu and FORBIDDEN_CXX_PRAGMA_RE.search(line):
            violations.append(
                PortabilityViolation(
                    location=f"{rel_path}:{line_no}",
                    kind="UNGUARDED_ISA_PRAGMA",
                    detail=f"higher-ISA target pragma in baseline translation unit: {line.strip()}",
                )
            )

        if is_test_file:
            continue

        for label, pat in HARDCODED_HOST_PATTERNS:
            if pat.search(line):
                violations.append(
                    PortabilityViolation(
                        location=f"{rel_path}:{line_no}",
                        kind="HARDCODED_HOST_PATH",
                        detail=f"{label}: {line.strip()}",
                    )
                )

        for label, pat in HARDCODED_CPU_PATTERNS:
            if pat.search(line):
                violations.append(
                    PortabilityViolation(
                        location=f"{rel_path}:{line_no}",
                        kind="HARDCODED_CPU_MODEL",
                        detail=f"{label}: {line.strip()}",
                    )
                )

        if rel_path not in CALIBRATION_FALLBACK_FILES and HARDCODED_PCIE5_RE.search(line):
            violations.append(
                PortabilityViolation(
                    location=f"{rel_path}:{line_no}",
                    kind="HARDCODED_PCIE_GEN5",
                    detail=f"hardcoded PCIe Gen 5 constant outside calibration/tests: {line.strip()}",
                )
            )

    return violations


def audit_disassembly_text(disasm_text: str, obj_label: str) -> List[PortabilityViolation]:
    """Inspect llvm-objdump -d output for AVX2/AVX-512/FMA instruction leakage in a baseline object."""
    if MULTI_ISA_TU_SUFFIX_RE.search(obj_label):
        return []

    violations: List[PortabilityViolation] = []
    # If llvm-objdump header specifies a non-x86 format (e.g. amdgcn or aarch64), skip x86 AVX scan.
    header_slice = disasm_text[:512]
    if "file format" in header_slice.lower() and not DISASM_X86_HINT_RE.search(header_slice):
        return []

    current_fn = "<unknown>"
    in_exempt_thirdparty_cpuid_fn = False
    for line_no, line in enumerate(disasm_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.endswith(">:") and "<" in stripped:
            current_fn = stripped
            in_exempt_thirdparty_cpuid_fn = bool(DISASM_THIRDPARTY_CPUID_FN_RE.search(current_fn))
            continue
        if in_exempt_thirdparty_cpuid_fn:
            continue
        # Only inspect disassembly instruction lines (hex address followed by ':')
        if ":" not in stripped:
            continue
        addr_part, _, insn_part = stripped.partition(":")
        addr_clean = addr_part.strip()
        if not addr_clean or not all(c in "0123456789abcdefABCDEF" for c in addr_clean):
            continue

        reg_m = DISASM_AVX_REG_RE.search(insn_part)
        op_m = DISASM_AVX_OP_RE.search(insn_part)
        if reg_m or op_m:
            token = reg_m.group(0) if reg_m else op_m.group(0)  # type: ignore[union-attr]
            violations.append(
                PortabilityViolation(
                    location=f"{obj_label}:{line_no}",
                    kind="OBJ_ISA_LEAK",
                    detail=(
                        f"AVX2/AVX-512/FMA leak ('{token}') in baseline host object "
                        f"inside {current_fn}: {insn_part.strip()}"
                    ),
                )
            )
            if len(violations) >= 20:
                break
    return violations


def find_llvm_objdump(llvm_bin: Optional[pathlib.Path]) -> Optional[pathlib.Path]:
    exe_name = "llvm-objdump.exe" if os.name == "nt" else "llvm-objdump"
    candidates: List[pathlib.Path] = []
    if llvm_bin is not None:
        candidates.append(llvm_bin / exe_name)
        candidates.append(llvm_bin / "llvm-objdump")
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(pathlib.Path(local_app) / "Valinor" / "rocm-10.2" / "lib" / "llvm" / "bin" / exe_name)
    rocm_path = os.environ.get("ROCM_PATH")
    if rocm_path:
        candidates.append(pathlib.Path(rocm_path) / "lib" / "llvm" / "bin" / exe_name)
    which_path = shutil.which("llvm-objdump")
    if which_path:
        candidates.append(pathlib.Path(which_path))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def iter_object_files(paths: Sequence[pathlib.Path]) -> Iterable[pathlib.Path]:
    for p in paths:
        if p.is_file():
            yield p
        elif p.is_dir():
            for item in sorted(p.rglob("*")):
                if item.is_file() and item.suffix.lower() in OBJECT_EXTENSIONS:
                    yield item


def audit_objects(
    obj_paths: Sequence[pathlib.Path],
    llvm_bin: Optional[pathlib.Path] = None,
) -> Tuple[List[PortabilityViolation], int]:
    files = list(iter_object_files(obj_paths))
    if not files:
        return [], 0

    objdump = find_llvm_objdump(llvm_bin)
    if objdump is None:
        return [
            PortabilityViolation(
                location="<llvm-objdump>",
                kind="TOOL_MISSING",
                detail="llvm-objdump not found; pass --llvm-bin <dir> to inspect object files",
            )
        ], 0

    violations: List[PortabilityViolation] = []
    inspected = 0
    for obj in files:
        label = obj.as_posix()
        if MULTI_ISA_TU_SUFFIX_RE.search(obj.name):
            continue
        inspected += 1
        proc = subprocess.run(
            [str(objdump), "-d", "--no-show-raw-insn", str(obj)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            violations.append(
                PortabilityViolation(
                    location=label,
                    kind="OBJDUMP_ERROR",
                    detail=f"llvm-objdump exited {proc.returncode}: {proc.stderr.strip()[:200]}",
                )
            )
            continue
        violations.extend(audit_disassembly_text(proc.stdout, label))
    return violations, inspected


def iter_audited_source_files(root: pathlib.Path) -> Iterable[pathlib.Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(is_excluded_dir(part) for part in rel_parts[:-1]):
            continue
        if is_under_dir(rel_parts, "scripts"):
            continue
        if path.name == "CMakeLists.txt" or path.suffix == ".cmake" or path.suffix in SOURCE_EXTENSIONS:
            yield path


def audit_tree(root: pathlib.Path) -> Tuple[List[PortabilityViolation], int]:
    violations: List[PortabilityViolation] = []
    checked = 0
    for path in iter_audited_source_files(root):
        checked += 1
        rel_parts = path.relative_to(root).parts
        rel = path.relative_to(root).as_posix()
        is_test = is_under_dir(rel_parts, "tests")
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            violations.append(PortabilityViolation(rel, "READ_ERROR", str(exc)))
            continue
        if path.name == "CMakeLists.txt" or path.suffix == ".cmake":
            violations.extend(audit_cmake_text(text, rel, check_hardcoded=not is_test))
        else:
            violations.extend(audit_cxx_text(text, rel, is_test_file=is_test))
    return violations, checked


def run_selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)

        # 1. Clean portable tree (including allowed per-file multi-ISA TU behind runtime CPUID dispatch)
        (root / "core" / "src").mkdir(parents=True)
        (root / "tests").mkdir(parents=True)
        (root / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(clean_test LANGUAGES CXX)\n"
            "set(CMAKE_CXX_STANDARD 20)\n"
            "# Comment mentioning -march=native and Ryzen is ignored\n"
            "set_source_files_properties(\n"
            "    core/src/gemv_avx2.cpp\n"
            "    PROPERTIES COMPILE_OPTIONS \"-mavx2;-mfma\"\n"
            ")\n",
            encoding="utf-8",
        )
        (root / "core" / "src" / "clean.cpp").write_text(
            "// Comment mentioning C:\\Users\\Chris and Ryzen 9 and PCIe Gen5 64.0 GB/s is allowed\n"
            "int portable_add(int a, int b) { return a + b; }\n",
            encoding="utf-8",
        )
        (root / "core" / "src" / "gemv_avx2.cpp").write_text(
            "#pragma GCC target(\"avx2\")\n"
            "int avx2_kernel(int x) { return x; }\n",
            encoding="utf-8",
        )
        (root / "tests" / "test_fixture.cpp").write_text(
            'const char* fixture_cpu = "Ryzen";\n'
            'const char* fixture_path = "C:\\\\Models\\\\toy.gguf";\n',
            encoding="utf-8",
        )
        clean_v, clean_n = audit_tree(root)
        assert clean_v == [], f"Expected clean temp tree to pass, got: {clean_v}"
        assert clean_n == 4, f"Expected 4 files audited, got {clean_n}"

        # 2. Inject global -march=native & -mavx2 & /arch:AVX512 in CMake -> MUST FAIL
        (root / "CMakeLists.txt").write_text(
            "target_compile_options(app PRIVATE -march=native -mavx2 /arch:AVX512)\n"
            "set_source_files_properties(core/src/clean.cpp PROPERTIES COMPILE_OPTIONS \"-mfma\")\n",
            encoding="utf-8",
        )
        isa_v, _ = audit_tree(root)
        isa_kinds = [v.kind for v in isa_v]
        assert isa_kinds.count("GLOBAL_ISA_FLAG") == 4, f"Expected 4 GLOBAL_ISA_FLAG violations, got {isa_v}"

        # 3. Restore clean CMake; inject hardcoded test-rig paths, CPU model strings, PCIe Gen5, and pragma
        (root / "CMakeLists.txt").write_text("project(clean_test LANGUAGES CXX)\n", encoding="utf-8")
        (root / "core" / "src" / "dirty.cpp").write_text(
            '#pragma GCC target("avx2")\n'
            'const char* p1 = "C:\\\\Users\\\\Chris\\\\models\\\\a.gguf";\n'
            'const char* p2 = "C:\\\\Models\\\\b.gguf";\n'
            'const char* p3 = "/root/valinor/model.gguf";\n'
            'const char* ip = "http://192.168.1.235:9931";\n'
            'const char* c1 = "AMD Ryzen 9";\n'
            'const char* c2 = "EPYC";\n'
            'const char* c3 = "Threadripper";\n'
            'const char* c4 = "Core i9";\n'
            'constexpr double kPcieGen5Bandwidth = 63.0;\n',
            encoding="utf-8",
        )
        dirty_v, _ = audit_tree(root)
        dirty_kinds = {v.kind for v in dirty_v}
        assert "UNGUARDED_ISA_PRAGMA" in dirty_kinds, f"Missing UNGUARDED_ISA_PRAGMA: {dirty_v}"
        assert "HARDCODED_HOST_PATH" in dirty_kinds, f"Missing HARDCODED_HOST_PATH: {dirty_v}"
        assert "HARDCODED_CPU_MODEL" in dirty_kinds, f"Missing HARDCODED_CPU_MODEL: {dirty_v}"
        assert "HARDCODED_PCIE_GEN5" in dirty_kinds, f"Missing HARDCODED_PCIE_GEN5: {dirty_v}"
        assert len(dirty_v) >= 10, f"Expected >= 10 dirty violations, got {len(dirty_v)}: {dirty_v}"

        # 4. Verify CLI exit code 1 on dirty tree and exit code 0 on clean tree
        assert main(["--root", str(root)]) == 1, "Expected exit code 1 on dirty tree"
        (root / "core" / "src" / "dirty.cpp").unlink()
        assert main(["--root", str(root)]) == 0, "Expected exit code 0 on clean tree"

        # 5. Disassembly ISA leak checks (SSE4.2 clean vs AVX2/AVX-512 leak vs allowed *_avx2.o)
        clean_disasm = (
            "kernel_sse42.o: file format elf64-x86-64\n"
            "0000000000000000 <dot_sse42>:\n"
            "   0: movaps (%rdi), %xmm0\n"
            "   3: mulps  (%rsi), %xmm0\n"
            "   6: addps  %xmm0, %xmm1\n"
            "   9: retq\n"
        )
        assert audit_disassembly_text(clean_disasm, "kernel_sse42.o") == []

        leaked_disasm = (
            "kernel_sse42.o: file format coff-x86-64\n"
            "0000000000000000 <dot_sse42>:\n"
            "   0: vmovups (%rcx), %ymm0\n"
            "   4: vfmadd231ps (%rdx), %ymm0, %ymm1\n"
            "   a: vmovaps %zmm0, (%r8){%k1}\n"
            "  10: retq\n"
        )
        leaks = audit_disassembly_text(leaked_disasm, "kernel_sse42.o")
        assert len(leaks) == 3, f"Expected 3 disassembly leaks, got {leaks}"
        # Same AVX2/AVX-512 instructions are explicitly allowed inside *_avx2.o / *_avx512.o
        assert audit_disassembly_text(leaked_disasm, "kernel_avx512.o") == []
        # Non-x86 object (e.g. aarch64) is never false-flagged
        arm_disasm = (
            "kernel.o: file format elf64-littleaarch64\n"
            "0000000000000000 <dot_arm>:\n"
            "   0: fmla v0.4s, v1.4s, v2.4s\n"
        )
        assert audit_disassembly_text(arm_disasm, "kernel.o") == []
        # Third-party nlohmann runtime CPUID-dispatched _avx2 helper is exempted,
        # while a baseline Valinor symbol in the same object leaking ymm0 STILL FAILS!
        mixed_disasm = (
            "core.o: file format coff-x86-64\n"
            "0000000000000000 <?vector_utf8_run_avx2@detail@json_abi_v3_12_0@nlohmann@@YA_NPEBE0AEAPEBE@Z>:\n"
            "   0: vpxor %ymm2, %ymm0, %ymm0\n"
            "0000000000000020 <valinor_baseline_fn>:\n"
            "  20: vfmadd231ps %ymm0, %ymm1, %ymm2\n"
        )
        mixed_leaks = audit_disassembly_text(mixed_disasm, "core.o")
        assert len(mixed_leaks) == 1 and "valinor_baseline_fn" in mixed_leaks[0].detail, (
            f"Expected exactly 1 leak in valinor_baseline_fn, got {mixed_leaks}"
        )

    print("[check_cpu_portability] self-test PASS")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Valinor WP-H1 CPU & Base-System Portability Auditor (Mandate #2)"
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to valinor/ root directory",
    )
    parser.add_argument(
        "--obj",
        action="append",
        type=pathlib.Path,
        default=[],
        help="Optional compiled object file or directory to disassemble with llvm-objdump",
    )
    parser.add_argument(
        "--obj-dir",
        action="append",
        type=pathlib.Path,
        default=[],
        help="Optional directory of compiled object files to inspect with llvm-objdump",
    )
    parser.add_argument(
        "--llvm-bin",
        type=pathlib.Path,
        default=None,
        help="Optional directory containing llvm-objdump",
    )
    parser.add_argument(
        "--selftest",
        "--self-test",
        dest="selftest",
        action="store_true",
        help="Run built-in unit self-test exercising positive & negative violations",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    root = args.root.resolve()
    violations, checked_files = audit_tree(root)

    obj_inputs = list(args.obj) + list(args.obj_dir)
    inspected_objs = 0
    if obj_inputs:
        obj_v, inspected_objs = audit_objects(obj_inputs, args.llvm_bin)
        violations.extend(obj_v)

    if violations:
        print(
            f"[check_cpu_portability] FAIL ({len(violations)} violation(s) under {root}):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  - {v.location} [{v.kind}]: {v.detail}", file=sys.stderr)
        return 1

    extra = f", {inspected_objs} baseline object(s) disassembled" if obj_inputs else ""
    print(f"[check_cpu_portability] PASS ({checked_files} source/CMake files audited{extra}, 0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
