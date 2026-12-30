#!/usr/bin/env python3
"""ADR-0002 & ADR-0003 Standalone / Clean-Room Firewall Verification Script.

Audits all source, header, and CMake files under valinor/ (excluding third_party/,
_deps/, and build directories) to verify:
  1. Zero parent-directory includes (#include "../") or out-of-tree CMake refs.
  2. Zero forbidden legacy tokens (ggml, llama_, llama.h, common/, vendor/).
  3. Zero NVIDIA CUDA or heavy ROCm math libraries (__CUDA_ARCH__, rocblas,
     hipblas, miopen, rocrand, rccl).
  4. Zero Wave64 dead code (wave64 / warpSize == 64).
  5. Every FetchContent_Declare in valinor/CMakeLists.txt pins an immutable
     40-hex-character Git SHA and is documented in valinor/THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import Iterable, List, Tuple


SOURCE_EXTENSIONS = {
    ".h", ".hpp", ".hh", ".hxx",
    ".c", ".cc", ".cpp", ".cxx",
    ".cu", ".cuh", ".hip",
    ".s", ".S",
    ".cmake",
    ".py",
}

EXCLUDED_DIRS = {
    "third_party",
    "_deps",
    ".git",
    "__pycache__",
}

# Patterns are compiled dynamically so this script can self-verify cleanly.
FORBIDDEN_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("parent-dir #include", re.compile(r'#\s*include\s*[<"]\.\./')),
    (
        "parent-dir CMake path",
        re.compile(
            r'(?:add_subdirectory|include|target_include_directories|add_test|set|file)\s*\([^)]*(?:\.\./|/\.\.(?:["\')\s;]|$))',
            re.IGNORECASE,
        ),
    ),
    ("legacy tensor lib token", re.compile(r'\b' + 'gg' + 'ml' + r'[a-z0-9_]*', re.IGNORECASE)),
    ("legacy engine prefix", re.compile(r'\b' + 'lla' + 'ma_' + r'[a-z0-9_]*', re.IGNORECASE)),
    ("legacy quantize/server binary", re.compile(r'\b' + 'lla' + r'ma-(?:quantize|server)\b', re.IGNORECASE)),
    ("legacy engine header", re.compile(r'[<"/\\]' + 'lla' + 'ma' + r'\.h\b', re.IGNORECASE)),
    ("legacy common/ include or path", re.compile(r'(?:#\s*include\s*[<"]|\b)' + 'com' + 'mon/', re.IGNORECASE)),
    ("legacy vendor/ include or path", re.compile(r'(?:#\s*include\s*[<"]|\b)' + 'ven' + 'dor/', re.IGNORECASE)),
    ("external Strata path/token", re.compile(r'\b' + 'Strata' + r'Build\b|\bsaatvik-viniak-' + r'Strata\b', re.IGNORECASE)),
    ("external Pyroclast path/token", re.compile(r'\b' + 'pyro' + r'clast\b', re.IGNORECASE)),
    ("CUDA arch macro", re.compile(r'__' + 'CU' + 'DA_ARCH__')),
    ("forbidden rocBLAS", re.compile(r'\broc' + 'blas\b', re.IGNORECASE)),
    ("forbidden hipBLAS/hipBLASLt", re.compile(r'\bhip' + 'blas(?:lt)?\b', re.IGNORECASE)),
    ("forbidden MIOpen", re.compile(r'\bmio' + 'pen\b', re.IGNORECASE)),
    ("forbidden rocRAND", re.compile(r'\broc' + 'rand\b', re.IGNORECASE)),
    ("forbidden RCCL", re.compile(r'\brc' + 'cl\b', re.IGNORECASE)),
    ("forbidden Wave64 dead code", re.compile(r'\bwave' + r'64\b|warpSize\s*==\s*64', re.IGNORECASE)),
]

CMAKE_PARENT_DIR_RE = re.compile(
    r'(?:add_subdirectory|include|target_include_directories|add_test|set|file)\s*\([^)]*(?:\.\./|/\.\.(?:["\')\s;]|$))',
    re.IGNORECASE | re.DOTALL,
)

FETCHCONTENT_BLOCK_RE = re.compile(
    r'FetchContent_Declare\s*\(\s*([A-Za-z0-9_.-]+)(.*?)\)',
    re.DOTALL,
)
GIT_TAG_RE = re.compile(r'\bGIT_TAG\s+([^\s)]+)')
HEX40_RE = re.compile(r'^[0-9a-fA-F]{40}$')


def is_excluded_dir(name: str) -> bool:
    return name in EXCLUDED_DIRS or name.startswith("build")


def iter_audited_files(root: pathlib.Path) -> Iterable[pathlib.Path]:
    self_path = pathlib.Path(__file__).resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.resolve() == self_path:
            continue
        rel_parts = path.relative_to(root).parts
        if any(is_excluded_dir(part) for part in rel_parts[:-1]):
            continue
        if path.name == "CMakeLists.txt" or path.suffix in SOURCE_EXTENSIONS:
            yield path


def audit_source_files(root: pathlib.Path) -> List[str]:
    violations: List[str] = []
    for path in iter_audited_files(root):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            violations.append(f"{path}: failed to read ({exc})")
            continue
        rel = path.relative_to(root).as_posix()
        for line_no, line in enumerate(text.splitlines(), start=1):
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        f"{rel}:{line_no}: forbidden {label}: {line.strip()}"
                    )
        # Check multi-line CMake parent-directory references (including add_test COMMAND ".../..")
        if path.name == "CMakeLists.txt" or path.suffix == ".cmake":
            if CMAKE_PARENT_DIR_RE.search(text):
                violations.append(f"{rel}: forbidden multi-line parent-dir CMake reference")
    return violations


def audit_fetchcontent_and_notices(root: pathlib.Path) -> List[str]:
    violations: List[str] = []
    cmake_path = root / "CMakeLists.txt"
    notices_path = root / "THIRD_PARTY_NOTICES.md"

    if not cmake_path.is_file():
        return [f"missing {cmake_path}"]
    if not notices_path.is_file():
        return [f"missing {notices_path}"]

    cmake_text = cmake_path.read_text(encoding="utf-8", errors="replace")
    notices_text = notices_path.read_text(encoding="utf-8", errors="replace")
    notices_low = notices_text.lower()

    declarations = list(FETCHCONTENT_BLOCK_RE.finditer(cmake_text))
    if not declarations:
        violations.append("valinor/CMakeLists.txt: no FetchContent_Declare entries found")
        return violations

    for match in declarations:
        dep_name = match.group(1)
        body = match.group(2)
        tag_match = GIT_TAG_RE.search(body)
        if not tag_match:
            violations.append(
                f"valinor/CMakeLists.txt: FetchContent_Declare({dep_name}) missing GIT_TAG"
            )
            continue
        sha = tag_match.group(1).strip('"').strip("'")
        if not HEX40_RE.match(sha):
            violations.append(
                f"valinor/CMakeLists.txt: FetchContent_Declare({dep_name}) GIT_TAG '{sha}' is not an immutable 40-hex SHA"
            )
        if dep_name.lower() not in notices_low:
            violations.append(
                f"valinor/THIRD_PARTY_NOTICES.md: missing notice entry for FetchContent dep '{dep_name}'"
            )
        if sha.lower() not in notices_low:
            violations.append(
                f"valinor/THIRD_PARTY_NOTICES.md: missing pinned SHA '{sha}' for dep '{dep_name}'"
            )

    return violations


def run_firewall_audit(root: pathlib.Path) -> List[str]:
    violations = audit_source_files(root)
    violations.extend(audit_fetchcontent_and_notices(root))
    return violations


def run_self_test() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "CMakeLists.txt").write_text(
            'FetchContent_Declare(gooddep GIT_REPOSITORY https://example.com/x.git GIT_TAG 0123456789abcdef0123456789abcdef01234567)\n',
            encoding="utf-8",
        )
        (root / "THIRD_PARTY_NOTICES.md").write_text(
            "gooddep 0123456789abcdef0123456789abcdef01234567 MIT\n",
            encoding="utf-8",
        )
        (root / "ok.cpp").write_text('#include "valinor/core/log.hpp"\nint f() { return 32; }\n', encoding="utf-8")
        assert run_firewall_audit(root) == [], "Expected clean temp tree to pass"

        # Inject violations in C++ and verify detection
        (root / "bad.cpp").write_text(
            '#include "../evil.h"\n'
            'int x = ' + 'gg' + 'ml_init();\n'
            'int y = ' + 'lla' + 'ma_free();\n'
            '#ifdef __' + 'CU' + 'DA_ARCH__\n#endif\n'
            'if (warpSize == 64) {}\n',
            encoding="utf-8",
        )
        v = run_firewall_audit(root)
        assert len(v) >= 5, f"Expected >=5 violations, got {v}"
        (root / "bad.cpp").unlink()

        # CAT1-HIGH-1 regression: .py files MUST be audited (catch llama-quantize, StrataBuild, ggml, pyroclast)
        (root / "bad_tool.py").write_text(
            'EXE = "' + 'lla' + 'ma-quantize.exe"\n'
            'SITE = r"C:\\Users\\x\\' + 'Strata' + 'Build\\rocm"\n'
            'KIND = "' + 'GG' + 'ML_TYPE_Q4_K"\n'
            'DIR = r"M:\\' + 'pyro' + 'clast\\model.gguf"\n',
            encoding="utf-8",
        )
        v_py = run_firewall_audit(root)
        assert len(v_py) >= 4, f"Expected >=4 Python firewall violations, got {v_py}"
        (root / "bad_tool.py").unlink()

        # CAT1-HIGH-3 regression: CMake add_test parent-dir traversal "${CMAKE_SOURCE_DIR}/.." MUST be caught!
        (root / "tests").mkdir()
        (root / "tests" / "CMakeLists.txt").write_text(
            'add_test(\n'
            '    NAME bad_escape\n'
            '    COMMAND python3 foo.py --repo-root "${CMAKE_SOURCE_DIR}/.."\n'
            ')\n',
            encoding="utf-8",
        )
        v_cm = run_firewall_audit(root)
        assert any("parent-dir CMake" in item for item in v_cm), f"Expected parent-dir CMake violation, got {v_cm}"
        (root / "tests" / "CMakeLists.txt").unlink()

        # Unpinned tag check
        (root / "CMakeLists.txt").write_text(
            'FetchContent_Declare(gooddep GIT_REPOSITORY https://example.com/x.git GIT_TAG v1.0.0)\n',
            encoding="utf-8",
        )
        v2 = run_firewall_audit(root)
        assert any("40-hex SHA" in item for item in v2), f"Expected SHA violation, got {v2}"

    print("[check_firewall] self-test PASS")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valinor ADR-0002 firewall auditor")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to valinor/ root directory",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    root = args.root.resolve()
    violations = run_firewall_audit(root)
    if violations:
        print(f"[check_firewall] FAIL ({len(violations)} violation(s) under {root}):", file=sys.stderr)
        for item in violations:
            print(f"  - {item}", file=sys.stderr)
        return 1

    checked_count = sum(1 for _ in iter_audited_files(root))
    print(f"[check_firewall] PASS ({checked_count} files audited, all FetchContent SHAs & notices verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
