#!/usr/bin/env python3
"""ADR-0003 Compile-Time Zero-Spill & Kernel Resource Checker.

Inspects AMDGPU kernel resource reports from either:
  1. `llvm-objdump --arch-name=amdgcn` / `llvm-readelf --notes` YAML (`amdhsa.kernels`)
     extracted from `.hsaco`, `.co`, ELF, or PE-bundled HIP binaries, OR
  2. Compiler remark logs produced with `-Rpass-analysis=kernel-resource-usage`.

Fails with non-zero exit code if ANY checked hot-path kernel has
`private_segment_size > 0` (VGPR scratch spill), unless explicitly whitelisted.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Set


@dataclasses.dataclass(frozen=True)
class KernelResource:
    name: str
    private_segment_size: int
    vgpr_count: Optional[int] = None
    sgpr_count: Optional[int] = None
    lds_bytes: Optional[int] = None


# Matches YAML blocks emitted by llvm-readelf --notes / llvm-objdump / amdhsa.kernels
YAML_NAME_RE = re.compile(r'^\s*-?\s*\.name:\s*[\'"]?([^\'"\r\n]+?)[\'"]?\s*$')
YAML_PRIV_RE = re.compile(r'^\s*\.private_segment_fixed_size:\s*(\d+)\s*$')
YAML_VGPR_RE = re.compile(r'^\s*\.vgpr_count:\s*(\d+)\s*$')
YAML_SGPR_RE = re.compile(r'^\s*\.sgpr_count:\s*(\d+)\s*$')
YAML_LDS_RE  = re.compile(r'^\s*\.group_segment_fixed_size:\s*(\d+)\s*$')

# Matches Clang -Rpass-analysis=kernel-resource-usage remarks:
#   remark: Function Name: my_kernel [-Rpass-analysis=kernel-resource-usage]
#   remark:     ScratchSize [bytes/lane/workitem]: 0 [-Rpass-analysis=kernel-resource-usage]
#   remark:     VGPRs: 64 [-Rpass-analysis=kernel-resource-usage]
RPASS_FUNC_RE    = re.compile(r'Function Name:\s*([^\s\[\]]+)')
RPASS_SCRATCH_RE = re.compile(r'ScratchSize(?:\s*\[[^\]]+\])?:\s*(\d+)')
RPASS_VGPR_RE    = re.compile(r'VGPRs:\s*(\d+)')
RPASS_SGPR_RE    = re.compile(r'(?:Total)?SGPRs:\s*(\d+)')
RPASS_LDS_RE     = re.compile(r'(?:LDSByteSize|LDS Size)(?:\s*\[[^\]]+\])?:\s*(\d+)')

# Matches objdump disassembly metadata headers (e.g., .amdhsa_private_segment_fixed_size 0)
ASM_LABEL_RE = re.compile(r'^\s*\.amdhsa_kernel\s+([^\s]+)')
ASM_PRIV_RE  = re.compile(r'^\s*\.amdhsa_private_segment_fixed_size\s+(\d+)')


def parse_amdhsa_yaml(text: str) -> List[KernelResource]:
    """Parse amdhsa.kernels YAML metadata from llvm-readelf / llvm-objdump output."""
    results: List[KernelResource] = []
    cur_name: Optional[str] = None
    cur_priv: Optional[int] = None
    cur_vgpr: Optional[int] = None
    cur_sgpr: Optional[int] = None
    cur_lds: Optional[int] = None

    def flush() -> None:
        nonlocal cur_name, cur_priv, cur_vgpr, cur_sgpr, cur_lds
        if cur_name is not None and cur_priv is not None:
            results.append(KernelResource(
                name=cur_name,
                private_segment_size=cur_priv,
                vgpr_count=cur_vgpr,
                sgpr_count=cur_sgpr,
                lds_bytes=cur_lds,
            ))
        cur_name = None
        cur_priv = None
        cur_vgpr = None
        cur_sgpr = None
        cur_lds = None

    for line in text.splitlines():
        if re.match(r'^\s*-\s+\.', line) and cur_name is not None and cur_priv is not None:
            flush()
        m = YAML_NAME_RE.match(line)
        if m:
            if cur_name is not None and cur_priv is not None:
                flush()
            cur_name = m.group(1).strip()
            continue
        m = YAML_PRIV_RE.match(line)
        if m:
            cur_priv = int(m.group(1))
            continue
        m = YAML_VGPR_RE.match(line)
        if m:
            cur_vgpr = int(m.group(1))
            continue
        m = YAML_SGPR_RE.match(line)
        if m:
            cur_sgpr = int(m.group(1))
            continue
        m = YAML_LDS_RE.match(line)
        if m:
            cur_lds = int(m.group(1))
            continue
    flush()
    return results


def parse_rpass_log(text: str) -> List[KernelResource]:
    """Parse Clang -Rpass-analysis=kernel-resource-usage log lines."""
    results: List[KernelResource] = []
    cur_name: Optional[str] = None
    cur_priv: Optional[int] = None
    cur_vgpr: Optional[int] = None
    cur_sgpr: Optional[int] = None
    cur_lds: Optional[int] = None

    def flush() -> None:
        nonlocal cur_name, cur_priv, cur_vgpr, cur_sgpr, cur_lds
        if cur_name is not None and cur_priv is not None:
            results.append(KernelResource(
                name=cur_name,
                private_segment_size=cur_priv,
                vgpr_count=cur_vgpr,
                sgpr_count=cur_sgpr,
                lds_bytes=cur_lds,
            ))
        cur_name = None
        cur_priv = None
        cur_vgpr = None
        cur_sgpr = None
        cur_lds = None

    for line in text.splitlines():
        m = RPASS_FUNC_RE.search(line)
        if m:
            flush()
            cur_name = m.group(1).strip()
            continue
        if cur_name is None:
            continue
        m = RPASS_SCRATCH_RE.search(line)
        if m:
            cur_priv = int(m.group(1))
            continue
        m = RPASS_VGPR_RE.search(line)
        if m:
            cur_vgpr = int(m.group(1))
            continue
        m = RPASS_SGPR_RE.search(line)
        if m:
            cur_sgpr = int(m.group(1))
            continue
        m = RPASS_LDS_RE.search(line)
        if m:
            cur_lds = int(m.group(1))
            continue
    flush()
    return results


def parse_amdhsa_asm(text: str) -> List[KernelResource]:
    """Parse .amdhsa_kernel / .amdhsa_private_segment_fixed_size directives."""
    results: List[KernelResource] = []
    cur_name: Optional[str] = None
    cur_priv: Optional[int] = None

    for line in text.splitlines():
        m = ASM_LABEL_RE.match(line)
        if m:
            cur_name = m.group(1).strip()
            cur_priv = 0
            continue
        if cur_name is not None:
            m = ASM_PRIV_RE.match(line)
            if m:
                cur_priv = int(m.group(1))
            elif ".end_amdhsa_kernel" in line:
                results.append(KernelResource(name=cur_name, private_segment_size=cur_priv or 0))
                cur_name = None
                cur_priv = None
    return results


def parse_any_resource_text(text: str) -> List[KernelResource]:
    """Parse kernel resources from YAML notes, Rpass logs, or AMDHSA asm text."""
    seen: Dict[str, KernelResource] = {}
    for res in parse_amdhsa_yaml(text) + parse_rpass_log(text) + parse_amdhsa_asm(text):
        prev = seen.get(res.name)
        if prev is None or res.private_segment_size > prev.private_segment_size:
            seen[res.name] = res
    return list(seen.values())


BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def _unbundle_and_read_notes(
    bundle_bytes: bytes,
    bundler: str,
    readelf: str,
    tmp_dir: pathlib.Path,
) -> List[str]:
    """Split one or more concatenated __CLANG_OFFLOAD_BUNDLE__ blobs and read AMDHSA notes."""
    outputs: List[str] = []
    offsets: List[int] = []
    pos = 0
    while True:
        idx = bundle_bytes.find(BUNDLE_MAGIC, pos)
        if idx == -1:
            break
        offsets.append(idx)
        pos = idx + len(BUNDLE_MAGIC)

    if not offsets:
        return outputs

    for b_idx, start in enumerate(offsets):
        end = offsets[b_idx + 1] if b_idx + 1 < len(offsets) else len(bundle_bytes)
        chunk = bundle_bytes[start:end]
        chunk_path = tmp_dir / f"bundle_{b_idx}.bin"
        chunk_path.write_bytes(chunk)

        lst = subprocess.run(
            [bundler, "--list", "--type=o", f"--input={chunk_path}"],
            capture_output=True,
            text=True,
            check=False,
        )
        targets = [line.strip() for line in lst.stdout.splitlines() if "amdgcn" in line]
        for t_idx, target in enumerate(targets):
            out_hsaco = tmp_dir / f"bundle_{b_idx}_{t_idx}.hsaco"
            unb = subprocess.run(
                [
                    bundler,
                    "--unbundle",
                    "--type=o",
                    f"--targets={target}",
                    f"--input={chunk_path}",
                    f"--output={out_hsaco}",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if unb.returncode == 0 and out_hsaco.is_file() and out_hsaco.stat().st_size > 0:
                notes = subprocess.run(
                    [readelf, "--notes", str(out_hsaco)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if notes.stdout:
                    outputs.append(notes.stdout)
    return outputs


def extract_code_object_metadata(binary_path: pathlib.Path, llvm_bin_dir: Optional[pathlib.Path] = None) -> str:
    """Invoke llvm-readelf / llvm-objdump / llvm-objcopy / clang-offload-bundler to dump AMDHSA metadata."""
    import tempfile

    def find_tool(name: str) -> Optional[str]:
        if llvm_bin_dir is not None:
            for ext in ("", ".exe"):
                cand = llvm_bin_dir / f"{name}{ext}"
                if cand.is_file():
                    return str(cand)
        return shutil.which(name)

    outputs: List[str] = []
    readelf = find_tool("llvm-readelf")
    bundler = find_tool("clang-offload-bundler")
    objcopy = find_tool("llvm-objcopy")

    if readelf:
        proc = subprocess.run([readelf, "--notes", str(binary_path)], capture_output=True, text=True, check=False)
        if proc.stdout:
            outputs.append(proc.stdout)

    if not parse_amdhsa_yaml("\n".join(outputs)) and readelf and bundler:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            raw_data = binary_path.read_bytes()
            if raw_data.startswith(BUNDLE_MAGIC):
                outputs.extend(
                    _unbundle_and_read_notes(raw_data, bundler, readelf, tmp_dir)
                )
            else:
                dumped = False
                if objcopy:
                    fatbin_path = tmp_dir / "fatbin.bin"
                    dump = subprocess.run(
                        [objcopy, f"--dump-section=.hip_fatbin={fatbin_path}", str(binary_path)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if dump.returncode == 0 and fatbin_path.is_file() and fatbin_path.stat().st_size > 0:
                        outputs.extend(
                            _unbundle_and_read_notes(fatbin_path.read_bytes(), bundler, readelf, tmp_dir)
                        )
                        dumped = True
                if not dumped and BUNDLE_MAGIC in raw_data:
                    outputs.extend(
                        _unbundle_and_read_notes(raw_data, bundler, readelf, tmp_dir)
                    )

    objdump = find_tool("llvm-objdump")
    if objdump and not parse_amdhsa_yaml("\n".join(outputs)):
        proc = subprocess.run([objdump, "-s", "-j", ".note", str(binary_path)], capture_output=True, text=True, check=False)
        if proc.stdout:
            outputs.append(proc.stdout)

    return "\n".join(outputs)


def check_kernels(
    kernels: Sequence[KernelResource],
    hot_patterns: Optional[Sequence[str]] = None,
    allowlist: Optional[Set[str]] = None,
) -> List[KernelResource]:
    """Return list of violating kernels (private_segment_size > 0)."""
    allow = allowlist or set()
    compiled_hot = [re.compile(p) for p in (hot_patterns or [])]
    violations: List[KernelResource] = []
    for k in kernels:
        if k.name in allow:
            continue
        if compiled_hot and not any(rx.search(k.name) for rx in compiled_hot):
            continue
        if k.private_segment_size > 0:
            violations.append(k)
    return violations


def run_self_test() -> int:
    sample_yaml = """
amdhsa.kernels:
  - .group_segment_fixed_size: 16384
    .kernarg_segment_align: 8
    .name:           k_q4k_decode_wmma_gfx12
    .private_segment_fixed_size: 0
    .sgpr_count:     48
    .vgpr_count:     96
  - .group_segment_fixed_size: 6480
    .name:           k_fattn_paged_gqa16
    .private_segment_fixed_size: 32
    .sgpr_count:     56
    .vgpr_count:     128
amdhsa.version:
  - 1
  - 2
"""
    yk = parse_amdhsa_yaml(sample_yaml)
    assert len(yk) == 2, f"Expected 2 YAML kernels, got {yk}"
    assert yk[0].name == "k_q4k_decode_wmma_gfx12" and yk[0].private_segment_size == 0 and yk[0].vgpr_count == 96
    assert yk[1].name == "k_fattn_paged_gqa16" and yk[1].private_segment_size == 32
    assert len(check_kernels(yk)) == 1
    assert len(check_kernels(yk, allowlist={"k_fattn_paged_gqa16"})) == 0
    assert len(check_kernels(yk, hot_patterns=[r"^k_q4k_"])) == 0
    assert len(check_kernels(yk, hot_patterns=[r"^k_fattn_"])) == 1

    sample_rpass = """
test.hip:42:1: remark: Function Name: k_m_turn_fused [-Rpass-analysis=kernel-resource-usage]
test.hip:42:1: remark:     SGPRs: 40 [-Rpass-analysis=kernel-resource-usage]
test.hip:42:1: remark:     VGPRs: 64 [-Rpass-analysis=kernel-resource-usage]
test.hip:42:1: remark:     ScratchSize [bytes/lane/workitem]: 0 [-Rpass-analysis=kernel-resource-usage]
test.hip:42:1: remark:     LDSByteSize [bytes/block]: 4096 [-Rpass-analysis=kernel-resource-usage]
test.hip:99:1: remark: Function Name: k_bad_spiller [-Rpass-analysis=kernel-resource-usage]
test.hip:99:1: remark:     VGPRs: 256 [-Rpass-analysis=kernel-resource-usage]
test.hip:99:1: remark:     ScratchSize [bytes/lane/workitem]: 64 [-Rpass-analysis=kernel-resource-usage]
"""
    rk = parse_rpass_log(sample_rpass)
    assert len(rk) == 2, f"Expected 2 Rpass kernels, got {rk}"
    assert rk[0].name == "k_m_turn_fused" and rk[0].private_segment_size == 0 and rk[0].lds_bytes == 4096
    assert rk[1].name == "k_bad_spiller" and rk[1].private_segment_size == 64
    assert len(check_kernels(rk)) == 1

    sample_asm = """
.amdhsa_kernel k_tier3_q4k_gfx11
  .amdhsa_group_segment_fixed_size 32768
  .amdhsa_private_segment_fixed_size 0
.end_amdhsa_kernel
.amdhsa_kernel k_tier3_spill_test
  .amdhsa_private_segment_fixed_size 16
.end_amdhsa_kernel
"""
    ak = parse_amdhsa_asm(sample_asm)
    assert len(ak) == 2 and ak[0].private_segment_size == 0 and ak[1].private_segment_size == 16
    assert len(check_kernels(ak)) == 1

    print("[check_zero_spill] self-test PASS (YAML, Rpass-analysis, AMDHSA asm)")
    return 0


BINARY_SUFFIXES = {".hsaco", ".co", ".o", ".obj", ".a", ".lib", ".so", ".dll", ".exe"}
BINARY_MAGICS = (b"\x7fELF", b"MZ", b"!<arch>\n", BUNDLE_MAGIC, b"CCOB")


def is_binary_object(path: pathlib.Path) -> bool:
    """Detect ELF/PE/archive/HSACO/bundle files even when Linux executables have no suffix."""
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(32)
    except OSError:
        return False
    return any(head.startswith(m) for m in BINARY_MAGICS)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Valinor ADR-0003 Zero-Spill Kernel Checker")
    parser.add_argument("--input", type=pathlib.Path, action="append", default=[], help="Log file or .hsaco/ELF binary to inspect")
    parser.add_argument("--llvm-bin", type=pathlib.Path, default=None, help="Directory containing llvm-readelf / llvm-objdump")
    parser.add_argument("--hot-pattern", action="append", default=[], help="Regex selecting hot-path kernels (default: check all)")
    parser.add_argument("--allow", action="append", default=[], help="Explicitly whitelisted kernel name")
    parser.add_argument("--require-non-empty", action="store_true", help="Fail if zero kernels are parsed")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.input:
        parser.error("provide at least one --input or --self-test")

    all_kernels: List[KernelResource] = []
    for path in args.input:
        if not path.is_file():
            print(f"[check_zero_spill] ERROR: file not found: {path}", file=sys.stderr)
            return 2
        if is_binary_object(path):
            text = extract_code_object_metadata(path, args.llvm_bin)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        all_kernels.extend(parse_any_resource_text(text))

    if args.require_non_empty and not all_kernels:
        print("[check_zero_spill] FAIL: no AMDGPU kernel metadata found", file=sys.stderr)
        return 1

    violations = check_kernels(all_kernels, args.hot_pattern or None, set(args.allow))
    if violations:
        print(f"[check_zero_spill] FAIL ({len(violations)} spilling kernel(s)):", file=sys.stderr)
        for v in violations:
            print(
                f"  - {v.name}: private_segment_size={v.private_segment_size} B/lane "
                f"(VGPRs={v.vgpr_count}, SGPRs={v.sgpr_count}, LDS={v.lds_bytes})",
                file=sys.stderr,
            )
        return 1

    print(f"[check_zero_spill] PASS ({len(all_kernels)} kernel(s) verified with private_segment_size == 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
