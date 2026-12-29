#!/usr/bin/env python3
"""
slice_gguf.py — Clean stdlib-only GGUF layer slicer (Mode A: HTTP Range, Mode B: local file).

Default Muse-Glimmer-1.5-30B 2-layer slice:
  - Keeps outer tensors: token_embd.weight, output_norm.weight, output.weight (if present)
  - Extracts blk.0 (SWA, sliding_window_pattern[0] = True)  -> blk.0
  - Extracts blk.3 (Full, sliding_window_pattern[3] = False) -> blk.1
  - Patches <arch>.block_count, <arch>.attention.sliding_window_pattern, and general.name
  - Preserves all other KV metadata verbatim (tokenizer arrays, chat template, RoPE, softcap, etc.)

Usage:
  Mode A (remote HTTP Range):
    python slice_gguf.py --url <bf16.gguf url> --out D:\\Models\\quant-slices-muse-2L\\muse-2L-BF16.gguf
  Mode B (local file):
    python slice_gguf.py --input C:\\Models\\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --out out.gguf
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
OUTER_TENSOR_NAMES = {"token_embd.weight", "output_norm.weight", "output.weight"}

# GGUF scalar value type byte widths
SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

# GGML block geometry: type_id -> (block_elems, block_bytes)
QUANT_GEOM = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    42: (64, 18),   # Q2_0
    43: (256, 110), # IQ3_K
    44: (256, 104), # IQ3_KS
    45: (256, 144), # IQ4_K
    46: (256, 176), # IQ5_K
    47: (256, 212), # IQ6_K
    48: (256, 140), # IQ4_KS
    49: (1, 1),     # FP8
    50: (256, 86),  # IQ2_M
    51: (256, 104), # IQ3_XS
}


def align_up(x: int, align: int) -> int:
    return (x + align - 1) // align * align


def tensor_nbytes(dims: List[int], qtype: int) -> int:
    if qtype not in QUANT_GEOM:
        raise ValueError(f"Unknown GGUF quant type id: {qtype}")
    qk, bsz = QUANT_GEOM[qtype]
    if not dims:
        return 0
    if dims[0] % qk != 0:
        raise ValueError(f"dim[0]={dims[0]} not divisible by block_size={qk} for type={qtype}")
    row_bytes = (dims[0] // qk) * bsz
    other = 1
    for d in dims[1:]:
        other *= d
    return row_bytes * other


@dataclass
class KvEntry:
    key: str
    vtype: int
    raw_value: bytes  # exact serialized payload bytes (without key or vtype)


@dataclass
class TensorEntry:
    name: str
    dims: List[int]
    qtype: int
    offset: int  # relative to data_offset

    @property
    def nbytes(self) -> int:
        return tensor_nbytes(self.dims, self.qtype)


@dataclass
class GgufHeader:
    version: int
    alignment: int
    data_offset: int
    kvs: List[KvEntry]
    tensors: List[TensorEntry]

    def get_kv(self, key: str) -> Optional[KvEntry]:
        for kv in self.kvs:
            if kv.key == key:
                return kv
        return None


class BufferReader:
    def __init__(self, data: bytes):
        self.data = data
        self.off = 0

    def need(self, n: int) -> None:
        if self.off + n > len(self.data):
            raise EOFError(f"Need {n} bytes at off={self.off}, have {len(self.data)}")

    def read_bytes(self, n: int) -> bytes:
        self.need(n)
        b = self.data[self.off : self.off + n]
        self.off += n
        return b

    def u32(self) -> int:
        self.need(4)
        v = struct.unpack_from("<I", self.data, self.off)[0]
        self.off += 4
        return v

    def u64(self) -> int:
        self.need(8)
        v = struct.unpack_from("<Q", self.data, self.off)[0]
        self.off += 8
        return v

    def read_str(self) -> str:
        n = self.u64()
        return self.read_bytes(n).decode("utf-8")

    def skip_value_raw(self, vtype: int) -> bytes:
        start = self.off
        self._skip_value(vtype)
        return self.data[start : self.off]

    def _skip_value(self, vtype: int) -> None:
        if vtype in SCALAR_SIZES:
            self.need(SCALAR_SIZES[vtype])
            self.off += SCALAR_SIZES[vtype]
        elif vtype == 8:  # STRING
            n = self.u64()
            self.need(n)
            self.off += n
        elif vtype == 9:  # ARRAY
            et = self.u32()
            cnt = self.u64()
            if et in SCALAR_SIZES:
                total = SCALAR_SIZES[et] * cnt
                self.need(total)
                self.off += total
            else:
                for _ in range(cnt):
                    self._skip_value(et)
        else:
            raise ValueError(f"Unknown GGUF value type: {vtype}")


def encode_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def parse_gguf_header(buf: bytes) -> GgufHeader:
    r = BufferReader(buf)
    magic = r.read_bytes(4)
    if magic != GGUF_MAGIC:
        raise ValueError(f"Bad GGUF magic: {magic!r}")
    version = r.u32()
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version: {version}")
    n_tensors = r.u64()
    n_kv = r.u64()

    kvs: List[KvEntry] = []
    alignment = DEFAULT_ALIGNMENT
    for _ in range(n_kv):
        k = r.read_str()
        vt = r.u32()
        raw = r.skip_value_raw(vt)
        kvs.append(KvEntry(k, vt, raw))
        if k == "general.alignment" and vt == 4:
            alignment = struct.unpack("<I", raw)[0]

    tensors: List[TensorEntry] = []
    for _ in range(n_tensors):
        name = r.read_str()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        qtype = r.u32()
        toff = r.u64()
        tensors.append(TensorEntry(name, dims, qtype, toff))

    data_offset = align_up(r.off, alignment)
    return GgufHeader(version, alignment, data_offset, kvs, tensors)


def serialize_gguf_header(
    version: int,
    alignment: int,
    kvs: List[KvEntry],
    tensors: List[TensorEntry],
) -> bytes:
    parts: List[bytes] = [
        GGUF_MAGIC,
        struct.pack("<IQQ", version, len(tensors), len(kvs)),
    ]
    for kv in kvs:
        parts.append(encode_string(kv.key))
        parts.append(struct.pack("<I", kv.vtype))
        parts.append(kv.raw_value)
    for t in tensors:
        parts.append(encode_string(t.name))
        parts.append(struct.pack("<I", len(t.dims)))
        for d in t.dims:
            parts.append(struct.pack("<Q", d))
        parts.append(struct.pack("<IQ", t.qtype, t.offset))
    hdr = b"".join(parts)
    padded_len = align_up(len(hdr), alignment)
    if padded_len > len(hdr):
        hdr += b"\x00" * (padded_len - len(hdr))
    return hdr


def decode_kv_string(kv: KvEntry) -> str:
    n = struct.unpack_from("<Q", kv.raw_value, 0)[0]
    return kv.raw_value[8 : 8 + n].decode("utf-8")


def decode_kv_bool_array(kv: KvEntry) -> List[bool]:
    et, cnt = struct.unpack_from("<IQ", kv.raw_value, 0)
    if et != 7:
        raise ValueError(f"Expected bool array (type 7), got {et}")
    return [bool(kv.raw_value[12 + i]) for i in range(cnt)]


def encode_kv_bool_array(vals: List[bool]) -> bytes:
    return struct.pack("<IQ", 7, len(vals)) + bytes(1 if v else 0 for v in vals)


def patch_kvs_for_slice(
    orig_kvs: List[KvEntry],
    layer_indices: List[int],
    new_name: Optional[str],
    expected_arch: Optional[str] = None,
) -> Tuple[List[KvEntry], str]:
    arch = expected_arch
    for kv in orig_kvs:
        if kv.key == "general.architecture" and kv.vtype == 8:
            arch = decode_kv_string(kv)
            break
    if not arch:
        raise ValueError("Missing general.architecture KV key")

    block_count_key = f"{arch}.block_count"
    swa_pat_key = f"{arch}.attention.sliding_window_pattern"

    out: List[KvEntry] = []
    saw_block_count = False
    for kv in orig_kvs:
        if kv.key == block_count_key:
            out.append(KvEntry(kv.key, 4, struct.pack("<I", len(layer_indices))))
            saw_block_count = True
        elif kv.key == swa_pat_key and kv.vtype == 9:
            pat = decode_kv_bool_array(kv)
            sliced = [pat[i] for i in layer_indices]
            out.append(KvEntry(kv.key, 9, encode_kv_bool_array(sliced)))
        elif kv.key == "general.name" and new_name is not None:
            out.append(KvEntry(kv.key, 8, encode_string(new_name)))
        else:
            out.append(kv)

    if not saw_block_count:
        raise ValueError(f"Missing {block_count_key} KV key in source GGUF")
    return out, arch


def select_and_renumber_tensors(
    orig_tensors: List[TensorEntry],
    layer_indices: List[int],
    alignment: int,
) -> List[Tuple[TensorEntry, TensorEntry]]:
    """Returns list of (src_tensor, dst_tensor) sorted by src absolute offset for sequential streaming."""
    layer_map: Dict[int, List[int]] = {}
    for new_i, old_i in enumerate(layer_indices):
        layer_map.setdefault(old_i, []).append(new_i)

    pairs: List[Tuple[TensorEntry, TensorEntry]] = []
    for t in orig_tensors:
        if t.name in OUTER_TENSOR_NAMES:
            pairs.append((t, TensorEntry(t.name, list(t.dims), t.qtype, 0)))
        elif t.name.startswith("blk."):
            parts = t.name.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                old_idx = int(parts[1])
                if old_idx in layer_map:
                    for new_idx in layer_map[old_idx]:
                        new_name = f"blk.{new_idx}.{parts[2]}"
                        pairs.append((t, TensorEntry(new_name, list(t.dims), t.qtype, 0)))

    # Order destination tensors cleanly: output/embd/norm/blk.0.../blk.1...
    def sort_key(pair: Tuple[TensorEntry, TensorEntry]):
        name = pair[1].name
        if name == "token_embd.weight":
            return (0, 0, name)
        if name == "output.weight":
            return (1, 0, name)
        if name == "output_norm.weight":
            return (2, 0, name)
        if name.startswith("blk."):
            parts = name.split(".", 2)
            return (3, int(parts[1]), parts[2])
        return (4, 0, name)

    pairs.sort(key=sort_key)

    cur_off = 0
    for src, dst in pairs:
        cur_off = align_up(cur_off, alignment)
        dst.offset = cur_off
        cur_off += src.nbytes

    return pairs


def http_fetch_range(url: str, start: int, end_inclusive: int, retries: int = 5) -> bytes:
    expected = end_inclusive - start + 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end_inclusive}",
                    "User-Agent": "valinor-slice-gguf/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"Unexpected HTTP status {resp.status}")
                data = resp.read()
                if resp.status == 200 and len(data) > expected:
                    data = data[start : end_inclusive + 1]
                if len(data) != expected:
                    raise RuntimeError(f"Short read: got {len(data)}, expected {expected}")
                return data
        except Exception as e:
            if attempt + 1 == retries:
                raise
            wait = min(2 ** attempt, 16)
            print(f"  [retry {attempt+1}/{retries}] range {start}-{end_inclusive}: {e}; sleep {wait}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def fetch_remote_header(url: str) -> GgufHeader:
    size = 24 * 1024 * 1024
    while True:
        print(f"Fetching remote GGUF header (0..{size-1}) ...", flush=True)
        buf = http_fetch_range(url, 0, size - 1)
        try:
            return parse_gguf_header(buf)
        except EOFError:
            size *= 2
            if size > 256 * 1024 * 1024:
                raise RuntimeError("GGUF header exceeds 256 MiB!")


def write_sliced_remote(
    url: str,
    out_path: str,
    layer_indices: List[int],
    new_name: Optional[str],
    chunk_mb: int = 16,
    workers: int = 8,
) -> dict:
    t0 = time.monotonic()
    hdr = fetch_remote_header(url)
    kvs, arch = patch_kvs_for_slice(hdr.kvs, layer_indices, new_name)
    pairs = select_and_renumber_tensors(hdr.tensors, layer_indices, hdr.alignment)

    dst_tensors = [dst for _, dst in pairs]
    dst_hdr_bytes = serialize_gguf_header(hdr.version, hdr.alignment, kvs, dst_tensors)
    total_data_bytes = (dst_tensors[-1].offset + dst_tensors[-1].nbytes) if dst_tensors else 0
    total_file_bytes = len(dst_hdr_bytes) + total_data_bytes

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".part"

    # Build list of independent chunk downloads: (src_abs_start, src_abs_end, dst_abs_start)
    chunk_bytes = chunk_mb * 1024 * 1024
    jobs: List[Tuple[int, int, int, str]] = []
    # Deduplicate by src offset? If a tensor is used once, straightforward:
    for src, dst in pairs:
        n = src.nbytes
        src_base = hdr.data_offset + src.offset
        dst_base = len(dst_hdr_bytes) + dst.offset
        pos = 0
        while pos < n:
            take = min(chunk_bytes, n - pos)
            jobs.append((src_base + pos, src_base + pos + take - 1, dst_base + pos, dst.name))
            pos += take

    download_bytes = sum(end - start + 1 for start, end, _, _ in jobs)
    print(
        f"Slicing {arch} layers {layer_indices} -> {len(dst_tensors)} tensors, "
        f"{download_bytes / (1024**3):.2f} GiB in {len(jobs)} chunks ({workers} workers)",
        flush=True,
    )

    with open(tmp_path, "wb") as f:
        f.write(dst_hdr_bytes)
        if total_data_bytes > 0:
            f.seek(total_file_bytes - 1)
            f.write(b"\x00")

    done_bytes = 0
    last_print = time.monotonic()

    def do_job(job: Tuple[int, int, int, str]) -> Tuple[int, bytes]:
        s, e, d_off, _ = job
        data = http_fetch_range(url, s, e)
        return d_off, data

    with open(tmp_path, "r+b") as wf:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            # Submit in bounded batches to keep RAM usage small (~workers * 2 * chunk_mb)
            pending = {}
            it = iter(jobs)
            max_inflight = workers * 2
            while True:
                while len(pending) < max_inflight:
                    try:
                        j = next(it)
                    except StopIteration:
                        break
                    fut = ex.submit(do_job, j)
                    pending[fut] = j
                if not pending:
                    break
                done, _ = concurrent.futures.wait(
                    pending.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done:
                    j = pending.pop(fut)
                    d_off, data = fut.result()
                    wf.seek(d_off)
                    wf.write(data)
                    done_bytes += len(data)
                    now = time.monotonic()
                    if now - last_print >= 3.0 or done_bytes == download_bytes:
                        mb_s = (done_bytes / (1024**2)) / max(now - t0, 1e-3)
                        pct = 100.0 * done_bytes / max(download_bytes, 1)
                        print(
                            f"  [{pct:5.1f}%] {done_bytes / (1024**3):.2f}/{download_bytes / (1024**3):.2f} GiB "
                            f"({mb_s:.1f} MiB/s) — wrote {j[3]}",
                            flush=True,
                        )
                        last_print = now

    os.replace(tmp_path, out_path)
    elapsed = time.monotonic() - t0
    print(f"Done: {out_path} ({total_file_bytes / (1024**3):.2f} GiB) in {elapsed:.1f}s", flush=True)
    return {
        "arch": arch,
        "layers": layer_indices,
        "n_tensors": len(dst_tensors),
        "total_bytes": total_file_bytes,
        "elapsed_s": round(elapsed, 2),
    }


def write_sliced_local(
    in_path: str,
    out_path: str,
    layer_indices: List[int],
    new_name: Optional[str],
) -> dict:
    t0 = time.monotonic()
    with open(in_path, "rb") as rf:
        hdr_probe = rf.read(64 * 1024 * 1024)
        hdr = parse_gguf_header(hdr_probe)
        kvs, arch = patch_kvs_for_slice(hdr.kvs, layer_indices, new_name)
        pairs = select_and_renumber_tensors(hdr.tensors, layer_indices, hdr.alignment)
        dst_tensors = [dst for _, dst in pairs]
        dst_hdr_bytes = serialize_gguf_header(hdr.version, hdr.alignment, kvs, dst_tensors)

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp_path = out_path + ".part"
        total_data_bytes = (dst_tensors[-1].offset + dst_tensors[-1].nbytes) if dst_tensors else 0
        total_file_bytes = len(dst_hdr_bytes) + total_data_bytes
        with open(tmp_path, "wb") as wf:
            wf.write(dst_hdr_bytes)
            buf_size = 16 * 1024 * 1024
            for src, dst in pairs:
                rf.seek(hdr.data_offset + src.offset)
                wf.seek(len(dst_hdr_bytes) + dst.offset)
                rem = src.nbytes
                while rem > 0:
                    chunk = rf.read(min(buf_size, rem))
                    if not chunk:
                        raise EOFError(f"Short read on {src.name}")
                    wf.write(chunk)
                    rem -= len(chunk)
            if total_file_bytes > wf.tell():
                wf.seek(total_file_bytes - 1)
                wf.write(b"\x00")
    os.replace(tmp_path, out_path)
    elapsed = time.monotonic() - t0
    print(f"Done (local): {out_path} ({total_file_bytes / (1024**3):.2f} GiB) in {elapsed:.1f}s", flush=True)
    return {
        "arch": arch,
        "layers": layer_indices,
        "n_tensors": len(dst_tensors),
        "total_bytes": total_file_bytes,
        "elapsed_s": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Slice a GGUF model to N full-width layers.")
    src_g = ap.add_mutually_exclusive_group(required=True)
    src_g.add_argument("--url", help="Remote GGUF URL supporting HTTP Range requests")
    src_g.add_argument("--input", help="Local GGUF file path")
    ap.add_argument("--out", required=True, help="Output GGUF path")
    ap.add_argument("--layers", default="0,3", help="Comma-separated source layer indices (default: 0,3)")
    ap.add_argument("--n-layers", type=int, default=0, help="Shortcut: take layers 0..N-1 (overrides --layers)")
    ap.add_argument("--name", default=None, help="Override general.name KV metadata")
    ap.add_argument("--chunk-mb", type=int, default=16, help="HTTP Range chunk size in MiB (default: 16)")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP Range workers (default: 8)")
    args = ap.parse_args()

    if args.n_layers > 0:
        layer_indices = list(range(args.n_layers))
    else:
        layer_indices = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    name = args.name or f"Muse-Glimmer-1.5-30B-{len(layer_indices)}L-Slice-BF16"

    if args.url:
        write_sliced_remote(args.url, args.out, layer_indices, name, args.chunk_mb, args.workers)
    else:
        write_sliced_local(args.input, args.out, layer_indices, name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
