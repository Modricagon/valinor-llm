#!/usr/bin/env python3
"""Valinor Native Tier 2 Fast Real-Server Proxy Benchmark & Regression Guard.

Clean-room, stdlib-only Python 3 benchmark harness (~60-85s end-to-end) exercising
100% of the live valinor-server HTTP/SSE serving path across 5 phases:
  - Phase 0: Pre-flight (/health, /v1/models, /api/snapshot) & optional binary
             SHA-256 + --valinor-auto-dry-run --json consistency cross-check.
  - Phase 1: Single-stream HTTP/SSE decode across 6 BetterBench-weighted
             categories (code, reasoning, prose, json, file_edit, summarization)
             with unique per-request nonces, strict cached_tokens == 0 hygiene,
             and exact 1:1 burst-collapsed SSE update gap math (2.0 ms threshold).
  - Phase 2: Fast cold prefill sweep at realistic non-power-of-two depths
             (default 1656, 6024, 11984, 23648) with 1-shot tokenizer ratio
             self-calibration and cached_tokens == 0 assertion.
  - Phase 3: Multi-stream concurrency burst (default -np 8 or auto slot detection).
  - Phase 4: Multi-turn prefix cache, SWA sliding-window block pool, and
             unlimited max_tokens protocol guard (verifying warm prefix hit,
             ancestor/continuation/divergent >SWA stability, and >256-token
             finish_reason == "stop" completion when max_tokens is omitted).
  - Background OS/VRAM observer (Windows direct PDH ctypes + DXGI snapshot,
    Linux DRM sysfs + snapshot) enforcing wddm_shared_spill_mib <= 0.1 MiB.

Zero third-party Python dependencies (strictly Python 3 standard library).
Exit codes: 0 = PASS, 1 = REGRESSION or GUARD FAILURE, 2 = CLI/usage error.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import ctypes
import datetime
import glob
import hashlib
import http.client
import io
import json
import math
import os
import pathlib
import platform
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


SCHEMA_VERSION = 1
PROVENANCE_TIER = "tier2_dev_proxy"
TOOL_NAME = "valinor_dev_server_bench"

CATEGORY_WEIGHTS: Dict[str, float] = {
    "code": 0.30,
    "reasoning": 0.20,
    "prose": 0.15,
    "json": 0.15,
    "file_edit": 0.10,
    "summarization": 0.10,
}

# Realistic BetterBench-aligned 6-category prompt suite.
# Each category carries 2 distinct prompts so passes=2 exercises varied tokens
# even in deterministic greedy (temp=0, seed=42) mode.
CATEGORY_PROMPTS: Dict[str, List[Tuple[str, str]]] = {
    "code": [
        (
            "code-lru-ttl",
            "Implement a thread-safe generic LRU cache with per-entry TTL expiration in Python 3.11+ "
            "using only the standard library (collections.OrderedDict and threading.RLock). "
            "Include get(key), put(key, value, ttl_s), purge_expired(), and stats() returning hits, "
            "misses, evictions, and current size. Follow with three concise unit test assertions.",
        ),
        (
            "code-ring-buffer",
            "Write a clean C++20 single-producer single-consumer bounded ring buffer class template "
            "using std::atomic acquire/release memory ordering, power-of-two capacity masking, "
            "try_push(const T&), try_pop(T&), size_approx(), and cache-line alignment via alignas(64). "
            "Avoid dynamic allocation after construction and explain the memory ordering invariants briefly.",
        ),
    ],
    "reasoning": [
        (
            "reasoning-scheduler",
            "Four compute jobs (A, B, C, D) must run on two identical workers starting at t=0. "
            "Job durations are A=7 min, B=4 min, C=5 min, D=6 min. Job C cannot start until B finishes, "
            "and Job D cannot start until A has run for at least 3 minutes (assume non-preemptive jobs, "
            "so D can only start at t>=3 when a worker is free). Prove the minimum possible makespan "
            "step by step and give an explicit schedule table showing start and finish times.",
        ),
        (
            "reasoning-combinatorics",
            "A distributed storage cluster has 9 independent nodes arranged in 3 racks of 3 nodes each. "
            "A quorum requires selecting 4 nodes such that no single rack contributes more than 2 nodes "
            "and at least 1 node comes from Rack 1. Calculate the exact number of valid quorums step by step, "
            "then verify your answer by subtracting invalid subsets from the unconstrained binomial count.",
        ),
    ],
    "prose": [
        (
            "prose-subsea-cables",
            "Write a clear, engaging technical essay explaining how modern transoceanic fiber-optic "
            "submarine cables are engineered, laid across abyssal trenches, powered with high-voltage "
            "direct current for erbium-doped optical repeaters, and repaired at sea when anchors or "
            "underwater landslides sever a span. Keep the prose vivid, factual, and well-structured.",
        ),
        (
            "prose-clock-sync",
            "Write a lucid narrative explaining why sub-microsecond time synchronization across "
            "modern datacenters is surprisingly difficult, tracing the progression from quartz crystal "
            "drift and NTP packet asymmetry to hardware-timestamped Precision Time Protocol (PTP) and "
            "atomic clock references. Emphasize physical intuition over equations.",
        ),
    ],
    "json": [
        (
            "json-deploy-spec",
            "Output ONLY a valid JSON object (no markdown fences) describing a 3-service production "
            "inference deployment topology with top-level keys: cluster_name, region, services (array of "
            "3 objects each containing name, replicas, port, health_check {path, interval_s, timeout_s}, "
            "resources {cpu_cores, memory_gib, gpu_count}, and retry_policy {max_attempts, backoff_ms}), "
            "and observability {metrics_port, log_level, trace_sample_rate}.",
        ),
        (
            "json-telemetry-schema",
            "Output ONLY a valid JSON object (no markdown fences) representing a benchmark run manifest "
            "with top-level keys: run_id, environment {os, kernel, gpu_model, vram_gib, driver_version}, "
            "workloads (array of 4 objects with id, prompt_tokens, output_tokens, ttft_ms, tok_per_sec, "
            "status), and thresholds {max_ttft_ms, min_tok_per_sec, max_vram_spill_mib}.",
        ),
    ],
    "file_edit": [
        (
            "file-edit-pool",
            "Review and fix the two bugs (an off-by-one capacity check and a missing lock around eviction) "
            "in the following Python snippet. Output the complete corrected class and a two-bullet changelog.\n\n"
            "```python\n"
            "import threading\n"
            "class BlockPool:\n"
            "    def __init__(self, max_blocks: int):\n"
            "        self.max_blocks = max_blocks\n"
            "        self.free = list(range(max_blocks))\n"
            "        self.in_use = {}\n"
            "        self.lock = threading.Lock()\n\n"
            "    def allocate(self, owner: str) -> int:\n"
            "        with self.lock:\n"
            "            if len(self.free) <= 1:\n"
            "                self._evict_oldest()\n"
            "            blk = self.free.pop()\n"
            "            self.in_use[blk] = owner\n"
            "            return blk\n\n"
            "    def _evict_oldest(self) -> None:\n"
            "        if not self.in_use:\n"
            "            raise RuntimeError('pool exhausted')\n"
            "        oldest = next(iter(self.in_use))\n"
            "        del self.in_use[oldest]\n"
            "        self.free.append(oldest)\n\n"
            "    def release(self, blk: int) -> None:\n"
            "        if blk in self.in_use:\n"
            "            del self.in_use[blk]\n"
            "            self.free.append(blk)\n"
            "```",
        ),
        (
            "file-edit-parser",
            "Fix the chunk-boundary handling bug and resource leak in the Python SSE line parser below, "
            "returning the complete fixed function and a concise explanation of both fixes.\n\n"
            "```python\n"
            "import json\n"
            "def parse_sse_file(path: str):\n"
            "    f = open(path, 'r', encoding='utf-8')\n"
            "    events = []\n"
            "    for raw in f:\n"
            "        line = raw.strip()\n"
            "        if not line.startswith('data:'):\n"
            "            continue\n"
            "        payload = line[6:]\n"
            "        if payload == '[DONE]':\n"
            "            return events\n"
            "        events.append(json.loads(payload))\n"
            "    return events\n"
            "```",
        ),
    ],
    "summarization": [
        (
            "summ-incident",
            "Summarize the following incident report into three short sections: Root Cause, Timeline, "
            "and Preventive Actions.\n\n"
            "Incident Report IR-412: At 14:12 UTC on Tuesday, p99 inference latency across the West-2 "
            "GPU cluster jumped from 42 ms to 390 ms while total request volume rose only 8%. Automated "
            "alerts initially pointed to network saturation, but NIC telemetry showed 18% utilization. "
            "At 14:21 UTC, on-call engineers inspected OS GPU memory counters and discovered that a "
            "background container image pre-puller had enabled an experimental cache-pinning flag, "
            "raising dedicated VRAM allocation from 15.1 GiB to 15.9 GiB on 16 GiB cards and triggering "
            "page migration into host memory across PCIe. Rolling back the pre-puller config at 14:29 UTC "
            "immediately restored local residency and returned p99 latency to 41 ms by 14:31 UTC. "
            "No customer requests returned HTTP 5xx errors, though 112 streaming responses exceeded the "
            "200 ms first-token SLO. Follow-up work includes adding an automated VRAM-spill gate in CI, "
            "isolating maintenance daemons from GPU device nodes, and surfacing OS local-vs-shared memory "
            "gauges in the primary health dashboard.",
        ),
        (
            "summ-architecture",
            "Produce a concise executive summary (4 bullet points max) of the following technical brief.\n\n"
            "Technical Brief TB-089: Modern speculative decoding pipelines pair a compact draft model "
            "with a full-size verifier so multiple candidate tokens are evaluated in a single forward "
            "pass. On memory-bandwidth-bound GPUs, verifying 8 to 15 candidate tokens costs nearly the "
            "same VRAM weight-read time as verifying a single token, multiplying effective output "
            "throughput by 3x to 6x whenever draft acceptance remains high. However, long-context "
            "prefills behave differently: during 8k to 32k token ingestion, compute intensity dominates "
            "and keeping draft KV buffers or intermediate hidden-state taps resident can reduce available "
            "scratch headroom. Evicting draft leases during large prefills and capturing only tail taps "
            "preserves full prefill throughput while immediately restoring speculative speed during decode.",
        ),
    ],
}

CONCURRENCY_PROMPTS: List[str] = [
    "Explain how hash table open addressing differs from separate chaining in three concise sentences.",
    "List four advantages of paged KV cache allocation over contiguous per-sequence buffers.",
    "Briefly describe how TCP congestion control uses AIMD to converge toward fair bandwidth sharing.",
    "Explain why B-trees outperform binary search trees on block-oriented NVMe storage.",
    "Summarize the difference between acquire-release and sequentially consistent atomic operations.",
    "Explain how radix trees accelerate shared prompt prefix matching in multi-turn LLM serving.",
    "Describe why SIMD warp/wavefront divergence reduces GPU ALU utilization on branch-heavy code.",
    "Briefly explain the trade-off between FP8 and INT4 weight quantization for decode bandwidth.",
]

# Non-repetitive technical paragraph templates for realistic prefill & Phase 4 prefix generation.
_FILLER_TOPICS: List[str] = [
    "memory hierarchy alignment, cache-line coalescing, and asynchronous DMA overlap across PCIe lanes",
    "paged attention block tables, reference counting, and copy-on-write prefix sharing across slots",
    "sliding-window attention ring buffers, physical block recycling, and sequence truncation invariants",
    "matrix-multiply accumulator tiling, shared-memory bank-conflict avoidance, and register pressure",
    "speculative verification trees, acceptance probability calibration, and draft eviction thresholds",
    "HTTP/1.1 chunked transfer framing, Server-Sent Events flushing, and TCP_NODELAY latency control",
    "quantized dequantization unpacking, group-scale alignment, and mixed-precision dot-product pipelines",
    "tensor-parallel all-reduce rings, barrier-free peer signaling, and rank-zero logit aggregation",
    "deterministic greedy argmax tie-breaking, seeded pseudo-random sampling, and grammar mask pruning",
    "VRAM budget reservation, hardware thermal hysteresis, and non-blocking health telemetry polling",
]

_FILLER_METRICS: List[str] = [
    "bandwidth utilization", "tail update latency", "resident footprint", "prefill throughput",
    "block pool headroom", "prefix reuse ratio", "DMA overlap efficiency", "scheduler fairness",
    "register occupancy", "kernel launch overhead", "token acceptance length", "queue wait time",
]


# ---------------------------------------------------------------------------
# Pure Numeric & SSE Math Helpers (Directly Unit-Testable)
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile matching BetterBench / check_roofline_gate.py."""
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    k = (len(s) - 1) * max(0.0, min(100.0, float(pct))) / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def collapse_update_gaps(
    raw_gaps_ms: Sequence[float],
    burst_threshold_ms: float = 2.0,
) -> Tuple[List[float], int]:
    """Collapse sub-threshold speculative SSE burst gaps into true inter-update gaps.

    Matches Section 4.2 & BetterBench 1:1:
      - Accumulates consecutive inter-chunk gaps until a gap >= burst_threshold_ms
        is seen, emitting the full inter-update interval from burst start to next
        burst start.
      - Returns (collapsed_gaps_ms, num_collapsed_updates).
      - When raw_gaps_ms is empty, returns ([], 1) assuming >= 1 delta arrived.
      - When all gaps are < burst_threshold_ms (single burst), returns ([], 1).
    """
    if not raw_gaps_ms:
        return [], 1
    collapsed: List[float] = []
    acc = 0.0
    for g in raw_gaps_ms:
        val = float(g)
        acc += val
        if val >= burst_threshold_ms:
            collapsed.append(acc)
            acc = 0.0
    if collapsed:
        return collapsed, len(collapsed) + 1
    return [], 1


def compute_sse_timing_metrics(
    t_sent: float,
    t_end: float,
    delta_timestamps: Sequence[float],
    prompt_tokens: int,
    completion_tokens: int,
    burst_threshold_ms: float = 2.0,
) -> Dict[str, Any]:
    """Compute exact BetterBench-compatible TTFT, burst-collapsed gaps, tok/upd & decode TPS."""
    wall_ms = max(0.0, (t_end - t_sent) * 1000.0)
    if not delta_timestamps:
        return {
            "ttft_ms": round(wall_ms, 4),
            "wall_ms": round(wall_ms, 4),
            "raw_gaps_ms": [],
            "collapsed_gaps_ms": [],
            "num_collapsed_updates": 0,
            "update_p50_ms": 0.0,
            "update_p99_ms": 0.0,
            "tokens_per_update": 0.0,
            "decode_tps": 0.0,
            "total_tps": 0.0,
            "client_pp_tps": round(prompt_tokens / (wall_ms / 1000.0), 4) if (prompt_tokens > 0 and wall_ms > 0.0) else 0.0,
        }

    t_first = float(delta_timestamps[0])
    t_last = float(delta_timestamps[-1])
    ttft_ms = max(0.0, (t_first - t_sent) * 1000.0)
    raw_gaps_ms = [
        max(0.0, (float(delta_timestamps[i]) - float(delta_timestamps[i - 1])) * 1000.0)
        for i in range(1, len(delta_timestamps))
    ]
    collapsed_gaps_ms, num_updates = collapse_update_gaps(raw_gaps_ms, burst_threshold_ms=burst_threshold_ms)

    eff_ctok = completion_tokens if completion_tokens > 0 else len(delta_timestamps)
    decode_span_s = max(0.0, t_last - t_first)
    if eff_ctok > 1 and decode_span_s > 0.0:
        decode_tps = (eff_ctok - 1) / decode_span_s
    elif eff_ctok > 0 and wall_ms > 0.0:
        decode_tps = eff_ctok / (wall_ms / 1000.0)
    else:
        decode_tps = 0.0

    total_tps = (eff_ctok / (wall_ms / 1000.0)) if (eff_ctok > 0 and wall_ms > 0.0) else 0.0
    client_pp_tps = (prompt_tokens / (ttft_ms / 1000.0)) if (prompt_tokens > 0 and ttft_ms > 0.0) else 0.0
    tokens_per_update = (eff_ctok / num_updates) if (eff_ctok > 0 and num_updates > 0) else 0.0

    gap_basis = collapsed_gaps_ms if collapsed_gaps_ms else raw_gaps_ms
    upd_p50 = percentile(gap_basis, 50.0) if gap_basis else 0.0
    upd_p99 = percentile(gap_basis, 99.0) if gap_basis else 0.0

    return {
        "ttft_ms": round(ttft_ms, 4),
        "wall_ms": round(wall_ms, 4),
        "raw_gaps_ms": [round(g, 5) for g in raw_gaps_ms],
        "collapsed_gaps_ms": [round(g, 5) for g in collapsed_gaps_ms],
        "num_collapsed_updates": num_updates,
        "update_p50_ms": round(upd_p50, 4),
        "update_p99_ms": round(upd_p99, 4),
        "tokens_per_update": round(tokens_per_update, 4),
        "decode_tps": round(decode_tps, 4),
        "total_tps": round(total_tps, 4),
        "client_pp_tps": round(client_pp_tps, 4),
    }


def depth_bucket_info(target_depth: int) -> Tuple[str, int, str]:
    """Map realistic target token depth to (short_label, bucket_depth, summary_key)."""
    if target_depth <= 3000:
        return "2k", 2000, "prefill_2k_tps"
    if target_depth <= 9000:
        return "8k", 8000, "prefill_8k_tps"
    if target_depth <= 18000:
        return "16k", 16000, "prefill_16k_tps"
    if target_depth <= 36000:
        return "32k", 32000, "prefill_32k_tps"
    k = max(1, int(round(target_depth / 1000.0)))
    return f"{k}k", k * 1000, f"prefill_{k}k_tps"


def build_synthetic_document(
    nonce: str,
    target_tokens: int,
    chars_per_token: float = 4.0,
    salt: str = "doc",
) -> str:
    """Build deterministic, varied technical prose targeting ~target_tokens."""
    target_chars = max(64, int(round(target_tokens * max(1.5, min(8.0, chars_per_token)))))
    parts: List[str] = [
        f"[nonce={nonce}][corpus={salt}] Engineering Reference Manual.\n"
    ]
    cur_len = len(parts[0])
    sec_idx = 1
    while cur_len < target_chars:
        topic = _FILLER_TOPICS[(sec_idx - 1) % len(_FILLER_TOPICS)]
        metric_a = _FILLER_METRICS[(sec_idx * 3) % len(_FILLER_METRICS)]
        metric_b = _FILLER_METRICS[(sec_idx * 5 + 2) % len(_FILLER_METRICS)]
        digest = hashlib.blake2b(
            f"{nonce}:{salt}:{sec_idx}".encode("utf-8"), digest_size=4
        ).hexdigest()
        para = (
            f"Section {sec_idx} (ref-{digest}): Subsystem node {sec_idx:04d} coordinates {topic}. "
            f"During sustained workload sweeps, operators track {metric_a} alongside {metric_b} "
            f"to confirm bounded allocation below device budget, clean block recycling after stream "
            f"completion, and predictable tail latency across concurrent queues.\n"
        )
        parts.append(para)
        cur_len += len(para)
        sec_idx += 1

    text = "".join(parts)
    if len(text) > target_chars:
        cut = text.rfind(" ", 0, target_chars)
        if cut > 64:
            text = text[:cut]
        else:
            text = text[:target_chars]
    return text


def make_nonce() -> str:
    return uuid.uuid4().hex[:12]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


# ---------------------------------------------------------------------------
# Stdlib HTTP / SSE Client (TCP_NODELAY, Chunk-Immediate Streaming)
# ---------------------------------------------------------------------------


def _iter_sse_lines(resp: http.client.HTTPResponse):
    """Yield complete decoded SSE lines immediately as HTTP chunks arrive (via read1)."""
    buf = bytearray()
    while True:
        chunk = resp.read1(8192)
        if not chunk:
            if buf:
                yield buf.decode("utf-8", errors="replace")
            break
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line_bytes = bytes(buf[:nl])
            del buf[: nl + 1]
            yield line_bytes.decode("utf-8", errors="replace")


class HttpClient:
    """Minimal stdlib HTTP/HTTPS client with TCP_NODELAY for exact SSE timing."""

    def __init__(self, base_url: str, api_key: str = "", timeout: float = 120.0) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme in --url '{base_url}' (expected http or https)")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)

    def _open_conn(self, timeout: Optional[float] = None) -> http.client.HTTPConnection:
        t = self.timeout if timeout is None else float(timeout)
        if self.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(self.host, self.port, timeout=t)
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=t)
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return conn

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def get_json(self, path: str, timeout: Optional[float] = None) -> Tuple[int, Optional[Dict[str, Any]], str]:
        full_path = f"{self.base_path}{path}"
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = self._open_conn(timeout=timeout)
            conn.request("GET", full_path, headers=self._headers())
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            status = int(resp.status)
            if not raw.strip():
                return status, None, ""
            try:
                parsed = json.loads(raw)
                return status, parsed if isinstance(parsed, dict) else {"data": parsed}, ""
            except json.JSONDecodeError as exc:
                return status, None, f"invalid JSON from GET {path}: {exc}"
        except Exception as exc:
            return 0, None, f"GET {path} failed: {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def post_chat_stream(
        self,
        payload: Dict[str, Any],
        burst_threshold_ms: float = 2.0,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """POST /v1/chat/completions with stream=true and capture per-chunk SSE timestamps."""
        full_path = f"{self.base_path}/v1/chat/completions"
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = self._headers(
            {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Content-Length": str(len(body_bytes)),
            }
        )

        conn: Optional[http.client.HTTPConnection] = None
        delta_timestamps: List[float] = []
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        finish_reason: Optional[str] = None
        usage: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}
        sse_error: Optional[str] = None
        http_status = 0

        try:
            conn = self._open_conn(timeout=timeout)
            t_sent = time.perf_counter()
            conn.request("POST", full_path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            http_status = int(resp.status)

            if http_status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")[:512]
                t_end = time.perf_counter()
                return {
                    "ok": False,
                    "http_status": http_status,
                    "error": f"HTTP {http_status}: {err_body}",
                    "ttft_ms": round((t_end - t_sent) * 1000.0, 4),
                    "wall_ms": round((t_end - t_sent) * 1000.0, 4),
                    "t_first": None,
                    "t_last": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "finish_reason": None,
                    "update_gaps_ms": [],
                    "collapsed_gaps_ms": [],
                    "update_p50_ms": 0.0,
                    "update_p99_ms": 0.0,
                    "tokens_per_update": 0.0,
                    "decode_tps": 0.0,
                    "total_tps": 0.0,
                    "client_pp_tps": 0.0,
                    "server_pp_tps": None,
                    "pp_tps": 0.0,
                    "timings": {},
                }

            # Read SSE stream immediately as HTTP chunks arrive (zero byte-by-byte overhead).
            for raw_line in _iter_sse_lines(resp):
                line = raw_line.strip()
                if not line or line.startswith(":") or line.startswith("event:"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue

                if "error" in chunk and chunk["error"] is not None:
                    err_obj = chunk["error"]
                    if isinstance(err_obj, dict):
                        sse_error = f"{err_obj.get('type', 'sse_error')}: {err_obj.get('message', err_obj)}"
                    else:
                        sse_error = str(err_obj)
                    continue

                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]

                choices = chunk.get("choices")
                if isinstance(choices, list) and choices:
                    c0 = choices[0] if isinstance(choices[0], dict) else {}
                    delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}
                    c_txt = delta.get("content")
                    r_txt = delta.get("reasoning_content")
                    has_content = isinstance(c_txt, str) and len(c_txt) > 0
                    has_reasoning = isinstance(r_txt, str) and len(r_txt) > 0
                    if has_content or has_reasoning:
                        delta_timestamps.append(time.perf_counter())
                        if has_content:
                            content_parts.append(c_txt)
                        if has_reasoning:
                            reasoning_parts.append(r_txt)
                    fr = c0.get("finish_reason")
                    if fr is not None:
                        finish_reason = str(fr)

            t_end = time.perf_counter()
        except Exception as exc:
            t_end = time.perf_counter()
            return {
                "ok": False,
                "http_status": http_status,
                "error": f"SSE request failed: {exc}",
                "ttft_ms": 0.0,
                "wall_ms": 0.0,
                "t_first": None,
                "t_last": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "finish_reason": None,
                "update_gaps_ms": [],
                "collapsed_gaps_ms": [],
                "update_p50_ms": 0.0,
                "update_p99_ms": 0.0,
                "tokens_per_update": 0.0,
                "decode_tps": 0.0,
                "total_tps": 0.0,
                "client_pp_tps": 0.0,
                "server_pp_tps": None,
                "pp_tps": 0.0,
                "timings": {},
            }
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        prompt_tokens = int(
            usage.get("prompt_tokens")
            if usage.get("prompt_tokens") is not None
            else (timings.get("prompt_n") or 0)
        )
        completion_tokens = int(
            usage.get("completion_tokens")
            if usage.get("completion_tokens") is not None
            else (
                timings.get("predicted_n")
                if timings.get("predicted_n") is not None
                else len(delta_timestamps)
            )
        )
        ptd = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
        if "cached_tokens" in ptd and ptd["cached_tokens"] is not None:
            cached_tokens = int(ptd["cached_tokens"])
        elif "cache_n" in timings and timings["cache_n"] is not None:
            cached_tokens = int(timings["cache_n"])
        else:
            cached_tokens = 0

        timing_stats = compute_sse_timing_metrics(
            t_sent=t_sent,
            t_end=t_end,
            delta_timestamps=delta_timestamps,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            burst_threshold_ms=burst_threshold_ms,
        )

        server_pp_raw = timings.get("prompt_per_second")
        server_pp_tps = (
            round(float(server_pp_raw), 4)
            if (server_pp_raw is not None and float(server_pp_raw) > 0.0)
            else None
        )
        if server_pp_tps is not None and cached_tokens == 0:
            primary_pp_tps = server_pp_tps
        else:
            primary_pp_tps = timing_stats["client_pp_tps"]

        ok = sse_error is None
        return {
            "ok": ok,
            "http_status": http_status,
            "error": sse_error,
            "ttft_ms": timing_stats["ttft_ms"],
            "wall_ms": timing_stats["wall_ms"],
            "t_first": delta_timestamps[0] if delta_timestamps else None,
            "t_last": delta_timestamps[-1] if delta_timestamps else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "finish_reason": finish_reason,
            "delta_chunks": len(delta_timestamps),
            "update_gaps_ms": timing_stats["raw_gaps_ms"],
            "collapsed_gaps_ms": timing_stats["collapsed_gaps_ms"],
            "num_collapsed_updates": timing_stats["num_collapsed_updates"],
            "update_p50_ms": timing_stats["update_p50_ms"],
            "update_p99_ms": timing_stats["update_p99_ms"],
            "tokens_per_update": timing_stats["tokens_per_update"],
            "decode_tps": timing_stats["decode_tps"],
            "total_tps": timing_stats["total_tps"],
            "client_pp_tps": timing_stats["client_pp_tps"],
            "server_pp_tps": server_pp_tps,
            "pp_tps": primary_pp_tps,
            "timings": timings,
            "content_chars": sum(len(p) for p in content_parts),
            "reasoning_chars": sum(len(p) for p in reasoning_parts),
        }


# ---------------------------------------------------------------------------
# Background OS / VRAM Observer (Windows Direct PDH ctypes + Linux DRM sysfs)
# ---------------------------------------------------------------------------


def detect_windows_server_pid(host: str, port: int) -> Optional[int]:
    """Best-effort detection of local valinor-server.exe PID on Windows."""
    if sys.platform != "win32":
        return None
    if host not in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        return None

    # 1. Match exact listening TCP port via netstat -ano -p tcp
    try:
        proc = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            port_suffix = f":{port}"
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[0].upper() == "TCP" and parts[3].upper() == "LISTENING":
                    local_addr = parts[1]
                    if local_addr.endswith(port_suffix):
                        try:
                            pid = int(parts[4])
                            if pid > 0:
                                return pid
                        except ValueError:
                            pass
    except Exception:
        pass

    # 2. Fallback: tasklist for valinor-server.exe
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq valinor-server.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            reader = csv.reader(io.StringIO(proc.stdout))
            for row in reader:
                if len(row) >= 2 and "valinor-server" in row[0].lower():
                    try:
                        pid = int(row[1].strip())
                        if pid > 0:
                            return pid
                    except ValueError:
                        pass
    except Exception:
        pass

    return None


class _PdhFmtCounterValue(ctypes.Structure):
    _fields_ = [
        ("CStatus", ctypes.c_uint32),
        ("largeValue", ctypes.c_int64),
    ]


class _PdhFmtCounterValueItemW(ctypes.Structure):
    _fields_ = [
        ("szName", ctypes.c_wchar_p),
        ("FmtValue", _PdhFmtCounterValue),
    ]


class _WinPdhGpuSampler:
    """Zero-overhead direct pdh.dll ctypes sampler for Windows GPU Process Memory."""

    PDH_FMT_LARGE = 0x00000400
    PDH_MORE_DATA = 0x800007D2

    def __init__(self) -> None:
        self._pdh: Any = None
        self._query = ctypes.c_void_p(0)
        self._counters: Dict[str, ctypes.c_void_p] = {}
        self.available = False
        self.error = ""
        self._init_pdh()

    def _init_pdh(self) -> None:
        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.WinDLL("pdh.dll")
            pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhOpenQueryW.restype = ctypes.c_uint32
            pdh.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_uint32
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_uint32
            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_uint32
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_uint32

            q = ctypes.c_void_p(0)
            st = pdh.PdhOpenQueryW(None, None, ctypes.byref(q))
            if st != 0:
                self.error = f"PdhOpenQueryW failed: 0x{st:08x}"
                return

            counter_specs = {
                "dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
                "local": r"\GPU Process Memory(*)\Local Usage",
                "non_local": r"\GPU Process Memory(*)\Non-Local Usage",
                "shared": r"\GPU Process Memory(*)\Shared Usage",
            }
            handles: Dict[str, ctypes.c_void_p] = {}
            for key, path in counter_specs.items():
                hc = ctypes.c_void_p(0)
                cst = pdh.PdhAddEnglishCounterW(q, path, None, ctypes.byref(hc))
                if cst == 0:
                    handles[key] = hc
            if not handles:
                pdh.PdhCloseQuery(q)
                self.error = "No GPU Process Memory PDH counters available"
                return

            self._pdh = pdh
            self._query = q
            self._counters = handles
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False

    def _read_counter_by_luid_for_pid(self, hc: ctypes.c_void_p, pid_prefix: str) -> Dict[str, int]:
        """Read PDH counter array grouped per adapter LUID for a specific process PID."""
        buf_size = ctypes.c_uint32(0)
        item_count = ctypes.c_uint32(0)
        st = self._pdh.PdhGetFormattedCounterArrayW(
            hc, self.PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
        )
        if st != self.PDH_MORE_DATA or buf_size.value == 0:
            return {}

        raw = ctypes.create_string_buffer(buf_size.value)
        st = self._pdh.PdhGetFormattedCounterArrayW(
            hc, self.PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), raw
        )
        if st != 0 or item_count.value == 0:
            return {}

        arr_type = _PdhFmtCounterValueItemW * item_count.value
        items = ctypes.cast(raw, ctypes.POINTER(arr_type)).contents
        by_luid: Dict[str, int] = {}
        for idx in range(item_count.value):
            name = items[idx].szName
            if not name:
                continue
            low = name.lower()
            if low.startswith(pid_prefix):
                if items[idx].FmtValue.CStatus == 0:
                    val = int(items[idx].FmtValue.largeValue)
                    if val >= 0:
                        luid_key = low[len(pid_prefix):] or "default"
                        by_luid[luid_key] = by_luid.get(luid_key, 0) + val
        return by_luid

    def sample(self, server_pid: int, world_size: int = 1) -> Optional[Dict[str, Any]]:
        if not self.available or server_pid <= 0:
            return None
        try:
            st = self._pdh.PdhCollectQueryData(self._query)
            if st != 0:
                return None
            pid_prefix = f"pid_{server_pid}_"
            per_metric_luids: Dict[str, Dict[str, int]] = {}
            all_luids: set[str] = set()
            for key, hc in self._counters.items():
                luids_map = self._read_counter_by_luid_for_pid(hc, pid_prefix)
                per_metric_luids[key] = luids_map
                all_luids.update(luids_map.keys())
            if not all_luids:
                return None
            mib = 1024.0 * 1024.0
            per_luid_mib: Dict[str, Dict[str, float]] = {}
            for luid in sorted(all_luids):
                per_luid_mib[luid] = {
                    f"{k}_mib": per_metric_luids.get(k, {}).get(luid, 0) / mib
                    for k in ("dedicated", "local", "non_local", "shared")
                }
            return select_primary_luid_metrics(per_luid_mib, world_size=max(1, world_size))
        except Exception:
            return None

    def close(self) -> None:
        if self._pdh is not None and self._query.value:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
            self._query = ctypes.c_void_p(0)
        self.available = False


def select_primary_luid_metrics(
    per_luid_mib: Dict[str, Dict[str, float]],
    world_size: int = 1,
) -> Dict[str, Any]:
    """Select the primary discrete GPU LUID(s) by Dedicated Usage.

    Prevents Windows integrated-GPU (UMA) LUIDs from double-counting pinned host
    RAM as Local Usage or Shared Usage alongside the discrete GPU LUID.
    """
    if not per_luid_mib:
        return {"dedicated_mib": 0.0, "local_mib": 0.0, "non_local_mib": 0.0, "shared_mib": 0.0, "demotion_mib": 0.0, "primary_luids": []}

    ranked = sorted(
        per_luid_mib.items(),
        key=lambda kv: (kv[1].get("dedicated_mib", 0.0), kv[1].get("local_mib", 0.0)),
        reverse=True,
    )
    selected = ranked[: max(1, int(world_size))]
    # Per-GPU maxima for budget/demotion comparison; primary LUID metrics for 1-GPU
    max_ded = max(m.get("dedicated_mib", 0.0) for _, m in selected)
    max_loc = max(m.get("local_mib", m.get("dedicated_mib", 0.0)) for _, m in selected)
    max_nonloc = max(m.get("non_local_mib", 0.0) for _, m in selected)
    max_shr = max(m.get("shared_mib", 0.0) for _, m in selected)
    max_demotion = max(
        max(0.0, m.get("dedicated_mib", 0.0) - m.get("local_mib", m.get("dedicated_mib", 0.0)))
        for _, m in selected
    )
    return {
        "dedicated_mib": max_ded,
        "local_mib": max_loc,
        "non_local_mib": max_nonloc,
        "shared_mib": max_shr,
        "demotion_mib": max_demotion,
        "primary_luids": [luid for luid, _ in selected],
    }


def _sample_win_typeperf_fallback(server_pid: int, world_size: int = 1) -> Optional[Dict[str, Any]]:
    """Fallback typeperf single-shot sampler grouped per LUID if pdh.dll is unavailable."""
    if sys.platform != "win32" or server_pid <= 0:
        return None
    counters = [
        rf"\GPU Process Memory(pid_{server_pid}_*)\Dedicated Usage",
        rf"\GPU Process Memory(pid_{server_pid}_*)\Local Usage",
        rf"\GPU Process Memory(pid_{server_pid}_*)\Shared Usage",
    ]
    try:
        proc = subprocess.run(
            ["typeperf", "-sc", "1", *counters],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        rows = list(csv.reader(io.StringIO(proc.stdout)))
        data_rows = [r for r in rows if len(r) >= 2 and r[0].strip() and not r[0].startswith("(PDH")]
        header_rows = [r for r in rows if len(r) >= 2 and r[0].startswith("(PDH")]
        if not header_rows or not data_rows:
            return None
        hdr = header_rows[0]
        vals = data_rows[-1]
        per_luid: Dict[str, Dict[str, float]] = {}
        mib = 1024.0 * 1024.0
        luid_re = re.compile(r"pid_\d+_([^)]+)\)", re.IGNORECASE)
        for col_name, raw_v in zip(hdr[1:], vals[1:]):
            try:
                v = float(raw_v)
            except ValueError:
                continue
            m = luid_re.search(col_name)
            luid = m.group(1).lower() if m else "default"
            entry = per_luid.setdefault(luid, {"dedicated_mib": 0.0, "local_mib": 0.0, "non_local_mib": 0.0, "shared_mib": 0.0})
            low = col_name.lower()
            if "dedicated usage" in low:
                entry["dedicated_mib"] += v / mib
            elif "local usage" in low and "non-local" not in low:
                entry["local_mib"] += v / mib
            elif "shared usage" in low:
                entry["shared_mib"] += v / mib
        return select_primary_luid_metrics(per_luid, world_size=world_size) if per_luid else None
    except Exception:
        return None


def _sample_linux_drm_sysfs() -> Optional[Dict[str, float]]:
    """Lightweight stdlib Linux AMD GPU VRAM & temperature reader from /sys/class/drm."""
    if not sys.platform.startswith("linux"):
        return None
    vram_used_bytes = 0
    vram_total_bytes = 0
    gtt_used_bytes = 0
    max_temp_c = 0.0
    found = False
    for card_dir in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        used_p = pathlib.Path(card_dir) / "mem_info_vram_used"
        tot_p = pathlib.Path(card_dir) / "mem_info_vram_total"
        gtt_p = pathlib.Path(card_dir) / "mem_info_gtt_used"
        if used_p.is_file() and tot_p.is_file():
            try:
                u = int(used_p.read_text(encoding="utf-8").strip())
                t = int(tot_p.read_text(encoding="utf-8").strip())
                if t > 0:
                    vram_used_bytes += u
                    vram_total_bytes += t
                    found = True
                if gtt_p.is_file():
                    gtt_used_bytes += int(gtt_p.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                pass
        for tfile in glob.glob(os.path.join(card_dir, "hwmon", "hwmon*", "temp*_input")):
            try:
                mc = int(pathlib.Path(tfile).read_text(encoding="utf-8").strip())
                c = mc / 1000.0
                if 0.0 < c < 150.0 and c > max_temp_c:
                    max_temp_c = c
            except (OSError, ValueError):
                pass
    if not found:
        return None
    mib = 1024.0 * 1024.0
    return {
        "vram_used_mib": vram_used_bytes / mib,
        "vram_total_mib": vram_total_bytes / mib,
        "gtt_used_mib": gtt_used_bytes / mib,
        "max_temp_c": max_temp_c,
    }


class OsVramObserver:
    """Background daemon thread polling OS VRAM / WDDM counters + /api/snapshot."""

    def __init__(
        self,
        client: HttpClient,
        check_wddm_spill: bool,
        server_pid: Optional[int] = None,
        world_size: int = 1,
        interval_s: float = 0.5,
        enabled: bool = True,
    ) -> None:
        self._client = client
        self._check_wddm_spill = check_wddm_spill
        self._server_pid = server_pid
        self._world_size = max(1, int(world_size))
        self._interval_s = max(0.1, float(interval_s))
        self._enabled = enabled
        self._phase_lock = threading.Lock()
        self._phase = "preflight"
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: List[Dict[str, Any]] = []
        self._pdh: Optional[_WinPdhGpuSampler] = None
        self._observer_method = "snapshot_only"

    def set_phase(self, phase: str) -> None:
        with self._phase_lock:
            self._phase = phase

    def _current_phase(self) -> str:
        with self._phase_lock:
            return self._phase

    def start(self) -> None:
        if not self._enabled:
            return
        if sys.platform == "win32":
            if self._server_pid is None:
                self._server_pid = detect_windows_server_pid(self._client.host, self._client.port)
            if self._server_pid and self._server_pid > 0:
                self._pdh = _WinPdhGpuSampler()
                if self._pdh.available:
                    self._observer_method = "windows_pdh_ctypes + snapshot"
                else:
                    self._observer_method = "windows_typeperf_fallback + snapshot"
            else:
                self._observer_method = "snapshot_only"
        elif sys.platform.startswith("linux"):
            self._observer_method = "linux_drm_sysfs + snapshot"
        else:
            self._observer_method = "snapshot_only"

        self._thread = threading.Thread(target=self._run, name="os-vram-observer", daemon=True)
        self._thread.start()

    def _poll_once(self) -> None:
        sample: Dict[str, Any] = {
            "ts": time.perf_counter(),
            "phase": self._current_phase(),
        }
        # 1. OS-level GPU counters
        if sys.platform == "win32" and self._server_pid:
            os_mem: Optional[Dict[str, Any]] = None
            if self._pdh is not None and self._pdh.available:
                os_mem = self._pdh.sample(self._server_pid, world_size=self._world_size)
            elif self._check_wddm_spill:
                os_mem = _sample_win_typeperf_fallback(self._server_pid, world_size=self._world_size)
            if os_mem is not None:
                sample["win_pdh"] = os_mem
        elif sys.platform.startswith("linux"):
            drm = _sample_linux_drm_sysfs()
            if drm is not None:
                sample["linux_drm"] = drm

        # 2. Server /api/snapshot telemetry
        st, snap, _ = self._client.get_json("/api/snapshot", timeout=2.0)
        if st == 200 and isinstance(snap, dict):
            mib = 1024.0 * 1024.0
            snap_rec: Dict[str, Any] = {}
            if snap.get("os_vram_used_bytes") is not None:
                snap_rec["os_vram_used_mib"] = float(snap["os_vram_used_bytes"]) / mib
            if snap.get("os_vram_total_bytes") is not None:
                snap_rec["os_vram_total_mib"] = float(snap["os_vram_total_bytes"]) / mib
            if snap.get("vram_used_bytes") is not None:
                snap_rec["vram_used_mib"] = float(snap["vram_used_bytes"]) / mib
            if snap.get("vram_pressure_ratio") is not None:
                snap_rec["vram_pressure_ratio"] = float(snap["vram_pressure_ratio"])
            if snap.get("max_temp_c") is not None:
                snap_rec["max_temp_c"] = float(snap["max_temp_c"])
            if snap.get("throttle_state") is not None:
                snap_rec["throttle_state"] = str(snap["throttle_state"])
            if snap.get("thermal_throttle_active") is not None:
                snap_rec["thermal_throttle_active"] = bool(snap["thermal_throttle_active"])
            if snap.get("wddm_shared_spill_mib") is not None:
                snap_rec["wddm_shared_spill_mib"] = float(snap["wddm_shared_spill_mib"])
            if snap.get("peak_local_mib") is not None:
                snap_rec["peak_local_mib"] = float(snap["peak_local_mib"])
            if snap.get("dxgi_local_budget_mib") is not None:
                snap_rec["dxgi_local_budget_mib"] = float(snap["dxgi_local_budget_mib"])
            sample["snapshot"] = snap_rec

        self._samples.append(sample)

    def _run(self) -> None:
        while not self._stop_ev.is_set():
            t0 = time.perf_counter()
            self._poll_once()
            elapsed = time.perf_counter() - t0
            wait_s = max(0.05, self._interval_s - elapsed)
            self._stop_ev.wait(wait_s)

    def stop_and_summarize(self, preflight_snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._thread is not None:
            self._stop_ev.set()
            self._thread.join(timeout=3.0)
        if self._pdh is not None:
            self._pdh.close()

        # If background thread did not collect a sample (e.g. ultra-fast mock run), do one final poll
        if self._enabled and not self._samples:
            self._poll_once()

        return summarize_os_vram_samples(
            samples=self._samples,
            platform_name=sys.platform,
            observer_method=self._observer_method,
            server_pid=self._server_pid,
            check_wddm_spill=self._check_wddm_spill,
            preflight_snapshot=preflight_snapshot,
        )


def summarize_os_vram_samples(
    samples: Sequence[Dict[str, Any]],
    platform_name: str,
    observer_method: str,
    server_pid: Optional[int],
    check_wddm_spill: bool,
    preflight_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summarize collected OS VRAM / WDDM samples into deterministic telemetry & pass/fail."""
    mib = 1024.0 * 1024.0
    pdh_all = [s["win_pdh"] for s in samples if isinstance(s.get("win_pdh"), dict)]
    active_phases = {"phase1_decode", "phase2_prefill", "phase3_concurrency", "phase4_guards"}
    pdh_active = [
        s["win_pdh"]
        for s in samples
        if isinstance(s.get("win_pdh"), dict) and s.get("phase") in active_phases
    ]
    if not pdh_active and len(pdh_all) > 1:
        pdh_active = pdh_all[1:]
    elif not pdh_active:
        pdh_active = pdh_all

    snaps = [s["snapshot"] for s in samples if isinstance(s.get("snapshot"), dict)]
    if preflight_snapshot and not snaps:
        snaps = [
            {
                k: v
                for k, v in {
                    "os_vram_used_mib": (
                        float(preflight_snapshot["os_vram_used_bytes"]) / mib
                        if preflight_snapshot.get("os_vram_used_bytes") is not None
                        else None
                    ),
                    "os_vram_total_mib": (
                        float(preflight_snapshot["os_vram_total_bytes"]) / mib
                        if preflight_snapshot.get("os_vram_total_bytes") is not None
                        else None
                    ),
                    "vram_pressure_ratio": preflight_snapshot.get("vram_pressure_ratio"),
                    "max_temp_c": preflight_snapshot.get("max_temp_c"),
                    "wddm_shared_spill_mib": preflight_snapshot.get("wddm_shared_spill_mib"),
                    "peak_local_mib": preflight_snapshot.get("peak_local_mib"),
                    "dxgi_local_budget_mib": preflight_snapshot.get("dxgi_local_budget_mib"),
                }.items()
                if v is not None
            }
        ]

    drm_all = [s["linux_drm"] for s in samples if isinstance(s.get("linux_drm"), dict)]

    # Snapshot DXGI budget & OS VRAM readings
    dxgi_budget_vals = [
        float(sn["dxgi_local_budget_mib"])
        for sn in snaps
        if sn.get("dxgi_local_budget_mib") is not None and float(sn["dxgi_local_budget_mib"]) > 0.0
    ]
    if not dxgi_budget_vals:
        dxgi_budget_vals = [
            float(sn["os_vram_total_mib"])
            for sn in snaps
            if sn.get("os_vram_total_mib") is not None and float(sn["os_vram_total_mib"]) > 0.0
        ]
    dxgi_budget_mib = round(min(dxgi_budget_vals), 2) if dxgi_budget_vals else 0.0

    snap_used_vals = [
        float(sn["os_vram_used_mib"])
        for sn in snaps
        if sn.get("os_vram_used_mib") is not None and float(sn["os_vram_used_mib"]) > 0.0
    ]
    snap_peak_used_mib = round(max(snap_used_vals), 2) if snap_used_vals else 0.0

    snap_pressure_vals = [
        float(sn["vram_pressure_ratio"])
        for sn in snaps
        if sn.get("vram_pressure_ratio") is not None
    ]
    peak_pressure_ratio = round(max(snap_pressure_vals), 4) if snap_pressure_vals else 0.0

    temp_vals = [
        float(sn["max_temp_c"])
        for sn in snaps
        if sn.get("max_temp_c") is not None and float(sn["max_temp_c"]) > 0.0
    ] + [
        float(d["max_temp_c"])
        for d in drm_all
        if d.get("max_temp_c") is not None and float(d["max_temp_c"]) > 0.0
    ]
    peak_temp_c = round(max(temp_vals), 1) if temp_vals else 0.0

    throttle_events = sum(
        1
        for sn in snaps
        if sn.get("thermal_throttle_active") is True
        or str(sn.get("throttle_state", "normal")).lower() not in ("", "normal", "none", "ok")
    )

    # Explicit snapshot-provided WDDM spill (used by mocks or future server export)
    snap_spill_vals = [
        float(sn["wddm_shared_spill_mib"])
        for sn in snaps
        if sn.get("wddm_shared_spill_mib") is not None
    ]
    snap_peak_local_vals = [
        float(sn["peak_local_mib"])
        for sn in snaps
        if sn.get("peak_local_mib") is not None
    ]

    peak_dedicated_mib: Optional[float] = None
    peak_local_mib: Optional[float] = None
    peak_shared_mib: Optional[float] = None
    peak_vram_demotion_mib: Optional[float] = None
    active_shared_delta_mib: Optional[float] = None
    raw_shared_delta_mib: Optional[float] = None
    wddm_shared_spill_mib: Optional[float] = None

    primary_luids: List[str] = []
    if pdh_all:
        ded_vals = [float(p.get("dedicated_mib", 0.0)) for p in pdh_all]
        loc_vals = [float(p.get("local_mib", p.get("dedicated_mib", 0.0))) for p in pdh_all]
        shr_vals = [float(p.get("shared_mib", 0.0)) for p in pdh_all]
        act_shr_vals = [float(p.get("shared_mib", 0.0)) for p in pdh_active]
        demotions = [
            float(p["demotion_mib"])
            if p.get("demotion_mib") is not None
            else max(0.0, float(p.get("dedicated_mib", 0.0)) - float(p.get("local_mib", p.get("dedicated_mib", 0.0))))
            for p in pdh_all
        ]
        for p in pdh_all:
            if isinstance(p.get("primary_luids"), list) and p["primary_luids"]:
                primary_luids = list(p["primary_luids"])
                break

        peak_dedicated_mib = round(max(ded_vals), 2)
        peak_local_mib = round(max(loc_vals), 2)
        peak_shared_mib = round(max(shr_vals), 2)
        peak_vram_demotion_mib = round(max(demotions), 4)
        raw_shared_delta_mib = round(max(0.0, max(shr_vals) - shr_vals[0]), 4) if shr_vals else 0.0
        active_shared_delta_mib = (
            round(max(0.0, max(act_shr_vals) - act_shr_vals[0]), 4) if act_shr_vals else 0.0
        )
        wddm_shared_spill_mib = round(max(peak_vram_demotion_mib, active_shared_delta_mib), 4)
    elif snap_spill_vals:
        wddm_shared_spill_mib = round(max(snap_spill_vals), 4)
        peak_local_mib = (
            round(max(snap_peak_local_vals), 2)
            if snap_peak_local_vals
            else (snap_peak_used_mib if snap_peak_used_mib > 0.0 else None)
        )
    elif drm_all:
        peak_local_mib = round(max(float(d["vram_used_mib"]) for d in drm_all), 2)
        if dxgi_budget_mib == 0.0:
            dxgi_budget_mib = round(max(float(d["vram_total_mib"]) for d in drm_all), 2)
    elif snap_peak_used_mib > 0.0:
        peak_local_mib = snap_peak_used_mib

    # If snapshot explicitly reports higher spill than PDH, preserve the max (never hide a spill)
    if snap_spill_vals and wddm_shared_spill_mib is not None:
        wddm_shared_spill_mib = round(max(wddm_shared_spill_mib, max(snap_spill_vals)), 4)

    local_headroom_mib: Optional[float] = None
    if peak_local_mib is not None and dxgi_budget_mib > 0.0:
        local_headroom_mib = round(dxgi_budget_mib - peak_local_mib, 2)

    passed = True
    detail_parts: List[str] = []
    if wddm_shared_spill_mib is not None:
        detail_parts.append(f"wddm_shared_spill={wddm_shared_spill_mib:.3f} MiB (limit <= 0.1)")
        if wddm_shared_spill_mib > 0.1 + 1e-9:
            passed = False
    elif check_wddm_spill and platform_name == "win32":
        passed = False
        detail_parts.append("WDDM spill check enabled but no Windows GPU Process Memory or snapshot spill telemetry collected")

    if check_wddm_spill and peak_local_mib is not None and dxgi_budget_mib > 0.0:
        detail_parts.append(f"peak_local={peak_local_mib:.2f} / budget={dxgi_budget_mib:.2f} MiB")
        if peak_local_mib >= dxgi_budget_mib:
            passed = False

    if not detail_parts:
        if peak_local_mib is not None:
            detail_parts.append(f"peak_vram={peak_local_mib:.2f} MiB")
        else:
            detail_parts.append("no OS VRAM counters available")

    return {
        "platform": platform_name,
        "observer_method": observer_method,
        "server_pid": server_pid,
        "primary_luids": primary_luids,
        "samples_count": len(samples),
        "pdh_samples_count": len(pdh_all),
        "wddm_check_enabled": check_wddm_spill,
        "wddm_shared_spill_mib": wddm_shared_spill_mib,
        "peak_vram_demotion_mib": peak_vram_demotion_mib,
        "active_shared_delta_mib": active_shared_delta_mib,
        "raw_shared_delta_mib": raw_shared_delta_mib,
        "peak_dedicated_mib": peak_dedicated_mib,
        "peak_local_mib": peak_local_mib,
        "peak_shared_mib": peak_shared_mib,
        "dxgi_local_budget_mib": dxgi_budget_mib if dxgi_budget_mib > 0.0 else None,
        "local_headroom_mib": local_headroom_mib,
        "snapshot_peak_os_vram_used_mib": snap_peak_used_mib if snap_peak_used_mib > 0.0 else None,
        "snapshot_peak_vram_pressure_ratio": peak_pressure_ratio,
        "peak_temp_c": peak_temp_c if peak_temp_c > 0.0 else None,
        "throttle_events": throttle_events,
        "passed": passed,
        "detail": "; ".join(detail_parts),
    }


# ---------------------------------------------------------------------------
# Phase Runners
# ---------------------------------------------------------------------------


def run_phase0_preflight(
    client: HttpClient,
    model_override: Optional[str],
    server_exe: Optional[pathlib.Path],
    model_path: Optional[pathlib.Path],
    draft_path: Optional[pathlib.Path],
) -> Tuple[Dict[str, Any], List[str]]:
    """Phase 0: /health, /v1/models, /api/snapshot + optional Autopilot dry-run check."""
    t0 = time.perf_counter()
    errors: List[str] = []

    h_st, health, h_err = client.get_json("/health", timeout=10.0)
    if h_st != 200 or not isinstance(health, dict):
        errors.append(f"GET /health failed (status={h_st}): {h_err}")
        health = {}
    elif health.get("model_loaded") is False:
        errors.append("GET /health reports model_loaded=false")

    m_st, models_doc, m_err = client.get_json("/v1/models", timeout=10.0)
    discovered_model = ""
    max_model_len = 0
    if m_st == 200 and isinstance(models_doc, dict):
        mdata = models_doc.get("data", [])
        if isinstance(mdata, list) and mdata and isinstance(mdata[0], dict):
            discovered_model = str(mdata[0].get("id") or "")
            if mdata[0].get("max_model_len"):
                max_model_len = int(mdata[0]["max_model_len"])
            elif isinstance(mdata[0].get("meta"), dict) and mdata[0]["meta"].get("context_length"):
                max_model_len = int(mdata[0]["meta"]["context_length"])
    else:
        errors.append(f"GET /v1/models failed (status={m_st}): {m_err}")

    s_st, snapshot, _ = client.get_json("/api/snapshot", timeout=10.0)
    snapshot_available = s_st == 200 and isinstance(snapshot, dict)
    if not snapshot_available:
        snapshot = {}

    model_id = model_override or discovered_model or str(snapshot.get("model") or health.get("model") or "default")
    arch = str(snapshot.get("arch") or health.get("arch") or "unknown")
    world_size = int(snapshot.get("world_size") or health.get("world_size") or 1)
    slots_list = snapshot.get("slots") if isinstance(snapshot.get("slots"), list) else []
    slot_count = len(slots_list) if slots_list else 1
    active_draft_n_max = int(snapshot.get("active_draft_n_max") or 0)
    kv_blocks_total = int(snapshot.get("kv_blocks_total") or 0)
    vram_used_bytes = int(snapshot.get("vram_used_bytes") or 0)

    # Optional binary SHA-256 + --valinor-auto-dry-run --json cross-check
    server_binary: Optional[Dict[str, Any]] = None
    dry_run_plan: Optional[Dict[str, Any]] = None
    autopilot_consistency: Dict[str, Any] = {
        "checked": False,
        "passed": True,
        "mismatches": [],
        "warnings": [],
    }
    if server_exe is not None:
        if not server_exe.is_file():
            errors.append(f"--server-exe not found: {server_exe}")
        else:
            st_stat = server_exe.stat()
            server_binary = {
                "path": str(server_exe.resolve()),
                "sha256": sha256_file(server_exe),
                "size_bytes": int(st_stat.st_size),
                "mtime_utc": datetime.datetime.fromtimestamp(
                    st_stat.st_mtime, tz=datetime.timezone.utc
                ).isoformat(),
            }
            if model_path is not None:
                cmd = [str(server_exe), "--valinor-auto-dry-run", "--json", "-m", str(model_path)]
                if draft_path is not None:
                    cmd.extend(["-md", str(draft_path)])
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20.0, check=False)
                    if proc.returncode != 0:
                        autopilot_consistency["checked"] = True
                        autopilot_consistency["passed"] = False
                        autopilot_consistency["mismatches"].append(
                            f"--valinor-auto-dry-run exited {proc.returncode}: {proc.stderr.strip()[:200]}"
                        )
                        errors.append(autopilot_consistency["mismatches"][-1])
                    else:
                        dry_run_plan = json.loads(proc.stdout)
                        autopilot_consistency["checked"] = True
                        if dry_run_plan.get("supported") is False:
                            rej = str(dry_run_plan.get("reject_reason") or "")
                            rej_low = rej.lower()
                            if "currently busy" in rej_low or "insufficient free vram" in rej_low:
                                # Expected when benchmarking against an already-loaded live server occupying the GPU
                                autopilot_consistency["skipped_busy_gpu"] = True
                                autopilot_consistency["warnings"].append(
                                    f"autopilot dry-run skipped consistency check because live server occupies GPU: {rej}"
                                )
                            else:
                                msg = f"autopilot dry-run unsupported: {rej}"
                                autopilot_consistency["passed"] = False
                                autopilot_consistency["mismatches"].append(msg)
                                errors.append(msg)
                        else:
                            dr_ws = int(dry_run_plan.get("world_size") or 0)
                            if dr_ws > 0 and world_size > 0 and dr_ws != world_size:
                                msg = f"world_size mismatch: live={world_size} vs autopilot_dry_run={dr_ws}"
                                autopilot_consistency["passed"] = False
                                autopilot_consistency["mismatches"].append(msg)
                                errors.append(msg)
                            dr_ctx = int(dry_run_plan.get("n_ctx") or 0)
                            if dr_ctx > 0 and max_model_len > 0 and dr_ctx != max_model_len:
                                autopilot_consistency["warnings"].append(
                                    f"n_ctx differs (explicit override?): live={max_model_len} vs autopilot_dry_run={dr_ctx}"
                                )
                except Exception as exc:
                    autopilot_consistency["checked"] = True
                    autopilot_consistency["passed"] = False
                    msg = f"failed running --valinor-auto-dry-run --json: {exc}"
                    autopilot_consistency["mismatches"].append(msg)
                    errors.append(msg)

    elapsed_s = round(time.perf_counter() - t0, 3)
    phase0 = {
        "elapsed_s": elapsed_s,
        "health": health,
        "models_status": m_st,
        "snapshot_available": snapshot_available,
        "snapshot": snapshot,
        "model": model_id,
        "arch": arch,
        "world_size": world_size,
        "max_model_len": max_model_len,
        "slot_count": slot_count,
        "active_draft_n_max": active_draft_n_max,
        "kv_blocks_total": kv_blocks_total,
        "vram_used_bytes": vram_used_bytes,
        "server_binary": server_binary,
        "autopilot_dry_run": dry_run_plan,
        "autopilot_consistency": autopilot_consistency,
    }
    return phase0, errors


def _make_cold_chat_payload(
    model: str,
    nonce: str,
    user_text: str,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> Dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": f"Session {nonce}. You are a precise technical assistant."},
            {"role": "user", "content": f"[nonce={nonce}] {user_text}"},
        ],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
        "stream": True,
        "cache_prompt": False,
    }


def run_phase1_decode(
    client: HttpClient,
    model: str,
    passes: int,
    warmup: int,
    temperature: float,
    seed: int,
    max_tokens: int,
    burst_threshold_ms: float,
    on_phase_change: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]], List[str]]:
    """Phase 1: 6 BetterBench-weighted single-stream HTTP/SSE decode categories."""
    t0 = time.perf_counter()
    errors: List[str] = []
    warmup_records: List[Dict[str, Any]] = []

    if on_phase_change:
        on_phase_change("warmup")
    for w_idx in range(max(0, warmup)):
        nonce = make_nonce()
        payload = _make_cold_chat_payload(
            model=model,
            nonce=nonce,
            user_text="Write a two-line Python function returning the square of an integer.",
            max_tokens=min(32, max_tokens),
            temperature=temperature,
            seed=seed,
        )
        rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
        rec["warmup_index"] = w_idx
        rec["nonce"] = nonce
        warmup_records.append(rec)
        if not rec["ok"]:
            errors.append(f"Phase 1 warmup[{w_idx}] failed: {rec.get('error')}")

    if on_phase_change:
        on_phase_change("phase1_decode")

    single_stream: Dict[str, List[Dict[str, Any]]] = {}
    cat_summary: Dict[str, Dict[str, Any]] = {}
    cold_cache_violations = 0

    for cat, weight in CATEGORY_WEIGHTS.items():
        prompts = CATEGORY_PROMPTS[cat]
        cat_recs: List[Dict[str, Any]] = []
        dec_vals: List[float] = []
        ttft_vals: List[float] = []
        all_collapsed_gaps: List[float] = []
        all_fallback_gaps: List[float] = []
        tpu_vals: List[float] = []
        cached_list: List[int] = []

        for p_idx in range(max(1, passes)):
            pid, ptext = prompts[p_idx % len(prompts)]
            nonce = make_nonce()
            payload = _make_cold_chat_payload(
                model=model,
                nonce=nonce,
                user_text=ptext,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + p_idx,
            )
            rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
            rec["category"] = cat
            rec["prompt_id"] = f"{pid}-p{p_idx}"
            rec["nonce"] = nonce
            cat_recs.append(rec)

            if not rec["ok"]:
                errors.append(f"Phase 1 {cat}[{p_idx}] failed: {rec.get('error')}")
                continue

            ct_cached = int(rec.get("cached_tokens") or 0)
            cached_list.append(ct_cached)
            if ct_cached > 0:
                cold_cache_violations += 1
                errors.append(
                    f"Phase 1 cold-cache violation in {cat}[{p_idx}]: cached_tokens={ct_cached} > 0"
                )

            dec_vals.append(float(rec["decode_tps"]))
            ttft_vals.append(float(rec["ttft_ms"]))
            all_collapsed_gaps.extend(float(g) for g in rec.get("collapsed_gaps_ms", []))
            all_fallback_gaps.extend(float(g) for g in rec.get("update_gaps_ms", []))
            if float(rec.get("tokens_per_update", 0.0)) > 0.0:
                tpu_vals.append(float(rec["tokens_per_update"]))

        single_stream[cat] = cat_recs
        gap_pool = all_collapsed_gaps if all_collapsed_gaps else all_fallback_gaps
        cat_summary[cat] = {
            "weight": weight,
            "passes": len(cat_recs),
            "ok_passes": len(dec_vals),
            "decode_tps_median": round(statistics.median(dec_vals), 4) if dec_vals else 0.0,
            "ttft_p50_ms": round(statistics.median(ttft_vals), 4) if ttft_vals else 0.0,
            "update_p50_ms": round(percentile(gap_pool, 50.0), 4) if gap_pool else 0.0,
            "update_p99_ms": round(percentile(gap_pool, 99.0), 4) if gap_pool else 0.0,
            "tokens_per_update_median": round(statistics.median(tpu_vals), 4) if tpu_vals else 0.0,
            "cached_tokens": cached_list,
        }

    # Weighted roll-up matching BetterBench 6-category weights
    w_sum = 0.0
    w_dec = 0.0
    w_p50 = 0.0
    w_p99 = 0.0
    w_ttft = 0.0
    w_tpu = 0.0
    for cat, weight in CATEGORY_WEIGHTS.items():
        cm = cat_summary.get(cat)
        if cm and cm["ok_passes"] > 0:
            w_dec += weight * cm["decode_tps_median"]
            w_p50 += weight * cm["update_p50_ms"]
            w_p99 += weight * cm["update_p99_ms"]
            w_ttft += weight * cm["ttft_p50_ms"]
            w_tpu += weight * cm["tokens_per_update_median"]
            w_sum += weight

    elapsed_s = round(time.perf_counter() - t0, 3)
    phase1 = {
        "elapsed_s": elapsed_s,
        "warmup_records": warmup_records,
        "categories": cat_summary,
        "weighted_decode_tps": round(w_dec / w_sum, 4) if w_sum > 0.0 else 0.0,
        "update_p50_ms": round(w_p50 / w_sum, 4) if w_sum > 0.0 else 0.0,
        "update_p99_ms": round(w_p99 / w_sum, 4) if w_sum > 0.0 else 0.0,
        "tokens_per_update_median": round(w_tpu / w_sum, 4) if w_sum > 0.0 else 0.0,
        "cold_ttft_p50_ms": round(w_ttft / w_sum, 4) if w_sum > 0.0 else 0.0,
        "cold_cache_violations": cold_cache_violations,
    }
    return phase1, single_stream, errors


def run_phase2_prefill(
    client: HttpClient,
    model: str,
    depths: Sequence[int],
    max_model_len: int,
    prefill_runs: int,
    prefill_warmup: int,
    temperature: float,
    seed: int,
    burst_threshold_ms: float,
    on_phase_change: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float, List[str]]:
    """Phase 2: Fast cold prefill sweep with 1-shot tokenizer ratio self-calibration."""
    t0 = time.perf_counter()
    if on_phase_change:
        on_phase_change("phase2_prefill")

    errors: List[str] = []
    chars_per_token = 4.0
    warmup_info: Optional[Dict[str, Any]] = None
    cold_cache_violations = 0

    usable_depths = [d for d in depths if not (max_model_len > 0 and d > max_model_len - 256)]

    # 1-shot warmup at the smallest usable depth to prime prefill kernels + calibrate chars/token
    if prefill_warmup > 0 and usable_depths:
        w_depth = usable_depths[0]
        for w_idx in range(prefill_warmup):
            nonce = make_nonce()
            body_text = build_synthetic_document(nonce, max(64, w_depth - 48), chars_per_token=chars_per_token, salt="pf-warm")
            user_prompt = (
                f"{body_text}\n\n"
                "Question: Reply with one short sentence stating the last section number shown above."
            )
            payload = _make_cold_chat_payload(
                model=model,
                nonce=nonce,
                user_text=user_prompt,
                max_tokens=16,
                temperature=temperature,
                seed=seed,
            )
            w_rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
            if not w_rec["ok"]:
                errors.append(f"Phase 2 warmup[{w_idx}] failed: {w_rec.get('error')}")
            else:
                ptok = int(w_rec.get("prompt_tokens") or 0)
                if ptok > 140:
                    est_body_tokens = max(32, ptok - 115)
                    measured_cpt = len(body_text) / float(est_body_tokens)
                    if 1.5 <= measured_cpt <= 8.0:
                        chars_per_token = measured_cpt
                elif ptok > 64:
                    est_body_tokens = max(32, ptok - 48)
                    measured_cpt = len(body_text) / float(est_body_tokens)
                    if 1.5 <= measured_cpt <= 8.0:
                        chars_per_token = measured_cpt
            warmup_info = {
                "target_depth": w_depth,
                "prompt_tokens": w_rec.get("prompt_tokens", 0),
                "ttft_ms": w_rec.get("ttft_ms", 0.0),
                "pp_tps": w_rec.get("pp_tps", 0.0),
                "cached_tokens": w_rec.get("cached_tokens", 0),
                "calibrated_chars_per_token": round(chars_per_token, 4),
            }

    prefill_list: List[Dict[str, Any]] = []
    depths_map: Dict[str, Dict[str, Any]] = {}

    for depth in depths:
        label, bucket_depth, summary_key = depth_bucket_info(depth)
        if label in depths_map:
            label = f"{label}_{depth}"
            summary_key = f"prefill_{depth}_tps"
        if max_model_len > 0 and depth > max_model_len - 256:
            entry: Dict[str, Any] = {
                "label": label,
                "summary_key": summary_key,
                "target_depth": depth,
                "bucket_depth": bucket_depth,
                "skipped": True,
                "reason": f"exceeds max_model_len {max_model_len} - 256",
                "prompt_tokens": [],
                "ttft_ms": [],
                "pp_tps": [],
                "server_prompt_per_second": [],
                "client_pp_tps": [],
                "cached_tokens": [],
                "cold_cache_violations": 0,
            }
            prefill_list.append(entry)
            depths_map[label] = entry
            continue

        ptoks: List[int] = []
        ttfts: List[float] = []
        pp_primary: List[float] = []
        pp_server: List[Optional[float]] = []
        pp_client: List[float] = []
        cached_list: List[int] = []
        depth_cache_violations = 0

        for r_idx in range(max(1, prefill_runs)):
            nonce = make_nonce()
            wrapper_overhead = 115 if depth >= 512 else 48
            body_text = build_synthetic_document(
                nonce=nonce,
                target_tokens=max(32, depth - wrapper_overhead),
                chars_per_token=chars_per_token,
                salt=f"pf-{depth}-r{r_idx}",
            )
            user_prompt = (
                f"{body_text}\n\n"
                "Question: Reply with one short sentence stating the last section number shown above."
            )
            payload = _make_cold_chat_payload(
                model=model,
                nonce=nonce,
                user_text=user_prompt,
                max_tokens=16,
                temperature=temperature,
                seed=seed + r_idx,
            )
            rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
            if not rec["ok"]:
                errors.append(f"Phase 2 prefill depth={depth}[{r_idx}] failed: {rec.get('error')}")
                continue

            ptok = int(rec.get("prompt_tokens") or 0)
            if ptok >= 1000 and r_idx == 0:
                refined_cpt = len(body_text) / float(max(64, ptok - wrapper_overhead))
                if 1.5 <= refined_cpt <= 8.0:
                    chars_per_token = refined_cpt
            ct_cached = int(rec.get("cached_tokens") or 0)
            ptoks.append(ptok)
            ttfts.append(float(rec["ttft_ms"]))
            pp_primary.append(float(rec["pp_tps"]))
            pp_server.append(rec["server_pp_tps"])
            pp_client.append(float(rec["client_pp_tps"]))
            cached_list.append(ct_cached)

            if ct_cached > 0:
                depth_cache_violations += 1
                cold_cache_violations += 1
                errors.append(
                    f"Phase 2 cold-cache violation at depth={depth}[{r_idx}]: cached_tokens={ct_cached} > 0"
                )

        srv_valid = [float(x) for x in pp_server if x is not None and x > 0.0]
        entry = {
            "label": label,
            "summary_key": summary_key,
            "target_depth": depth,
            "bucket_depth": bucket_depth,
            "skipped": False,
            "runs": len(pp_primary),
            "prompt_tokens": ptoks,
            "prompt_tokens_median": round(statistics.median(ptoks), 1) if ptoks else 0.0,
            "ttft_ms": [round(x, 4) for x in ttfts],
            "ttft_p50_ms": round(statistics.median(ttfts), 4) if ttfts else 0.0,
            "pp_tps": [round(x, 4) for x in pp_primary],
            "server_prompt_per_second": pp_server,
            "client_pp_tps": [round(x, 4) for x in pp_client],
            "pp_tps_median": round(statistics.median(pp_primary), 4) if pp_primary else 0.0,
            "server_pp_tps_median": round(statistics.median(srv_valid), 4) if srv_valid else None,
            "client_pp_tps_median": round(statistics.median(pp_client), 4) if pp_client else 0.0,
            "cached_tokens": cached_list,
            "cold_cache_violations": depth_cache_violations,
        }
        prefill_list.append(entry)
        depths_map[label] = entry

    elapsed_s = round(time.perf_counter() - t0, 3)
    phase2 = {
        "elapsed_s": elapsed_s,
        "calibrated_chars_per_token": round(chars_per_token, 4),
        "warmup": warmup_info,
        "depths": depths_map,
        "cold_cache_violations": cold_cache_violations,
    }
    return phase2, prefill_list, chars_per_token, errors


def run_phase3_concurrency(
    client: HttpClient,
    model: str,
    concurrency_spec: str,
    no_concurrency: bool,
    detected_slots: int,
    temperature: float,
    seed: int,
    burst_threshold_ms: float,
    on_phase_change: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Phase 3: Multi-stream concurrent HTTP/SSE decode burst."""
    if no_concurrency:
        return {
            "skipped": True,
            "reason": "--no-concurrency",
            "elapsed_s": 0.0,
            "concurrency": 0,
            "ok_streams": 0,
            "failed_streams": 0,
            "aggregate_decode_tps": None,
            "per_stream_decode_tps": {},
            "update_p50_ms": None,
            "update_p99_ms": None,
            "ttft_p50_ms": None,
            "records": [],
        }, []

    if concurrency_spec.strip().lower() == "auto":
        if detected_slots <= 1:
            return {
                "skipped": True,
                "reason": f"auto-detected single-slot server (slots={detected_slots})",
                "elapsed_s": 0.0,
                "concurrency": 1,
                "ok_streams": 0,
                "failed_streams": 0,
                "aggregate_decode_tps": None,
                "per_stream_decode_tps": {},
                "update_p50_ms": None,
                "update_p99_ms": None,
                "ttft_p50_ms": None,
                "records": [],
            }, []
        n_streams = detected_slots
    else:
        n_streams = max(1, int(concurrency_spec))

    if on_phase_change:
        on_phase_change("phase3_concurrency")

    t0 = time.perf_counter()
    barrier = threading.Barrier(n_streams)
    errors: List[str] = []

    def _worker(idx: int) -> Dict[str, Any]:
        nonce = make_nonce()
        prompt = CONCURRENCY_PROMPTS[idx % len(CONCURRENCY_PROMPTS)]
        payload = _make_cold_chat_payload(
            model=model,
            nonce=nonce,
            user_text=prompt,
            max_tokens=64,
            temperature=temperature,
            seed=seed + idx,
        )
        try:
            barrier.wait(timeout=10.0)
        except threading.BrokenBarrierError:
            pass
        rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
        rec["stream_index"] = idx
        rec["nonce"] = nonce
        return rec

    t_burst_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_streams) as pool:
        futs = [pool.submit(_worker, i) for i in range(n_streams)]
        records = [f.result() for f in futs]
    t_burst_end = time.perf_counter()

    ok_recs = [r for r in records if r["ok"]]
    failed_recs = [r for r in records if not r["ok"]]
    for r in failed_recs:
        errors.append(f"Phase 3 stream[{r.get('stream_index')}] failed: {r.get('error')}")

    total_ctok = sum(int(r.get("completion_tokens") or 0) for r in ok_recs)
    first_ts = [float(r["t_first"]) for r in ok_recs if r.get("t_first") is not None]
    last_ts = [float(r["t_last"]) for r in ok_recs if r.get("t_last") is not None]
    wall_total_s = max(1e-6, t_burst_end - t_burst_start)
    if first_ts and last_ts and max(last_ts) > min(first_ts):
        wall_decode_s = max(last_ts) - min(first_ts)
    else:
        wall_decode_s = wall_total_s

    agg_decode_tps = round(total_ctok / wall_decode_s, 4) if total_ctok > 0 else 0.0
    agg_e2e_tps = round(total_ctok / wall_total_s, 4) if total_ctok > 0 else 0.0

    per_stream_tps = [float(r["decode_tps"]) for r in ok_recs if float(r.get("decode_tps", 0.0)) > 0.0]
    ttfts = [float(r["ttft_ms"]) for r in ok_recs]
    all_gaps: List[float] = []
    all_fallback_gaps: List[float] = []
    for r in ok_recs:
        all_gaps.extend(float(g) for g in r.get("collapsed_gaps_ms", []))
        all_fallback_gaps.extend(float(g) for g in r.get("update_gaps_ms", []))
    gap_pool = all_gaps if all_gaps else all_fallback_gaps

    elapsed_s = round(time.perf_counter() - t0, 3)
    compact_recs = [
        {
            "stream_index": r.get("stream_index"),
            "ok": r["ok"],
            "http_status": r["http_status"],
            "error": r.get("error"),
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "cached_tokens": r["cached_tokens"],
            "ttft_ms": r["ttft_ms"],
            "decode_tps": r["decode_tps"],
            "update_p50_ms": r["update_p50_ms"],
            "update_p99_ms": r["update_p99_ms"],
            "wall_ms": r["wall_ms"],
        }
        for r in records
    ]

    return {
        "skipped": False,
        "reason": "",
        "elapsed_s": elapsed_s,
        "concurrency": n_streams,
        "max_tokens": 64,
        "ok_streams": len(ok_recs),
        "failed_streams": len(failed_recs),
        "total_completion_tokens": total_ctok,
        "wall_total_s": round(wall_total_s, 4),
        "wall_decode_s": round(wall_decode_s, 4),
        "aggregate_decode_tps": agg_decode_tps,
        "aggregate_end_to_end_tps": agg_e2e_tps,
        "per_stream_decode_tps": {
            "min": round(min(per_stream_tps), 4) if per_stream_tps else 0.0,
            "median": round(statistics.median(per_stream_tps), 4) if per_stream_tps else 0.0,
            "max": round(max(per_stream_tps), 4) if per_stream_tps else 0.0,
        },
        "update_p50_ms": round(percentile(gap_pool, 50.0), 4) if gap_pool else 0.0,
        "update_p99_ms": round(percentile(gap_pool, 99.0), 4) if gap_pool else 0.0,
        "ttft_p50_ms": round(statistics.median(ttfts), 4) if ttfts else 0.0,
        "records": compact_recs,
    }, errors


def run_phase4_guards(
    client: HttpClient,
    model: str,
    max_model_len: int,
    target_prefix_tokens: int,
    chars_per_token: float,
    temperature: float,
    seed: int,
    burst_threshold_ms: float,
    no_phase4: bool,
    on_phase_change: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Phase 4: Multi-turn prefix cache, >SWA window block-pool stability, and unlimited max_tokens guard."""
    if no_phase4:
        return {
            "skipped": True,
            "elapsed_s": 0.0,
            "passed": True,
            "warm_ttft_ms": None,
            "checks": {},
        }, []

    if on_phase_change:
        on_phase_change("phase4_guards")

    t0 = time.perf_counter()
    errors: List[str] = []

    # Auto-clamp shared prefix cleanly on small-context / tiny mock servers while
    # staying strictly > 4096 SWA window on full-context servers (>= 8k ctx).
    eff_prefix_tokens = max(128, int(target_prefix_tokens))
    if max_model_len > 0:
        max_safe = max(128, int((max_model_len - 512) * 0.72))
        if eff_prefix_tokens > max_safe:
            eff_prefix_tokens = max_safe

    session_nonce = make_nonce()
    shared_prefix = build_synthetic_document(
        nonce=session_nonce,
        target_tokens=eff_prefix_tokens,
        chars_per_token=chars_per_token,
        salt="p4-shared",
    )

    def _chat_warm_payload(sys_text: str, user_text: str, max_tok: Optional[int], req_seed: int) -> Dict[str, Any]:
        p: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_text},
            ],
            "temperature": float(temperature),
            "seed": int(req_seed),
            "stream": True,
            "cache_prompt": True,
        }
        if max_tok is not None:
            p["max_tokens"] = int(max_tok)
        return p

    checks: Dict[str, Dict[str, Any]] = {}

    # 1. Turn 1 — Cold long shared prefix (~6,000 tok > 4096 SWA window)
    r1 = client.post_chat_stream(
        _chat_warm_payload(
            shared_prefix,
            "Based on Section 1 of the reference manual above, state two key invariants in two short sentences.",
            max_tok=64,
            req_seed=seed,
        ),
        burst_threshold_ms=burst_threshold_ms,
    )
    t1_ok = bool(r1["ok"] and r1["http_status"] == 200)
    checks["turn1_cold_prefix"] = {
        "passed": t1_ok,
        "http_status": r1["http_status"],
        "prompt_tokens": r1["prompt_tokens"],
        "cached_tokens": r1["cached_tokens"],
        "completion_tokens": r1["completion_tokens"],
        "ttft_ms": r1["ttft_ms"],
        "error": r1.get("error"),
        "detail": (
            f"HTTP {r1['http_status']}, prompt={r1['prompt_tokens']} tok, "
            f"cached={r1['cached_tokens']}, cold_ttft={r1['ttft_ms']:.2f} ms"
            + (f" ({r1['error']})" if r1.get("error") else "")
        ),
    }
    if not t1_ok:
        errors.append(f"Phase 4 turn1_cold_prefix failed: {r1.get('error')}")

    # 2. Turn 2 — Repeated shared prefix (MUST hit prefix cache: cached_tokens > 0 + warm TTFT!)
    r2 = client.post_chat_stream(
        _chat_warm_payload(
            shared_prefix,
            "Based on Section 2 of the reference manual above, summarize the failure recovery check in two short sentences.",
            max_tok=64,
            req_seed=seed + 1,
        ),
        burst_threshold_ms=burst_threshold_ms,
    )
    t2_cache_hit = int(r2.get("cached_tokens") or 0) > 0
    t2_ok = bool(r2["ok"] and r2["http_status"] == 200 and t2_cache_hit)
    speedup = (
        round(float(r1["ttft_ms"]) / float(r2["ttft_ms"]), 2)
        if (float(r1.get("ttft_ms") or 0.0) > 0.0 and float(r2.get("ttft_ms") or 0.0) > 0.0)
        else 0.0
    )
    checks["turn2_warm_prefix_cache"] = {
        "passed": t2_ok,
        "http_status": r2["http_status"],
        "prompt_tokens": r2["prompt_tokens"],
        "cached_tokens": r2["cached_tokens"],
        "completion_tokens": r2["completion_tokens"],
        "ttft_ms": r2["ttft_ms"],
        "ttft_speedup_x": speedup,
        "error": r2.get("error"),
        "detail": (
            f"HTTP {r2['http_status']}, prompt={r2['prompt_tokens']} tok, "
            f"cached={r2['cached_tokens']} (required > 0), warm_ttft={r2['ttft_ms']:.2f} ms ({speedup:.2f}x vs cold)"
            + (f" ({r2['error']})" if r2.get("error") else "")
        ),
    }
    if not t2_ok:
        reason = r2.get("error") or f"cached_tokens={r2['cached_tokens']} (expected > 0)"
        errors.append(f"Phase 4 turn2_warm_prefix_cache failed: {reason}")

    # 3a. Ancestor sub-prefix (~2,000 tok = exact 1/3 prefix of shared_prefix)
    ancestor_len = max(128, len(shared_prefix) // 3)
    cut_nl = shared_prefix.rfind("\n", 0, ancestor_len)
    ancestor_prefix = shared_prefix[: cut_nl + 1] if cut_nl > 64 else shared_prefix[:ancestor_len]
    r3a = client.post_chat_stream(
        _chat_warm_payload(
            ancestor_prefix,
            "State the primary goal of Section 1 in one sentence.",
            max_tok=32,
            req_seed=seed + 2,
        ),
        burst_threshold_ms=burst_threshold_ms,
    )
    t3a_ok = bool(r3a["ok"] and r3a["http_status"] == 200)
    checks["turn3a_ancestor_subprefix"] = {
        "passed": t3a_ok,
        "http_status": r3a["http_status"],
        "prompt_tokens": r3a["prompt_tokens"],
        "cached_tokens": r3a["cached_tokens"],
        "ttft_ms": r3a["ttft_ms"],
        "error": r3a.get("error"),
        "detail": (
            f"HTTP {r3a['http_status']}, prompt={r3a['prompt_tokens']} tok, "
            f"cached={r3a['cached_tokens']}, ttft={r3a['ttft_ms']:.2f} ms"
            + (f" ({r3a['error']})" if r3a.get("error") else "")
        ),
    }
    if not t3a_ok:
        errors.append(f"Phase 4 turn3a_ancestor_subprefix failed (SWA/radix guard): {r3a.get('error')}")

    # 3b. Continuation (~7,500 tok = shared_prefix + ~1,500 extra tokens)
    cont_extra_tokens = max(64, eff_prefix_tokens // 4)
    cont_addendum = build_synthetic_document(
        nonce=session_nonce,
        target_tokens=cont_extra_tokens,
        chars_per_token=chars_per_token,
        salt="p4-cont",
    )
    continuation_prefix = f"{shared_prefix}\n{cont_addendum}"
    r3b = client.post_chat_stream(
        _chat_warm_payload(
            continuation_prefix,
            "Confirm that the appended addendum was processed in one short sentence.",
            max_tok=32,
            req_seed=seed + 3,
        ),
        burst_threshold_ms=burst_threshold_ms,
    )
    t3b_ok = bool(r3b["ok"] and r3b["http_status"] == 200)
    checks["turn3b_continuation_prefix"] = {
        "passed": t3b_ok,
        "http_status": r3b["http_status"],
        "prompt_tokens": r3b["prompt_tokens"],
        "cached_tokens": r3b["cached_tokens"],
        "ttft_ms": r3b["ttft_ms"],
        "error": r3b.get("error"),
        "detail": (
            f"HTTP {r3b['http_status']}, prompt={r3b['prompt_tokens']} tok, "
            f"cached={r3b['cached_tokens']}, ttft={r3b['ttft_ms']:.2f} ms"
            + (f" ({r3b['error']})" if r3b.get("error") else "")
        ),
    }
    if not t3b_ok:
        errors.append(f"Phase 4 turn3b_continuation_prefix failed (SWA/radix guard): {r3b.get('error')}")

    # 3c. Divergent prompt (~5,000 tok = short shared head + brand-new body past SWA)
    head_len = max(64, len(shared_prefix) // 12)
    head_cut = shared_prefix.rfind("\n", 0, head_len)
    shared_head = shared_prefix[: head_cut + 1] if head_cut > 32 else shared_prefix[:head_len]
    div_body = build_synthetic_document(
        nonce=make_nonce(),
        target_tokens=max(96, int(eff_prefix_tokens * 0.75)),
        chars_per_token=chars_per_token,
        salt="p4-divergent",
    )
    divergent_prefix = f"{shared_head}\n{div_body}"
    r3c = client.post_chat_stream(
        _chat_warm_payload(
            divergent_prefix,
            "Confirm that the divergent document branch was processed in one short sentence.",
            max_tok=32,
            req_seed=seed + 4,
        ),
        burst_threshold_ms=burst_threshold_ms,
    )
    t3c_ok = bool(r3c["ok"] and r3c["http_status"] == 200)
    checks["turn3c_divergent_prefix"] = {
        "passed": t3c_ok,
        "http_status": r3c["http_status"],
        "prompt_tokens": r3c["prompt_tokens"],
        "cached_tokens": r3c["cached_tokens"],
        "ttft_ms": r3c["ttft_ms"],
        "error": r3c.get("error"),
        "detail": (
            f"HTTP {r3c['http_status']}, prompt={r3c['prompt_tokens']} tok, "
            f"cached={r3c['cached_tokens']}, ttft={r3c['ttft_ms']:.2f} ms"
            + (f" ({r3c['error']})" if r3c.get("error") else "")
        ),
    }
    if not t3c_ok:
        errors.append(f"Phase 4 turn3c_divergent_prefix failed (SWA/radix guard): {r3c.get('error')}")

    # 4. Turn 4 — max_tokens OMITTED protocol guard (must produce > 256 tokens AND finish_reason == "stop")
    t4_nonce = make_nonce()
    t4_payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": f"Session {t4_nonce}. Be concise and direct; keep any reasoning brief and obey word budgets strictly.",
            },
            {
                "role": "user",
                "content": (
                    f"[nonce={t4_nonce}] Write a concise 3-part technical overview "
                    "(280 to 340 words total, strictly under 400 words) of paged KV caches and "
                    "sliding-window attention: (1) block tables, (2) radix prefix reuse, and "
                    "(3) bounded physical block reference counting. End immediately with a single "
                    "sentence starting with 'Conclusion:'."
                ),
            },
        ],
        "temperature": float(temperature),
        "seed": int(seed + 5),
        "stream": True,
        "cache_prompt": False,
        # INTENTIONALLY OMITTING max_tokens / max_completion_tokens / n_predict!
    }
    r4 = client.post_chat_stream(t4_payload, burst_threshold_ms=burst_threshold_ms)
    t4_ctok = int(r4.get("completion_tokens") or 0)
    t4_fr = r4.get("finish_reason")
    t4_ok = bool(r4["ok"] and r4["http_status"] == 200 and t4_ctok > 256 and t4_fr == "stop")
    checks["turn4_unlimited_max_tokens"] = {
        "passed": t4_ok,
        "http_status": r4["http_status"],
        "prompt_tokens": r4["prompt_tokens"],
        "completion_tokens": t4_ctok,
        "finish_reason": t4_fr,
        "ttft_ms": r4["ttft_ms"],
        "wall_ms": r4["wall_ms"],
        "error": r4.get("error"),
        "detail": (
            f"HTTP {r4['http_status']}, completion_tokens={t4_ctok} (required > 256), "
            f"finish_reason={t4_fr!r} (required 'stop')"
            + (f" ({r4['error']})" if r4.get("error") else "")
        ),
    }
    if not t4_ok:
        reason = r4.get("error") or f"completion_tokens={t4_ctok}, finish_reason={t4_fr!r}"
        errors.append(f"Phase 4 turn4_unlimited_max_tokens failed (256-tok truncation guard): {reason}")

    all_passed = all(bool(c["passed"]) for c in checks.values())
    elapsed_s = round(time.perf_counter() - t0, 3)
    phase4 = {
        "skipped": False,
        "elapsed_s": elapsed_s,
        "target_prefix_tokens": eff_prefix_tokens,
        "actual_prefix_tokens": r1.get("prompt_tokens", 0),
        "cold_ttft_ms": r1.get("ttft_ms"),
        "warm_ttft_ms": r2.get("ttft_ms") if t2_ok else None,
        "passed": all_passed,
        "checks": checks,
    }
    return phase4, errors


# ---------------------------------------------------------------------------
# Baseline Comparison & Regression Gate Evaluator
# ---------------------------------------------------------------------------


def _extract_baseline_summary(doc: Dict[str, Any]) -> Dict[str, float]:
    """Extract comparable headline numeric metrics from a baseline JSON artifact."""
    out: Dict[str, float] = {}
    src = doc.get("summary")
    if not isinstance(src, dict):
        src = doc.get("betterbench_summary")
    if not isinstance(src, dict):
        src = doc

    alias_map = {
        "weighted_decode_tps": ("weighted_decode_tps", "weighted_decode_tps_median", "decode_tps"),
        "update_p50_ms": ("update_p50_ms", "weighted_update_p50_ms", "p50_ms"),
        "update_p99_ms": ("update_p99_ms", "weighted_update_p99_ms", "p99_ms"),
        "cold_ttft_p50_ms": ("cold_ttft_p50_ms", "weighted_ttft_p50_ms", "ttft_cold_ms", "ttft_ms"),
        "warm_ttft_p50_ms": ("warm_ttft_p50_ms", "warm_autopilot_ttft_p50_ms", "autopilot_ttft_p50_ms"),
        "prefill_2k_tps": ("prefill_2k_tps", "prefill_2k"),
        "prefill_8k_tps": ("prefill_8k_tps", "prefill_8k"),
        "prefill_16k_tps": ("prefill_16k_tps", "prefill_16k"),
        "prefill_32k_tps": ("prefill_32k_tps", "prefill_32k"),
    }
    for canon, aliases in alias_map.items():
        for k in aliases:
            if k in src and src[k] is not None:
                try:
                    out[canon] = float(src[k])
                    break
                except (TypeError, ValueError):
                    pass

    # Pick up any additional prefill_<N>k_tps keys dynamically
    for k, v in src.items():
        if re.match(r"^prefill_\d+k_tps$", str(k)) and v is not None and k not in out:
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                pass
    return out


def compare_against_baseline(
    measured_summary: Dict[str, Any],
    baseline_doc: Dict[str, Any],
    baseline_path: str,
    max_regress_pct: float = 2.0,
    max_decode_regress_pct: float = 3.0,
    max_ttft_regress_pct: float = 5.0,
    max_ttft_regress_ms: float = 5.0,
) -> Tuple[Dict[str, Any], List[str]]:
    """Evaluate Section 4.3 regression thresholds against a baseline JSON."""
    base = _extract_baseline_summary(baseline_doc)
    deltas: List[Dict[str, Any]] = []
    failures: List[str] = []

    def _check(metric: str, lower_is_better: bool, tol_pct: float, abs_guard_ms: float = 0.0) -> None:
        m_raw = measured_summary.get(metric)
        b_raw = base.get(metric)
        if m_raw is None or b_raw is None:
            return
        m_val = float(m_raw)
        b_val = float(b_raw)
        if b_val <= 0.0 or m_val <= 0.0:
            return
        delta_abs = m_val - b_val
        delta_pct = (delta_abs / b_val) * 100.0

        if lower_is_better:
            regressed_pct = delta_pct > tol_pct + 1e-9
            regressed_abs = (abs_guard_ms <= 0.0) or (delta_abs > abs_guard_ms + 1e-9)
            passed = not (regressed_pct and regressed_abs)
            rule = f"<= +{tol_pct:.1f}%" + (f" OR <= +{abs_guard_ms:.1f} ms" if abs_guard_ms > 0.0 else "")
        else:
            passed = delta_pct >= -(tol_pct + 1e-9)
            rule = f">= -{tol_pct:.1f}%"

        detail = f"{m_val:.2f} vs base {b_val:.2f} ({delta_pct:+.2f}%, {delta_abs:+.2f}; rule {rule})"
        deltas.append(
            {
                "metric": metric,
                "measured": round(m_val, 4),
                "baseline": round(b_val, 4),
                "delta_abs": round(delta_abs, 4),
                "delta_pct": round(delta_pct, 2),
                "lower_is_better": lower_is_better,
                "rule": rule,
                "passed": passed,
                "detail": detail,
            }
        )
        if not passed:
            failures.append(f"Baseline regression on {metric}: {detail}")

    _check("update_p50_ms", lower_is_better=True, tol_pct=max_regress_pct)
    _check("weighted_decode_tps", lower_is_better=False, tol_pct=max_decode_regress_pct)
    _check("cold_ttft_p50_ms", lower_is_better=True, tol_pct=max_ttft_regress_pct, abs_guard_ms=max_ttft_regress_ms)
    _check("warm_ttft_p50_ms", lower_is_better=True, tol_pct=max_ttft_regress_pct, abs_guard_ms=max_ttft_regress_ms)

    prefill_keys = sorted(
        {k for k in measured_summary if re.match(r"^prefill_\d+k_tps$", str(k))}
        & set(base.keys()),
        key=lambda x: int(re.findall(r"\d+", x)[0]),
    )
    for pk in prefill_keys:
        _check(pk, lower_is_better=False, tol_pct=max_regress_pct)

    passed = len(failures) == 0
    return {
        "baseline_path": baseline_path,
        "checked_metrics": len(deltas),
        "passed": passed,
        "deltas": deltas,
    }, failures


# ---------------------------------------------------------------------------
# Terminal & Markdown Reporting
# ---------------------------------------------------------------------------


def format_terminal_summary(report: Dict[str, Any]) -> str:
    s = report["summary"]
    p0 = report["phase0_preflight"]
    p1 = report["phase1_decode"]
    p2 = report["phase2_prefill"]
    p3 = report["phase3_concurrency"]
    p4 = report["phase4_guards"]
    vram = report["os_vram_telemetry"]

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append(
        f"Valinor Native Tier 2 Dev Server Proxy [{report['verdict']}] "
        f"| {p0['model']} ({p0['arch']}, TP={p0['world_size']}, ctx={p0['max_model_len']}) "
        f"| wall={report['wall_time_s']:.1f}s"
    )
    lines.append("=" * 78)
    lines.append(
        f"  Decode (Phase 1, {p1['elapsed_s']:.1f}s): "
        f"weighted={s['weighted_decode_tps']:.2f} t/s | "
        f"upd_p50={s['update_p50_ms']:.2f} ms | upd_p99={s['update_p99_ms']:.2f} ms | "
        f"tok/upd={s['tokens_per_update_median']:.2f} | cold_ttft={s['cold_ttft_p50_ms']:.1f} ms"
    )

    pf_parts: List[str] = []
    for entry in report["prefill"]:
        if entry.get("skipped"):
            pf_parts.append(f"{entry['label']}=SKIP")
        else:
            pf_parts.append(
                f"{entry['label']}({int(round(entry.get('prompt_tokens_median', 0)))}t)={entry.get('pp_tps_median', 0.0):.1f} t/s"
            )
    lines.append(f"  Prefill (Phase 2, {p2['elapsed_s']:.1f}s): " + " | ".join(pf_parts))

    if p3.get("skipped"):
        lines.append(f"  Concurrency (Phase 3): SKIPPED ({p3.get('reason', '')})")
    else:
        ps = p3.get("per_stream_decode_tps", {})
        lines.append(
            f"  Concurrency (Phase 3, {p3['elapsed_s']:.1f}s, N={p3['concurrency']}): "
            f"agg={p3['aggregate_decode_tps']:.1f} t/s | "
            f"stream min/med/max={ps.get('min', 0.0):.1f}/{ps.get('median', 0.0):.1f}/{ps.get('max', 0.0):.1f} t/s | "
            f"upd_p99={p3.get('update_p99_ms', 0.0):.2f} ms"
        )

    if p4.get("skipped"):
        lines.append("  Guards (Phase 4): SKIPPED (--no-phase4)")
    else:
        w_ttft = s.get("warm_ttft_p50_ms")
        w_str = f"{w_ttft:.1f} ms" if w_ttft is not None else "n/a"
        c4 = p4.get("checks", {})
        t2_cached = c4.get("turn2_warm_prefix_cache", {}).get("cached_tokens", 0)
        t4_ctok = c4.get("turn4_unlimited_max_tokens", {}).get("completion_tokens", 0)
        t4_fr = c4.get("turn4_unlimited_max_tokens", {}).get("finish_reason")
        lines.append(
            f"  Guards (Phase 4, {p4['elapsed_s']:.1f}s): "
            f"{'PASS' if p4['passed'] else 'FAIL'} | warm_ttft={w_str} (cached={t2_cached}t) | "
            f"unlimited_out={t4_ctok}t ({t4_fr})"
        )

    spill = vram.get("wddm_shared_spill_mib")
    spill_str = f"{spill:.3f} MiB" if spill is not None else "n/a"
    loc = vram.get("peak_local_mib")
    bud = vram.get("dxgi_local_budget_mib")
    loc_str = f"{loc:.1f}" if loc is not None else "n/a"
    bud_str = f"{bud:.1f}" if bud is not None else "n/a"
    lines.append(
        f"  OS/VRAM ({vram['observer_method']}): "
        f"{'PASS' if vram['passed'] else 'FAIL'} | wddm_spill={spill_str} | "
        f"peak_local={loc_str} / budget={bud_str} MiB | cold_cache_violations={s['cold_cache_violations']}"
    )

    bc = report.get("baseline_comparison")
    if isinstance(bc, dict) and bc.get("deltas"):
        lines.append("-" * 78)
        lines.append(f"  Baseline Comparison ({bc['baseline_path']}) -> {'PASS' if bc['passed'] else 'FAIL'}:")
        for d in bc["deltas"]:
            mark = "PASS" if d["passed"] else "FAIL"
            lines.append(f"    [{mark}] {d['metric']:<22s}: {d['detail']}")

    if report.get("failures"):
        lines.append("-" * 78)
        lines.append(f"  FAILURES ({len(report['failures'])}):")
        for fmsg in report["failures"]:
            lines.append(f"    - {fmsg}")
    lines.append("=" * 78)
    return "\n".join(lines)


def format_markdown_summary(report: Dict[str, Any]) -> str:
    s = report["summary"]
    p0 = report["phase0_preflight"]
    p1 = report["phase1_decode"]
    p3 = report["phase3_concurrency"]
    p4 = report["phase4_guards"]
    vram = report["os_vram_telemetry"]

    md: List[str] = [
        f"# Valinor Native Tier 2 Dev Server Proxy Report (`{report['verdict']}`)",
        "",
        f"- **Provenance Tier:** `{report['provenance_tier']}` (schema v{report['schema_version']})",
        f"- **Model:** `{p0['model']}` (`{p0['arch']}`, `TP={p0['world_size']}`, `ctx={p0['max_model_len']}`)",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Total Wall Time:** `{report['wall_time_s']:.2f} s`",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Weighted Decode (`temp={report['config']['temperature']}`) | `{s['weighted_decode_tps']:.2f} tok/s` |",
        f"| Update Latency `p50` / `p99` | `{s['update_p50_ms']:.2f} ms` / `{s['update_p99_ms']:.2f} ms` |",
        f"| Tokens per Update (median) | `{s['tokens_per_update_median']:.2f}` |",
        f"| Cold TTFT `p50` | `{s['cold_ttft_p50_ms']:.2f} ms` |",
        f"| Warm Prefix TTFT (Phase 4) | `{s['warm_ttft_p50_ms']:.2f} ms` |" if s.get("warm_ttft_p50_ms") is not None else "| Warm Prefix TTFT (Phase 4) | `n/a` |",
    ]
    for entry in report["prefill"]:
        if not entry.get("skipped"):
            md.append(
                f"| Cold Prefill `{entry['label']}` (`~{int(round(entry.get('prompt_tokens_median', 0)))}` tok) | `{entry.get('pp_tps_median', 0.0):.2f} tok/s` |"
            )
    if not p3.get("skipped"):
        md.append(f"| Concurrency (`N={p3['concurrency']}`) Aggregate Decode | `{p3['aggregate_decode_tps']:.2f} tok/s` |")
    if vram.get("wddm_shared_spill_mib") is not None:
        md.append(f"| WDDM Shared Spill | `{vram['wddm_shared_spill_mib']:.3f} MiB` |")
    md.append(f"| Cold Cache Violations | `{s['cold_cache_violations']}` |")
    md.append(f"| Phase 4 SWA/Cache/Protocol Guard | `{'PASS' if p4.get('passed') else 'FAIL'}` |")

    md.extend(["", "## Phase 1 Per-Category Breakdown", "", "| Category | Weight | Decode tok/s | Update p50 ms | Update p99 ms | tok/upd | Cold TTFT ms |", "|---|---:|---:|---:|---:|---:|---:|"])
    for cat, cm in p1["categories"].items():
        md.append(
            f"| `{cat}` | {cm['weight']:.2f} | {cm['decode_tps_median']:.2f} | {cm['update_p50_ms']:.2f} | "
            f"{cm['update_p99_ms']:.2f} | {cm['tokens_per_update_median']:.2f} | {cm['ttft_p50_ms']:.2f} |"
        )

    bc = report.get("baseline_comparison")
    if isinstance(bc, dict) and bc.get("deltas"):
        md.extend(["", f"## Baseline Comparison (`{bc['baseline_path']}`)", "", "| Metric | Measured | Baseline | Delta % | Status |", "|---|---:|---:|---:|:---:|"])
        for d in bc["deltas"]:
            md.append(
                f"| `{d['metric']}` | {d['measured']:.2f} | {d['baseline']:.2f} | {d['delta_pct']:+.2f}% | {'PASS' if d['passed'] else 'FAIL'} |"
            )

    if report.get("failures"):
        md.extend(["", "## Failures", ""])
        for fmsg in report["failures"]:
            md.append(f"- {fmsg}")
    md.append("")
    return "\n".join(md)


# ---------------------------------------------------------------------------
# Orchestrator & CLI
# ---------------------------------------------------------------------------


def parse_prefill_depths(raw: str) -> List[int]:
    out: List[int] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        v = int(s)
        if v < 32:
            raise ValueError(f"Invalid prefill depth {v} (must be >= 32)")
        out.append(v)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Valinor Native Tier 2 Fast Real-Server Proxy Benchmark & Regression Guard"
    )
    p.add_argument("--url", default="http://127.0.0.1:9931", help="Target valinor-server base URL")
    p.add_argument("--api-key", default="", help="Optional Bearer API key")
    p.add_argument("--model", default="", help="Optional model ID override (auto-discovered via /v1/models)")
    p.add_argument("--out", type=pathlib.Path, default=None, help="Output JSON report path")
    p.add_argument("--markdown-out", type=pathlib.Path, default=None, help="Optional Markdown summary path")
    p.add_argument("--baseline", type=pathlib.Path, default=None, help="Optional baseline JSON for regression gate")
    p.add_argument("--server-exe", type=pathlib.Path, default=None, help="Optional valinor-server binary for SHA-256 & dry-run check")
    p.add_argument("--model-path", type=pathlib.Path, default=None, help="Optional model GGUF path for --valinor-auto-dry-run --json")
    p.add_argument("--draft-path", type=pathlib.Path, default=None, help="Optional draft GGUF path for --valinor-auto-dry-run --json")

    p.add_argument("--passes", type=int, default=2, help="Measured passes per Phase 1 category (default: 2)")
    p.add_argument("--warmup", type=int, default=1, help="Short warmup requests before Phase 1 (default: 1)")
    p.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    p.add_argument("--max-tokens", type=int, default=192, help="Max completion tokens for Phase 1 decode (default: 192)")
    p.add_argument("--burst-threshold-ms", type=float, default=2.0, help="SSE speculative burst-collapse threshold in ms (default: 2.0)")

    p.add_argument("--prefill-depths", default="1656,6024,11984,23648", help="Comma-separated Phase 2 prefill token depths")
    p.add_argument("--prefill-runs", type=int, default=2, help="Measured cold runs per prefill depth (default: 2)")
    p.add_argument("--prefill-warmup", type=int, default=1, help="Warmup runs at first prefill depth (default: 1)")

    p.add_argument("--concurrency", default="8", help="Phase 3 concurrent stream count or 'auto' (default: 8)")
    p.add_argument("--no-concurrency", action="store_true", help="Skip Phase 3 concurrency burst")
    p.add_argument("--no-phase4", action="store_true", help="Skip Phase 4 prefix cache, SWA & unlimited max_tokens guard")
    p.add_argument("--phase4-prefix-tokens", type=int, default=6000, help="Phase 4 shared prefix token target (default: 6000)")

    p.add_argument("--check-wddm-spill", action="store_true", help="Enforce Windows WDDM Shared spill <= 0.1 MiB & DXGI LocalBudget")
    p.add_argument("--server-pid", type=int, default=None, help="Optional Windows valinor-server PID override")
    p.add_argument("--observer-interval", type=float, default=0.5, help="Background OS/VRAM poll interval in seconds (default: 0.5)")
    p.add_argument("--no-observer", action="store_true", help="Disable background OS/VRAM observer thread")

    p.add_argument("--max-regress-pct", type=float, default=2.0, help="Max allowed regression %% for update_p50_ms & prefill (default: 2.0)")
    p.add_argument("--max-decode-regress-pct", type=float, default=3.0, help="Max allowed regression %% for weighted_decode_tps (default: 3.0)")
    p.add_argument("--max-ttft-regress-pct", type=float, default=5.0, help="Max allowed regression %% for TTFT (default: 5.0)")
    p.add_argument("--max-ttft-regress-ms", type=float, default=5.0, help="Absolute ms guard paired with TTFT %% regression (default: 5.0)")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP socket timeout in seconds (default: 120.0)")
    return p


def run_benchmark(args: argparse.Namespace) -> Tuple[int, Dict[str, Any]]:
    t_total_start = time.perf_counter()
    depths = parse_prefill_depths(args.prefill_depths)
    client = HttpClient(args.url, api_key=args.api_key, timeout=args.timeout)

    all_failures: List[str] = []

    # Phase 0: Pre-flight & Provenance
    phase0, p0_errs = run_phase0_preflight(
        client=client,
        model_override=(args.model.strip() or None),
        server_exe=args.server_exe,
        model_path=args.model_path,
        draft_path=args.draft_path,
    )
    all_failures.extend(p0_errs)

    # Start background OS/VRAM observer after Phase 0 confirms server is up
    observer = OsVramObserver(
        client=client,
        check_wddm_spill=bool(args.check_wddm_spill),
        server_pid=args.server_pid,
        world_size=int(phase0.get("world_size") or 1),
        interval_s=args.observer_interval,
        enabled=(not args.no_observer),
    )
    observer.start()

    model_id = phase0["model"]
    max_model_len = int(phase0.get("max_model_len") or 0)
    detected_slots = int(phase0.get("slot_count") or 1)

    try:
        # Phase 1: Single-Stream HTTP/SSE Decode
        phase1, single_stream, p1_errs = run_phase1_decode(
            client=client,
            model=model_id,
            passes=args.passes,
            warmup=args.warmup,
            temperature=args.temp,
            seed=args.seed,
            max_tokens=args.max_tokens,
            burst_threshold_ms=args.burst_threshold_ms,
            on_phase_change=observer.set_phase,
        )
        all_failures.extend(p1_errs)

        # Phase 2: Fast Cold Prefill Sweep
        phase2, prefill_list, calibrated_cpt, p2_errs = run_phase2_prefill(
            client=client,
            model=model_id,
            depths=depths,
            max_model_len=max_model_len,
            prefill_runs=args.prefill_runs,
            prefill_warmup=args.prefill_warmup,
            temperature=args.temp,
            seed=args.seed,
            burst_threshold_ms=args.burst_threshold_ms,
            on_phase_change=observer.set_phase,
        )
        all_failures.extend(p2_errs)

        # Phase 3: Concurrency Burst
        phase3, p3_errs = run_phase3_concurrency(
            client=client,
            model=model_id,
            concurrency_spec=str(args.concurrency),
            no_concurrency=bool(args.no_concurrency),
            detected_slots=detected_slots,
            temperature=args.temp,
            seed=args.seed,
            burst_threshold_ms=args.burst_threshold_ms,
            on_phase_change=observer.set_phase,
        )
        all_failures.extend(p3_errs)

        # Phase 4: Multi-Turn Prefix Cache, SWA & Protocol Guard
        phase4, p4_errs = run_phase4_guards(
            client=client,
            model=model_id,
            max_model_len=max_model_len,
            target_prefix_tokens=args.phase4_prefix_tokens,
            chars_per_token=calibrated_cpt,
            temperature=args.temp,
            seed=args.seed,
            burst_threshold_ms=args.burst_threshold_ms,
            no_phase4=bool(args.no_phase4),
            on_phase_change=observer.set_phase,
        )
        all_failures.extend(p4_errs)
    finally:
        os_vram = observer.stop_and_summarize(preflight_snapshot=phase0.get("snapshot"))

    if not os_vram["passed"]:
        all_failures.append(f"OS/VRAM guard failed: {os_vram['detail']}")

    total_cold_cache_violations = int(phase1.get("cold_cache_violations", 0)) + int(
        phase2.get("cold_cache_violations", 0)
    )

    summary: Dict[str, Any] = {
        "weighted_decode_tps": phase1["weighted_decode_tps"],
        "update_p50_ms": phase1["update_p50_ms"],
        "update_p99_ms": phase1["update_p99_ms"],
        "tokens_per_update_median": phase1["tokens_per_update_median"],
        "cold_ttft_p50_ms": phase1["cold_ttft_p50_ms"],
        "warm_ttft_p50_ms": phase4.get("warm_ttft_ms"),
        "concurrency_aggregate_decode_tps": phase3.get("aggregate_decode_tps"),
        "concurrency_streams": phase3.get("concurrency", 0) if not phase3.get("skipped") else 0,
        "wddm_shared_spill_mib": os_vram.get("wddm_shared_spill_mib"),
        "peak_local_mib": os_vram.get("peak_local_mib"),
        "dxgi_local_budget_mib": os_vram.get("dxgi_local_budget_mib"),
        "cold_cache_violations": total_cold_cache_violations,
        "phase4_passed": bool(phase4.get("passed", True)),
    }
    for entry in prefill_list:
        if not entry.get("skipped") and entry.get("summary_key"):
            summary[entry["summary_key"]] = entry.get("pp_tps_median", 0.0)

    baseline_cmp: Optional[Dict[str, Any]] = None
    if args.baseline is not None:
        if not args.baseline.is_file():
            all_failures.append(f"--baseline file not found: {args.baseline}")
        else:
            bdoc = json.loads(args.baseline.read_text(encoding="utf-8"))
            baseline_cmp, b_errs = compare_against_baseline(
                measured_summary=summary,
                baseline_doc=bdoc,
                baseline_path=str(args.baseline),
                max_regress_pct=args.max_regress_pct,
                max_decode_regress_pct=args.max_decode_regress_pct,
                max_ttft_regress_pct=args.max_ttft_regress_pct,
                max_ttft_regress_ms=args.max_ttft_regress_ms,
            )
            all_failures.extend(b_errs)

    guards: List[Dict[str, Any]] = [
        {
            "name": "preflight_health",
            "passed": len(p0_errs) == 0,
            "detail": "ok" if not p0_errs else "; ".join(p0_errs),
        },
        {
            "name": "cold_cache_hygiene",
            "passed": total_cold_cache_violations == 0,
            "detail": f"cold_cache_violations={total_cold_cache_violations} (required 0)",
        },
        {
            "name": "phase4_swa_cache_protocol",
            "passed": bool(phase4.get("passed", True)),
            "detail": "skipped" if phase4.get("skipped") else ("PASS" if phase4.get("passed") else "; ".join(p4_errs)),
        },
        {
            "name": "os_vram_wddm_spill",
            "passed": bool(os_vram["passed"]),
            "detail": os_vram["detail"],
        },
    ]
    if baseline_cmp is not None:
        guards.append(
            {
                "name": "baseline_regression_gate",
                "passed": bool(baseline_cmp["passed"]),
                "detail": f"{baseline_cmp['checked_metrics']} metrics checked",
            }
        )

    wall_time_s = round(time.perf_counter() - t_total_start, 3)
    overall_pass = len(all_failures) == 0
    exit_code = 0 if overall_pass else 1

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "provenance_tier": PROVENANCE_TIER,
        "tool": TOOL_NAME,
        "timestamp_utc": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "host": {
            "hostname": platform.node(),
            "os": platform.platform(),
            "python": platform.python_version(),
        },
        "wall_time_s": wall_time_s,
        "verdict": "PASS" if overall_pass else "FAIL",
        "exit_code": exit_code,
        "config": {
            "url": args.url,
            "model": model_id,
            "passes": args.passes,
            "warmup": args.warmup,
            "temperature": args.temp,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "unique_nonce": True,
            "burst_threshold_ms": args.burst_threshold_ms,
            "prefill_depths": depths,
            "prefill_runs": args.prefill_runs,
            "prefill_warmup": args.prefill_warmup,
            "concurrency": args.concurrency,
            "concurrency_skipped": bool(phase3.get("skipped")),
            "phase4_enabled": not args.no_phase4,
            "check_wddm_spill": bool(args.check_wddm_spill),
            "weights": dict(CATEGORY_WEIGHTS),
            "thresholds": {
                "max_regress_pct": args.max_regress_pct,
                "max_decode_regress_pct": args.max_decode_regress_pct,
                "max_ttft_regress_pct": args.max_ttft_regress_pct,
                "max_ttft_regress_ms": args.max_ttft_regress_ms,
                "max_wddm_shared_spill_mib": 0.1,
            },
        },
        "phase0_preflight": phase0,
        "summary": summary,
        "single_stream": single_stream,
        "phase1_decode": phase1,
        "prefill": prefill_list,
        "phase2_prefill": phase2,
        "phase3_concurrency": phase3,
        "phase4_guards": phase4,
        "os_vram_telemetry": os_vram,
        "guards": guards,
        "baseline_comparison": baseline_cmp,
        "failures": all_failures,
    }
    return exit_code, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
        parse_prefill_depths(args.prefill_depths)
        if str(args.concurrency).strip().lower() != "auto":
            if int(args.concurrency) < 1:
                raise ValueError("--concurrency must be >= 1 or 'auto'")
    except (SystemExit, ValueError) as exc:
        if isinstance(exc, SystemExit):
            raise
        print(f"[dev_server_bench] argument error: {exc}", file=sys.stderr)
        return 2

    rc, report = run_benchmark(args)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(format_markdown_summary(report), encoding="utf-8")

    print(format_terminal_summary(report))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
