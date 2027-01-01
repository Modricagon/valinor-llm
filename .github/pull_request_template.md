## Summary

<!-- Describe what this PR changes and why. Draft PRs and AI-assisted contributions are genuinely welcome — the one thing we care most about is being upfront about what was tested vs. untested. -->

## Scope

- [ ] Valinor Native Engine / Server / Monitor (`/valinor/`)
- [ ] Desktop Launcher, Headless Web UI, or Updater (`tools/valinor-launcher/`)
- [ ] Valinor Classic (`src/`, `ggml/`, `common/`, `tools/server/` — legacy)
- [ ] Documentation / Hardware Reports (`docs/`, `README.md`)
- [ ] Build / Packaging / CI
- [ ] Other (describe above)

## Related Issues / Discussions

<!-- e.g., Fixes #123, Closes #456, or links to a GitHub Discussion. Delete if none. -->

---

## Valinor Native Guardrails *(Check all that apply if touching `/valinor/` or `tools/valinor-launcher/`)*

- [ ] **Clean-Room Firewall:** Zero code copied or adapted from `llama.cpp`, `Avalon`, `Strata`, or any other engine under `/valinor/`; `amdhip64` Wave32-only; any new `FetchContent` dependency pins a 40-char Git SHA and is recorded in `valinor/THIRD_PARTY_NOTICES.md` (`check_firewall.py` PASS)
- [ ] **Equal-Citizenship Quant Parity:** No unwaived single-quant speed hacks (e.g. `if (quant == QuantId::Q4_K)`); kernel optimizations apply cleanly across all 33 active Tier-A quants (`check_quant_parity.py` PASS)
- [ ] **Anti-Benchmaxxing & Real-World Safety:** Smooth, physically grounded thresholds (no cliffs tuned to synthetic prompt lengths); preserves `temp > 0`, `T=1`, `-np 8` concurrency, `32K+` long-context scaling, and active-turn cache hygiene
- [ ] **GPU Kernel & Memory Safety:** `0 B` VGPR spill (`check_zero_spill.py`), `0` unguarded transcendental ISA hazards (`check_isa_hazards.py`), `0.0 MiB` WDDM Shared spill on Windows, HIP Graphs bit-identical to `--no-graphs`, and Tier-1 kill switches for Tier-3/WMMA paths
- [ ] **Portability, Ecosystem Sync & Actionable Diagnostics:** Portable `x86-64-v2` host baseline (`check_cpu_portability.py`), CLI/arch/quant/JSON sync across server/monitor/launcher (`check_ecosystem_sync.py`), structured `log_diag_*` errors with zero leaked API keys or bare numeric `hipError_t` (`check_error_logging.py`)
- [ ] **Tests & Coverage:** Added regression/unit tests alongside the change (Zone 1 `0` `LCOV_EXCL`; Launcher `--self-test` / `--self-test-live` if UI/Launcher touched)

---

## Verification & Benchmark Provenance

**Hardware & OS tested (and any paths NOT tested — partial hardware is completely fine!):**
- **Tested on:** <!-- e.g., Windows 11 + 1x RX 9070 XT 16 GiB (ROCm 10.2), Linux + 2x RX 7900 XT TP=2, CPU-only, etc. -->
- **Untested paths:** <!-- e.g., 2x GPU TP=2, Linux build, Windows WDDM, etc. -->

**Checks run:**
- [ ] **Tier 0 (Offline Fast Gate):** `ctest` + static hardening scripts (`check_firewall.py`, `check_isa_hazards.py`, `check_cpu_portability.py`, `check_ecosystem_sync.py`, `check_quant_parity.py`, `check_error_logging.py`) + `valinor-launcher --self-test` (if applicable)
- [ ] **Tier 1 (Kernel / Quant A/B):** `valinor-engine --bench-quick` / `--bench-quants`
- [ ] **Tier 2 (Live Server & Hardening):** `valinor/scripts/dev_server_bench.py` (default caches ON) + `check_roofline_gate.py --dev-proxy --hardening` / `valinor-launcher --self-test-live`
- [ ] **Tier 3 (Official / Milestone):** Official `BetterBench --quick`, `ASan+UBSan+LSan` / `TSan`, Zone 1 `llvm-cov`, `rocprofv3`
- [ ] **Not applicable / Docs-only**

<!-- Provenance note: Please label any speed numbers clearly as Tier 1 (`valinor-engine`), Tier 2 (`dev_server_bench.py`), or Tier 3 (Official `BetterBench --quick`) — never present Tier 1/2 dev-proxy numbers as Official BetterBench results. -->

**Before / After Results or `--valinor-auto-dry-run` Output (if relevant):**
```text

```

## Docs & Changelog

- [ ] Updated `docs/VALINOR-CHANGES.md` (and `docs/VALINOR-FLAGS-REFERENCE.md` / Launcher `tooltips.js` if adding user-facing flags or changing defaults), or N/A
- [ ] Read [CONTRIBUTING.md](https://github.com/chaples55/valinor-llm/blob/main/CONTRIBUTING.md) and [AGENTS.md](https://github.com/chaples55/valinor-llm/blob/main/AGENTS.md)
