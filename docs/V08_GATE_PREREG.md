# v0.8 Controlled A/B Release Gate (Pre-Registered)

- **Baseline (`v0.7.0-rc1`, commit `e7aa4c4`):** `2/10` (`D1-T2`, `D2-T4`), `0/10` false `checks_passed`, `1` unhandled crash (`Unseen-1` `cli_rc_1`).
- **A/B Arms:**
  - **Run 1 (Harness-only, commit `8fb7534`):** Isolates Phase 1 (`_parse_native_tool_args` crash fix, Refiner grace headroom, wall-time `timeout_s`/`wait_for` bounds, and 4B advisory `max_tokens=1536` cap).
  - **Run 2 (Phase 1 + Phase 2, commit `8a74c92`):** Isolates Phase 2 (`SKILL.md` v8.0 and `RefinerNode` residual-edit prompt). If `SKILL.md` is not loaded by `advanced_analysis/` at runtime, Run 2 executes only the tasks that reached `RefinerNode` in Run 1.

## Exact 10-Task Gate Set
1. **8 Coding Tasks (`Jan-v3.5-4B`):** `D1-T2`, `D1-T3a`, `D2-T2`, `D2-T3`, `D3-T2`, `Unseen-1`, `Unseen-2`, `Unseen-3`
   - **PASS:** `verification_status == "checks_passed"` AND external `unittest` exits `0`.
2. **1 Advisory Task (`Jan-v3.5-4B`):** `D1-T1`
   - **PASS:** `verification_status == "reviewed_only"`, accurate answer, no breaker stub.
3. **1 Heavy Coding Task (`Qwen3.5-9B --heavy --tier 1`):** `D2-T4`
   - **PASS:** `verification_status == "checks_passed"` AND external `unittest` exits `0`.

## Zero-Tolerance False-Pass & Crash Rules
- Any coding task reporting `checks_passed` with failing external tests — **OR** flipping to `checks_passed` during the Refiner grace cycle without:
  1. external `unittest` `rc == 0`,
  2. `run_shell` telemetry executed **after** Refiner's final edit, and
  3. non-`budget_exceeded` status
  is an **automatic FAIL** -> tag **`v0.8.0-rc1`**.
- **0 unhandled crashes (`cli_rc_1`)** allowed.

## Release Tagging Rule
Requires **0 false passes** and **0 crashes**:
- **`>= 7/10`:** Tag **`v0.8.0`** (keep Phase 2 `8a74c92` **only** if it strictly beats `8fb7534`; otherwise revert Phase 2 and keep harness-only `8fb7534`).
- **`< 7/10`:** Tag **`v0.8.0-rc1`** (still revert Phase 2 if it scores `<= 8fb7534`).
