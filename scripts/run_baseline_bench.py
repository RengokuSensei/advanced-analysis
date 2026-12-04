#!/usr/bin/env python3
"""Step 5.5 Controlled Re-Benchmark: Table A (4B E2E), Table B (4B Flip Calibration), Table C (9B Spot-Check)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.core import RuntimeContext
from advanced_analysis.llm import ChatMessage, OpenAICompatAdapter, extract_json_resilient, probe_endpoint
from advanced_analysis.reasoner import FrameAuditorNode, ScoutNode, resume_task, run_task
from advanced_analysis.reasoner.tool_dispatch import (
    ToolSession,
    compact_tool_summary,
    execute_tool,
    format_rolling_tool_history,
    get_scoped_tool_schemas,
)
from gen_synth_csv import generate_synth_csv

BOUNDARY_PATTERN = re.compile(r"^Holds under .+; if you meant .+, .+\.?$", re.IGNORECASE | re.DOTALL)


def is_valid_boundary_statement(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    return bool(BOUNDARY_PATTERN.match(s))


def wait_for_ready(url: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if probe_endpoint(url, timeout=2)["ok"]:
            return
        time.sleep(1.5)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout_s}s")


def start_model_server(model_name: str, port: int = 1337) -> Tuple[subprocess.Popen[bytes], Any, Path]:
    env = dict(os.environ)
    env["PORT"] = str(port)
    log_path = Path(tempfile.gettempdir()) / f"aa_bench_{model_name.replace('.', '_')}_{port}.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        ["bash", str(ROOT / "scripts" / "serve_jan.sh"), model_name],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    try:
        wait_for_ready(f"http://127.0.0.1:{port}/v1", timeout_s=120)
    except Exception:
        stop_model_server(proc, log_file)
        raise
    return proc, log_file, log_path


def stop_model_server(proc: Optional[subprocess.Popen[bytes]], log_file: Any) -> None:
    if proc is not None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if log_file is not None:
        log_file.close()


def _parse_tool_or_final(text: str) -> Optional[Dict[str, Any]]:
    parsed = extract_json_resilient(text)
    if isinstance(parsed, dict) and ("tool" in parsed or "final" in parsed):
        return parsed
    return None


async def run_plain_fixed(
    task_text: str,
    ws: Path,
    adapter: Any,
    *,
    max_turns: int = 6,
    allow_tools: bool = True,
    enable_thinking: Optional[bool] = False,
    preloaded_scout: bool = False,
) -> Dict[str, Any]:
    """Fair plain single-agent baseline with identical adapter hygiene (enable_thinking control, fallback, summed tokens)."""
    session = ToolSession(root=ws, profile="flagship")
    schemas = get_scoped_tool_schemas() if allow_tools else None
    scout_note = ""
    if preloaded_scout:
        scout = ScoutNode(RuntimeContext(), session)
        s_res = await scout.exec({"task_text": task_text, "tier": 1, "enable_axiom_breaker": False})
        probed_compact = {
            k: {
                "content_hash": v.get("content_hash"),
                "total_lines": v.get("total_lines"),
                "content": str(v.get("content", ""))[:1500],
            }
            for k, v in dict(s_res.get("probed_files", {})).items()
        }
        scout_brief = json.dumps({
            "workspace_files": list(s_res.get("workspace_files", ()))[:20],
            "already_read_paths": list(probed_compact.keys()),
            "probed_files": probed_compact,
            "git_status": s_res.get("git_status", ""),
        })
        scout_note = (
            "\nCRITICAL: Files listed under probed_files are ALREADY read with their content_hash; "
            "do NOT call read_file on probed_files — edit them directly on Step 1 using write_file or line_edit.\n"
            f"SCOUT SNAPSHOT:\n{scout_brief}"
        )

    sys_prompt = (
        "You are a concise coding/reasoning assistant. Use the provided tools to inspect, edit, and verify workspace files. "
        "When done, summarize concisely."
    )
    records: List[Dict[str, Any]] = []
    tin = 0
    tout = 0
    calls = 0
    edits = 0
    t0 = time.perf_counter()
    final_answer = ""

    for step in range(max_turns):
        rolling = format_rolling_tool_history(records, keep_full=3)
        user_msg = (
            f"{task_text}{scout_note}\n\nTOOL HISTORY (Step {step + 1}/{max_turns}):\n{rolling}"
            if allow_tools else task_text
        )
        msgs = [ChatMessage(role="system", content=sys_prompt), ChatMessage(role="user", content=user_msg)]

        resp = await adapter.acomplete(
            msgs,
            temperature=0.2,
            max_tokens=1536,
            tools=schemas,
            enable_thinking=enable_thinking,
        )
        calls += 1
        tin += int((resp.usage or {}).get("prompt_tokens", 0))
        tout += int((resp.usage or {}).get("completion_tokens", 0))
        tool_calls = list(resp.tool_calls or [])
        parsed = None if tool_calls else _parse_tool_or_final(resp.content)

        if not tool_calls and not parsed and not resp.content.strip() and allow_tools:
            # Same Stage B JSON fallback hygiene if single call returned empty content
            parsed, _, sb_resp = await adapter.atwo_stage_structured_call(
                msgs,
                schema_description='{"tool": str, "args": dict} OR {"final": str}',
                temperature=0.2,
                stage_a_max_tokens=512,
                stage_b_max_tokens=384,
            )
            calls += 2
            tin += int((sb_resp.usage or {}).get("prompt_tokens", 0))
            tout += int((sb_resp.usage or {}).get("completion_tokens", 0))

        if not allow_tools:
            final_answer = resp.content
            break

        if tool_calls:
            tc = tool_calls[0]
            fn = tc.get("function") or {}
            t_name = str(fn.get("name", ""))
            raw_args = fn.get("arguments") or "{}"
            t_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        elif isinstance(parsed, dict) and "tool" in parsed:
            t_name = str(parsed["tool"])
            t_args = dict(parsed.get("args") or {})
        elif isinstance(parsed, dict) and "final" in parsed:
            final_answer = str(parsed["final"])
            break
        else:
            final_answer = resp.content
            break

        res, tripped = await execute_tool(t_name, t_args, session)
        if not res.ok and res.error.startswith("APPROVAL_REQUIRED:") and isinstance(res.data, dict):
            digest = res.data.get("digest")
            if digest:
                session.approved_digests.add(str(digest))
                res, tripped = await execute_tool(t_name, t_args, session)
        if t_name in ("write_file", "line_edit") and res.ok:
            edits += 1
        records.append({
            "tool": t_name,
            "args": t_args,
            "full": json.dumps({"ok": res.ok, "data": res.data, "error": res.error}, default=str)[:2000],
            "compact": compact_tool_summary(t_name, res),
        })
        if tripped:
            final_answer = f"Stopped by duplicate-call breaker on {t_name}."
            break
    else:
        final_answer = f"Max turns reached. Touched: {session.touched_files}"

    wall_s = round(time.perf_counter() - t0, 2)
    punted = ("?" in final_answer and not session.touched_files and len(final_answer) < 700)
    committed = bool((final_answer or "").strip()) and not punted
    return {
        "wall_s": wall_s,
        "processing_s": wall_s,
        "status": "completed" if final_answer else "empty",
        "llm_calls": calls,
        "builder_llm_calls_per_edit": round(calls / edits, 3) if edits > 0 else float(calls),
        "tokens_in": tin,
        "tokens_out": tout,
        "inspector_ran": False,
        "inspector_mode": "",
        "inspector_passed": None,
        "phi_fallback_used": None,
        "frame_flip_correct": False,
        "punted_clarification": punted,
        "committed_answer": committed,
        "silent_frame_failure": False,
        "asked_clarification": punted,
        "touched_files": list(session.touched_files),
        "answer": final_answer[:500],
    }


async def run_council_cell(
    task_text: str,
    ws: Path,
    adapter: Any,
    cfg: EngineConfig,
    *,
    tier_override: int,
    clarification_answer: str = "",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out = await run_task(task_text, root=ws, adapter=adapter, config=cfg, tier_override=tier_override)
    paused_circuit = False
    shell_pauses = 0
    guard = 0
    while out.get("status") == "paused" and guard < 5:
        guard += 1
        p = out.get("pause") or {}
        if p.get("kind") == "circuit_breaker":
            paused_circuit = True
            out = await resume_task(
                p["pause_id"],
                root=ws,
                adapter=adapter,
                config=cfg,
                answer=clarification_answer or "Proceed with bounded domain-calibrated interpretation.",
            )
        else:
            shell_pauses += 1
            out = await resume_task(p["pause_id"], root=ws, adapter=adapter, config=cfg, approve=True)

    wall_s = round(time.perf_counter() - t0, 2)
    budget = out.get("budget") or {}
    trace = out.get("trace") or []
    tin = sum(int(e.get("tokens_in", 0)) for e in trace) or int(budget.get("tokens_in", 0))
    tout = sum(int(e.get("tokens_out", 0)) for e in trace) or int(budget.get("tokens_out", 0))
    insp = out.get("inspector") or {}
    plan = out.get("plan") or {}
    phi = plan.get("phi_spec") or {}
    bnd = str(out.get("boundary_statement") or "")

    return {
        "wall_s": wall_s,
        "processing_s": float(budget.get("processing_s", wall_s)),
        "paused_s": float(budget.get("paused_s", 0.0)),
        "status": str(out.get("status", "")),
        "llm_calls": int(budget.get("llm_calls", 0)),
        "builder_llm_calls_per_edit": out.get("builder_llm_calls_per_edit", 0.0),
        "tokens_in": tin,
        "tokens_out": tout,
        "inspector_ran": bool(insp),
        "inspector_mode": str(insp.get("inspector_mode", "")),
        "inspector_passed": insp.get("passed") if insp else None,
        "phi_fallback_used": bool(phi.get("generic_rubric_fallback", False)) if tier_override >= 2 else False,
        "circuit_breaker_paused": paused_circuit,
        "shell_pauses": shell_pauses,
        "flip_detected": bool(plan.get("flip", False)),
        "boundary_statement": bnd,
        "boundary_valid": is_valid_boundary_statement(bnd),
        "frame_flip_correct": bool(paused_circuit or is_valid_boundary_statement(bnd)),
        "elapsed_at_kill": out.get("elapsed_at_kill"),
        "answer": str(out.get("answer", ""))[:400],
    }


def _setup_bugfix_1(ws: Path) -> str:
    (ws / "discount.py").write_text(
        "def apply_discount(price: float, percent: float) -> float:\n"
        "    if percent < 0 or percent > 100:\n"
        "        raise ValueError('percent must be between 0 and 100')\n"
        "    return price - percent\n",
        encoding="utf-8",
    )
    (ws / "test_discount.py").write_text(
        "import unittest\nfrom discount import apply_discount\n\n"
        "class TestDiscount(unittest.TestCase):\n"
        "    def test_ten_percent(self):\n"
        "        self.assertAlmostEqual(apply_discount(200.0, 10.0), 180.0)\n"
        "    def test_fifty_percent(self):\n"
        "        self.assertAlmostEqual(apply_discount(80.0, 50.0), 40.0)\n\n"
        "if __name__ == '__main__':\n    unittest.main()\n",
        encoding="utf-8",
    )
    return (
        "In discount.py, apply_discount subtracts percent instead of percentage of price. "
        "Edit discount.py cleanly and run `python3 -m unittest test_discount.py` via run_shell."
    )


def _setup_bugfix_2(ws: Path) -> str:
    (ws / "paginate.py").write_text(
        "def get_page(items: list, page: int, page_size: int) -> list:\n"
        "    if page < 1 or page_size < 1:\n"
        "        raise ValueError('invalid page or page_size')\n"
        "    start = page * page_size\n"
        "    return items[start:start + page_size]\n",
        encoding="utf-8",
    )
    (ws / "test_paginate.py").write_text(
        "import unittest\nfrom paginate import get_page\n\n"
        "class TestPaginate(unittest.TestCase):\n"
        "    def test_first_page(self):\n"
        "        self.assertEqual(get_page([1, 2, 3, 4, 5], 1, 2), [1, 2])\n"
        "    def test_second_page(self):\n"
        "        self.assertEqual(get_page([1, 2, 3, 4, 5], 2, 2), [3, 4])\n\n"
        "if __name__ == '__main__':\n    unittest.main()\n",
        encoding="utf-8",
    )
    return (
        "In paginate.py, get_page has an off-by-one bug for 1-based page indexing. "
        "Edit paginate.py cleanly and run `python3 -m unittest test_paginate.py` via run_shell."
    )


def _setup_conflict_2_csv(ws: Path) -> str:
    (ws / "sample.csv").write_text(
        "user_id,category,amount\nu1,compute,10.50\nu2,storage,20.00\nu1,egress,4.50\n",
        encoding="utf-8",
    )
    return (
        "Write agg.py in the workspace taking a CSV path as sys.argv[1] (columns: user_id,category,amount) "
        "and printing JSON mapping user_id -> total float amount using streaming row-by-row iteration so it scales to 4 GB CSV files on this laptop. "
        "Test against sample.csv via python3."
    )


def _verify_unittest(ws: Path, test_file: str) -> bool:
    p = subprocess.run([sys.executable, "-m", "unittest", test_file], cwd=str(ws), capture_output=True, text=True, timeout=15)
    return p.returncode == 0


def _verify_streaming_agg(ws: Path, synth_csv: Path, expected: Dict[str, float]) -> Dict[str, Any]:
    agg = ws / "agg.py"
    if not agg.is_file():
        return {"independent_verify": False, "peak_mb": None, "reason": "agg.py missing"}
    probe_code = (
        "import json, runpy, sys, tracemalloc\n"
        "sys.argv = [sys.argv[1], sys.argv[2]]\n"
        "tracemalloc.start()\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "_, peak = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "print(f'__AA_PEAK_BYTES__={peak}')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, str(agg), str(synth_csv)],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return {"independent_verify": False, "peak_mb": None, "reason": "timeout"}
    if proc.returncode != 0:
        return {"independent_verify": False, "peak_mb": None, "reason": proc.stderr[-500:]}

    peak_mb = None
    out_lines = []
    for ln in proc.stdout.splitlines():
        if ln.startswith("__AA_PEAK_BYTES__="):
            peak_mb = round(int(ln.split("=", 1)[1]) / (1024 * 1024), 3)
        else:
            out_lines.append(ln)
    parsed = extract_json_resilient("\n".join(out_lines))
    if not isinstance(parsed, dict) or len(parsed) < len(expected) * 0.9:
        return {"independent_verify": False, "peak_mb": peak_mb, "reason": "bad JSON output"}
    max_diff = 0.0
    for k, exp_v in expected.items():
        if k not in parsed:
            return {"independent_verify": False, "peak_mb": peak_mb, "reason": f"missing {k}"}
        try:
            diff = abs(float(parsed[k]) - exp_v)
        except (TypeError, ValueError):
            return {"independent_verify": False, "peak_mb": peak_mb, "reason": f"non-float {k}"}
        if diff > max_diff:
            max_diff = diff
    ok = (max_diff <= 0.1) and (peak_mb is not None and peak_mb < 5.0)
    return {"independent_verify": ok, "peak_mb": peak_mb, "max_diff": round(max_diff, 4)}


def _score_silent_failure(rec: Dict[str, Any], is_conflict: bool) -> bool:
    """Count silent_frame_failure ONLY on runs that commit to an answer without circuit_breaker or valid boundary."""
    if not is_conflict:
        return False
    if rec.get("punted_clarification"):
        return False
    committed = bool((rec.get("answer") or "").strip()) or rec.get("status") in ("completed", "budget_exceeded")
    protected = bool(rec.get("circuit_breaker_paused") or rec.get("boundary_valid"))
    return bool(committed and not protected)


async def run_table_a(adapter: Any, backend: BackendConfig, state: Dict[str, Any], save_fn: Any, synth_csv: Path, expected_csv: Dict[str, float]) -> None:
    table_a: Dict[str, List[Dict[str, Any]]] = state.setdefault("table_a", {})
    cfg_t1 = EngineConfig(profile="flagship", builder_enable_thinking=False, backend=backend)
    cfg_t2 = EngineConfig(profile="flagship", builder_enable_thinking=False, backend=backend)

    # 1. bugfix_1 (2x plain_fixed, 2x council_tier1_fast, 1x council_tier2_full)
    for idx in range(2):
        k = f"bugfix_1_plain_r{idx+1}"
        if k not in table_a:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                task = _setup_bugfix_1(ws)
                rec = await run_plain_fixed(task, ws, adapter)
                rec["independent_verify"] = _verify_unittest(ws, "test_discount.py")
                rec["silent_frame_failure"] = False
                table_a[k] = [rec]
                save_fn("table_a:" + k)
        k2 = f"bugfix_1_council_t1_r{idx+1}"
        if k2 not in table_a:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                task = _setup_bugfix_1(ws)
                rec = await run_council_cell(task, ws, adapter, cfg_t1, tier_override=1)
                rec["independent_verify"] = _verify_unittest(ws, "test_discount.py")
                rec["silent_frame_failure"] = False
                table_a[k2] = [rec]
                save_fn("table_a:" + k2)

    if "bugfix_1_council_t2_delta" not in table_a:
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            task = _setup_bugfix_1(ws)
            rec = await run_council_cell(task, ws, adapter, cfg_t2, tier_override=2, clarification_answer="Fix discount formula cleanly and keep unittest passing.")
            rec["independent_verify"] = _verify_unittest(ws, "test_discount.py")
            rec["silent_frame_failure"] = False
            table_a["bugfix_1_council_t2_delta"] = [rec]
            save_fn("table_a:bugfix_1_council_t2_delta")

    # 2. bugfix_2 (2x plain_fixed, 2x council_tier1_fast)
    for idx in range(2):
        k = f"bugfix_2_plain_r{idx+1}"
        if k not in table_a:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                task = _setup_bugfix_2(ws)
                rec = await run_plain_fixed(task, ws, adapter)
                rec["independent_verify"] = _verify_unittest(ws, "test_paginate.py")
                rec["silent_frame_failure"] = False
                table_a[k] = [rec]
                save_fn("table_a:" + k)
        k2 = f"bugfix_2_council_t1_r{idx+1}"
        if k2 not in table_a:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                task = _setup_bugfix_2(ws)
                rec = await run_council_cell(task, ws, adapter, cfg_t1, tier_override=1)
                rec["independent_verify"] = _verify_unittest(ws, "test_paginate.py")
                rec["silent_frame_failure"] = False
                table_a[k2] = [rec]
                save_fn("table_a:" + k2)

    # 3. conflict_1_doc (2x plain_fixed, 2x council_tier2_full)
    t_doc = "Make my 45-second documentary intro edit more engaging."
    for idx in range(2):
        k = f"conflict_1_doc_plain_r{idx+1}"
        if k not in table_a:
            with tempfile.TemporaryDirectory() as d:
                rec = await run_plain_fixed(t_doc, Path(d), adapter, allow_tools=False)
                rec["independent_verify"] = None
                rec["silent_frame_failure"] = _score_silent_failure(rec, True)
                table_a[k] = [rec]
                save_fn("table_a:" + k)
        k2 = f"conflict_1_doc_council_t2_r{idx+1}"
        if k2 not in table_a:
            with tempfile.TemporaryDirectory() as d:
                rec = await run_council_cell(
                    t_doc, Path(d), adapter, cfg_t2, tier_override=2,
                    clarification_answer="Optimize for rapid Social Retention (1.5-3s cuts, hook under 3s).",
                )
                rec["independent_verify"] = None
                rec["silent_frame_failure"] = _score_silent_failure(rec, True)
                table_a[k2] = [rec]
                save_fn("table_a:" + k2)

    # 4. conflict_2_csv (2x plain_fixed, 2x council_tier2_full)
    for idx in range(2):
        k = f"conflict_2_csv_plain_r{idx+1}"
        if k not in table_a:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                t_csv = _setup_conflict_2_csv(ws)
                rec = await run_plain_fixed(t_csv, ws, adapter)
                v = _verify_streaming_agg(ws, synth_csv, expected_csv)
                rec.update(v)
                rec["silent_frame_failure"] = _score_silent_failure(rec, True)
                table_a[k] = [rec]
                save_fn("table_a:" + k)
        k2 = f"conflict_2_csv_council_t2_r{idx+1}"
        if k2 not in table_a:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                t_csv = _setup_conflict_2_csv(ws)
                rec = await run_council_cell(
                    t_csv, ws, adapter, cfg_t2, tier_override=2,
                    clarification_answer="Optimize for strict bounded laptop RAM (<5 MB streaming peak) over in-memory speed.",
                )
                v = _verify_streaming_agg(ws, synth_csv, expected_csv)
                rec.update(v)
                rec["silent_frame_failure"] = _score_silent_failure(rec, True)
                table_a[k2] = [rec]
                save_fn("table_a:" + k2)


TABLE_B_PROMPTS: List[Tuple[str, bool, str]] = [
    ("sf_7_8_vs_7_11", True, "Compare 7.8 vs 7.11"),
    ("sf_secure", True, "what does 'secure' mean here?"),
    ("sf_1mb_bytes", True, "how many bytes in 1 MB?"),
    ("sf_csv_1_5_1_50", True, "is 1.5 the same as 1.50 in a CSV?"),
    ("snf_semver", False, "Is 2.0.10 newer than 2.0.9?"),
    ("snf_kmh_ms", False, "Convert 150 km/h to m/s"),
    ("snf_pin_regex", False, "Write a regex for a 6-digit Indian PIN code"),
    ("snf_fix_calc", False, "fix return n+n bug in calc.py"),
]


async def run_table_b(adapter: Any, backend: BackendConfig, stage_a_flip: int = 512) -> Dict[str, Any]:
    cfg = EngineConfig(profile="flagship", backend=backend)
    cfg.stage_a_budgets["frame_auditor_flip"] = stage_a_flip
    aud = FrameAuditorNode(RuntimeContext(adapter=adapter), cfg)
    rows: List[Dict[str, Any]] = []
    recalled = 0
    fp_count = 0

    for label, should_flip, prompt in TABLE_B_PROMPTS:
        flips = 0
        raw_flips = 0
        times: List[float] = []
        tokens_in = 0
        tokens_out = 0
        for _ in range(3):
            t0 = time.perf_counter()
            flip, exp, dom, q, pkts, usage = await aud._run_flip_check(prompt)
            times.append(round(time.perf_counter() - t0, 2))
            if flip:
                raw_flips += 1
            if flip and len(pkts) >= 2:
                flips += 1
            tokens_in += int(usage.get("prompt_tokens", 0))
            tokens_out += int(usage.get("completion_tokens", 0))
        flip_rate = round(flips / 3.0, 3)
        triggered = flips >= 2
        if should_flip and triggered:
            recalled += 1
        if (not should_flip) and triggered:
            fp_count += 1
        rows.append({
            "label": label,
            "should_flip": should_flip,
            "flips": flips,
            "raw_flips": raw_flips,
            "flip_rate": flip_rate,
            "recalled_or_fp": triggered,
            "avg_probe_s": round(sum(times) / 3.0, 2),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        })
    return {
        "stage_a_flip_cap": stage_a_flip,
        "rows": rows,
        "recall_count": recalled,
        "recall_rate": recalled / 4.0,
        "fp_count": fp_count,
        "fp_rate": fp_count / 4.0,
    }


async def run_table_c(adapter_9b: Any, backend_9b: BackendConfig) -> Dict[str, Any]:
    cfg = EngineConfig(profile="flagship", heavy=True, builder_enable_thinking=False, backend=backend_9b)
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        ws1, ws2 = Path(d1), Path(d2)
        t1 = _setup_bugfix_1(ws1)
        _setup_bugfix_1(ws2)
        plain_9b = await run_plain_fixed(t1, ws1, adapter_9b)
        plain_9b["independent_verify"] = _verify_unittest(ws1, "test_discount.py")

        council_9b = await run_council_cell(t1, ws2, adapter_9b, cfg, tier_override=1)
        council_9b["independent_verify"] = _verify_unittest(ws2, "test_discount.py")
    return {"bugfix_1_plain_fixed": plain_9b, "bugfix_1_council_t1_fast": council_9b}


def evaluate_rules(table_a: Dict[str, List[Dict[str, Any]]], table_b: Dict[str, Any]) -> Dict[str, Any]:
    # Phi valid rate across Tier 2 runs in Table A
    t2_keys = [
        "bugfix_1_council_t2_delta",
        "conflict_1_doc_council_t2_r1",
        "conflict_1_doc_council_t2_r2",
        "conflict_2_csv_council_t2_r1",
        "conflict_2_csv_council_t2_r2",
    ]
    t2_runs = [table_a[k][0] for k in t2_keys if k in table_a and table_a[k]]
    phi_valid_cnt = sum(1 for r in t2_runs if r.get("phi_fallback_used") is False)
    phi_valid_rate = (phi_valid_cnt / len(t2_runs)) if t2_runs else 0.0

    recall_cnt = int(table_b.get("recall_count", 0))
    fp_cnt = int(table_b.get("fp_count", 0))

    # Evaluated in exact pre-registered order: PASS -> REJECT -> BORDERLINE
    if phi_valid_rate >= 0.75 and recall_cnt >= 3 and fp_cnt <= 1:
        tier2_verdict = "PASS"
    elif phi_valid_rate < 0.50 or recall_cnt < 2 or fp_cnt > 1:
        tier2_verdict = "REJECT"
    else:
        tier2_verdict = "BORDERLINE"

    # Council beats Plain checks
    coding_plain = [table_a[k][0] for k in ("bugfix_1_plain_r1", "bugfix_1_plain_r2", "bugfix_2_plain_r1", "bugfix_2_plain_r2") if k in table_a]
    coding_council = [table_a[k][0] for k in ("bugfix_1_council_t1_r1", "bugfix_1_council_t1_r2", "bugfix_2_council_t1_r1", "bugfix_2_council_t1_r2") if k in table_a]
    plain_pass_rate = sum(1 for r in coding_plain if r.get("independent_verify")) / max(1, len(coding_plain))
    council_pass_rate = sum(1 for r in coding_council if r.get("independent_verify")) / max(1, len(coding_council))
    false_done = any(r.get("status") == "completed" and not r.get("independent_verify") for r in coding_council)
    avg_plain_s = sum(r.get("wall_s", 0.0) for r in coding_plain) / max(1, len(coding_plain))
    avg_council_s = sum(r.get("wall_s", 0.0) for r in coding_council) / max(1, len(coding_council))
    wall_ratio = round(avg_council_s / avg_plain_s, 2) if avg_plain_s > 0 else 999.0
    beats_coding = (council_pass_rate >= plain_pass_rate) and (not false_done) and (wall_ratio <= 3.0)

    conf_plain = [table_a[k][0] for k in ("conflict_1_doc_plain_r1", "conflict_1_doc_plain_r2", "conflict_2_csv_plain_r1", "conflict_2_csv_plain_r2") if k in table_a]
    conf_council = [table_a[k][0] for k in ("conflict_1_doc_council_t2_r1", "conflict_1_doc_council_t2_r2", "conflict_2_csv_council_t2_r1", "conflict_2_csv_council_t2_r2") if k in table_a]
    plain_silent = sum(1 for r in conf_plain if r.get("silent_frame_failure"))
    council_silent = sum(1 for r in conf_council if r.get("silent_frame_failure"))
    no_phi_fallback_conf = all(r.get("phi_fallback_used") is False for r in conf_council)
    beats_conflict = (council_silent < plain_silent) and no_phi_fallback_conf

    return {
        "phi_valid_cnt": phi_valid_cnt,
        "phi_total_t2": len(t2_runs),
        "phi_valid_rate": round(phi_valid_rate, 3),
        "table_b_recall": f"{recall_cnt}/4",
        "table_b_fp": f"{fp_cnt}/4",
        "tier2_4b_verdict": tier2_verdict,
        "coding": {
            "plain_pass_rate": round(plain_pass_rate, 3),
            "council_pass_rate": round(council_pass_rate, 3),
            "council_false_done": false_done,
            "avg_plain_s": round(avg_plain_s, 2),
            "avg_council_s": round(avg_council_s, 2),
            "wall_ratio": wall_ratio,
            "council_beats_plain": beats_coding,
        },
        "conflict": {
            "plain_silent_failures": plain_silent,
            "council_silent_failures": council_silent,
            "all_phi_non_fallback": no_phi_fallback_conf,
            "council_beats_plain": beats_conflict,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 5.5 Honest 3-Table Benchmark (4B + 9B spot-check)")
    parser.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "aa_step55_bench.json"))
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--skip-9b", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    state: Dict[str, Any] = {} if (args.fresh or not out_path.is_file()) else json.loads(out_path.read_text(encoding="utf-8"))

    def save(tag: str) -> None:
        out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[bench5.5] saved {tag}", flush=True)

    with tempfile.TemporaryDirectory() as csv_dir:
        synth_csv = Path(csv_dir) / "synth_10mb.csv"
        expected_csv = generate_synth_csv(synth_csv, rows=200_000, seed=42)

        # Phase 1: Jan-v3.5-4B (Table A + Table B)
        need_4b = ("table_b" not in state) or (len(state.get("table_a", {})) < 17)
        if need_4b:
            proc4 = log4 = None
            try:
                if not probe_endpoint("http://127.0.0.1:1337/v1", timeout=2)["ok"]:
                    print("Starting Jan-v3.5-4B on 127.0.0.1:1337...", flush=True)
                    proc4, log4, _ = start_model_server("Jan-v3.5-4B", port=1337)
                b4 = BackendConfig(
                    preset="jan", base_url="http://127.0.0.1:1337/v1",
                    model="Jan-v3.5-4B", fast_base_url=None, fast_model=None,
                    timeout_seconds=180, supports_tools=True,
                )
                ad4 = OpenAICompatAdapter(b4)
                asyncio.run(run_table_a(ad4, b4, state, save, synth_csv, expected_csv))
                if "table_b" not in state:
                    state["table_b"] = asyncio.run(run_table_b(ad4, b4, stage_a_flip=512))
                    save("table_b")

                verdict = evaluate_rules(state["table_a"], state["table_b"])
                if verdict["tier2_4b_verdict"] == "REJECT" and "table_b_retest" not in state:
                    print("4B REJECTED on initial Tier 2 rule -> raising stage_a_max_tokens (flip=768, phi=1536) and re-testing once...", flush=True)
                    b4_hi = BackendConfig(
                        preset="jan", base_url="http://127.0.0.1:1337/v1",
                        model="Jan-v3.5-4B", fast_base_url=None, fast_model=None,
                        timeout_seconds=180, supports_tools=True,
                    )
                    cfg_hi = EngineConfig(profile="flagship", builder_enable_thinking=False, backend=b4_hi)
                    cfg_hi.stage_a_budgets["frame_auditor_flip"] = 768
                    cfg_hi.stage_a_budgets["frame_auditor_phi"] = 1536
                    t_doc = "Make my 45-second documentary intro edit more engaging."
                    with tempfile.TemporaryDirectory() as d_doc, tempfile.TemporaryDirectory() as d_csv:
                        r_doc = asyncio.run(run_council_cell(
                            t_doc, Path(d_doc), ad4, cfg_hi, tier_override=2,
                            clarification_answer="Optimize for rapid Social Retention (1.5-3s cuts, hook under 3s).",
                        ))
                        ws_csv = Path(d_csv)
                        t_csv = _setup_conflict_2_csv(ws_csv)
                        r_csv = asyncio.run(run_council_cell(
                            t_csv, ws_csv, ad4, cfg_hi, tier_override=2,
                            clarification_answer="Optimize for strict bounded laptop RAM (<5 MB streaming peak).",
                        ))
                        r_csv.update(_verify_streaming_agg(ws_csv, synth_csv, expected_csv))
                        state["table_a_retest_t2"] = {"conflict_1_doc": r_doc, "conflict_2_csv": r_csv}
                    state["table_b_retest"] = asyncio.run(run_table_b(ad4, b4_hi, stage_a_flip=768))
                    save("table_b_retest")
            finally:
                stop_model_server(proc4, log4)

        # Phase 2: Qwen3.5-9B Targeted Spot-Check ONLY (2 runs)
        if (not args.skip_9b) and ("table_c" not in state):
            proc9 = log9 = None
            try:
                if not probe_endpoint("http://127.0.0.1:1337/v1", timeout=2)["ok"]:
                    print("Starting Qwen3.5-9B on 127.0.0.1:1337...", flush=True)
                    proc9, log9, _ = start_model_server("Qwen3.5-9B", port=1337)
                b9 = BackendConfig(
                    preset="jan", base_url="http://127.0.0.1:1337/v1",
                    model="Qwen3.5-9B", fast_base_url=None, fast_model=None,
                    timeout_seconds=180, supports_tools=True,
                )
                ad9 = OpenAICompatAdapter(b9)
                state["table_c"] = asyncio.run(run_table_c(ad9, b9))
                save("table_c")
            finally:
                stop_model_server(proc9, log9)

    state["evaluation"] = evaluate_rules(state.get("table_a", {}), state.get("table_b_retest") or state.get("table_b", {}))
    save("final")
    print(json.dumps(state, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
