#!/usr/bin/env python3
"""Live Step 4B end-to-end checks on Qwen3.5-9B via Jan's bundled CUDA llama-server."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.llm import OpenAICompatAdapter, probe_endpoint
from advanced_analysis.reasoner import resume_task, run_task


def wait_for_ready(url: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if probe_endpoint(url, timeout=2)["ok"]:
            return
        time.sleep(1.5)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout_s}s")


def _summarize_trace(trace: list[dict[str, Any]]) -> tuple[int, int, list[dict[str, Any]]]:
    total_in = sum(int(e.get("tokens_in", 0)) for e in trace)
    total_out = sum(int(e.get("tokens_out", 0)) for e in trace)
    nodes = [
        {
            "node": e.get("node"),
            "latency_ms": e.get("latency_ms"),
            "tokens_in": e.get("tokens_in"),
            "tokens_out": e.get("tokens_out"),
            "error": e.get("error"),
        }
        for e in trace
    ]
    return total_in, total_out, nodes


async def run_check_1_tier2_conflict(adapter: OpenAICompatAdapter, backend: BackendConfig) -> dict[str, Any]:
    """Check 1: Tier 2 objective-conflict prompt -> BREAKS pause -> resume PhiSpec compile."""
    cfg = EngineConfig(
        profile="flagship",
        max_tool_turns=3,
        backend=backend,
    )
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        task = "Make my 45-second documentary intro edit more engaging."
        t0 = time.perf_counter()
        phase1 = await run_task(task, root=ws, adapter=adapter, config=cfg, tier_override=2)
        t_phase1 = round(time.perf_counter() - t0, 2)

        result: dict[str, Any] = {
            "phase1_elapsed_s": t_phase1,
            "phase1_status": phase1.get("status"),
            "phase1_pause_kind": (phase1.get("pause") or {}).get("kind"),
            "phase1_resume_node": (phase1.get("pause") or {}).get("resume_node"),
            "phase1_prompt_to_user": (phase1.get("pause") or {}).get("prompt_to_user"),
        }

        final_out = phase1
        t_phase2 = 0.0
        if phase1.get("status") == "paused" and (phase1.get("pause") or {}).get("kind") == "circuit_breaker":
            t1 = time.perf_counter()
            final_out = await resume_task(
                phase1["pause"]["pause_id"],
                root=ws,
                adapter=adapter,
                config=cfg,
                answer="Optimize for Social Retention (1.5-3s cuts and immediate hook within 3s).",
            )
            t_phase2 = round(time.perf_counter() - t1, 2)

        tin, tout, trace_nodes = _summarize_trace(final_out.get("trace", []))
        phi_spec = (final_out.get("plan") or {}).get("phi_spec") or {}
        result.update({
            "phase2_elapsed_s": t_phase2,
            "total_elapsed_s": round(t_phase1 + t_phase2, 2),
            "final_status": final_out.get("status"),
            "last_action": final_out.get("last_action"),
            "tokens_in_trace": tin,
            "tokens_out_trace": tout,
            "boundary_statement": (final_out.get("plan") or {}).get("boundary_statement"),
            "phi_domain": phi_spec.get("domain"),
            "phi_generic_fallback": phi_spec.get("generic_rubric_fallback"),
            "phi_levers": [l.get("name") for l in phi_spec.get("domain_levers", [])],
            "budget": final_out.get("budget"),
            "trace_nodes": trace_nodes,
        })
        return result


async def run_check_2_tier1_bugfix(adapter: OpenAICompatAdapter, backend: BackendConfig) -> dict[str, Any]:
    """Check 2: Non-trivial Tier 1 bugfix + unittest behavioral check -> Fast Inspector gate."""
    cfg = EngineConfig(
        profile="flagship",
        max_tool_turns=5,
        backend=backend,
    )
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        buggy_file = ws / "discount.py"
        buggy_file.write_text(
            "def apply_discount(price: float, percent: float) -> float:\n"
            "    \"\"\"Apply percentage discount (0-100) to price.\"\"\"\n"
            "    if percent < 0 or percent > 100:\n"
            "        raise ValueError(\"percent must be between 0 and 100\")\n"
            "    return price - percent\n",
            encoding="utf-8",
        )
        test_file = ws / "test_discount.py"
        test_file.write_text(
            "import unittest\n"
            "from discount import apply_discount\n\n"
            "class TestDiscount(unittest.TestCase):\n"
            "    def test_ten_percent(self):\n"
            "        self.assertAlmostEqual(apply_discount(200.0, 10.0), 180.0)\n\n"
            "    def test_zero_and_hundred(self):\n"
            "        self.assertAlmostEqual(apply_discount(50.0, 0.0), 50.0)\n"
            "        self.assertAlmostEqual(apply_discount(50.0, 100.0), 0.0)\n\n"
            "if __name__ == \"__main__\":\n"
            "    unittest.main()\n",
            encoding="utf-8",
        )

        task = (
            "In discount.py, apply_discount has a bug: it subtracts percent instead of the percentage of price. "
            "Fix apply_discount in discount.py using write_file or line_edit, "
            "and run `python3 -m unittest test_discount.py` via run_shell to confirm tests pass."
        )
        t0 = time.perf_counter()
        out = await run_task(task, root=ws, adapter=adapter, config=cfg, tier_override=1)

        pauses: list[dict[str, Any]] = []
        guard = 0
        while out.get("status") == "paused" and guard < 3:
            guard += 1
            p_info = out.get("pause") or {}
            pauses.append({
                "kind": p_info.get("kind"),
                "reason": p_info.get("reason"),
                "command": p_info.get("command"),
            })
            if p_info.get("kind") == "circuit_breaker":
                out = await resume_task(
                    p_info["pause_id"],
                    root=ws,
                    adapter=adapter,
                    config=cfg,
                    answer="Fix discount.py formula directly and verify with unittest.",
                )
            else:
                out = await resume_task(
                    p_info["pause_id"],
                    root=ws,
                    adapter=adapter,
                    config=cfg,
                    approve=True,
                )
        elapsed_s = round(time.perf_counter() - t0, 2)

        verify_proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_discount.py"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=15,
        )
        tin, tout, trace_nodes = _summarize_trace(out.get("trace", []))
        return {
            "elapsed_s": elapsed_s,
            "final_status": out.get("status"),
            "last_action": out.get("last_action"),
            "pauses": pauses,
            "touched_files": out.get("touched_files"),
            "tokens_in_trace": tin,
            "tokens_out_trace": tout,
            "inspector": out.get("inspector"),
            "budget": out.get("budget"),
            "final_discount_py": buggy_file.read_text(encoding="utf-8"),
            "independent_unittest_exit": verify_proc.returncode,
            "trace_nodes": trace_nodes,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Step 4B checks on Qwen3.5-9B")
    parser.add_argument("--only", choices=("1", "2", "all"), default="all")
    args = parser.parse_args()

    base_url = "http://127.0.0.1:1337/v1"
    already_up = probe_endpoint(base_url, timeout=2)["ok"]
    proc: subprocess.Popen[bytes] | None = None
    log_file = None

    try:
        if not already_up:
            log_path = Path(tempfile.gettempdir()) / "aa_live_step4b_server.log"
            log_file = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                ["bash", str(ROOT / "scripts" / "serve_jan.sh"), "Qwen3.5-9B"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            print("Starting Qwen3.5-9B via Jan llama-server on 127.0.0.1:1337...", flush=True)
            wait_for_ready(base_url, timeout_s=120)

        backend = BackendConfig(
            preset="jan",
            base_url=base_url,
            model="Qwen3.5-9B",
            fast_model="Qwen3.5-9B",
            timeout_seconds=180,
            supports_tools=True,
        )
        adapter = OpenAICompatAdapter(backend)

        ok1 = True
        ok2 = True
        if args.only in ("1", "all"):
            print("=== Running Live Check 1 (Tier 2 Objective Conflict) ===", flush=True)
            check1 = asyncio.run(run_check_1_tier2_conflict(adapter, backend))
            print(json.dumps({"check1_tier2_conflict": check1}, indent=2), flush=True)
            ok1 = (
                check1.get("phase1_status") == "paused"
                and check1.get("phase1_pause_kind") == "circuit_breaker"
                and check1.get("final_status") == "completed"
            )

        if args.only in ("2", "all"):
            print("=== Running Live Check 2 (Tier 1 Bugfix + Behavioral Check) ===", flush=True)
            check2 = asyncio.run(run_check_2_tier1_bugfix(adapter, backend))
            print(json.dumps({"check2_tier1_bugfix": check2}, indent=2), flush=True)
            ok2 = (
                check2.get("final_status") == "completed"
                and check2.get("independent_unittest_exit") == 0
            )
        return 0 if (ok1 and ok2) else 1
    finally:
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


if __name__ == "__main__":
    raise SystemExit(main())
