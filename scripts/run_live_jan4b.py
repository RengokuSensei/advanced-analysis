#!/usr/bin/env python3
"""Live Tier 1 bugfix test on Jan-v3.5-4B (edge_android profile) and fixture capture."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from advanced_analysis.config import EngineConfig
from advanced_analysis.core import ProgressEvent
from advanced_analysis.llm import OpenAICompatAdapter, probe_endpoint
from advanced_analysis.reasoner import resume_task, run_task


def wait_for_ready(url: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if probe_endpoint(url, timeout=2)["ok"]:
            return
        time.sleep(1.5)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout_s}s")


async def run_edge_bugfix(cfg: EngineConfig, adapter: OpenAICompatAdapter) -> Dict[str, Any]:
    events: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        buggy = ws / "discount.py"
        buggy.write_text(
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
        task = (
            "In discount.py, apply_discount subtracts percent instead of the percentage of price. "
            "Fix apply_discount in discount.py using write_file or line_edit, "
            "and run `python3 -m unittest test_discount.py` via run_shell to verify all tests pass."
        )
        t0 = time.perf_counter()
        out = await run_task(
            task,
            root=ws,
            adapter=adapter,
            config=cfg,
            tier_override=1,
            on_event=lambda e: events.append(e.to_dict()),
        )
        guard = 0
        while out.get("status") == "paused" and guard < 4:
            guard += 1
            p = out.get("pause") or {}
            out = await resume_task(
                p["pause_id"],
                root=ws,
                adapter=adapter,
                config=cfg,
                approve=(p.get("kind") != "circuit_breaker"),
                answer="Fix discount.py directly and verify with unittest." if p.get("kind") == "circuit_breaker" else None,
                on_event=lambda e: events.append(e.to_dict()),
            )
        elapsed_s = round(time.perf_counter() - t0, 2)
        verify_proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_discount.py"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=15,
        )
        trace = out.get("trace", [])
        tin = sum(int(e.get("tokens_in", 0)) for e in trace)
        tout = sum(int(e.get("tokens_out", 0)) for e in trace)
        return {
            "profile": cfg.profile,
            "model": cfg.backend.model,
            "elapsed_s": elapsed_s,
            "status": out.get("status"),
            "tier": out.get("tier"),
            "budget": out.get("budget"),
            "inspector": out.get("inspector"),
            "selection": out.get("selection"),
            "tokens_in_trace": tin,
            "tokens_out_trace": tout,
            "independent_unittest_exit": verify_proc.returncode,
            "final_discount_py": buggy.read_text(encoding="utf-8"),
            "events_count": len(events),
            "events_sample": events[:20],
            "trace": trace,
        }


def main() -> int:
    cfg = EngineConfig.for_profile("edge_android")
    base_url = cfg.backend.base_url
    already_up = probe_endpoint(base_url, timeout=2)["ok"]
    proc = None
    log_file = None

    try:
        if not already_up:
            env = dict(os.environ)
            env["PORT"] = "8080"
            log_path = Path(tempfile.gettempdir()) / "aa_live_jan4b_server.log"
            log_file = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                ["bash", str(ROOT / "scripts" / "serve_jan.sh"), "Jan-v3.5-4B"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            print("Starting Jan-v3.5-4B via Jan llama-server on 127.0.0.1:8080...", flush=True)
            wait_for_ready(base_url, timeout_s=120)

        probe = probe_endpoint(base_url, timeout=2)
        adapter = OpenAICompatAdapter(cfg.backend)
        result = asyncio.run(run_edge_bugfix(cfg, adapter))
        result["probe"] = probe

        fixture_path = ROOT / "tests" / "fixtures" / "jan_4b_smoke.json"
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        fixture_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(json.dumps({
            "fixture_saved": str(fixture_path),
            "elapsed_s": result["elapsed_s"],
            "status": result["status"],
            "tokens_in_trace": result["tokens_in_trace"],
            "tokens_out_trace": result["tokens_out_trace"],
            "llm_calls": (result.get("budget") or {}).get("llm_calls"),
            "inspector_mode": (result.get("inspector") or {}).get("inspector_mode"),
            "independent_unittest_exit": result["independent_unittest_exit"],
        }, indent=2), flush=True)
        return 0 if result["independent_unittest_exit"] == 0 else 1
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
