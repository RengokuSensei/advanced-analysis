#!/usr/bin/env python3
"""Live Step 4A end-to-end test on Qwen3.5-9B via Jan's bundled CUDA llama-server."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.llm import OpenAICompatAdapter, probe_endpoint
from advanced_analysis.reasoner import run_task


def wait_for_ready(url: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if probe_endpoint(url, timeout=2)["ok"]:
            return
        time.sleep(1.5)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout_s}s")


def main() -> int:
    base_url = "http://127.0.0.1:1337/v1"
    already_up = probe_endpoint(base_url, timeout=2)["ok"]
    proc = None
    log_file = None

    try:
        if not already_up:
            log_path = Path(tempfile.gettempdir()) / "aa_live_step4a_server.log"
            log_file = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                ["bash", str(ROOT / "scripts" / "serve_jan.sh"), "Qwen3.5-9B"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            print("Starting Qwen3.5-9B via Jan llama-server on 127.0.0.1:1337...")
            wait_for_ready(base_url, timeout_s=120)

        cfg = EngineConfig(
            profile="flagship",
            max_tool_turns=5,
            backend=BackendConfig(
                preset="jan",
                base_url=base_url,
                model="Qwen3.5-9B",
                fast_model="Qwen3.5-9B",
                timeout_seconds=180,
                supports_tools=True,
            ),
        )
        adapter = OpenAICompatAdapter(cfg.backend)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            buggy = ws / "calc.py"
            buggy.write_text(
                "def square(n: int) -> int:\n"
                "    return n *\n",
                encoding="utf-8",
            )
            task = (
                "Fix the syntax error in calc.py so square(n) returns n * n, "
                "using write_file or line_edit, and make sure diagnostics pass."
            )
            t0 = time.perf_counter()
            out = asyncio.run(run_task(task, root=ws, adapter=adapter, config=cfg, tier_override=1))
            elapsed_s = round(time.perf_counter() - t0, 2)
            final_code = buggy.read_text(encoding="utf-8")
            total_in = sum(int(e.get("tokens_in", 0)) for e in out.get("trace", []))
            total_out = sum(int(e.get("tokens_out", 0)) for e in out.get("trace", []))

            summary = {
                "elapsed_s": elapsed_s,
                "status": out.get("status"),
                "tier": out.get("tier"),
                "last_action": out.get("last_action"),
                "touched_files": out.get("touched_files"),
                "tokens_in_trace": total_in,
                "tokens_out_trace": total_out,
                "final_calc_py": final_code,
                "inspector_passed": out.get("inspector", {}).get("passed"),
                "trace_nodes": [
                    {
                        "node": e["node"],
                        "latency_ms": e["latency_ms"],
                        "tokens_in": e["tokens_in"],
                        "tokens_out": e["tokens_out"],
                        "error": e["error"],
                    }
                    for e in out.get("trace", [])
                ],
            }
            print(json.dumps(summary, indent=2))
            return 0 if out.get("status") == "completed" else 1
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_file is not None:
            log_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
