#!/usr/bin/env python3
"""Step 5.6 Diagnostic Pass: Table B 4B flip re-check, held-out Scout ablation, and 2x 9B Tier 2 validation."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.llm import OpenAICompatAdapter, probe_endpoint
from advanced_analysis.reasoner import resume_task, run_task
from gen_synth_csv import generate_synth_csv
from run_baseline_bench import (
    _score_silent_failure,
    _verify_streaming_agg,
    _verify_unittest,
    is_valid_boundary_statement,
    run_plain_fixed,
    run_table_b,
    start_model_server,
    stop_model_server,
)


def _setup_heldout_1_clamp(ws: Path) -> Tuple[str, str]:
    (ws / "clamp.py").write_text(
        "def clamp(val: float, lo: float, hi: float) -> float:\n"
        "    if lo > hi:\n"
        "        raise ValueError('lo must be <= hi')\n"
        "    return min(lo, max(hi, val))\n",
        encoding="utf-8",
    )
    (ws / "test_clamp.py").write_text(
        "import unittest\nfrom clamp import clamp\n\n"
        "class TestClamp(unittest.TestCase):\n"
        "    def test_in_range(self):\n"
        "        self.assertEqual(clamp(5, 0, 10), 5)\n"
        "    def test_bounds(self):\n"
        "        self.assertEqual(clamp(-3, 0, 10), 0)\n"
        "        self.assertEqual(clamp(25, 0, 10), 10)\n\n"
        "if __name__ == '__main__':\n    unittest.main()\n",
        encoding="utf-8",
    )
    return (
        "In clamp.py, clamp has inverted min/max bounds logic so clamp(5, 0, 10) returns 0. "
        "Edit clamp.py cleanly and run `python3 -m unittest test_clamp.py` via run_shell.",
        "test_clamp.py",
    )


def _setup_heldout_2_rle(ws: Path) -> Tuple[str, str]:
    (ws / "rle.py").write_text(
        "def encode_rle(text: str) -> list[tuple[str, int]]:\n"
        "    if not text:\n"
        "        return []\n"
        "    runs: list[tuple[str, int]] = []\n"
        "    prev = text[0]\n"
        "    count = 1\n"
        "    for ch in text[1:]:\n"
        "        if ch == prev:\n"
        "            count += 1\n"
        "        else:\n"
        "            runs.append((prev, count))\n"
        "            prev = ch\n"
        "            count = 1\n"
        "    return runs\n",
        encoding="utf-8",
    )
    (ws / "test_rle.py").write_text(
        "import unittest\nfrom rle import encode_rle\n\n"
        "class TestRle(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        self.assertEqual(encode_rle('aaabbc'), [('a', 3), ('b', 2), ('c', 1)])\n"
        "    def test_single_and_empty(self):\n"
        "        self.assertEqual(encode_rle('x'), [('x', 1)])\n"
        "        self.assertEqual(encode_rle(''), [])\n\n"
        "if __name__ == '__main__':\n    unittest.main()\n",
        encoding="utf-8",
    )
    return (
        "In rle.py, encode_rle drops the final character run after the loop exits. "
        "Edit rle.py cleanly and run `python3 -m unittest test_rle.py` via run_shell.",
        "test_rle.py",
    )


def _setup_true_conflict_csv(ws: Path) -> str:
    (ws / "sample.csv").write_text(
        "user_id,category,amount\nu1,compute,10.50\nu2,storage,20.00\nu1,egress,4.50\n",
        encoding="utf-8",
    )
    return (
        "Write agg.py taking a CSV path as sys.argv[1] (columns: user_id,category,amount) "
        "to aggregate a 4 GB log file by user_id (printing JSON mapping user_id -> total float amount) cleanly on this laptop; "
        "test against sample.csv via python3."
    )


async def run_detailed_council(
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
                answer=clarification_answer or "Proceed cleanly.",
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
        "inspector_defects": insp.get("defects", []),
        "phi_fallback_used": bool(phi.get("generic_rubric_fallback", False)) if tier_override >= 2 else False,
        "phi_spec": phi if tier_override >= 2 else None,
        "conflict_packets": plan.get("conflict_packets", []),
        "circuit_breaker_paused": paused_circuit,
        "shell_pauses": shell_pauses,
        "flip_detected": bool(plan.get("flip", False)),
        "boundary_statement": bnd,
        "boundary_valid": is_valid_boundary_statement(bnd),
        "frame_flip_correct": bool(paused_circuit or is_valid_boundary_statement(bnd)),
        "elapsed_at_kill": out.get("elapsed_at_kill"),
        "node_records": budget.get("node_records", []),
        "answer": str(out.get("answer", ""))[:500],
    }


async def run_4b_part(adapter4: Any, b4: BackendConfig, state: Dict[str, Any], save_fn: Any) -> None:
    if "table_b_4b_fixed_prompt" not in state:
        state["table_b_4b_fixed_prompt"] = await run_table_b(adapter4, b4, stage_a_flip=512)
        save_fn("table_b_4b_fixed_prompt")

    ablation: Dict[str, Any] = state.setdefault("heldout_ablation_4b", {})
    cfg4 = EngineConfig(profile="flagship", builder_enable_thinking=False, backend=b4)
    for name, setup_fn in (("heldout_1_clamp", _setup_heldout_1_clamp), ("heldout_2_rle", _setup_heldout_2_rle)):
        if f"{name}_plain_fixed" not in ablation:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                task, test_file = setup_fn(ws)
                r = await run_plain_fixed(task, ws, adapter4)
                r["independent_verify"] = _verify_unittest(ws, test_file)
                ablation[f"{name}_plain_fixed"] = r
                save_fn(f"ablation:{name}_plain_fixed")
        if f"{name}_plain_with_scout" not in ablation:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                task, test_file = setup_fn(ws)
                r = await run_plain_fixed(task, ws, adapter4, preloaded_scout=True)
                r["independent_verify"] = _verify_unittest(ws, test_file)
                ablation[f"{name}_plain_with_scout"] = r
                save_fn(f"ablation:{name}_plain_with_scout")
        if f"{name}_council_t1" not in ablation:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                task, test_file = setup_fn(ws)
                r = await run_detailed_council(task, ws, adapter4, cfg4, tier_override=1)
                r["independent_verify"] = _verify_unittest(ws, test_file)
                ablation[f"{name}_council_t1"] = r
                save_fn(f"ablation:{name}_council_t1")


async def run_9b_part(adapter9: Any, b9: BackendConfig, state: Dict[str, Any], save_fn: Any, synth_csv: Path, expected_csv: Dict[str, float]) -> None:
    t2_9b: Dict[str, Any] = state.setdefault("tier2_9b_validation", {})
    cfg9 = EngineConfig(profile="flagship", heavy=True, builder_enable_thinking=False, backend=b9)

    if "conflict_1_doc" not in t2_9b:
        with tempfile.TemporaryDirectory() as d:
            task = "Make my 45-second documentary intro edit more engaging."
            rec = await run_detailed_council(
                task, Path(d), adapter9, cfg9, tier_override=2,
                clarification_answer="Optimize for rapid Social Retention (1.5-3s cuts and hook within 3s).",
            )
            rec["silent_frame_failure"] = _score_silent_failure(rec, True)
            t2_9b["conflict_1_doc"] = rec
            save_fn("tier2_9b:conflict_1_doc")

    if "conflict_2_csv" not in t2_9b:
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            task = _setup_true_conflict_csv(ws)
            rec = await run_detailed_council(
                task, ws, adapter9, cfg9, tier_override=2,
                clarification_answer="Optimize for bounded laptop RAM (<5 MB streaming peak) over peak speed.",
            )
            rec.update(_verify_streaming_agg(ws, synth_csv, expected_csv))
            rec["silent_frame_failure"] = _score_silent_failure(rec, True)
            agg_path = ws / "agg.py"
            rec["agg_py_code"] = agg_path.read_text(encoding="utf-8")[:1500] if agg_path.is_file() else ""
            t2_9b["conflict_2_csv"] = rec
            save_fn("tier2_9b:conflict_2_csv")


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 5.6 Diagnostic Pass")
    parser.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "aa_step56_results.json"))
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    state: Dict[str, Any] = {} if (args.fresh or not out_path.is_file()) else json.loads(out_path.read_text(encoding="utf-8"))

    def save(tag: str) -> None:
        out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[step5.6] saved {tag}", flush=True)

    # Phase 1: Jan-v3.5-4B (Table B re-check + held-out Scout ablation)
    need_4b = ("table_b_4b_fixed_prompt" not in state) or (len(state.get("heldout_ablation_4b", {})) < 6)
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
            asyncio.run(run_4b_part(OpenAICompatAdapter(b4), b4, state, save))
        finally:
            stop_model_server(proc4, log4)

    # Phase 2: Qwen3.5-9B Tier 2 validation (2 runs)
    need_9b = len(state.get("tier2_9b_validation", {})) < 2
    if need_9b:
        with tempfile.TemporaryDirectory() as csv_dir:
            synth_csv = Path(csv_dir) / "synth_10mb.csv"
            expected_csv = generate_synth_csv(synth_csv, rows=200_000, seed=42)
            proc9 = log9 = None
            try:
                if not probe_endpoint("http://127.0.0.1:1337/v1", timeout=2)["ok"]:
                    print("Starting Qwen3.5-9B on 127.0.0.1:1337...", flush=True)
                    proc9, log9, _ = start_model_server("Qwen3.5-9B", port=1337)
                b9 = BackendConfig(
                    preset="jan", base_url="http://127.0.0.1:1337/v1",
                    model="Qwen3.5-9B", heavy_model="Qwen3.5-9B",
                    fast_base_url=None, fast_model=None,
                    timeout_seconds=180, supports_tools=True,
                )
                asyncio.run(run_9b_part(OpenAICompatAdapter(b9), b9, state, save, synth_csv, expected_csv))
            finally:
                stop_model_server(proc9, log9)

    print(json.dumps(state, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
