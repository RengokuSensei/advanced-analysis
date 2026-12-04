"""Step 4A unit tests for MetacognitiveGate, Scout, Builder, BlindInspector, Refiner, and HITL Resume."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.core import SharedStore
from advanced_analysis.llm import MockModelAdapter, ModelResponse
from advanced_analysis.reasoner import (
    BlindInspectorNode,
    CheckpointStaleError,
    FuzzyCallBreaker,
    resume_task,
    run_task,
)


class TestStep4ALoop(unittest.TestCase):
    def test_tier0_single_call_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EngineConfig(
                profile="flagship",
                backend=BackendConfig(model="Qwen3.5-9B", fast_model="Jan-v3.5-4B"),
            )
            adapter = MockModelAdapter(
                lambda msgs, kw: ModelResponse(content="41.67 m/s", usage={"prompt_tokens": 5, "completion_tokens": 3})
            )
            out = asyncio.run(run_task("Convert 150 km/h to m/s", root=Path(tmp), adapter=adapter, config=cfg))
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["tier"], 0)
            self.assertEqual(out["answer"], "41.67 m/s")
            self.assertEqual(len(adapter.calls), 1)
            self.assertEqual(adapter.calls[0]["kwargs"]["model"], "Jan-v3.5-4B")
            self.assertEqual([e["node"] for e in out["trace"]], ["MetacognitiveGate"])

    def test_three_file_edit_per_file_baseline_inspector_isolation_and_refiner_reverify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ok1.py").write_text("a = 1\n", encoding="utf-8")
            (root / "ok2.py").write_text("b = 2\n", encoding="utf-8")
            (root / "broken.py").write_text("c = 3\n", encoding="utf-8")

            b_step = 0
            r_done = False

            def clean_responder(msgs, kw):
                nonlocal b_step, r_done
                sys_txt = msgs[0].content
                user_txt = msgs[-1].content

                # BlindInspector must NEVER see Builder's secret tool reasoning marker
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    self.assertNotIn("SECRET_BUILDER_ONLY", user_txt)
                    return ModelResponse(content="Auditing per-file diagnostics.")
                if "Extract and format" in sys_txt:
                    if "c = (" in user_txt or "SyntaxError" in user_txt:
                        return ModelResponse(content='{"passed": false, "defects": ["Fix syntax in broken.py"], "missing_sensor": ""}')
                    return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}')

                # Refiner fixes broken.py cleanly
                if "You are Refiner" in sys_txt:
                    if not r_done:
                        r_done = True
                        return ModelResponse(
                            content="Fixing broken.py",
                            tool_calls=[{"function": {"name": "write_file", "arguments": json.dumps({"path": "broken.py", "content": "c = 300\n"})}}],
                        )
                    return ModelResponse(content="Refined broken.py cleanly.")

                # Builder edits ok1.py, ok2.py, and introduces a syntax error in broken.py
                b_step += 1
                actions = [
                    {"name": "read_file", "arguments": '{"path": "ok1.py"}'},
                    {"name": "write_file", "arguments": json.dumps({"path": "ok1.py", "content": "a = 10\n"})},
                    {"name": "read_file", "arguments": '{"path": "ok2.py"}'},
                    {"name": "write_file", "arguments": json.dumps({"path": "ok2.py", "content": "b = 20\n"})},
                    {"name": "read_file", "arguments": '{"path": "broken.py"}'},
                    {"name": "write_file", "arguments": json.dumps({"path": "broken.py", "content": "c = (\n"})},
                ]
                if b_step <= len(actions):
                    return ModelResponse(
                        content="SECRET_BUILDER_ONLY",
                        tool_calls=[{"function": actions[b_step - 1]}],
                        thinking="SECRET_BUILDER_ONLY",
                    )
                return ModelResponse(content="Edited ok1.py, ok2.py, broken.py.", thinking="SECRET_BUILDER_ONLY")

            cfg = EngineConfig(
                profile="flagship",
                backend=BackendConfig(supports_tools=True),
                tier_budgets={1: {"max_llm_calls": 20, "max_wall_s": 540.0}},
            )
            adapter = MockModelAdapter(clean_responder)
            out = asyncio.run(run_task(
                "Edit ok1.py, ok2.py, and broken.py",
                root=root, adapter=adapter, config=cfg, tier_override=1,
            ))
            self.assertEqual(out["status"], "completed")
            self.assertEqual((root / "broken.py").read_text(), "c = 300\n")
            per_file = out["refiner"]["per_file_diagnostics"]
            self.assertEqual(per_file["ok1.py"]["diff"]["counts"]["new"], 0)
            self.assertEqual(per_file["ok2.py"]["diff"]["counts"]["new"], 0)
            self.assertEqual(per_file["broken.py"]["diff"]["counts"]["new"], 0)
            self.assertFalse(out["refiner"]["class1_failed"])

    def test_two_stage_tool_fallback_and_fuzzy_duplicate_breaker(self) -> None:
        # 1. Unit test FuzzyCallBreaker semantics directly
        brk = FuzzyCallBreaker()
        # 2 adjacent reads (lines 1-20 and 21-40) -> no trip
        self.assertFalse(brk.record_and_check("read_file", {"path": "a.py", "start_line": 1, "end_line": 20}))
        self.assertFalse(brk.record_and_check("read_file", {"path": "a.py", "start_line": 21, "end_line": 40}))
        # 2 reads in same bucket -> no trip yet, and write clears read cache
        self.assertFalse(brk.record_and_check("read_file", {"path": "a.py", "start_line": 2, "end_line": 18}))
        brk.clear_reads_for("a.py")
        self.assertFalse(brk.record_and_check("read_file", {"path": "a.py", "start_line": 3, "end_line": 19}))
        # Now 3 matching fuzzy calls in last 4 calls -> trips!
        self.assertFalse(brk.record_and_check("read_file", {"path": "a.py", "start_line": 4, "end_line": 15}))
        self.assertTrue(brk.record_and_check("read_file", {"path": "a.py", "start_line": 5, "end_line": 17}))

        # 2. End-to-end two-stage JSON tool fallback (supports_tools=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "target.py").write_text("x = 1\n", encoding="utf-8")
            extract_calls = 0

            def two_stage_resp(msgs, kw):
                nonlocal extract_calls
                sys_txt = msgs[0].content
                if "Extract and format" in sys_txt:
                    extract_calls += 1
                    if extract_calls <= 2:
                        return ModelResponse(content='{"tool": "read_file", "args": {"path": "target.py", "start_line": 1, "end_line": 10}}')
                    if extract_calls == 3:
                        return ModelResponse(content='{"tool": "read_file", "args": {"path": "target.py", "start_line": 2, "end_line": 12}}')
                    return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}')
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Looks clean.")
                return ModelResponse(content="Let me read target.py again.")

            cfg = EngineConfig(
                profile="edge_android",
                backend=BackendConfig(supports_tools=False),
                tier_budgets={1: {"max_llm_calls": 20, "max_wall_s": 540.0}},
            )
            out = asyncio.run(run_task("Inspect target.py", root=root, adapter=MockModelAdapter(two_stage_resp), config=cfg, tier_override=1))
            self.assertEqual(out["status"], "completed")
            # Breaker tripped on 3rd fuzzy read of target.py (lines 1-10, 1-10, 2-12)
            self.assertIn("duplicate-call breaker", out["answer"].lower())

    def test_inspector_direct_isolation_and_refiner_pass_cap(self) -> None:
        from advanced_analysis.core import RuntimeContext

        store = SharedStore({
            "builder": {
                "requirements": "Fix app.py",
                "kill_gates": ["ast ok"],
                "artifact": "Done",
                "telemetry": "ok",
                "builder_thinking": "HIDDEN_THOUGHT",
                "builder_tool_history": [{"tool": "read_file", "secret": "HIDDEN_TOOL"}],
                "per_file_diagnostics": {},
            }
        })
        insp = BlindInspectorNode(RuntimeContext())
        view = insp.make_view(store)
        with self.assertRaises(PermissionError):
            _ = view["builder_tool_history"]
        with self.assertRaises(PermissionError):
            _ = view["builder_thinking"]
        prep_res = asyncio.run(insp.prep(view))
        joined = json.dumps(prep_res["messages"])
        self.assertNotIn("HIDDEN_THOUGHT", joined)
        self.assertNotIn("HIDDEN_TOOL", joined)

        # Verify Refiner caps at 2 passes even when syntax stays broken and discloses unresolved defect
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.py").write_text("x = 1\n", encoding="utf-8")

            def broken_forever(msgs, kw):
                sys_txt = msgs[0].content
                if "You are Builder" in sys_txt:
                    if not any("Turn 1" in m.content for m in msgs):
                        return ModelResponse(content="write bad", tool_calls=[{"function": {"name": "write_file", "arguments": json.dumps({"path": "bad.py", "content": "x = (\n"})}}])
                    return ModelResponse(content="Done.")
                if "You are Refiner" in sys_txt:
                    return ModelResponse(content="Could not fix.")
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Broken.")
                return ModelResponse(content='{"passed": false, "defects": ["Syntax error"], "missing_sensor": ""}')

            cfg = EngineConfig(
                profile="flagship",
                backend=BackendConfig(supports_tools=True),
                tier_budgets={1: {"max_llm_calls": 20, "max_wall_s": 540.0}},
            )
            out = asyncio.run(run_task("Edit bad.py", root=root, adapter=MockModelAdapter(broken_forever), config=cfg, tier_override=1))
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["refiner"]["refine_pass"], 2)
            self.assertTrue(out["refiner"]["unresolved_defects"])

    def test_hitl_pause_stale_refusal_and_approved_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("val = 1\n", encoding="utf-8")
            phase = {"mode": "pause"}

            def responder(msgs, kw):
                sys_txt = msgs[0].content
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Verified.")
                if "Extract and format" in sys_txt:
                    return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}')
                if phase["mode"] == "pause":
                    return ModelResponse(
                        content="Need to run python check",
                        tool_calls=[{"function": {"name": "run_shell", "arguments": json.dumps({"command": "python3 -c \"print('APPROVED_OK')\""})}}],
                    )
                if not any("Turn 1" in m.content for m in msgs):
                    return ModelResponse(
                        content="Re-running approved python check",
                        tool_calls=[{"function": {"name": "run_shell", "arguments": json.dumps({"command": "python3 -c \"print('APPROVED_OK')\""})}}],
                    )
                return ModelResponse(content="Executed approved command cleanly.")

            cfg = EngineConfig(
                profile="flagship",
                backend=BackendConfig(supports_tools=True),
                tier_budgets={1: {"max_llm_calls": 20, "max_wall_s": 540.0}},
            )
            adapter = MockModelAdapter(responder)
            paused = asyncio.run(run_task("Check app.py via python", root=root, adapter=adapter, config=cfg, tier_override=1))
            self.assertEqual(paused["status"], "paused")
            pause_id = paused["pause"]["pause_id"]
            self.assertIn("app.py", paused["pause"]["file_hashes"])

            # Mutate app.py externally -> CHECKPOINT_STALE
            (root / "app.py").write_text("val = 999\n", encoding="utf-8")
            with self.assertRaises(CheckpointStaleError) as ctx:
                asyncio.run(resume_task(pause_id, root=root, adapter=adapter, config=cfg, approve=True))
            self.assertIn("CHECKPOINT_STALE", str(ctx.exception))

            # Restore app.py -> resume with approve=True succeeds cleanly
            (root / "app.py").write_text("val = 1\n", encoding="utf-8")
            phase["mode"] = "resume"
            resumed = asyncio.run(resume_task(pause_id, root=root, adapter=adapter, config=cfg, approve=True))
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["answer"], "Executed approved command cleanly.")


if __name__ == "__main__":
    unittest.main()
