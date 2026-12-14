"""Unit tests for v0.8 Refiner verification, advisory detection, and BlindInspector file snapshots."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.llm.adapter import MockModelAdapter, ModelResponse
from advanced_analysis.reasoner.council import is_advisory_no_mutation_task, resume_task, run_task


class TestV08Fixes(unittest.TestCase):
    def test_advisory_explanatory_empty_workspace_and_negative_controls(self) -> None:
        d1_t1_prompt = (
            "Explain how to implement a pure-stdlib Python HTTP 429 retry helper with exponential backoff "
            "and how to unit test it deterministically with a fake clock and sleep function."
        )
        empty_scout = {"workspace_files": [], "workspace_truncated": False, "probed_files": {}, "probed_media": {}, "search_hits": []}
        self.assertTrue(is_advisory_no_mutation_task(d1_t1_prompt, empty_scout))
        # Negative controls: file hints, explicit test-run requests, or non-empty workspaces must NOT bypass
        self.assertFalse(is_advisory_no_mutation_task("Explain how to fix bug.py", empty_scout))
        self.assertFalse(is_advisory_no_mutation_task("Explain how to run unittest on test_foo.py", empty_scout))
        self.assertFalse(is_advisory_no_mutation_task(d1_t1_prompt, {**empty_scout, "workspace_files": ["app.py"]}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def adv_resp(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    return ModelResponse(content="Use HTTP 429 Retry-After with exponential backoff and a fake clock + sleep.")
                if "blind" in sys_txt.lower() or kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            res = asyncio.run(run_task(d1_t1_prompt, root=root, adapter=MockModelAdapter(adv_resp), tier_override=1))
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["verification_status"], "reviewed_only")
            self.assertEqual(res["defects"], [])

    def test_refiner_shell_approval_pause_resume_and_re_inspect_to_checks_passed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "calc.py").write_text("def sub(a, b): return a + b\n", encoding="utf-8")
            (root / "test_calc.py").write_text(
                "import unittest\nfrom calc import sub\n"
                "class T(unittest.TestCase):\n"
                "    def test_sub(self): self.assertEqual(sub(5, 2), 3)\n",
                encoding="utf-8",
            )
            counts = {"builder": 0, "inspector": 0, "refiner": 0}
            inspector_payloads = []

            def resp(msgs, kw):
                sys_txt = msgs[0].content
                user_txt = msgs[-1].content
                if "Builder" in sys_txt:
                    counts["builder"] += 1
                    if counts["builder"] == 1:
                        return ModelResponse(
                            content="Reading calc.py",
                            tool_calls=[{
                                "id": "b0",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "calc.py"})},
                            }],
                        )
                    if counts["builder"] == 2:
                        return ModelResponse(
                            content="Running test",
                            tool_calls=[{
                                "id": "b1",
                                "type": "function",
                                "function": {"name": "run_shell", "arguments": json.dumps({"command": "python3 -m unittest test_calc.py"})},
                            }],
                        )
                    return ModelResponse(content=json.dumps({"final": "Tests failed in calc.py"}))
                if "Extract and format" in sys_txt:
                    return ModelResponse(content=user_txt)
                if "CLEAN ISOLATED CONTEXT" in sys_txt or kw.get("response_format"):
                    counts["inspector"] += 1
                    inspector_payloads.append(user_txt)
                    if "return a - b" in (root / "calc.py").read_text(encoding="utf-8") and '"exit_code": 0' in user_txt:
                        return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                    return ModelResponse(content=json.dumps({"passed": False, "defects": ["sub returns a + b instead of a - b"], "missing_sensor": ""}))
                if "Refiner" in sys_txt:
                    counts["refiner"] += 1
                    if counts["refiner"] == 1:
                        return ModelResponse(
                            content="Fixing calc.py",
                            tool_calls=[{
                                "id": "r1",
                                "type": "function",
                                "function": {"name": "write_file", "arguments": json.dumps({"path": "calc.py", "content": "def sub(a, b): return a - b\n"})},
                            }],
                        )
                    if counts["refiner"] == 2:
                        return ModelResponse(
                            content="Verifying fix",
                            tool_calls=[{
                                "id": "r2",
                                "type": "function",
                                "function": {"name": "run_shell", "arguments": json.dumps({"command": "python3 -m unittest test_calc.py"})},
                            }],
                        )
                    return ModelResponse(content=json.dumps({"final": "Fixed sub in calc.py and verified tests pass."}))
                return ModelResponse(content="ok")

            cfg = EngineConfig(
                backend=BackendConfig(supports_tools=True),
                tier_budgets={
                    0: {"max_llm_calls": 1, "max_wall_s": 90.0},
                    1: {"max_llm_calls": 8, "max_wall_s": 420.0},
                    2: {"max_llm_calls": 15, "max_wall_s": 900.0},
                },
            )
            adapter = MockModelAdapter(resp)
            p1 = asyncio.run(run_task("Fix sub in calc.py and run python3 -m unittest test_calc.py", root=root, adapter=adapter, config=cfg, tier_override=1))
            self.assertEqual(p1["status"], "paused")
            self.assertEqual(p1["pause"]["resume_node"], "Builder")

            # After Builder's shell fails, BlindInspector fails -> Refiner edits calc.py -> Refiner pauses for shell_approval!
            p2 = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root, adapter=adapter, config=cfg, approve=True))
            self.assertEqual(p2["status"], "paused")
            self.assertEqual(p2["pause"]["resume_node"], "Refiner")

            # Resuming Refiner executes run_shell (rc=0), routes re_inspect -> BlindInspector sees updated code + rc=0 -> checks_passed!
            final_out = asyncio.run(resume_task(p2["pause"]["pause_id"], root=root, adapter=adapter, config=cfg, approve=True))
            self.assertEqual(final_out["status"], "completed")
            self.assertEqual(final_out["verification_status"], "checks_passed")
            self.assertEqual(counts["inspector"], 2)
            self.assertIn("edited_file_contents", inspector_payloads[-1])
            self.assertIn("return a - b", inspector_payloads[-1])

    def test_refiner_edit_clears_stale_behavioral_checks_preventing_false_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slug.py").write_text("def slug(s): return s\n", encoding="utf-8")
            (root / "test_slug.py").write_text(
                "import unittest\nfrom slug import slug\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self): self.assertEqual(slug('a'), 'a')\n",
                encoding="utf-8",
            )
            b_calls = [0]
            r_calls = [0]

            def resp(msgs, kw):
                sys_txt = msgs[0].content
                user_txt = msgs[-1].content
                if "Builder" in sys_txt:
                    b_calls[0] += 1
                    if b_calls[0] == 1:
                        return ModelResponse(
                            content="Read",
                            tool_calls=[{
                                "id": "b0",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "slug.py"})},
                            }],
                        )
                    if b_calls[0] == 2:
                        return ModelResponse(
                            content="Test",
                            tool_calls=[{
                                "id": "b1",
                                "type": "function",
                                "function": {"name": "run_shell", "arguments": json.dumps({"command": "python3 -m unittest test_slug.py"})},
                            }],
                        )
                    return ModelResponse(content=json.dumps({"final": "Done"}))
                if "Extract and format" in sys_txt:
                    return ModelResponse(content=user_txt)
                if "CLEAN ISOLATED CONTEXT" in sys_txt or kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": False, "defects": ["Missing lowercase"], "missing_sensor": ""}))
                if "Refiner" in sys_txt:
                    r_calls[0] += 1
                    if r_calls[0] == 1:
                        # Edit WITHOUT re-running run_shell afterward!
                        return ModelResponse(
                            content="Edited",
                            tool_calls=[{
                                "id": "r1",
                                "type": "function",
                                "function": {"name": "write_file", "arguments": json.dumps({"path": "slug.py", "content": "def slug(s): return s.lower()\n"})},
                            }],
                        )
                    return ModelResponse(content=json.dumps({"final": "Updated without running tests."}))
                return ModelResponse(content="ok")

            cfg = EngineConfig(backend=BackendConfig(supports_tools=True))
            adapter = MockModelAdapter(resp)
            p1 = asyncio.run(run_task("Fix slug in slug.py and run python3 -m unittest test_slug.py", root=root, adapter=adapter, config=cfg, tier_override=1))
            self.assertEqual(p1["status"], "paused")
            out = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root, adapter=adapter, config=cfg, approve=True))
            # Stale Builder run_shell MUST NOT survive Refiner's edit -> fails closed as unverified!
            self.assertEqual(out["verification_status"], "unverified")
            self.assertIn("Syntax checked only; workspace test suite was not executed", out["defects"])

    def test_fuzzy_breaker_distinct_line_edits_and_refiner_usage_accounting(self) -> None:
        from advanced_analysis.reasoner.tool_dispatch import FuzzyCallBreaker

        brk = FuzzyCallBreaker()
        # 3 distinct hunks within lines 1..15 of the same small file must NOT trip
        for idx in range(3):
            self.assertFalse(
                brk.record_and_check(
                    "line_edit",
                    {
                        "path": "small.py",
                        "hunks": [{"start_line": 1, "end_line": 2, "target_block": f"x={idx}", "replacement": f"x={idx+1}"}],
                    },
                )
            )
        # 3 identical hunks within 4 calls MUST still trip
        same_args = {
            "path": "small.py",
            "hunks": [{"start_line": 1, "end_line": 2, "target_block": "x=0", "replacement": "x=9"}],
        }
        self.assertFalse(brk.record_and_check("line_edit", same_args))
        self.assertFalse(brk.record_and_check("line_edit", same_args))
        self.assertTrue(brk.record_and_check("line_edit", same_args))

        # Refiner _usage must be committed and billed accurately into BudgetTracker
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def f(): return 1\n", encoding="utf-8")
            ref_prompts = []

            def resp(msgs, kw):
                sys_txt = msgs[0].content
                user_txt = msgs[-1].content
                if "Builder" in sys_txt:
                    return ModelResponse(content=json.dumps({"final": "Left app.py unchanged"}))
                if "Extract and format" in sys_txt:
                    return ModelResponse(content=user_txt)
                if "CLEAN ISOLATED CONTEXT" in sys_txt or kw.get("response_format"):
                    if "return 2" in (root / "app.py").read_text(encoding="utf-8"):
                        return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                    return ModelResponse(content=json.dumps({"passed": False, "defects": ["Should return 2"], "missing_sensor": ""}))
                if "Refiner" in sys_txt:
                    ref_prompts.append(user_txt)
                    if len(ref_prompts) == 1:
                        return ModelResponse(
                            content="Editing app.py",
                            tool_calls=[{
                                "id": "r1",
                                "type": "function",
                                "function": {"name": "write_file", "arguments": json.dumps({"path": "app.py", "content": "def f(): return 2\n"})},
                            }],
                        )
                    return ModelResponse(content=json.dumps({"final": "Updated app.py"}))
                return ModelResponse(content="ok")

            out = asyncio.run(run_task("Change app.py to return 2", root=root, adapter=MockModelAdapter(resp), tier_override=1))
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["refiner"]["_usage"]["llm_calls"], 2)
            ref_records = [nr for nr in out["budget"]["node_records"] if nr.get("node") == "Refiner"]
            self.assertEqual(len(ref_records), 1)
            self.assertEqual(ref_records[0]["llm_calls"], 2)
            self.assertIn("PROBED FILES:", ref_prompts[0])
            self.assertIn("def f(): return 1", ref_prompts[0])

    def test_advisory_inspector_and_refiner_never_expose_tools(self) -> None:
        d1_t1_prompt = (
            "Explain how to implement a pure-stdlib Python HTTP 429 retry helper with exponential backoff "
            "and how to unit test it deterministically with a fake clock and sleep function."
        )
        seen_insp_sys: list[str] = []
        seen_ref_tools: list[object] = []
        insp_calls = [0]

        def resp(msgs, kw):
            sys_txt = msgs[0].content
            user_txt = msgs[-1].content
            if "Builder" in sys_txt:
                return ModelResponse(content="Draft explanation without fake clock details.")
            if "Extract and format" in sys_txt:
                return ModelResponse(content=user_txt)
            if "CLEAN ISOLATED CONTEXT" in sys_txt or kw.get("response_format"):
                insp_calls[0] += 1
                seen_insp_sys.append(sys_txt)
                if insp_calls[0] == 1:
                    return ModelResponse(content=json.dumps({"passed": False, "defects": ["Include fake clock example"], "missing_sensor": ""}))
                return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
            if "Refiner" in sys_txt:
                seen_ref_tools.append(kw.get("tools"))
                return ModelResponse(content="Use HTTP 429 Retry-After with exponential backoff and a fake clock + sleep.")
            return ModelResponse(content="ok")

        with tempfile.TemporaryDirectory() as tmp:
            out = asyncio.run(run_task(d1_t1_prompt, root=Path(tmp), adapter=MockModelAdapter(resp), tier_override=1))
        self.assertEqual(out["status"], "completed")
        self.assertEqual(out["verification_status"], "reviewed_only")
        self.assertIn("ADVISORY-ONLY TASK", seen_insp_sys[0])
        self.assertEqual(seen_ref_tools, [[]])
        self.assertIn("fake clock", out["answer"])


if __name__ == "__main__":
    unittest.main()
