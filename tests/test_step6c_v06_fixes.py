"""Step 6C Regression Suite: Consolidated v0.6 Fixes Across Engine, Tools, UI, and MCP."""

from __future__ import annotations

import asyncio
import io
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List

from advanced_analysis.config import DEFAULT_TIER_BUDGETS, BackendConfig, EngineConfig
from advanced_analysis.core import CancelToken, ProgressEvent
from advanced_analysis.llm import MockModelAdapter, ModelResponse
from advanced_analysis.mcp_server import McpStdioServer
from advanced_analysis.reasoner import resume_task, run_task
from advanced_analysis.reasoner.council import _extract_target_candidates
from advanced_analysis.reasoner.tool_dispatch import ToolSession, execute_tool
from advanced_analysis.server import ServerState
from advanced_analysis.tools.diagnostics import diagnostics
from advanced_analysis.tools.fs_tools import ReadTracker, line_edit, read_file, search_files, write_file


class TestStep6CV06Fixes(unittest.TestCase):
    def test_advisory_single_shot_skips_tool_loop_and_cutoff_stub_is_unverified(self) -> None:
        seen_temps: List[float] = []
        seen_tools: List[Any] = []
        seen_users: List[str] = []

        def adv_handler(msgs, kw):
            sys_txt = msgs[0].content
            user_txt = msgs[1].content if len(msgs) > 1 else ""
            if "Builder" in sys_txt:
                seen_temps.append(float(kw.get("temperature", -1.0)))
                seen_tools.append(kw.get("tools"))
                seen_users.append(user_txt)
                return ModelResponse(content="Day 1-5 Onboarding Plan: codebase walkthrough, tests, PR review.")
            if kw.get("response_format"):
                return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
            return ModelResponse(content="Looks complete.")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "secret.py").write_text("API_KEY = 'demo'\n", encoding="utf-8")
            out = asyncio.run(
                run_task(
                    "Write a 1-week onboarding plan for a new backend engineer",
                    root=root,
                    adapter=MockModelAdapter(adv_handler),
                    config=EngineConfig.for_profile("flagship"),
                    tier_override=1,
                )
            )
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["verification_status"], "reviewed_only")
            self.assertIn("Onboarding Plan", out["answer"])
            self.assertEqual(seen_tools, [[]])
            self.assertTrue(all("TOOL HISTORY" not in u for u in seen_users))
            self.assertEqual(out["builder_llm_calls"], 1)

            # Even if a rubber-stamping Inspector returns passed=True, cutoff stub MUST be unverified
            def stub_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    return ModelResponse(
                        content='{"final": "Stopped Builder turn to reserve 1 LLM call slot(s) for BlindInspector/Refiner."}'
                    )
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="Rubber stamped.")

            out_stub = asyncio.run(
                run_task(
                    "Write a 1-week onboarding plan for a new backend engineer",
                    root=root,
                    adapter=MockModelAdapter(stub_handler),
                    config=EngineConfig.for_profile("flagship"),
                    tier_override=1,
                )
            )
            self.assertEqual(out_stub["verification_status"], "unverified")
            self.assertTrue(out_stub["defects"])

    def test_tier1_cap_10_wall_420_and_low_temperature_builder(self) -> None:
        self.assertEqual(DEFAULT_TIER_BUDGETS[1]["max_llm_calls"], 10)
        self.assertEqual(DEFAULT_TIER_BUDGETS[1]["max_wall_s"], 420.0)

        builder_temps: List[float] = []
        step = {"n": 0}

        def multi_turn_handler(msgs, kw):
            sys_txt = msgs[0].content
            if "Builder" in sys_txt:
                builder_temps.append(float(kw.get("temperature", -1.0)))
                step["n"] += 1
                if step["n"] <= 7:
                    return ModelResponse(
                        content="Editing",
                        tool_calls=[
                            {
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "counter.py", "content": f"N = {step['n']}\n"}),
                                }
                            }
                        ],
                    )
                return ModelResponse(content='{"final": "Updated counter cleanly after 7 turns."}')
            if kw.get("response_format"):
                return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
            return ModelResponse(content="ok")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "counter.py").write_text("N = 0\n", encoding="utf-8")
            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=True), enable_two_stage_json=False)
            out = asyncio.run(
                run_task(
                    "Update counter.py step by step",
                    root=root,
                    adapter=MockModelAdapter(multi_turn_handler),
                    config=cfg,
                    tier_override=1,
                )
            )
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["verification_status"], "checks_passed")
            self.assertEqual(step["n"], 8)
            self.assertTrue(all(t <= 0.1 for t in builder_temps), f"Unexpected temps: {builder_temps}")

    def test_target_extraction_diag_baseline_fallback_and_search_filename_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models.py"
            models.write_text("class Order:\n    subtotal: float = 0.0\n", encoding="utf-8")
            cands = _extract_target_candidates(
                "Add discount in models.py, update order.subtotal and order.discount, and create agg.py",
                {},
                root,
            )
            self.assertIn("models.py", cands)
            self.assertIn("agg.py", cands)
            self.assertNotIn("order.subtotal", cands)
            self.assertNotIn("order.discount", cands)

            # search_files filename fallback returns matching_paths when content matches == 0
            sr = asyncio.run(search_files(root, "models.py"))
            self.assertTrue(sr.ok)
            self.assertEqual(sr.data["matches"], [])
            self.assertEqual(sr.data["matching_paths"], ["models.py"])
            self.assertIn("read_file", sr.data["hint"])

            # execute_tool("diagnostics") falls back cleanly when passed content_hash instead of baseline_id
            session = ToolSession(root=root)
            r_read, _ = asyncio.run(execute_tool("read_file", {"path": "models.py"}, session))
            self.assertTrue(r_read.ok)
            c_hash = r_read.data["content_hash"]
            r_write, _ = asyncio.run(
                execute_tool(
                    "write_file",
                    {"path": "models.py", "content": "class Order:\n    subtotal: float = 1.0\n"},
                    session,
                )
            )
            self.assertTrue(r_write.ok)
            r_diag, _ = asyncio.run(
                execute_tool("diagnostics", {"path": "models.py", "baseline_id": c_hash}, session)
            )
            self.assertTrue(r_diag.ok, r_diag.error)
            self.assertIn("baseline_note", r_diag.data)
            self.assertEqual(r_diag.data["baseline_id"], session.edited_baselines["models.py"])

    def test_read_file_prefixes_line_edit_fallback_ambiguity_and_rich_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "sample.py"
            target.write_text(
                "def alpha():\n    return 1\n\ndef divide_sum(nums):\n    total = sum(nums)\n    return total / len(nums) - 1\n",
                encoding="utf-8",
            )
            tracker = ReadTracker()
            r = asyncio.run(read_file(root, "sample.py", start_line=4, end_line=6, tracker=tracker))
            self.assertTrue(r.ok)
            self.assertEqual(
                r.data["content"],
                "L4: def divide_sum(nums):\nL5:     total = sum(nums)\nL6:     return total / len(nums) - 1",
            )

            # Offset by 2 lines + trimmed indentation succeeds when unique within +/-5 lines
            e_ok = asyncio.run(
                line_edit(
                    root,
                    "sample.py",
                    [
                        {
                            "start_line": 2,
                            "end_line": 3,
                            "target_block": "def divide_sum(nums):\n  total = sum(nums)\nreturn total / len(nums) - 1",
                            "replacement": "def divide_sum(nums):\n    return sum(nums) / len(nums) if nums else 0.0",
                        }
                    ],
                    expected_hash=r.data["content_hash"],
                    tracker=tracker,
                )
            )
            self.assertTrue(e_ok.ok, e_ok.error)
            self.assertIn("if nums else 0.0", target.read_text(encoding="utf-8"))

            # Fail closed on >1 matching duplicate blocks within +/-5 lines
            dup = root / "dup.py"
            dup.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
            r_dup = asyncio.run(read_file(root, "dup.py", tracker=tracker))
            e_amb = asyncio.run(
                line_edit(
                    root,
                    "dup.py",
                    [{"start_line": 2, "end_line": 2, "target_block": "x = 1", "replacement": "x = 9"}],
                    expected_hash=r_dup.data["content_hash"],
                    tracker=tracker,
                )
            )
            self.assertFalse(e_amb.ok)
            self.assertIn("ambiguous", e_amb.error.lower())
            self.assertIn("attempted=", e_amb.error)
            self.assertIn("actual_at_lines=", e_amb.error)
            self.assertIn("Re-read the file", e_amb.error)

    def test_ui_pause_cancel_telemetry_and_mcp_root_hint(self) -> None:
        # 1. Static & JS diagnostics check on updated web/index.html
        repo_root = Path(__file__).resolve().parent.parent
        html_path = repo_root / "advanced_analysis" / "web" / "index.html"
        html_txt = html_path.read_text(encoding="utf-8")
        self.assertIn('id="sgPauseId"', html_txt)
        self.assertIn('"run: paused"', html_txt)
        self.assertIn('stealthOutput.textContent = "Running..."', html_txt)
        self.assertIsNone(re.search(r"""\sstyle\s*=\s*['"]""", html_txt))
        self.assertIsNone(re.search(r"""\son[a-z]+\s*=\s*['"]""", html_txt))
        diag = asyncio.run(diagnostics(repo_root, "advanced_analysis/web/index.html"))
        self.assertTrue(diag.ok, diag.data)

        # 2. SSE abort remaining calls must not double-count flushed in-flight calls, and pause/resume carries run_shell telemetry
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("VAL = 1\n", encoding="utf-8")
            (root / "test_app.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )

            # Part A: SSE abort counter after FrameAuditor 2 calls
            tok = CancelToken()
            events: List[ProgressEvent] = []
            fa_calls = {"n": 0}

            def fa_cancel_resp(msgs, kw):
                fa_calls["n"] += 1
                if fa_calls["n"] == 2:
                    tok.cancel("user_cancelled")
                return ModelResponse(content="checking", usage={"prompt_tokens": 50, "completion_tokens": 10})

            cfg_t2 = EngineConfig(heavy=True, backend=BackendConfig(model="Qwen3.5-9B", supports_tools=False))
            out_cancel = asyncio.run(
                run_task(
                    "Design architecture tradeoff for app.py",
                    root=root,
                    adapter=MockModelAdapter(fa_cancel_resp),
                    config=cfg_t2,
                    tier_override=2,
                    on_event=events.append,
                    cancel_token=tok,
                )
            )
            self.assertEqual(out_cancel["status"], "interrupted")
            abort_evs = [e for e in events if e.event_type == "abort"]
            self.assertEqual(len(abort_evs), 1)
            self.assertEqual(out_cancel["budget"]["llm_calls"], 2)
            self.assertEqual(abort_evs[0].budget_remaining_calls, 15 - 2)

            # Part B: shell_approval CWD, MCP --root hint, and post-resume run_shell telemetry in BlindInspector
            inspector_telemetry: List[str] = []

            def sh_handler(msgs, kw):
                sys_txt = msgs[0].content
                user_txt = msgs[1].content if len(msgs) > 1 else ""
                if "Builder" in sys_txt:
                    if "[Turn 1] run_shell" in user_txt or "Ran 1 test" in user_txt or "TOOL RESULT" in user_txt:
                        return ModelResponse(content='{"final": "Ran unittest cleanly."}')
                    return ModelResponse(content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -m unittest test_app.py"}}))
                if "CLEAN ISOLATED CONTEXT" in sys_txt or ("passed" in user_txt and kw.get("response_format")):
                    inspector_telemetry.append(user_txt)
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="Looks verified.")

            cfg_t1 = EngineConfig(
                profile="flagship",
                backend=BackendConfig(supports_tools=False),
                enable_two_stage_json=False,
            )
            pause_out = asyncio.run(
                run_task(
                    "Run python3 -m unittest test_app.py via run_shell",
                    root=root,
                    adapter=MockModelAdapter(sh_handler),
                    config=cfg_t1,
                    tier_override=1,
                )
            )
            self.assertEqual(pause_out["status"], "paused")
            self.assertEqual(pause_out["run_status"], "paused")
            self.assertEqual(pause_out["pause"]["approval_details"].get("cwd"), str(root.resolve()))
            pid = pause_out["pause"]["pause_id"]

            # MCP refusal includes --root <workspace>
            state = ServerState(workspace_root=root, config=cfg_t1, adapter_factory=lambda _c: MockModelAdapter(sh_handler))
            mcp = McpStdioServer(state, err_stream=io.StringIO())
            try:
                mcp_resp = mcp.handle_line(
                    json.dumps(
                        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "aa_resume", "arguments": {"pause_id": pid, "approve": True}}}
                    )
                )
                assert mcp_resp is not None
                err_payload = json.loads(mcp_resp["result"]["content"][0]["text"])
                self.assertEqual(err_payload["error"], "mcp_shell_approval_forbidden")
                self.assertIn(f"--root {root.resolve()}", err_payload["message"])
            finally:
                state.initiate_shutdown(1.0)

            res_out = asyncio.run(
                resume_task(
                    pid,
                    root=root,
                    adapter=MockModelAdapter(sh_handler),
                    config=cfg_t1,
                    approve=True,
                )
            )
            self.assertEqual(res_out["status"], "completed")
            self.assertEqual(res_out["verification_status"], "checks_passed")
            self.assertTrue(inspector_telemetry)
            self.assertIn("shell_executions", inspector_telemetry[0])
            self.assertIn("behavioral_checks", inspector_telemetry[0])

    def test_syntax_only_fails_closed_when_workspace_test_suite_not_executed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "plainbuggy.py").write_text("def divide_sum(nums):\n    return sum(nums) / len(nums) - 1\n", encoding="utf-8")
            (root / "test_plainbuggy.py").write_text(
                "import unittest\nfrom plainbuggy import divide_sum\n"
                "class T(unittest.TestCase):\n"
                "    def test_avg(self): self.assertEqual(divide_sum([2, 4, 6]), 4.0)\n",
                encoding="utf-8",
            )
            b_step = {"n": 0}

            def syntax_only_resp(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    b_step["n"] += 1
                    if b_step["n"] == 1:
                        return ModelResponse(
                            content=json.dumps(
                                {
                                    "tool": "write_file",
                                    "args": {
                                        "path": "plainbuggy.py",
                                        "content": "def divide_sum(nums):\n    return (sum(nums) / len(nums)) - 1 if nums else 0.0\n",
                                    },
                                }
                            )
                        )
                    return ModelResponse(content='{"final": "Edited plainbuggy.py."}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=False), enable_two_stage_json=False)
            out = asyncio.run(
                run_task(
                    "Fix divide_sum in plainbuggy.py so empty lists return 0.0 and remove the stray - 1 bug, then verify by running python3 -m unittest test_plainbuggy.py.",
                    root=root,
                    adapter=MockModelAdapter(syntax_only_resp),
                    config=cfg,
                    tier_override=1,
                )
            )
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["verification_status"], "unverified")
            self.assertNotEqual(out["verification_status"], "checks_passed")
            self.assertTrue(any("Syntax checked only; workspace test suite was not executed" in d for d in out["defects"]))

    def test_explicit_multi_file_targets_require_all_files_changed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models.py").write_text("from dataclasses import dataclass\n@dataclass\nclass Order:\n    subtotal: float\n", encoding="utf-8")
            (root / "service.py").write_text("from models import Order\ndef final_total(o: Order): return o.subtotal\n", encoding="utf-8")
            (root / "test_service.py").write_text(
                "import unittest\nfrom models import Order\nfrom service import final_total\n"
                "class T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(final_total(Order(100.0)), 100.0)\n",
                encoding="utf-8",
            )
            b_step = {"n": 0}

            def partial_resp(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    b_step["n"] += 1
                    if b_step["n"] == 1:
                        return ModelResponse(
                            content=json.dumps(
                                {
                                    "tool": "write_file",
                                    "args": {
                                        "path": "models.py",
                                        "content": "from dataclasses import dataclass\n@dataclass\nclass Order:\n    subtotal: float\n    discount: float = 0.0\n",
                                    },
                                }
                            )
                        )
                    if b_step["n"] == 2:
                        return ModelResponse(
                            content=json.dumps(
                                {
                                    "tool": "write_file",
                                    "args": {
                                        "path": "service.py",
                                        "content": "from models import Order\ndef final_total(o: Order): return max(0.0, o.subtotal - o.discount)\n",
                                    },
                                }
                            )
                        )
                    if b_step["n"] == 3:
                        return ModelResponse(
                            content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -m unittest test_service.py"}})
                        )
                    return ModelResponse(content='{"final": "Updated models and service and ran tests."}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=False), enable_two_stage_json=False)
            p1 = asyncio.run(
                run_task(
                    "Add discount: float = 0.0 in models.py, update final_total in service.py, update test_service.py to test discount, and run python3 -m unittest test_service.py.",
                    root=root,
                    adapter=MockModelAdapter(partial_resp),
                    config=cfg,
                    tier_override=1,
                )
            )
            self.assertEqual(p1["status"], "paused")
            out = asyncio.run(
                resume_task(p1["pause"]["pause_id"], root=root, adapter=MockModelAdapter(partial_resp), config=cfg, approve=True)
            )
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["verification_status"], "unverified")
            self.assertTrue(any("test_service.py" in d for d in out["defects"]))

            # Contrast: run-only unittest reference (not a requested mutation target) succeeds cleanly
            (root / "plainbuggy.py").write_text("def divide_sum(nums): return sum(nums) / len(nums) - 1\n", encoding="utf-8")
            (root / "test_plainbuggy.py").write_text(
                "import unittest\nfrom plainbuggy import divide_sum\n"
                "class TP(unittest.TestCase):\n    def test_ok(self): self.assertEqual(divide_sum([2, 4, 6]), 4.0)\n",
                encoding="utf-8",
            )
            step2 = {"n": 0}

            def one_target_resp(msgs, kw):
                if "Builder" in msgs[0].content:
                    step2["n"] += 1
                    if step2["n"] == 1:
                        return ModelResponse(
                            content=json.dumps(
                                {
                                    "tool": "write_file",
                                    "args": {"path": "plainbuggy.py", "content": "def divide_sum(nums): return sum(nums) / len(nums) if nums else 0.0\n"},
                                }
                            )
                        )
                    if step2["n"] == 2:
                        return ModelResponse(
                            content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -m unittest test_plainbuggy.py"}})
                        )
                    return ModelResponse(content='{"final": "Fixed plainbuggy.py and verified tests pass."}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            p_one = asyncio.run(
                run_task(
                    "Fix divide_sum in plainbuggy.py, then verify by running python3 -m unittest test_plainbuggy.py.",
                    root=root,
                    adapter=MockModelAdapter(one_target_resp),
                    config=cfg,
                    tier_override=1,
                )
            )
            self.assertEqual(p_one["status"], "paused")
            res_one = asyncio.run(
                resume_task(p_one["pause"]["pause_id"], root=root, adapter=MockModelAdapter(one_target_resp), config=cfg, approve=True)
            )
            self.assertEqual(res_one["verification_status"], "checks_passed")

    def test_consecutive_shell_approval_resumes_never_raise_mappingproxy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "t1.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )
            turn = {"n": 0}

            def two_pause_resp(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    turn["n"] += 1
                    if turn["n"] == 1:
                        return ModelResponse(content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -m unittest t1.py"}}))
                    if turn["n"] == 2:
                        return ModelResponse(content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -c 'print(42)'"}}))
                    return ModelResponse(content='{"final": "Executed both shell checks cleanly."}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="Verified.")

            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=False), enable_two_stage_json=False)
            out1 = asyncio.run(run_task("Run python3 -m unittest t1.py and python3 -c 'print(42)'", root=root, adapter=MockModelAdapter(two_pause_resp), config=cfg, tier_override=1))
            self.assertEqual(out1["status"], "paused")
            pid1 = out1["pause"]["pause_id"]

            out2 = asyncio.run(resume_task(pid1, root=root, adapter=MockModelAdapter(two_pause_resp), config=cfg, approve=True))
            self.assertEqual(out2["status"], "paused")
            pid2 = out2["pause"]["pause_id"]

            out3 = asyncio.run(resume_task(pid2, root=root, adapter=MockModelAdapter(two_pause_resp), config=cfg, approve=True))
            self.assertEqual(out3["status"], "completed")
            self.assertEqual(out3["verification_status"], "checks_passed")
            self.assertGreaterEqual(len(out3["budget"]["node_records"]), 3)
