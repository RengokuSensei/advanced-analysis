"""Step 5 unit tests for ProgressEvent, CLI HITL/stealth/receipt, fast_backend fallback, and Termux parity."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from advanced_analysis.cli import (
    EXIT_PAUSED,
    EXIT_SUCCESS,
    execute_cli_resume,
    execute_cli_run,
    format_stealth_output,
    main as cli_main,
    render_engine_receipt,
    sanitize_terminal_text,
)
from advanced_analysis.config import BackendConfig, EngineConfig, PlatformInfo, resolve_temp_dir
from advanced_analysis.core import PROGRESS_EVENT_TYPES, ProgressEvent, RuntimeContext, SharedStore, StepTicker
from advanced_analysis.llm import ChatMessage, MockModelAdapter, ModelResponse
from advanced_analysis.reasoner import BlindInspectorNode, FrameAuditorNode, run_task


def _ns(**kwargs) -> argparse.Namespace:
    defaults = {
        "root": ".",
        "profile": "flagship",
        "tier": "1",
        "url": "",
        "model": "",
        "fast_url": "",
        "fast_model": "",
        "max_concurrent_llm": 0,
        "frontier": False,
        "non_interactive": False,
        "receipt": False,
        "json": False,
        "quiet": True,
        "approve": False,
        "answer": "",
        "force": False,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


class TestStep5TighteningAndEvents(unittest.TestCase):
    def test_boundary_statement_empty_when_uncontested(self) -> None:
        def uncontested_phi(msgs, kw):
            sys_txt = msgs[0].content
            if "Domain-Calibrated Phi Compiler" in sys_txt:
                return ModelResponse(content="Uncontested bugfix.")
            return ModelResponse(content=json.dumps({
                "domain": "code",
                "decision_rule": "Pass unittest.",
                "boundary_statement": "Hallucinated boundary that must be stripped",
                "kill_gates": [{"name": "unit", "check_type": "executable", "command": "python3 -m unittest", "description": "run tests"}],
                "domain_levers": [
                    {"name": "correctness", "weight": 0.5, "high_anchor": "all pass", "low_anchor": "fails"},
                    {"name": "diff_scope", "weight": 0.3, "high_anchor": "minimal", "low_anchor": "bloated"},
                    {"name": "readability", "weight": 0.2, "high_anchor": "clean", "low_anchor": "noisy"},
                ],
                "anti_patterns": [{"name": "dead_code", "penalty": 0.5, "description": "unused"}],
            }))

        aud = FrameAuditorNode(RuntimeContext(adapter=MockModelAdapter(uncontested_phi)), EngineConfig())
        phi, _ = asyncio.run(aud._compile_phi("Fix discount.py", "", "code", []))
        self.assertEqual(phi.boundary_statement, "")

    def test_tier1_fast_fail_closed_on_failing_unittest(self) -> None:
        clean_diags = {"calc.py": {"total_diagnostics": 0, "diff": {"counts": {"new": 0}}}}
        calls = 0

        def resp_fn(m, kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(content="Diagnostics clean, unittest exited 1.", usage={"prompt_tokens": 12, "completion_tokens": 9})
            return ModelResponse(content='{"passed": false, "defects": ["unittest failed"], "missing_sensor": ""}', usage={"prompt_tokens": 14, "completion_tokens": 6})

        insp = BlindInspectorNode(RuntimeContext(adapter=MockModelAdapter(resp_fn)), EngineConfig())
        store = SharedStore({
            "builder": {
                "requirements": "Fix calc.py",
                "kill_gates": ["unittest"],
                "artifact": "Done",
                "telemetry": "exit_code=1",
                "per_file_diagnostics": clean_diags,
                "behavioral_checks": [{"command": "python3 -m unittest", "exit_code": 1, "ok": False}],
                "tier": 1,
            }
        })
        prep = asyncio.run(insp.prep(insp.make_view(store)))
        res = asyncio.run(insp.exec(prep))
        self.assertEqual(res["inspector_mode"], "tier2_full")
        self.assertFalse(res["passed"])
        self.assertEqual(calls, 2)

    def test_progress_event_stream_order_budget_countdown_and_ticker_coalesce(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            mono_t = [50.0]
            step = 0

            def responder(msgs, kw):
                nonlocal step
                mono_t[0] += 2.0
                sys_txt = msgs[0].content
                if "You are Builder" in sys_txt:
                    step += 1
                    if step == 1:
                        return ModelResponse(
                            content="Read file",
                            tool_calls=[{"function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}}],
                            usage={"prompt_tokens": 20, "completion_tokens": 10},
                        )
                    return ModelResponse(content="Done.", usage={"prompt_tokens": 25, "completion_tokens": 8})
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Verified.", usage={"prompt_tokens": 10, "completion_tokens": 5})
                return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}', usage={"prompt_tokens": 10, "completion_tokens": 5})

            events: list[ProgressEvent] = []
            err_buf = io.StringIO()
            ticker = StepTicker(stream=err_buf, enabled=True)

            def handle(ev: ProgressEvent) -> None:
                events.append(ev)
                ticker.handle(ev)
                # Ensure every event is valid JSON and in taxonomy
                self.assertIn(ev.event_type, PROGRESS_EVENT_TYPES)
                json.loads(ev.to_json())

            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=True))
            out = asyncio.run(run_task(
                "Inspect a.py",
                root=root,
                adapter=MockModelAdapter(responder),
                config=cfg,
                tier_override=1,
                time_fn=lambda: mono_t[0],
                on_event=handle,
            ))
            self.assertEqual(out["status"], "completed")
            types = [e.event_type for e in events]
            self.assertIn("enter", types)
            self.assertIn("llm_call", types)
            self.assertIn("llm_result", types)
            self.assertIn("tool_call", types)
            self.assertIn("tool_result", types)
            self.assertIn("verify", types)
            self.assertIn("exit", types)
            # Budget remaining_s monotonically non-increasing
            rems = [e.budget_remaining_s for e in events]
            self.assertEqual(rems, sorted(rems, reverse=True))
            self.assertLess(rems[-1], rems[0])
            # Coalesced ticker line combines tool_call + tool_result in one line
            self.assertTrue(any("read_file" in ln and "->" in ln for ln in ticker.lines))


class TestStep5CliReceiptAndEdge(unittest.TestCase):
    def test_noninteractive_exit_75_status_and_ansi_sanitized_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("v = 1\n", encoding="utf-8")
            evil_cmd = "python3 -c \"print('\x1b[31mINJECTED\x1b[0m')\""
            phase = {"mode": "pause"}

            def responder(msgs, kw):
                sys_txt = msgs[0].content
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Ok.")
                if "Extract and format" in sys_txt:
                    return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}')
                if phase["mode"] == "pause":
                    return ModelResponse(
                        content="Run python",
                        tool_calls=[{"function": {"name": "run_shell", "arguments": json.dumps({"command": evil_cmd})}}],
                    )
                if not any("Turn 1" in m.content for m in msgs):
                    return ModelResponse(
                        content="Run approved python",
                        tool_calls=[{"function": {"name": "run_shell", "arguments": json.dumps({"command": evil_cmd})}}],
                    )
                return ModelResponse(content="Fixed and verified.")

            adapter = MockModelAdapter(responder)
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf), contextlib.redirect_stdout(out_buf):
                rc = execute_cli_run(
                    _ns(task="Check app.py", root=str(root), non_interactive=True, quiet=True),
                    adapter=adapter,
                )
            self.assertEqual(rc, EXIT_PAUSED)
            self.assertIn("PAUSED: kind=shell_approval, pause_id=", err_buf.getvalue())
            self.assertIn("resume ", err_buf.getvalue())

            # aa status --last-pause --id-only returns the exact unresolved pause ID
            stat_out = io.StringIO()
            with contextlib.redirect_stdout(stat_out):
                rc_stat = cli_main(["status", "--root", str(root), "--last-pause", "--id-only"])
            self.assertEqual(rc_stat, EXIT_SUCCESS)
            pause_id = stat_out.getvalue().strip()
            self.assertTrue(pause_id.startswith("pause_"))

            # ANSI sanitization unit verification & inline TTY prompt showing Digest + sanitized cmd
            san = sanitize_terminal_text(evil_cmd)
            self.assertNotIn("\x1b", san)
            self.assertIn("\\x1b", san)

            # Inline resume prompt (tty=True) displays Digest, sanitized command, then completes & prints receipt
            phase["mode"] = "resume"
            # Trigger pause again via run + inline approval inside one TTY session
            phase["mode"] = "pause"
            tty_err = io.StringIO()
            tty_out = io.StringIO()

            def fake_input(prompt_txt: str) -> str:
                phase["mode"] = "resume"
                return "y"

            with contextlib.redirect_stderr(tty_err), contextlib.redirect_stdout(tty_out):
                rc2 = execute_cli_run(
                    _ns(task="Check app.py", root=str(root), non_interactive=False, receipt=True, quiet=True),
                    adapter=adapter,
                    input_fn=fake_input,
                    is_tty=True,
                )
            self.assertEqual(rc2, EXIT_SUCCESS)
            self.assertNotIn("\x1b", tty_err.getvalue())
            self.assertIn("\\x1b", tty_err.getvalue())
            self.assertIn("Digest  : sha256:", tty_err.getvalue())
            self.assertIn("CWD     :", tty_err.getvalue())
            stdout_txt = tty_out.getvalue()
            self.assertIn("Fixed and verified.", stdout_txt)
            # Stealth omits Boundary when empty, while receipt preserves ordered sections
            self.assertNotIn("Boundary: Fixed", stdout_txt)
            expected_sections = [
                "=== ENGINE RECEIPT ===",
                "Mode / Frames",
                "Auditor Ruling",
                "Confidence",
                "PhiSpec",
                "SelectionRecord",
                "Per-Node Metrics:",
                "Timing",
                "Assumptions/Unv",
            ]
            last_idx = -1
            for sec in expected_sections:
                idx = stdout_txt.find(sec)
                self.assertGreater(idx, last_idx, f"Missing or out-of-order receipt section: {sec}")
                last_idx = idx

            # aa status lists last runs cleanly
            tbl_out = io.StringIO()
            with contextlib.redirect_stdout(tbl_out):
                rc_tbl = cli_main(["status", "--root", str(root)])
            self.assertEqual(rc_tbl, EXIT_SUCCESS)
            self.assertIn("TX_ID", tbl_out.getvalue())
            self.assertIn("completed", tbl_out.getvalue())

    def test_stealth_boundary_and_receipt_helpers(self) -> None:
        out_nobnd = {"answer": "42", "boundary_statement": "", "status": "completed"}
        self.assertEqual(format_stealth_output(out_nobnd), "42")
        out_bnd = {
            "answer": "Cut sheet ready.",
            "boundary_statement": "Holds under Social Retention; if you meant Cinematic Tension, rapid cuts break emotional build.",
            "status": "completed",
        }
        stealth = format_stealth_output(out_bnd)
        self.assertIn("Cut sheet ready.", stealth)
        self.assertIn("Boundary: Holds under Social Retention", stealth)
        receipt = render_engine_receipt(out_bnd, model="Qwen3.5-9B")
        self.assertIn("Qwen3.5-9B", receipt)

    def test_fast_backend_none_default_and_probe_fallback(self) -> None:
        cfg_default = EngineConfig.for_profile("flagship")
        self.assertIsNone(cfg_default.backend.fast_base_url)
        self.assertIsNone(cfg_default.backend.fast_model)
        edge_cfg = EngineConfig.for_profile("edge_android")
        self.assertIsNone(edge_cfg.backend.fast_base_url)
        self.assertIsNone(edge_cfg.backend.fast_model)

        # Configure unreachable fast_base_url -> 2s probe fails -> falls back cleanly with ProgressEvent
        seen_models: list[str] = []

        def primary_resp(msgs, kw):
            seen_models.append(str(kw.get("model")))
            return ModelResponse(content="41.67 m/s", usage={"prompt_tokens": 10, "completion_tokens": 5})

        cfg_fb = EngineConfig(
            profile="flagship",
            backend=BackendConfig(
                model="Qwen3.5-9B",
                fast_base_url="http://127.0.0.1:59999/v1",
                fast_model="Jan-v3.5-4B",
            ),
        )
        events: list[ProgressEvent] = []
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("advanced_analysis.reasoner.council.probe_endpoint", return_value={"ok": False, "url": "http://127.0.0.1:59999/v1/models", "models": [], "error": "refused"}) as m_probe:
                out = asyncio.run(run_task(
                    "Convert 150 km/h to m/s",
                    root=Path(tmp),
                    adapter=MockModelAdapter(primary_resp),
                    config=cfg_fb,
                    tier_override=0,
                    on_event=events.append,
                ))
        m_probe.assert_called_once()
        self.assertEqual(out["status"], "completed")
        self.assertEqual(seen_models, ["Qwen3.5-9B"])
        self.assertTrue(any("falling back to primary Qwen3.5-9B" in e.detail for e in events))

    def test_termux_prefix_tmpdir_detection_without_hardcoded_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as fake_prefix:
            termux_tmp = Path(fake_prefix) / "tmp"
            termux_tmp.mkdir(parents=True, exist_ok=True)
            with mock.patch.dict(os.environ, {"TERMUX_VERSION": "0.118.0", "PREFIX": fake_prefix}, clear=False):
                env_no_tmpdir = {k: v for k, v in os.environ.items() if k != "TMPDIR"}
                with mock.patch.dict(os.environ, env_no_tmpdir, clear=True):
                    resolved = resolve_temp_dir()
                    self.assertEqual(resolved, str(termux_tmp))
                    info = PlatformInfo.detect()
                    self.assertTrue(info.is_termux_android)
                    self.assertEqual(info.tmp_dir, str(termux_tmp))


class TestStep55EfficiencyAndReserve(unittest.TestCase):
    def test_model_default_split_and_heavy_cli_flag(self) -> None:
        from advanced_analysis.cli import _cfg_from_args

        cfg_default = BackendConfig()
        self.assertEqual(cfg_default.model, "Jan-v3.5-4B")
        self.assertEqual(cfg_default.heavy_model, "Qwen3.5-9B")
        self.assertFalse(EngineConfig().builder_enable_thinking)

        cfg_norm = _cfg_from_args(_ns())
        self.assertEqual(cfg_norm.backend.model, "Jan-v3.5-4B")

        cfg_heavy = _cfg_from_args(_ns(heavy=True))
        self.assertTrue(cfg_heavy.heavy)
        self.assertEqual(cfg_heavy.backend.model, "Qwen3.5-9B")

    def test_tier1_and_tier2_reserve_slot_cutoffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")

            # Tier 1: max_llm_calls=3 -> Builder runs 2 calls, stops when remaining==1, BlindInspector runs cleanly
            b_turns = 0

            def tier1_resp(msgs, kw):
                nonlocal b_turns
                sys_txt = msgs[0].content
                if "You are Builder" in sys_txt:
                    self.assertIs(kw.get("enable_thinking"), False)
                    b_turns += 1
                    return ModelResponse(
                        content="Read again",
                        tool_calls=[{"function": {"name": "write_file", "arguments": json.dumps({"path": "a.py", "content": f"x = {b_turns}\n"})}}],
                        usage={"prompt_tokens": 10, "completion_tokens": 5},
                    )
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Ok", usage={"prompt_tokens": 5, "completion_tokens": 5})
                return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}', usage={"prompt_tokens": 5, "completion_tokens": 5})

            cfg1 = EngineConfig(
                profile="flagship",
                backend=BackendConfig(supports_tools=True),
                tier_budgets={1: {"max_llm_calls": 3, "max_wall_s": 540.0}},
            )
            out1 = asyncio.run(run_task("Fix a.py", root=root, adapter=MockModelAdapter(tier1_resp), config=cfg1, tier_override=1))
            self.assertEqual(b_turns, 2)
            self.assertIn("inspector", out1)
            self.assertTrue(out1["inspector"]["passed"])
            self.assertEqual(out1["builder_llm_calls"], 2)
            self.assertEqual(out1["builder_edit_count"], 2)
            self.assertEqual(out1["builder_llm_calls_per_edit"], 1.0)

            # Tier 2: max_llm_calls=7 (FrameAuditor=4, Builder gets 1 turn before remaining<=2, reserves 2 for Inspector/Refiner)
            t2_b_turns = 0

            def tier2_resp(msgs, kw):
                nonlocal t2_b_turns
                sys_txt = msgs[0].content
                user_txt = msgs[-1].content
                if "Frame Flip Detector" in sys_txt:
                    return ModelResponse(content="Uncontested", usage={"prompt_tokens": 5, "completion_tokens": 5})
                if "packets" in user_txt and "Extract and format" in sys_txt:
                    return ModelResponse(content='{"flip": false, "expensive_irreversible": false, "domain": "code", "question": "", "packets": []}', usage={"prompt_tokens": 5, "completion_tokens": 5})
                if "Domain-Calibrated Phi" in sys_txt:
                    return ModelResponse(content="Phi", usage={"prompt_tokens": 5, "completion_tokens": 5})
                if "kill_gates" in user_txt and "Extract and format" in sys_txt:
                    return ModelResponse(content=json.dumps({
                        "domain": "code", "decision_rule": "rule", "boundary_statement": "",
                        "kill_gates": [{"name": "ok", "check_type": "qualitative", "command": "", "description": "ok"}],
                        "domain_levers": [
                            {"name": "correctness", "weight": 0.5, "high_anchor": "pass", "low_anchor": "fail"},
                            {"name": "diff_size", "weight": 0.3, "high_anchor": "small", "low_anchor": "large"},
                            {"name": "latency", "weight": 0.2, "high_anchor": "fast", "low_anchor": "slow"},
                        ],
                        "anti_patterns": [{"name": "bloat", "penalty": 0.4, "description": "bloat"}],
                    }), usage={"prompt_tokens": 5, "completion_tokens": 5})
                if "You are Builder" in sys_txt:
                    t2_b_turns += 1
                    return ModelResponse(
                        content="Working",
                        tool_calls=[{"function": {"name": "write_file", "arguments": json.dumps({"path": "a.py", "content": f"y = {t2_b_turns}\n"})}}],
                        usage={"prompt_tokens": 5, "completion_tokens": 5},
                    )
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Verified.", usage={"prompt_tokens": 5, "completion_tokens": 5})
                return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}', usage={"prompt_tokens": 5, "completion_tokens": 5})

            cfg2 = EngineConfig(
                profile="flagship",
                backend=BackendConfig(supports_tools=True),
                tier_budgets={2: {"max_llm_calls": 7, "max_wall_s": 900.0}},
            )
            out2 = asyncio.run(run_task("Fix a.py", root=root, adapter=MockModelAdapter(tier2_resp), config=cfg2, tier_override=2))
            self.assertEqual(t2_b_turns, 1)
            self.assertTrue(out2["inspector"]["passed"])

    def test_fuzzy_breaker_disjoint_slices_and_timeout_flushes_inflight_calls(self) -> None:
        from advanced_analysis.reasoner.tool_dispatch import FuzzyCallBreaker

        brk = FuzzyCallBreaker()
        self.assertFalse(brk.record_and_check("read_file", {"path": "big.py", "start_line": 1, "end_line": 10}))
        self.assertFalse(brk.record_and_check("read_file", {"path": "big.py", "start_line": 11, "end_line": 20}))
        self.assertFalse(brk.record_and_check("read_file", {"path": "big.py", "start_line": 21, "end_line": 30}))
        brk.clear_all_reads()
        self.assertFalse(brk.record_and_check("read_file", {"path": "big.py", "start_line": 1, "end_line": 10}))

        # Timeout mid-Builder flushes completed in-flight LLM calls with status='timeout' and elapsed_at_kill
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            step = 0

            async def slow_step(*a, **kw):
                await asyncio.sleep(0.25)
                return ModelResponse(content="too late")

            class SlowOnSecondAdapter(MockModelAdapter):
                async def acomplete(self, messages, **kwargs):
                    nonlocal step
                    step += 1
                    if step == 1:
                        return ModelResponse(
                            content="Edit",
                            tool_calls=[{"function": {"name": "write_file", "arguments": json.dumps({"path": "a.py", "content": "x = 2\n"})}}],
                            usage={"prompt_tokens": 111, "completion_tokens": 22},
                        )
                    await asyncio.sleep(0.3)
                    return ModelResponse(content="never")

            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=True))
            from advanced_analysis.reasoner import council as council_mod

            orig_init = council_mod.BuilderNode.__init__

            def short_timeout_init(self_node, runtime, session, config):
                orig_init(self_node, runtime, session, config)
                self_node.timeout_s = 0.08

            with mock.patch.object(council_mod.BuilderNode, "__init__", short_timeout_init):
                out = asyncio.run(run_task("Fix a.py", root=root, adapter=SlowOnSecondAdapter(lambda m, kw: ModelResponse(content="")), config=cfg, tier_override=1))

            self.assertEqual(out["status"], "timeout")
            self.assertIn("elapsed_at_kill", out)
            self.assertGreater(out["budget"]["llm_calls"], 0)
            self.assertEqual(out["budget"]["tokens_in"], 111)
            self.assertEqual(out["budget"]["tokens_out"], 22)
            # Flushed into trace as well
            bldr_traces = [t for t in out["trace"] if t["node"] == "Builder"]
            self.assertTrue(bldr_traces)
            self.assertEqual(bldr_traces[0]["tokens_in"], 111)

    def test_resume_after_prior_edit_and_shell_pause_preserves_history(self) -> None:
        from advanced_analysis.reasoner import resume_task

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            step = 0

            def responder(msgs, kw):
                nonlocal step
                sys_txt = msgs[0].content
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Ok.", usage={"prompt_tokens": 5, "completion_tokens": 5})
                if "Extract and format" in sys_txt:
                    return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}', usage={"prompt_tokens": 5, "completion_tokens": 5})
                step += 1
                if step == 1:
                    return ModelResponse(
                        content="Edit app.py",
                        tool_calls=[{"function": {"name": "write_file", "arguments": json.dumps({"path": "app.py", "content": "x = 2\n"})}}],
                        usage={"prompt_tokens": 10, "completion_tokens": 5},
                    )
                if step == 2:
                    return ModelResponse(
                        content="Run python test",
                        tool_calls=[{"function": {"name": "run_shell", "arguments": json.dumps({"command": "python3 -c \"print('OK')\""})}}],
                        usage={"prompt_tokens": 10, "completion_tokens": 5},
                    )
                return ModelResponse(content="All verified cleanly.", usage={"prompt_tokens": 10, "completion_tokens": 5})

            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=True))
            ad = MockModelAdapter(responder)
            paused = asyncio.run(run_task("Fix app.py", root=root, adapter=ad, config=cfg, tier_override=1))
            self.assertEqual(paused["status"], "paused")
            resumed = asyncio.run(resume_task(paused["pause"]["pause_id"], root=root, adapter=ad, config=cfg, approve=True))
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["inspector"]["inspector_mode"], "tier1_fast")
            self.assertTrue(resumed["inspector"]["passed"])


if __name__ == "__main__":
    unittest.main()
