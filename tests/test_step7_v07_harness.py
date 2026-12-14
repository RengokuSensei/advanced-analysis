"""Offline regression unit tests for v0.7.0 harness upgrades."""

from __future__ import annotations

import asyncio
import http.server
import io
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from advanced_analysis.cli import EXIT_ERROR, EXIT_SUCCESS, build_parser, execute_cli_resume, execute_cli_run
from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.llm import ChatMessage, LLMTimeoutError, MockModelAdapter, ModelResponse, OpenAICompatAdapter
from advanced_analysis.reasoner import ToolSession, execute_tool, resume_task, run_task
from advanced_analysis.tools.fs_tools import ReadTracker, line_edit, read_file, write_file


class _SSETestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    scenario = "normal_stream"

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        _ = self.rfile.read(length)
        scen = type(self).scenario

        if scen == "slow_ttft_then_stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            time.sleep(0.28)
            chunks = [
                'data: {"model":"Jan-v3.5-4B","choices":[{"delta":{"reasoning_content":"plan "}}]}\n\n',
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n\n',
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]}}]}\n\n',
                'data: {"choices":[{"finish_reason":"tool_calls","delta":{}}],"usage":{"prompt_tokens":14,"completion_tokens":9,"total_tokens":23}}\n\n',
                "data: [DONE]\n\n",
            ]
            for c in chunks:
                b = c.encode("utf-8")
                self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return

        if scen == "mid_stream_stall":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            time.sleep(0.26)
            first = b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
            self.wfile.write(f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n")
            self.wfile.flush()
            time.sleep(0.6)
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        body = json.dumps({
            "model": "Jan-v3.5-4B",
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }).encode("utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestV07HarnessUpgrades(unittest.TestCase):
    def test_strip_line_prefixes_and_single_line_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefixed_code = "L1: def add(a, b):\nL2:     return a + b\nL3: \n"
            res = asyncio.run(write_file(root, "calc.py", prefixed_code))
            self.assertTrue(res.ok)
            self.assertEqual(res.data.get("note"), "Stripped accidental L<num>: line prefixes")
            self.assertEqual((root / "calc.py").read_text(encoding="utf-8"), "def add(a, b):\n    return a + b\n\n")

            # Single-line data matching ^L\d+: MUST NOT be stripped
            single_res = asyncio.run(write_file(root, "label.txt", "L1: keep_literal_single_line\n"))
            self.assertTrue(single_res.ok)
            self.assertNotIn("note", single_res.data)
            self.assertEqual((root / "label.txt").read_text(encoding="utf-8"), "L1: keep_literal_single_line\n")

            # < 60% prefixed lines MUST NOT be stripped (2 of 4 = 50%, even though >=2 lines)
            partial_mix = "L1: alpha\nL2: beta\ngamma\ndelta\n"
            mix_res = asyncio.run(write_file(root, "mix.txt", partial_mix))
            self.assertTrue(mix_res.ok)
            self.assertNotIn("note", mix_res.data)
            self.assertEqual((root / "mix.txt").read_text(encoding="utf-8"), partial_mix)

            # Read then line_edit with accidental L<num>: prefixes in both target_block and replacement
            tracker = ReadTracker()
            rr = asyncio.run(read_file(root, "calc.py", tracker=tracker))
            self.assertTrue(rr.ok)
            le = asyncio.run(
                line_edit(
                    root,
                    "calc.py",
                    [{
                        "start_line": 1,
                        "end_line": 2,
                        "target_block": "L1: def add(a, b):\nL2:     return a + b",
                        "replacement": "L1: def add(a, b):\nL2:     return a * b",
                    }],
                    tracker=tracker,
                )
            )
            self.assertTrue(le.ok)
            self.assertEqual(le.data.get("note"), "Stripped accidental L<num>: line prefixes")
            self.assertEqual((root / "calc.py").read_text(encoding="utf-8"), "def add(a, b):\n    return a * b\n\n")

    def test_immediate_ast_syntax_feedback_on_write_and_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess = ToolSession(root=root)

            wr, tripped = asyncio.run(
                execute_tool(
                    "write_file",
                    {"path": "broken.py", "content": "def bad():\nreturn 1\n"},
                    sess,
                )
            )
            self.assertFalse(tripped)
            self.assertTrue(wr.ok)
            self.assertFalse(wr.data.get("syntax_ok", True))
            self.assertIn("IndentationError", str(wr.data.get("syntax_error", "")))
            self.assertIn("line 2", str(wr.data.get("syntax_error", "")))
            self.assertIn("broken.py", sess.touched_files)

            rr = asyncio.run(read_file(root, "broken.py", tracker=sess.tracker))
            self.assertTrue(rr.ok)
            ed, _ = asyncio.run(
                execute_tool(
                    "line_edit",
                    {
                        "path": "broken.py",
                        "hunks": [{
                            "start_line": 1,
                            "end_line": 2,
                            "target_block": "def bad():\nreturn 1",
                            "replacement": "def bad(:\n    return 1",
                        }],
                    },
                    sess,
                )
            )
            self.assertTrue(ed.ok)
            self.assertIn("SyntaxError", str(ed.data.get("syntax_error", "")))

    def test_small_and_empty_workspace_tool_scoping_and_max_tokens(self) -> None:
        seen_tools_small: list[list[str]] = []
        seen_max_tokens: list[int | None] = []

        def small_resp(msgs, kw):
            if "Builder" in msgs[0].content:
                seen_tools_small.append([t["function"]["name"] for t in (kw.get("tools") or [])])
                seen_max_tokens.append(kw.get("max_tokens"))
                return ModelResponse(content='{"final": "Updated cleanly."}')
            if kw.get("response_format"):
                return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
            return ModelResponse(content='{"pattern": ""}')

        # <= 25 non-truncated files omits search_files
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(6):
                (root / f"f{i}.py").write_text(f"V = {i}\n", encoding="utf-8")
            asyncio.run(run_task("Fix bug in f0.py", root=root, adapter=MockModelAdapter(small_resp), tier_override=1))
            self.assertTrue(seen_tools_small)
            self.assertNotIn("search_files", seen_tools_small[0])
            self.assertIn("read_file", seen_tools_small[0])
            self.assertEqual(seen_max_tokens[0], 3072)

        # 0 files AND no target file names omits search_files, glob, AND read_file
        seen_empty_tools: list[list[str]] = []

        def empty_resp(msgs, kw):
            if "Builder" in msgs[0].content:
                seen_empty_tools.append([t["function"]["name"] for t in (kw.get("tools") or [])])
                return ModelResponse(content='{"final": "Python GIL serializes bytecode execution per process."}')
            if kw.get("response_format"):
                return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
            return ModelResponse(content="ok")

        with tempfile.TemporaryDirectory() as tmp:
            out = asyncio.run(
                run_task(
                    "How does Python GIL impact multithreaded scripts vs multiprocessing?",
                    root=Path(tmp),
                    adapter=MockModelAdapter(empty_resp),
                    tier_override=1,
                )
            )
            self.assertEqual(out["status"], "completed")
            self.assertTrue(seen_empty_tools)
            self.assertNotIn("search_files", seen_empty_tools[0])
            self.assertNotIn("glob", seen_empty_tools[0])
            self.assertNotIn("read_file", seen_empty_tools[0])

        # 0 files WITH named target keeps read_file (while omitting search_files)
        seen_named_empty: list[list[str]] = []

        def named_empty_resp(msgs, kw):
            if "Builder" in msgs[0].content:
                seen_named_empty.append([t["function"]["name"] for t in (kw.get("tools") or [])])
                return ModelResponse(content='{"final": "Done."}')
            if kw.get("response_format"):
                return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
            return ModelResponse(content="ok")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(
                run_task(
                    "Write helper.py to sort numbers",
                    root=Path(tmp),
                    adapter=MockModelAdapter(named_empty_resp),
                    tier_override=1,
                )
            )
            self.assertTrue(seen_named_empty)
            self.assertNotIn("search_files", seen_named_empty[0])
            self.assertIn("read_file", seen_named_empty[0])

    def test_streaming_sse_ttft_vs_idle_timeout_and_fail_closed_trace(self) -> None:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SSETestHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # 1) Slow TTFT (0.28s > idle=0.12s, < timeout_s=2.0s) succeeds and reassembles tool_calls + usage
            _SSETestHandler.scenario = "slow_ttft_then_stream"
            cfg_ok = BackendConfig(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="Jan-v3.5-4B",
                timeout_seconds=2,
                idle_timeout_seconds=0.15,
            )
            resp = OpenAICompatAdapter(cfg_ok).complete([ChatMessage(role="user", content="hi")])
            self.assertEqual(resp.thinking, "plan")
            self.assertEqual(resp.finish_reason, "tool_calls")
            self.assertEqual(resp.usage["prompt_tokens"], 14)
            self.assertEqual(resp.usage["completion_tokens"], 9)
            self.assertEqual(resp.tool_calls[0]["function"]["name"], "read_file")
            self.assertEqual(json.loads(resp.tool_calls[0]["function"]["arguments"]), {"path": "a.py"})

            # 2) Post-token mid-stream stall (0.6s > idle=0.15s) raises LLMTimeoutError (a TimeoutError)
            _SSETestHandler.scenario = "mid_stream_stall"
            cfg_stall = BackendConfig(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="Jan-v3.5-4B",
                timeout_seconds=2,
                idle_timeout_seconds=0.15,
            )
            with self.assertRaises(LLMTimeoutError):
                OpenAICompatAdapter(cfg_stall).complete([ChatMessage(role="user", content="hi")])
        finally:
            srv.shutdown()
            srv.server_close()

        # 3) URLError(TimeoutError) inside Builder fails closed cleanly with trace + explicit untouched defects
        def timeout_resp(msgs, kw):
            if "Builder" in msgs[0].content:
                raise urllib.error.URLError(TimeoutError("timed out"))
            return ModelResponse(content="ok")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("X = 1\n", encoding="utf-8")
            (root / "b.py").write_text("Y = 2\n", encoding="utf-8")
            out_buf = io.StringIO()
            with patch("sys.stdout", out_buf):
                args = build_parser().parse_args([
                    "run",
                    "Update a.py and b.py cleanly",
                    "--root", str(root),
                    "--tier", "1",
                    "--json",
                    "--quiet",
                ])
                code = execute_cli_run(args, adapter=MockModelAdapter(timeout_resp), is_tty=False)
            self.assertEqual(code, EXIT_ERROR)
            out = json.loads(out_buf.getvalue())
            self.assertEqual(out["status"], "timeout")
            self.assertEqual(out["verification_status"], "unverified")
            self.assertTrue(Path(out["trace_path"]).is_file())
            defects_joined = " ".join(out.get("defects", []))
            self.assertIn("a.py", defects_joined)
            self.assertIn("b.py", defects_joined)

    def test_heavy_tier1_budget_and_resume_tier_flag_without_ambiguity(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k not in ("AA_TIMEOUT", "AA_TIER_BUDGET")}
        with patch.dict(os.environ, clean_env, clear=True):
            cfg_heavy = EngineConfig(heavy=True)
            self.assertEqual(cfg_heavy.backend.timeout_seconds, 420)
            self.assertEqual(cfg_heavy.tier_budgets[1]["max_wall_s"], 900.0)

            args_cli = build_parser().parse_args(["run", "hi", "--heavy"])
            self.assertTrue(args_cli.heavy)

        # argparse must accept `resume <id> --approve --tier 1` without ambiguous prefix collision with --tier2-*
        parsed = build_parser().parse_args(["resume", "pause_123", "--approve", "--tier", "1"])
        self.assertEqual(parsed.pause_id, "pause_123")
        self.assertTrue(parsed.approve)
        self.assertEqual(parsed.tier, "1")

    def test_zero_llm_post_approval_resume_even_past_max_wall_s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def mul(a, b): return a + b\n", encoding="utf-8")
            (root / "test_app.py").write_text(
                "import unittest\nfrom app import mul\n"
                "class T(unittest.TestCase):\n"
                "    def test_mul(self): self.assertEqual(mul(3, 4), 12)\n",
                encoding="utf-8",
            )

            call_counts = {"builder": 0, "inspector": 0}
            t_clk = [0.0]

            def clk() -> float:
                return t_clk[0]

            def pause_resp(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    call_counts["builder"] += 1
                    t_clk[0] += 220.0
                    if call_counts["builder"] == 1:
                        return ModelResponse(
                            content="",
                            tool_calls=[{
                                "id": "tc1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "app.py", "content": "def mul(a, b): return a * b\n"}),
                                },
                            }],
                            usage={"prompt_tokens": 50, "completion_tokens": 20},
                        )
                    return ModelResponse(
                        content="",
                        tool_calls=[{
                            "id": "tc2",
                            "type": "function",
                            "function": {
                                "name": "run_shell",
                                "arguments": json.dumps({"argv": ["python3", "-m", "unittest", "test_app.py"]}),
                            },
                        }],
                        usage={"prompt_tokens": 60, "completion_tokens": 20},
                    )
                if "blind" in sys_txt.lower() or kw.get("response_format"):
                    call_counts["inspector"] += 1
                    return ModelResponse(
                        content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}),
                        usage={"prompt_tokens": 30, "completion_tokens": 10},
                    )
                return ModelResponse(content="ok")

            adapter = MockModelAdapter(pause_resp)
            cfg = EngineConfig(
                tier_budgets={
                    0: {"max_llm_calls": 1, "max_wall_s": 90.0},
                    1: {"max_llm_calls": 10, "max_wall_s": 420.0},
                    2: {"max_llm_calls": 15, "max_wall_s": 900.0},
                }
            )
            p_out = asyncio.run(run_task("Fix app.py and run unittest", root=root, adapter=adapter, config=cfg, tier_override=1, time_fn=clk))
            self.assertEqual(p_out["status"], "paused")
            self.assertGreaterEqual(p_out["budget"]["processing_s"], 420.0)
            pause_id = p_out["pause"]["pause_id"]

            builder_calls_before_resume = call_counts["builder"]
            resumed_buf = io.StringIO()
            with patch("sys.stdout", resumed_buf):
                args = build_parser().parse_args([
                    "resume", pause_id, "--root", str(root), "--approve", "--tier", "1", "--json", "--quiet",
                ])
                code = execute_cli_resume(args, adapter=adapter, is_tty=False)

            self.assertEqual(code, EXIT_SUCCESS)
            r_out = json.loads(resumed_buf.getvalue())
            # Zero additional Builder LLM calls during post-wall-time resume; BlindInspector ran cleanly under grace!
            self.assertEqual(call_counts["builder"], builder_calls_before_resume)
            self.assertEqual(call_counts["inspector"], 1)
            self.assertEqual(r_out["status"], "completed")
            self.assertEqual(r_out["verification_status"], "checks_passed")

        # Failing approved command past max_wall_s MUST NOT receive grace BlindInspector completion
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            (root2 / "app.py").write_text("def mul(a, b): return a + b\n", encoding="utf-8")
            fail_calls = {"builder": 0, "inspector": 0}
            clk2 = [0.0]

            def fail_resp(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    fail_calls["builder"] += 1
                    clk2[0] += 450.0
                    return ModelResponse(
                        content="",
                        tool_calls=[{
                            "id": "tc_f",
                            "type": "function",
                            "function": {
                                "name": "run_shell",
                                "arguments": json.dumps({"argv": ["python3", "-c", "import sys; sys.exit(1)"]}),
                            },
                        }],
                    )
                if "blind" in sys_txt.lower() or kw.get("response_format"):
                    fail_calls["inspector"] += 1
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            ad2 = MockModelAdapter(fail_resp)
            cfg2 = EngineConfig(
                tier_budgets={
                    0: {"max_llm_calls": 1, "max_wall_s": 90.0},
                    1: {"max_llm_calls": 10, "max_wall_s": 420.0},
                    2: {"max_llm_calls": 15, "max_wall_s": 900.0},
                }
            )
            p2 = asyncio.run(run_task("Run python3 check in app.py", root=root2, adapter=ad2, config=cfg2, tier_override=1, time_fn=lambda: clk2[0]))
            self.assertEqual(p2["status"], "paused")
            r2 = asyncio.run(resume_task(p2["pause"]["pause_id"], root=root2, adapter=ad2, config=cfg2, approve=True, time_fn=lambda: clk2[0]))
            self.assertEqual(fail_calls["inspector"], 0)
            self.assertEqual(r2["status"], "budget_exceeded")
            self.assertEqual(r2["verification_status"], "unverified")

    def test_ui_and_readme_reviewed_only_honesty_wording(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        html = (repo / "advanced_analysis" / "web" / "index.html").read_text(encoding="utf-8")
        readme = (repo / "README.md").read_text(encoding="utf-8")
        self.assertIn("Reviewed only (not fact-checked)", html)
        self.assertIn("does not imply factual correctness on `reviewed_only` runs", readme)

    def test_malformed_native_tool_args_do_not_crash_loop(self) -> None:
        from advanced_analysis.reasoner.council import _parse_native_tool_args

        self.assertEqual(_parse_native_tool_args(None), ({}, None))
        self.assertEqual(_parse_native_tool_args("   "), ({}, None))
        self.assertEqual(_parse_native_tool_args('{"path": "a.py",}'), ({"path": "a.py"}, None))
        args, err = _parse_native_tool_args('{"path": "a.py", "content": "unterminated', finish_reason="length")
        self.assertIsNone(args)
        self.assertIn("truncated native tool arguments JSON", err or "")
        args2, err2 = _parse_native_tool_args("[1, 2]")
        self.assertIsNone(args2)
        self.assertIn("non_dict", err2 or "")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def add(a, b): return a - b\n", encoding="utf-8")
            step_n = [0]

            def resp_fn(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    step_n[0] += 1
                    if step_n[0] == 1:
                        return ModelResponse(
                            content="",
                            finish_reason="length",
                            tool_calls=[{
                                "id": "tc_bad",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": '{"path": "app.py", "content": "def add(a, b):\\n',
                                },
                            }],
                        )
                    if step_n[0] == 2:
                        self.assertIn("truncated native tool arguments JSON", msgs[-1].content)
                        return ModelResponse(
                            content="",
                            tool_calls=[{
                                "id": "tc_ok",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "app.py", "content": "def add(a, b): return a + b\n"}),
                                },
                            }],
                        )
                    return ModelResponse(content=json.dumps({"final": "Fixed app.py"}))
                if "blind" in sys_txt.lower() or kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            res = asyncio.run(run_task("Fix add in app.py", root=root, adapter=MockModelAdapter(resp_fn), tier_override=1))
            self.assertEqual(res["status"], "completed")
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "def add(a, b): return a + b\n")

    def test_refiner_grace_after_inspector_defects_and_advisory_4b_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def mul(a, b): return a + b\n", encoding="utf-8")
            counts = {"builder": 0, "inspector": 0, "refiner": 0}

            def resp_fn(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    counts["builder"] += 1
                    # Consume 5 calls so BlindInspector hits 6/6
                    if counts["builder"] < 5:
                        return ModelResponse(
                            content="",
                            tool_calls=[{
                                "id": f"tc_b_{counts['builder']}",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})},
                            }],
                        )
                    return ModelResponse(
                        content="",
                        tool_calls=[{
                            "id": "tc_b_5",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "app.py", "content": "def mul(a, b): return a + b\n"}),
                            },
                        }],
                    )
                if "blind" in sys_txt.lower() or kw.get("response_format"):
                    counts["inspector"] += 1
                    code = (root / "app.py").read_text(encoding="utf-8")
                    if "a * b" in code:
                        return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                    return ModelResponse(content=json.dumps({
                        "passed": False,
                        "defects": ["mul returns a + b instead of a * b"],
                        "missing_sensor": "",
                    }))
                if "Refiner" in sys_txt:
                    counts["refiner"] += 1
                    if counts["refiner"] == 1:
                        return ModelResponse(
                            content="",
                            tool_calls=[{
                                "id": "tc_r_1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "app.py", "content": "def mul(a, b): return a * b\n"}),
                                },
                            }],
                        )
                    return ModelResponse(content=json.dumps({"final": "Fixed mul in app.py"}))
                return ModelResponse(content="ok")

            cfg = EngineConfig(
                tier_budgets={
                    0: {"max_llm_calls": 1, "max_wall_s": 90.0},
                    1: {"max_llm_calls": 6, "max_wall_s": 420.0},
                    2: {"max_llm_calls": 15, "max_wall_s": 900.0},
                }
            )
            res = asyncio.run(run_task("Fix mul in app.py", root=root, adapter=MockModelAdapter(resp_fn), config=cfg, tier_override=1))
            self.assertEqual(counts["inspector"], 2)
            self.assertEqual(counts["refiner"], 2)
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["verification_status"], "checks_passed")
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "def mul(a, b): return a * b\n")

        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            seen_max_tokens: List[int] = []

            def adv_resp(msgs, kw):
                if "Builder" in msgs[0].content:
                    seen_max_tokens.append(int(kw.get("max_tokens") or 0))
                    return ModelResponse(content="1. Step one\n2. Step two\n3. Step three")
                if "blind" in msgs[0].content.lower() or kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            cfg2 = EngineConfig(backend=BackendConfig(model="Jan-v3.5-4B"))
            res2 = asyncio.run(run_task("Give a 3-step rollout plan", root=root2, adapter=MockModelAdapter(adv_resp), config=cfg2, tier_override=1))
            self.assertEqual(res2["status"], "completed")
            self.assertEqual(seen_max_tokens, [1536])


if __name__ == "__main__":
    unittest.main()
