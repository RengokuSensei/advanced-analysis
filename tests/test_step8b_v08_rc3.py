"""Offline unit tests for v0.8.0-rc3: opt-in run-scoped test approvals and self-authored test provenance."""

from __future__ import annotations

import asyncio
import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from advanced_analysis.cli import (  # noqa: E402
    EXIT_SUCCESS,
    _prompt_inline_hitl,
    build_parser,
    execute_cli_resume,
    render_engine_receipt,
)
from advanced_analysis.config import BackendConfig, EngineConfig  # noqa: E402
from advanced_analysis.llm import MockModelAdapter, ModelResponse  # noqa: E402
from advanced_analysis.mcp_server import McpStdioServer  # noqa: E402
from advanced_analysis.reasoner import load_pause, resume_task, run_task  # noqa: E402
from advanced_analysis.reasoner.tool_dispatch import RUN_SCOPED_TEST_APPROVAL_CAP, ToolSession  # noqa: E402
from advanced_analysis.safety.shellguard import ShellGuard  # noqa: E402
from advanced_analysis.server import AdvancedAnalysisHTTPServer, ServerState  # noqa: E402


def _make_cfg() -> EngineConfig:
    return EngineConfig(
        backend=BackendConfig(base_url="http://127.0.0.1:0/v1", model="MockLocal-4B", supports_tools=False),
        enable_two_stage_json=False,
    )


def _read_audit_events(root: Path) -> list[dict]:
    audit_path = root / ".aa_state" / "audit.jsonl"
    if not audit_path.is_file():
        return []
    return [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _http_post_json(port: int, path: str, token: str, body: dict) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _http_get_sse(port: int, path: str, token: str) -> list[dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
    try:
        conn.request("GET", path, headers={"Authorization": f"Bearer {token}"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()
    frames = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines = []
        for ln in block.split("\n"):
            if ln.startswith("event:"):
                ev_name = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].lstrip())
        if data_lines:
            frames.append({"event": ev_name, "data": json.loads("\n".join(data_lines))})
    return frames


class TestV08Rc3RunApprovalsAndTestProvenance(unittest.TestCase):
    def test_shellguard_is_recognized_test_runner(self) -> None:
        self.assertTrue(ShellGuard.is_recognized_test_runner("python3 -m unittest"))
        self.assertTrue(ShellGuard.is_recognized_test_runner("python -m unittest test_app.py -v"))
        self.assertTrue(ShellGuard.is_recognized_test_runner(argv=["python3", "-m", "pytest", "-q"]))
        self.assertTrue(ShellGuard.is_recognized_test_runner("pytest tests/test_unit.py"))
        self.assertTrue(ShellGuard.is_recognized_test_runner("npm test"))
        self.assertTrue(ShellGuard.is_recognized_test_runner("pnpm test -- --watch=false"))
        self.assertTrue(ShellGuard.is_recognized_test_runner("yarn test"))
        self.assertTrue(ShellGuard.is_recognized_test_runner("cargo test"))
        self.assertTrue(ShellGuard.is_recognized_test_runner("go test ./..."))

        for bad in (
            'python3 -c "print(1)"',
            "python3 app.py",
            "python3 evil.py -m unittest",
            "python3 -m unittest; echo done",
            "python3 -m unittest && rm -rf /",
            "python3 -m unittest || true",
            "python3 -m unittest | cat",
            "python3 -m unittest > out.txt",
            "python3 -m unittest $(id)",
            "python3 -m unittest `id`",
            "sudo pytest",
            "rm -rf /",
        ):
            self.assertFalse(ShellGuard.is_recognized_test_runner(bad), f"Must reject: {bad}")

    def test_single_use_default_vs_opt_in_approve_for_run_cli_and_audit(self) -> None:
        cfg = _make_cfg()

        # Part A: Single-use approval remains default (second test execution STILL pauses)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def val(): return 1\n", encoding="utf-8")
            (root / "test_app.py").write_text(
                "import unittest\nfrom app import val\n"
                "class T(unittest.TestCase):\n    def test_v(self): self.assertEqual(val(), 2)\n",
                encoding="utf-8",
            )
            step = {"b": 0}

            def single_use_handler(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    step["b"] += 1
                    n = step["b"]
                    if n == 1:
                        return ModelResponse(content=json.dumps({
                            "tool": "run_shell",
                            "args": {"command": "python3 -m unittest test_app.py"},
                        }))
                    if n == 2:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {"path": "app.py", "content": "def val(): return 2\n"},
                        }))
                    if n == 3:
                        return ModelResponse(content=json.dumps({
                            "tool": "run_shell",
                            "args": {"command": "python3 -m unittest test_app.py"},
                        }))
                    return ModelResponse(content='{"final": "Done"}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            ad = MockModelAdapter(single_use_handler)
            p1 = asyncio.run(run_task("Fix app.py and run test_app.py", root=root, adapter=ad, config=cfg, tier_override=1))
            self.assertEqual(p1["status"], "paused")
            self.assertTrue(p1["pause"]["approval_details"]["is_recognized_test_runner"])
            p2 = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root, adapter=ad, config=cfg, approve=True))
            self.assertEqual(p2["status"], "paused", "Single-use approve=True must require fresh approval on 2nd run")
            scopes = [e.get("approval_scope") for e in _read_audit_events(root) if e.get("event") == "shell_approval_used"]
            self.assertEqual(scopes, ["once"])

        # Part B: Explicit opt-in --approve-for-run reuses exact test command within run & logs approval_scope="run"
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            (root2 / "app.py").write_text("def val(): return 1\n", encoding="utf-8")
            (root2 / "test_app.py").write_text(
                "import unittest\nfrom app import val\n"
                "class T(unittest.TestCase):\n    def test_v(self): self.assertEqual(val(), 2)\n",
                encoding="utf-8",
            )
            step2 = {"b": 0}

            def run_scope_handler(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    step2["b"] += 1
                    n = step2["b"]
                    if n in (1, 3, 5):
                        return ModelResponse(content=json.dumps({
                            "tool": "run_shell",
                            "args": {"command": "python3 -m unittest test_app.py"},
                        }))
                    if n == 2:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {"path": "app.py", "content": "def val(): return 1 + 1\n"},
                        }))
                    if n == 4:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {"path": "app.py", "content": "def val(): return 2\n"},
                        }))
                    return ModelResponse(content='{"final": "Fixed app.py and verified 3 test runs."}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            ad2 = MockModelAdapter(run_scope_handler)
            p1 = asyncio.run(run_task("Fix app.py and run python3 -m unittest test_app.py", root=root2, adapter=ad2, config=cfg, tier_override=1))
            self.assertEqual(p1["status"], "paused")

            out_buf = io.StringIO()
            args = build_parser().parse_args([
                "resume", p1["pause"]["pause_id"], "--root", str(root2), "--approve-for-run", "--json", "--quiet",
            ])
            with patch("sys.stdout", out_buf):
                rc = execute_cli_resume(args, adapter=ad2, is_tty=False)
            self.assertEqual(rc, EXIT_SUCCESS)
            final_out = json.loads(out_buf.getvalue())
            self.assertEqual(final_out["status"], "completed")
            self.assertEqual(final_out["verification_status"], "checks_passed")
            self.assertEqual(len(final_out["run_approvals"]), 1)
            self.assertEqual(final_out["run_approvals"][0]["approval_scope"], "run")
            self.assertEqual(final_out["run_approvals"][0]["used_count"], 3)
            self.assertEqual(final_out["run_approvals"][0]["remaining_uses"], RUN_SCOPED_TEST_APPROVAL_CAP - 3)

            receipt = render_engine_receipt(final_out)
            self.assertIn("approval_scope=run", receipt)
            self.assertIn("used=3/5", receipt)

            used_events = [e for e in _read_audit_events(root2) if e.get("event") == "shell_approval_used"]
            self.assertEqual([e.get("approval_scope") for e in used_events], ["run", "run", "run"])
            self.assertEqual([e.get("uses_remaining") for e in used_events], [4, 3, 2])

    def test_run_scoped_boundaries_cap_cmd_cwd_nontest_and_new_run(self) -> None:
        cfg = _make_cfg()

        # 1. Hard cap of 5: 6th call within same run MUST pause for fresh approval
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            (root / "test_app.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )
            heavy_cfg = EngineConfig(
                backend=BackendConfig(base_url="http://127.0.0.1:0/v1", model="MockHeavy-9B", supports_tools=False),
                enable_two_stage_json=False,
                heavy=True,
                tier_budgets={
                    0: {"max_llm_calls": 1, "max_wall_s": 90.0},
                    1: {"max_llm_calls": 25, "max_wall_s": 900.0},
                    2: {"max_llm_calls": 25, "max_wall_s": 900.0},
                },
            )
            calls = {"b": 0}

            def six_calls_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    calls["b"] += 1
                    n = calls["b"]
                    # Odd turns: run_shell (6 times across 1,3,5,7,9,11); Even turns: edit app.py
                    if n % 2 == 1 and n <= 11:
                        return ModelResponse(content=json.dumps({
                            "tool": "run_shell",
                            "args": {"command": "python3 -m unittest test_app.py"},
                        }))
                    if n % 2 == 0 and n <= 10:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {"path": "app.py", "content": f"x = {n}\n"},
                        }))
                    return ModelResponse(content='{"final": "Done"}')
                return ModelResponse(content="ok")

            ad = MockModelAdapter(six_calls_handler)
            p1 = asyncio.run(run_task("Run python3 -m unittest test_app.py repeatedly", root=root, adapter=ad, config=heavy_cfg, tier_override=1))
            self.assertEqual(p1["status"], "paused")
            p2 = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root, adapter=ad, config=heavy_cfg, approve_for_run=True))
            self.assertEqual(p2["status"], "paused", "6th test execution must exceed cap=5 and pause cleanly")
            self.assertEqual(p2["pause"]["kind"], "shell_approval")
            used_events = [e for e in _read_audit_events(root) if e.get("event") == "shell_approval_used"]
            self.assertEqual(len(used_events), 5)
            self.assertEqual([e["uses_remaining"] for e in used_events], [4, 3, 2, 1, 0])

        # 2. Different command in same run MUST require fresh approval
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            (root2 / "test_a.py").write_text("import unittest\nclass A(unittest.TestCase):\n    def test_a(self): pass\n", encoding="utf-8")
            (root2 / "test_b.py").write_text("import unittest\nclass B(unittest.TestCase):\n    def test_b(self): pass\n", encoding="utf-8")
            calls2 = {"b": 0}

            def diff_cmd_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    calls2["b"] += 1
                    cmd = "python3 -m unittest test_a.py" if calls2["b"] == 1 else "python3 -m unittest test_b.py"
                    return ModelResponse(content=json.dumps({"tool": "run_shell", "args": {"command": cmd}}))
                return ModelResponse(content="ok")

            ad2 = MockModelAdapter(diff_cmd_handler)
            p1 = asyncio.run(run_task("Run unittest tests", root=root2, adapter=ad2, config=cfg, tier_override=1))
            p2 = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root2, adapter=ad2, config=cfg, approve_for_run=True))
            self.assertEqual(p2["status"], "paused")
            self.assertIn("test_b.py", p2["pause"]["approval_details"]["normalized_command"])

        # 3. Non-test command refuses run-scoped registration & requires fresh approval on 2nd call
        with tempfile.TemporaryDirectory() as tmp3:
            root3 = Path(tmp3)
            (root3 / "app.py").write_text("x = 1\n", encoding="utf-8")
            sess = ToolSession(root=root3, run_id="run_test_3")
            non_test_dec = ShellGuard.evaluate(command="python3 -c 'print(1)'", cwd=str(root3))
            self.assertFalse(
                sess.register_run_scoped_approval(
                    digest=non_test_dec.digest,
                    normalized_command=non_test_dec.normalized_command,
                    cwd=str(root3),
                )
            )
            calls3 = {"b": 0}

            def nontest_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    calls3["b"] += 1
                    return ModelResponse(content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -c 'print(1)'"}}))
                return ModelResponse(content="ok")

            ad3 = MockModelAdapter(nontest_handler)
            p1 = asyncio.run(run_task("Run python3 check in app.py", root=root3, adapter=ad3, config=cfg, tier_override=1))
            self.assertFalse(p1["pause"]["approval_details"]["is_recognized_test_runner"])
            p2 = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root3, adapter=ad3, config=cfg, approve_for_run=True))
            self.assertEqual(p2["status"], "paused", "Non-test command must NOT receive run-scoped reuse")

        # 4. Different CWD and different run_id refuse reuse; new run_task requires fresh approval
        with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
            ra, rb = Path(dir_a), Path(dir_b)
            dec_a = ShellGuard.evaluate(command="python3 -m unittest test_app.py", cwd=str(ra))
            s_a = ToolSession(root=ra, run_id="run_one")
            self.assertTrue(
                s_a.register_run_scoped_approval(
                    digest=dec_a.digest,
                    normalized_command=dec_a.normalized_command,
                    cwd=str(ra),
                )
            )
            s_other_cwd = ToolSession(root=rb, run_id="run_one", run_scoped_approvals=dict(s_a.run_scoped_approvals))
            self.assertFalse(s_other_cwd.has_approval_for(command="python3 -m unittest test_app.py"))
            s_other_run = ToolSession(root=ra, run_id="run_two", run_scoped_approvals=dict(s_a.run_scoped_approvals))
            self.assertFalse(s_other_run.has_approval_for(command="python3 -m unittest test_app.py"))

            (ra / "test_app.py").write_text("import unittest\nclass T(unittest.TestCase):\n    def test_t(self): pass\n", encoding="utf-8")

            def new_run_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    if "TOOL RESULT" in msgs[-1].content or "Ran 1 test" in msgs[-1].content:
                        return ModelResponse(content='{"final": "OK"}')
                    return ModelResponse(content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -m unittest test_app.py"}}))
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            ad_nr = MockModelAdapter(new_run_handler)
            p_r1 = asyncio.run(run_task("Run python3 -m unittest test_app.py", root=ra, adapter=ad_nr, config=cfg, tier_override=1))
            done_r1 = asyncio.run(resume_task(p_r1["pause"]["pause_id"], root=ra, adapter=ad_nr, config=cfg, approve_for_run=True))
            self.assertEqual(done_r1["status"], "completed")
            p_r2 = asyncio.run(run_task("Run python3 -m unittest test_app.py", root=ra, adapter=ad_nr, config=cfg, tier_override=1))
            self.assertEqual(p_r2["status"], "paused", "Fresh run_task MUST require fresh approval")

    def test_mcp_still_forbids_shell_approval_and_approve_for_run(self) -> None:
        cfg = _make_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test_app.py").write_text("import unittest\nclass T(unittest.TestCase):\n    def test_t(self): pass\n", encoding="utf-8")

            def h(msgs, kw):
                if "Builder" in msgs[0].content:
                    return ModelResponse(content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -m unittest test_app.py"}}))
                return ModelResponse(content="ok")

            p_out = asyncio.run(run_task("Run unittest on test_app.py", root=root, adapter=MockModelAdapter(h), config=cfg, tier_override=1))
            self.assertEqual(p_out["status"], "paused")
            pid = p_out["pause"]["pause_id"]

            state = ServerState(workspace_root=root, config=cfg, adapter_factory=lambda _c: MockModelAdapter(h))
            mcp = McpStdioServer(state, err_stream=io.StringIO())
            try:
                resp1 = mcp.handle_line(json.dumps({
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "aa_resume", "arguments": {"pause_id": pid, "approve": True}},
                }))
                assert resp1 is not None
                err1 = json.loads(resp1["result"]["content"][0]["text"])
                self.assertTrue(resp1["result"]["isError"])
                self.assertEqual(err1["error"], "mcp_shell_approval_forbidden")

                resp2 = mcp.handle_line(json.dumps({
                    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "aa_resume", "arguments": {"pause_id": pid, "approve_for_run": True}},
                }))
                assert resp2 is not None
                err2 = json.loads(resp2["result"]["content"][0]["text"])
                self.assertTrue(resp2["result"]["isError"])
                self.assertEqual(err2["error"], "mcp_shell_approval_forbidden")
                self.assertFalse(load_pause(root, pid).resolved)
            finally:
                state.initiate_shutdown(1.0)

    def test_cli_inline_prompt_and_web_resume_approve_for_run(self) -> None:
        buf = io.StringIO()
        prompts: list[str] = []

        def fake_input(prompt: str) -> str:
            prompts.append(prompt)
            return "r"

        pause_test = {
            "kind": "shell_approval",
            "prompt_to_user": "Approve",
            "approval_details": {
                "normalized_command": "python3 -m unittest test_app.py",
                "cwd": "/tmp/ws",
                "digest": "abc123",
                "is_recognized_test_runner": True,
            },
        }
        c_run = _prompt_inline_hitl(pause_test, input_fn=fake_input, err_stream=buf)
        self.assertEqual(c_run, {"approve": False, "approve_for_run": True, "cancelled": False})
        self.assertIn("[y] once / [r] this run / [N] deny", prompts[-1])
        self.assertIn("max 5 uses", buf.getvalue())

        pause_non_test = {
            "kind": "shell_approval",
            "prompt_to_user": "Approve",
            "approval_details": {
                "normalized_command": "python3 -c 'print(1)'",
                "cwd": "/tmp/ws",
                "digest": "def456",
                "is_recognized_test_runner": False,
            },
        }
        buf2 = io.StringIO()
        c_once = _prompt_inline_hitl(pause_non_test, input_fn=lambda _p: "y", err_stream=buf2)
        self.assertEqual(c_once, {"approve": True, "approve_for_run": False, "cancelled": False})

        ui_html = (REPO_ROOT / "advanced_analysis" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("sgApproveRunBtn", ui_html)
        self.assertIn("sgRunScopeWarn", ui_html)
        self.assertIn("self_tests_passed", ui_html)

        # End-to-end Web server POST /api/resume/<id> with {"approve_for_run": true}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def k(): return 1\n", encoding="utf-8")
            (root / "test_app.py").write_text(
                "import unittest\nfrom app import k\n"
                "class T(unittest.TestCase):\n    def test_k(self): self.assertEqual(k(), 2)\n",
                encoding="utf-8",
            )
            step = {"b": 0}

            def web_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    step["b"] += 1
                    n = step["b"]
                    if n in (1, 3):
                        return ModelResponse(content=json.dumps({
                            "tool": "run_shell",
                            "args": {"command": "python3 -m unittest test_app.py"},
                        }))
                    if n == 2:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {"path": "app.py", "content": "def k(): return 2\n"},
                        }))
                    return ModelResponse(content='{"final": "Fixed app.py via web run-scoped test approval."}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            cfg = _make_cfg()
            tok = "web-rc3-token"
            state = ServerState(
                workspace_root=root,
                config=cfg,
                token=tok,
                bind_host="127.0.0.1",
                adapter_factory=lambda _c: MockModelAdapter(web_handler),
            )
            srv = AdvancedAnalysisHTTPServer(("127.0.0.1", 0), state)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            port = int(srv.server_address[1])
            try:
                st, raw = _http_post_json(port, "/api/run", tok, {"task": "Fix app.py and run test_app.py", "tier": 1})
                self.assertEqual(st, 202)
                run1 = json.loads(raw.decode("utf-8"))["run_id"]
                ev1 = _http_get_sse(port, f"/api/stream/{run1}", tok)
                self.assertEqual(ev1[-1]["event"], "pause")
                pid = ev1[-1]["data"]["pause"]["pause_id"]

                st2, raw2 = _http_post_json(port, f"/api/resume/{pid}", tok, {"approve_for_run": True})
                self.assertEqual(st2, 202)
                run2 = json.loads(raw2.decode("utf-8"))["run_id"]
                ev2 = _http_get_sse(port, f"/api/stream/{run2}", tok)
                self.assertEqual(ev2[-1]["event"], "done")
                self.assertEqual(ev2[-1]["data"]["verification_status"], "checks_passed")
            finally:
                srv.state.initiate_shutdown(1.0)
                srv.shutdown()
                srv.server_close()

    def test_self_authored_tests_passed_unseen2_vs_preexisting_checks_passed(self) -> None:
        cfg = _make_cfg()

        # 1. Reproduces Unseen-2: no pre-existing test suite; agent authors test_slugify.py and runs it -> self_tests_passed
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slugify.py").write_text("def slugify(s: str) -> str:\n    return s.lower()\n", encoding="utf-8")
            step = {"b": 0}

            def unseen2_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    step["b"] += 1
                    n = step["b"]
                    if n == 1:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {
                                "path": "slugify.py",
                                "content": "def slugify(s: str) -> str:\n    return s.strip().lower().replace(' ', '-')\n",
                            },
                        }))
                    if n == 2:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {
                                "path": "test_slugify.py",
                                "content": (
                                    "import unittest\nfrom slugify import slugify\n"
                                    "class T(unittest.TestCase):\n"
                                    "    def test_basic(self): self.assertEqual(slugify('Hello World'), 'hello-world')\n"
                                ),
                            },
                        }))
                    if n == 3:
                        return ModelResponse(content=json.dumps({
                            "tool": "run_shell",
                            "args": {"command": "python3 -m unittest test_slugify.py"},
                        }))
                    return ModelResponse(content='{"final": "Updated slugify.py and verified self-authored test_slugify.py."}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            ad = MockModelAdapter(unseen2_handler)
            p1 = asyncio.run(run_task("Implement slugify in slugify.py", root=root, adapter=ad, config=cfg, tier_override=1))
            self.assertEqual(p1["status"], "paused")
            out = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root, adapter=ad, config=cfg, approve=True))
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["verification_status"], "self_tests_passed")
            self.assertNotEqual(out["verification_status"], "checks_passed")
            self.assertEqual(out["inspector"]["verification_status"], "self_tests_passed")
            self.assertIn("agent-authored tests", out["verification_note"])
            self.assertEqual(out["self_test_targets"], ["test_slugify.py"])

        # 2. Pre-existing test_real.py untouched, agent creates test_weak.py and runs ONLY test_weak.py -> self_tests_passed
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            (root2 / "slugify.py").write_text("def slugify(s): return s\n", encoding="utf-8")
            (root2 / "test_real.py").write_text(
                "import unittest\nfrom slugify import slugify\n"
                "class TR(unittest.TestCase):\n    def test_real(self): self.assertEqual(slugify('A!! B'), 'a-b')\n",
                encoding="utf-8",
            )
            step2 = {"b": 0}

            def selective_weak_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    step2["b"] += 1
                    n = step2["b"]
                    if n == 1:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {"path": "slugify.py", "content": "def slugify(s): return s.lower()\n"},
                        }))
                    if n == 2:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {
                                "path": "test_weak.py",
                                "content": "import unittest\nclass TW(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
                            },
                        }))
                    if n == 3:
                        return ModelResponse(content=json.dumps({
                            "tool": "run_shell",
                            "args": {"command": "python3 -m unittest test_weak.py"},
                        }))
                    return ModelResponse(content='{"final": "Ran test_weak.py"}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            ad2 = MockModelAdapter(selective_weak_handler)
            p1 = asyncio.run(run_task("Fix slugify.py and test", root=root2, adapter=ad2, config=cfg, tier_override=1))
            out2 = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root2, adapter=ad2, config=cfg, approve=True))
            self.assertEqual(out2["verification_status"], "self_tests_passed")

        # 3. Untouched pre-existing test_semver.py runs -> full checks_passed
        with tempfile.TemporaryDirectory() as tmp3:
            root3 = Path(tmp3)
            (root3 / "semver.py").write_text("def cmp(): return 0\n", encoding="utf-8")
            (root3 / "test_semver.py").write_text(
                "import unittest\nfrom semver import cmp\n"
                "class TS(unittest.TestCase):\n    def test_cmp(self): self.assertEqual(cmp(), 1)\n",
                encoding="utf-8",
            )
            step3 = {"b": 0}

            def preexisting_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    step3["b"] += 1
                    n = step3["b"]
                    if n == 1:
                        return ModelResponse(content=json.dumps({
                            "tool": "write_file",
                            "args": {"path": "semver.py", "content": "def cmp(): return 1\n"},
                        }))
                    if n == 2:
                        return ModelResponse(content=json.dumps({
                            "tool": "run_shell",
                            "args": {"command": "python3 -m unittest test_semver.py"},
                        }))
                    return ModelResponse(content='{"final": "Fixed semver.py"}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            ad3 = MockModelAdapter(preexisting_handler)
            p1 = asyncio.run(run_task("Fix cmp in semver.py and run python3 -m unittest test_semver.py", root=root3, adapter=ad3, config=cfg, tier_override=1))
            out3 = asyncio.run(resume_task(p1["pause"]["pause_id"], root=root3, adapter=ad3, config=cfg, approve=True))
            self.assertEqual(out3["verification_status"], "checks_passed")
            self.assertEqual(out3["verification_note"], "")


if __name__ == "__main__":
    unittest.main()
