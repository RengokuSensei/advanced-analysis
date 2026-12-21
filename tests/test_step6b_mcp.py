"""Step 6B Verification Suite: Stdio MCP Server, Workspace Lockfile, and Security Policy."""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.core import WorkspaceDaemonLock, WorkspaceLockError, is_pid_alive
from advanced_analysis.llm import MockModelAdapter, ModelResponse
from advanced_analysis.mcp_server import McpStdioServer, serve_mcp_stdio
from advanced_analysis.reasoner import load_pause, run_task
from advanced_analysis.safety.audit import AuditStore
from advanced_analysis.server import ServerState


def _make_state(root: Path, handler_fn: Any) -> ServerState:
    cfg = EngineConfig(
        backend=BackendConfig(
            base_url="http://127.0.0.1:0/v1",
            model="MockLocal-4B",
            heavy_model="MockHeavy-9B",
            supports_tools=False,
        ),
        enable_two_stage_json=False,
    )
    return ServerState(
        workspace_root=root,
        config=cfg,
        adapter_factory=lambda _cfg: MockModelAdapter(handler_fn),
    )


def _rpc_call(mcp: McpStdioServer, msg_id: Any, method: str, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
    req: Dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        req["params"] = params
    resp = mcp.handle_line(json.dumps(req))
    assert resp is not None
    return resp


def _tool_payload(resp: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    res = resp["result"]
    data = json.loads(res["content"][0]["text"])
    return bool(res.get("isError", False)), data


class TestStep6BMcpAndLockfile(unittest.TestCase):
    def test_stdio_subprocess_initialize_and_tools_list_pure_ndjson(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            reqs = "\n".join(
                [
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "test"}},
                        }
                    ),
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                    json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
                ]
            ) + "\n"
            proc = subprocess.run(
                [sys.executable, "-m", "advanced_analysis.cli", "mcp", "--workspace", tmp],
                input=reqs,
                text=True,
                capture_output=True,
                cwd=str(repo_root),
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 3, f"Expected 3 JSON-RPC responses (no reply to notification), got stdout={proc.stdout!r}")
            msgs = [json.loads(ln) for ln in lines]
            self.assertEqual([m["id"] for m in msgs], [1, 2, 3])
            self.assertEqual(msgs[0]["result"]["serverInfo"]["name"], "advanced-analysis")
            self.assertIn("tools", msgs[0]["result"]["capabilities"])
            tool_names = [t["name"] for t in msgs[1]["result"]["tools"]]
            self.assertEqual(
                tool_names,
                [
                    "aa_run",
                    "aa_status",
                    "aa_resume",
                    "aa_diagnostics",
                    "aa_undo",
                    "aa_memory_search",
                    "aa_memory_stats",
                    "aa_memory_route",
                ],
            )
            self.assertEqual(msgs[2]["result"], {})
            self.assertIn("[aa-mcp] ready", proc.stderr)
            self.assertFalse((Path(tmp) / ".aa_state" / ".daemon_lock").exists())

    def test_jsonrpc_error_codes_and_param_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = _make_state(Path(tmp), lambda msgs, kw: ModelResponse(content="ok"))
            mcp = McpStdioServer(state, err_stream=io.StringIO())
            try:
                bad_json = mcp.handle_line("{not valid json")
                assert bad_json is not None
                self.assertEqual(bad_json["error"]["code"], -32700)

                bad_req = mcp.handle_line(json.dumps({"jsonrpc": "1.0", "id": 9, "method": "ping"}))
                assert bad_req is not None
                self.assertEqual(bad_req["error"]["code"], -32600)

                unknown_method = _rpc_call(mcp, 10, "nonexistent/method", {})
                self.assertEqual(unknown_method["error"]["code"], -32601)

                bad_params_type = mcp.handle_line(json.dumps({"jsonrpc": "2.0", "id": 11, "method": "ping", "params": []}))
                assert bad_params_type is not None
                self.assertEqual(bad_params_type["error"]["code"], -32602)

                unknown_tool = _rpc_call(mcp, 12, "tools/call", {"name": "no_such_tool", "arguments": {}})
                self.assertEqual(unknown_tool["error"]["code"], -32602)

                missing_task = _rpc_call(mcp, 13, "tools/call", {"name": "aa_run", "arguments": {"tier": 1}})
                self.assertEqual(missing_task["error"]["code"], -32602)

                bool_tier = _rpc_call(mcp, 14, "tools/call", {"name": "aa_run", "arguments": {"task": "hi", "tier": True}})
                self.assertEqual(bool_tier["error"]["code"], -32602)

                missing_pause = _rpc_call(mcp, 15, "tools/call", {"name": "aa_resume", "arguments": {}})
                self.assertEqual(missing_pause["error"]["code"], -32602)

                missing_diag_path = _rpc_call(mcp, 16, "tools/call", {"name": "aa_diagnostics", "arguments": {}})
                self.assertEqual(missing_diag_path["error"]["code"], -32602)
            finally:
                state.initiate_shutdown(1.0)

    def test_aa_run_non_blocking_and_aa_status_poll_to_completion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "calc.py"
            target.write_text("def add(a, b): return a - b\n", encoding="utf-8")
            step = {"b": 0}

            def mock_handler(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    step["b"] += 1
                    if step["b"] == 1:
                        return ModelResponse(
                            content=json.dumps(
                                {
                                    "tool": "write_file",
                                    "args": {"path": "calc.py", "content": "def add(a, b): return a + b\n"},
                                }
                            )
                        )
                    return ModelResponse(content=json.dumps({"final": "Fixed add() in calc.py."}))
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            state = _make_state(root, mock_handler)
            mcp = McpStdioServer(state, err_stream=io.StringIO())
            try:
                run_resp = _rpc_call(
                    mcp,
                    20,
                    "tools/call",
                    {"name": "aa_run", "arguments": {"task": "Fix add in calc.py", "tier": 1}},
                )
                is_err, payload = _tool_payload(run_resp)
                self.assertFalse(is_err, payload)
                self.assertEqual(payload["status"], "running")
                run_id = payload["run_id"]

                final_status: Dict[str, Any] = {}
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    st_resp = _rpc_call(mcp, 21, "tools/call", {"name": "aa_status", "arguments": {"run_id": run_id}})
                    st_err, st_data = _tool_payload(st_resp)
                    self.assertFalse(st_err, st_data)
                    if st_data["run"]["status"] != "running":
                        final_status = st_data
                        break
                    time.sleep(0.03)

                self.assertTrue(final_status, "aa_run did not complete before timeout")
                self.assertEqual(final_status["run"]["status"], "completed")
                self.assertEqual(final_status["detail"]["verification_status"], "checks_passed")
                self.assertIn("Fixed add() in calc.py", final_status["stealth"])
                self.assertIn("a + b", target.read_text(encoding="utf-8"))
            finally:
                state.initiate_shutdown(1.0)

    def test_notifications_cancelled_checkpoints_and_aa_resume_completes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "calc.py"
            target.write_text("def add(a, b): return a - b\n", encoding="utf-8")

            in_step2 = threading.Event()
            release_step2 = threading.Event()
            resumed = {"flag": False}
            b_calls = {"n": 0}

            def mock_handler(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    b_calls["n"] += 1
                    if b_calls["n"] == 1:
                        return ModelResponse(
                            content=json.dumps(
                                {
                                    "tool": "write_file",
                                    "args": {"path": "calc.py", "content": "def add(a, b): return a + b\n"},
                                }
                            )
                        )
                    if not resumed["flag"]:
                        in_step2.set()
                        release_step2.wait(timeout=5.0)
                        return ModelResponse(content=json.dumps({"final": "Should be interrupted."}))
                    return ModelResponse(content=json.dumps({"final": "Resumed via MCP after cancellation."}))
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            state = _make_state(root, mock_handler)
            mcp = McpStdioServer(state, err_stream=io.StringIO())
            try:
                run_resp = _rpc_call(
                    mcp,
                    101,
                    "tools/call",
                    {"name": "aa_run", "arguments": {"task": "Fix calc.py", "tier": 1}},
                )
                is_err, run_data = _tool_payload(run_resp)
                self.assertFalse(is_err, run_data)
                run_id = run_data["run_id"]
                self.assertTrue(in_step2.wait(timeout=4.0))

                # Cancel via MCP notification (no 'id' -> must produce None) referenced by requestId
                notif_resp = mcp.handle_line(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/cancelled",
                            "params": {"requestId": 101},
                        }
                    )
                )
                self.assertIsNone(notif_resp)
                release_step2.set()

                ckpt_id = ""
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    st_resp = _rpc_call(mcp, 102, "tools/call", {"name": "aa_status", "arguments": {"run_id": run_id}})
                    _, st_data = _tool_payload(st_resp)
                    if st_data["run"]["status"] != "running":
                        self.assertEqual(st_data["run"]["status"], "interrupted")
                        ckpt_id = str(st_data["run"].get("checkpoint_id") or "")
                        break
                    time.sleep(0.03)
                self.assertTrue(ckpt_id, "Cancelled run did not persist checkpoint_id")
                pause = load_pause(root, ckpt_id)
                self.assertEqual(pause.kind, "cancelled")

                resumed["flag"] = True
                res_resp = _rpc_call(
                    mcp,
                    103,
                    "tools/call",
                    {"name": "aa_resume", "arguments": {"pause_id": ckpt_id}},
                )
                res_err, res_data = _tool_payload(res_resp)
                self.assertFalse(res_err, res_data)
                run2_id = res_data["run_id"]

                done_data: Dict[str, Any] = {}
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    st2 = _rpc_call(mcp, 104, "tools/call", {"name": "aa_status", "arguments": {"run_id": run2_id}})
                    _, s2 = _tool_payload(st2)
                    if s2["run"]["status"] != "running":
                        done_data = s2
                        break
                    time.sleep(0.03)
                self.assertEqual(done_data["run"]["status"], "completed")
                self.assertIn("Resumed via MCP", done_data["detail"]["answer"])
            finally:
                release_step2.set()
                state.initiate_shutdown(1.0)

    def test_aa_resume_handles_circuit_breaker_and_refuses_shell_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "app.py"
            target.write_text("x = 1\n", encoding="utf-8")

            # Part A: Generate a real shell_approval pause via ShellGuard and verify MCP refuses it even with approve=True
            cfg = EngineConfig(
                backend=BackendConfig(base_url="http://127.0.0.1:0/v1", model="MockLocal-4B", supports_tools=False),
                enable_two_stage_json=False,
            )

            def shell_handler(msgs, kw):
                sys_txt = msgs[0].content
                if "Builder" in sys_txt:
                    return ModelResponse(content=json.dumps({"tool": "run_shell", "args": {"command": "python3 -c 'print(123)'"}}))
                return ModelResponse(content="ok")

            pause_out = asyncio.run(
                run_task("Inspect app.py with shell", root=root, adapter=MockModelAdapter(shell_handler), config=cfg, tier_override=1)
            )
            self.assertEqual(pause_out["status"], "paused")
            shell_pause_id = pause_out["pause"]["pause_id"]
            self.assertEqual(pause_out["pause"]["kind"], "shell_approval")

            state = _make_state(root, lambda msgs, kw: ModelResponse(content="ok"))
            mcp = McpStdioServer(state, err_stream=io.StringIO())
            try:
                refuse_resp = _rpc_call(
                    mcp,
                    201,
                    "tools/call",
                    {"name": "aa_resume", "arguments": {"pause_id": shell_pause_id, "approve": True}},
                )
                is_err, err_data = _tool_payload(refuse_resp)
                self.assertTrue(is_err)
                self.assertEqual(err_data["error"], "mcp_shell_approval_forbidden")
                self.assertIn("aa resume", err_data["message"])
                self.assertIn("aa serve", err_data["message"])
                # Must leave the shell_approval pause unresolved
                self.assertFalse(load_pause(root, shell_pause_id).resolved)
            finally:
                state.initiate_shutdown(1.0)

            # Part B: Verify aa_resume works normally on a real Tier 2 circuit_breaker pause
            phase = {"stage": "cb_pause"}

            def cb_handler(msgs, kw):
                sys_txt = msgs[0].content
                user_txt = msgs[1].content if len(msgs) > 1 else ""
                if phase["stage"] == "cb_pause":
                    if "Frame Flip Detector" in sys_txt:
                        return ModelResponse(content="Flip detected")
                    return ModelResponse(
                        content=json.dumps(
                            {
                                "flip": True,
                                "expensive_irreversible": True,
                                "domain": "systems",
                                "question": "Pick latency vs throughput frame?",
                                "packets": [
                                    {"axis": "Latency", "reading": "p99 bound", "claim": "Small batches", "breaks": "Drops peak throughput"},
                                    {"axis": "Throughput", "reading": "Max rows/s", "claim": "Huge batches", "breaks": "Spikes p99 tail latency"},
                                ],
                            }
                        )
                    )
                if "Phi Compiler" in sys_txt:
                    return ModelResponse(content="Phi draft")
                if kw.get("response_format") and "domain_levers" in user_txt:
                    return ModelResponse(
                        content=json.dumps(
                            {
                                "domain": "systems",
                                "decision_rule": "Locked to Latency.",
                                "boundary_statement": "Holds under Latency; if you meant Throughput, tail latency exceeds SLA.",
                                "kill_gates": [
                                    {
                                        "name": "SyntaxCheck",
                                        "check_type": "executable",
                                        "command": "python3 -m py_compile app.py",
                                        "description": "Valid syntax",
                                    }
                                ],
                                "domain_levers": [
                                    {"name": "BatchSize", "weight": 0.5, "high_anchor": "Single item", "low_anchor": "Unbounded"},
                                    {"name": "Backpressure", "weight": 0.3, "high_anchor": "Bounded queue", "low_anchor": "Drop tail"},
                                    {"name": "Serialization", "weight": 0.2, "high_anchor": "Binary", "low_anchor": "Verbose"},
                                ],
                                "anti_patterns": [{"name": "Buffering", "penalty": 0.5, "description": "Excess buffering"}],
                            }
                        )
                    )
                if "Builder" in sys_txt:
                    return ModelResponse(content=json.dumps({"final": "Circuit breaker resolved with user preference."}))
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="Verified.")

            cfg_cb = EngineConfig(
                heavy=True,
                backend=BackendConfig(
                    base_url="http://127.0.0.1:0/v1",
                    model="MockHeavy-9B",
                    heavy_model="MockHeavy-9B",
                    supports_tools=False,
                ),
                enable_two_stage_json=False,
            )
            cb_out = asyncio.run(
                run_task(
                    "Tune app.py latency vs throughput",
                    root=root,
                    adapter=MockModelAdapter(cb_handler),
                    config=cfg_cb,
                    tier_override=2,
                )
            )
            self.assertEqual(cb_out["status"], "paused")
            cb_pause_id = cb_out["pause"]["pause_id"]
            self.assertEqual(cb_out["pause"]["kind"], "circuit_breaker")

            phase["stage"] = "resumed"
            state_cb = ServerState(
                workspace_root=root,
                config=cfg_cb,
                adapter_factory=lambda _cfg: MockModelAdapter(cb_handler),
            )
            mcp_cb = McpStdioServer(state_cb, err_stream=io.StringIO())
            try:
                ok_resp = _rpc_call(
                    mcp_cb,
                    202,
                    "tools/call",
                    {"name": "aa_resume", "arguments": {"pause_id": cb_pause_id, "answer": "Latency"}},
                )
                cb_err, cb_data = _tool_payload(ok_resp)
                self.assertFalse(cb_err, cb_data)
                self.assertEqual(cb_data["kind"], "circuit_breaker")
                run_cb_id = cb_data["run_id"]
                deadline = time.monotonic() + 5.0
                done_cb: Dict[str, Any] = {}
                while time.monotonic() < deadline:
                    st = _rpc_call(mcp_cb, 203, "tools/call", {"name": "aa_status", "arguments": {"run_id": run_cb_id}})
                    _, sd = _tool_payload(st)
                    if sd["run"]["status"] != "running":
                        done_cb = sd
                        break
                    time.sleep(0.03)
                self.assertTrue(done_cb, "cb resume timed out")
                self.assertEqual(done_cb["run"]["status"], "completed")
                self.assertIn("Circuit breaker resolved", done_cb["detail"]["answer"])
            finally:
                state_cb.initiate_shutdown(1.0)

    def test_aa_diagnostics_and_aa_undo_enforce_workspace_jail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "ok.py"
            good.write_text("x = 1 + 2\n", encoding="utf-8")
            broken = root / "bad.py"
            broken.write_text("def broken(:\n", encoding="utf-8")

            audit = AuditStore(root)
            tx_id = audit.new_tx_id("mcp")
            audit.snapshot_before(tx_id, good, node="Builder")
            good.write_text("x = 42\n", encoding="utf-8")
            audit.finalize_tx_file(tx_id, good, node="Builder")

            state = _make_state(root, lambda msgs, kw: ModelResponse(content="ok"))
            mcp = McpStdioServer(state, err_stream=io.StringIO())
            try:
                # Diagnostics rejects traversal outside workspace
                esc_diag = _rpc_call(
                    mcp,
                    301,
                    "tools/call",
                    {"name": "aa_diagnostics", "arguments": {"path": "../outside.py"}},
                )
                esc_err, esc_data = _tool_payload(esc_diag)
                self.assertTrue(esc_err)
                self.assertEqual(esc_data["error"], "path_outside_workspace")

                # Diagnostics reports clean=True on valid file and clean=False (isError=False) on syntax error
                ok_diag = _rpc_call(mcp, 302, "tools/call", {"name": "aa_diagnostics", "arguments": {"path": "ok.py"}})
                is_err, d_ok = _tool_payload(ok_diag)
                self.assertFalse(is_err)
                self.assertTrue(d_ok["clean"])

                bad_diag = _rpc_call(mcp, 303, "tools/call", {"name": "aa_diagnostics", "arguments": {"path": "bad.py"}})
                bad_err, d_bad = _tool_payload(bad_diag)
                self.assertFalse(bad_err)
                self.assertFalse(d_bad["clean"])
                self.assertGreaterEqual(d_bad["data"]["total_diagnostics"], 1)

                # Undo rejects path escape
                esc_undo = _rpc_call(
                    mcp,
                    304,
                    "tools/call",
                    {"name": "aa_undo", "arguments": {"path": "../escape.txt"}},
                )
                u_esc_err, u_esc_data = _tool_payload(esc_undo)
                self.assertTrue(u_esc_err)
                self.assertEqual(u_esc_data["error"], "path_outside_workspace")

                # Valid undo reverts ok.py back to "x = 1 + 2\n"
                ok_undo = _rpc_call(mcp, 305, "tools/call", {"name": "aa_undo", "arguments": {"tx_id": tx_id}})
                u_err, u_data = _tool_payload(ok_undo)
                self.assertFalse(u_err, u_data)
                self.assertEqual(good.read_text(encoding="utf-8"), "x = 1 + 2\n")
            finally:
                state.initiate_shutdown(1.0)

    def test_workspace_lockfile_blocks_live_pid_and_recovers_stale_dead_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock_path = root / ".aa_state" / ".daemon_lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)

            # Live PID blocks second daemon unless AA_ALLOW_MULTI_DAEMON=1
            lock_path.write_text(f"{os.getpid()}:http\n", encoding="utf-8")
            with self.assertRaises(WorkspaceLockError) as cm:
                WorkspaceDaemonLock(root, "mcp").acquire()
            self.assertIn(str(os.getpid()), str(cm.exception))
            self.assertIn("AA_ALLOW_MULTI_DAEMON=1", str(cm.exception))

            # CLI `aa mcp` exits cleanly non-zero without polluting stdout when locked
            repo_root = Path(__file__).resolve().parent.parent
            cli_locked = subprocess.run(
                [sys.executable, "-m", "advanced_analysis.cli", "mcp", "--workspace", str(root)],
                input="",
                text=True,
                capture_output=True,
                cwd=str(repo_root),
                timeout=10,
            )
            self.assertNotEqual(cli_locked.returncode, 0)
            self.assertEqual(cli_locked.stdout.strip(), "")
            self.assertIn(str(os.getpid()), cli_locked.stderr)

            # Env override permits co-existence without deleting original owner's lock
            old_env = os.environ.get("AA_ALLOW_MULTI_DAEMON")
            os.environ["AA_ALLOW_MULTI_DAEMON"] = "1"
            try:
                override_lock = WorkspaceDaemonLock(root, "mcp").acquire()
                self.assertFalse(override_lock.owns_lock)
                override_lock.release()
                self.assertTrue(lock_path.is_file())
            finally:
                if old_env is None:
                    os.environ.pop("AA_ALLOW_MULTI_DAEMON", None)
                else:
                    os.environ["AA_ALLOW_MULTI_DAEMON"] = old_env

            # Spawn a guaranteed-short-lived process to get a dead PID
            dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
            dead_pid = dead_proc.pid
            dead_proc.wait(timeout=5)
            self.assertFalse(is_pid_alive(dead_pid))

            lock_path.write_text(f"{dead_pid}:http\n", encoding="utf-8")
            err_buf = io.StringIO()
            cfg = EngineConfig(
                backend=BackendConfig(base_url="http://127.0.0.1:0/v1", model="MockLocal-4B"),
                enable_two_stage_json=False,
            )
            rc = serve_mcp_stdio(
                workspace_root=root,
                config=cfg,
                in_stream=io.StringIO(""),
                out_stream=io.StringIO(),
                err_stream=err_buf,
            )
            self.assertEqual(rc, 0)
            self.assertIn("Recovered stale http lockfile", err_buf.getvalue())
            self.assertFalse(lock_path.exists())

    def test_cli_mcp_parser_accepts_workspace_and_shared_flags(self) -> None:
        from advanced_analysis.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["mcp", "--workspace", "/tmp/ws", "--heavy"])
        self.assertEqual(args.command, "mcp")
        self.assertEqual(args.workspace, "/tmp/ws")
        self.assertTrue(args.heavy)
