"""Step 6A Verification Suite: Core Cleanups, HTTP/SSE Server Security Perimeter, and Offline Web UI."""

from __future__ import annotations

import asyncio
import http.client
import json
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from advanced_analysis import __version__
from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.llm import MockModelAdapter, ModelResponse
from advanced_analysis.reasoner import run_task
from advanced_analysis.reasoner.frame_auditor import PHI_JSON_SCHEMA
from advanced_analysis.safety.audit import AuditStore
from advanced_analysis.server import AdvancedAnalysisHTTPServer, ServerState
from advanced_analysis.tools.diagnostics import diagnostics


def _http_call(
    port: int,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        raw_body: Optional[bytes] = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _parse_sse_text(raw_text: str) -> List[Dict[str, Any]]:
    frames: List[Dict[str, Any]] = []
    for block in raw_text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        ev_id = ""
        ev_name = "message"
        data_lines: List[str] = []
        comments: List[str] = []
        for ln in block.split("\n"):
            if ln.startswith(":"):
                comments.append(ln[1:].strip())
            elif ln.startswith("id:"):
                ev_id = ln[3:].strip()
            elif ln.startswith("event:"):
                ev_name = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].lstrip())
        if data_lines:
            frames.append({
                "id": int(ev_id) if ev_id.isdigit() else ev_id,
                "event": ev_name,
                "data": json.loads("\n".join(data_lines)),
            })
        elif comments:
            frames.append({"event": "heartbeat", "comment": "\n".join(comments)})
    return frames


def _start_test_server(
    root: Path,
    responder: Any,
    *,
    config: Optional[EngineConfig] = None,
    token: str = "test-secret-token-6a",
    allowed_origins: Tuple[str, ...] = (),
    heartbeat_interval_s: float = 15.0,
) -> Tuple[AdvancedAnalysisHTTPServer, threading.Thread, int]:
    cfg = config or EngineConfig.for_profile("flagship")
    adapter = MockModelAdapter(responder)
    state = ServerState(
        workspace_root=root,
        config=cfg,
        token=token,
        bind_host="127.0.0.1",
        allowed_origins=allowed_origins,
        heartbeat_interval_s=heartbeat_interval_s,
        adapter_factory=lambda _c: adapter,
    )
    srv = AdvancedAnalysisHTTPServer(("127.0.0.1", 0), state)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, int(srv.server_address[1])


class TestStep6ACoreCleanups(unittest.TestCase):
    def test_advisory_task_narrows_out_search_files_and_schema_has_no_echo(self) -> None:
        # 1. Verify PHI_JSON_SCHEMA boundary_statement uses caching example, not Social Retention
        desc = PHI_JSON_SCHEMA["properties"]["boundary_statement"]["description"]
        self.assertNotIn("Social Retention", desc)
        self.assertNotIn("Cinematic Tension", desc)
        self.assertIn("Low-Latency Caching", desc)

        seen_builder_tools: List[List[str]] = []
        seen_phi_prompts: List[str] = []

        def advisory_resp(msgs, kw):
            sys_txt = msgs[0].content
            user_txt = msgs[1].content if len(msgs) > 1 else ""
            if "Builder" in sys_txt:
                tools = kw.get("tools") or []
                seen_builder_tools.append([t["function"]["name"] for t in tools])
                return ModelResponse(
                    content='{"final": "Advisory pacing outline complete."}',
                    usage={"prompt_tokens": 20, "completion_tokens": 10},
                )
            if "blind auditor" in sys_txt.lower():
                return ModelResponse(content="Clean advisory plan.")
            if kw.get("response_format") and "passed" in user_txt:
                return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
            if "Frame Flip Detector" in sys_txt:
                return ModelResponse(content="NO_FLIP")
            if kw.get("response_format") and "flip" in user_txt:
                return ModelResponse(content=json.dumps({
                    "flip": False, "expensive_irreversible": False, "domain": "media", "question": "", "packets": []
                }))
            if "Phi Compiler" in sys_txt:
                seen_phi_prompts.append(user_txt)
                return ModelResponse(content="Phi draft")
            return ModelResponse(content=json.dumps({
                "domain": "media",
                "decision_rule": "Optimize narrative arc.",
                "boundary_statement": "",
                "kill_gates": [{"name": "ArcCheck", "check_type": "qualitative", "command": "", "description": "Clear arc"}],
                "domain_levers": [
                    {"name": "Pacing", "weight": 0.4, "high_anchor": "Measured", "low_anchor": "Rushed"},
                    {"name": "ClarityOfHook", "weight": 0.3, "high_anchor": "Sharp", "low_anchor": "Vague"},
                    {"name": "Depth", "weight": 0.3, "high_anchor": "Concrete", "low_anchor": "Shallow"},
                ],
                "anti_patterns": [{"name": "RushCut", "penalty": 0.5, "description": "Skipping payoff"}],
            }))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = asyncio.run(run_task(
                "Create a documentary editing & pacing plan for a 90s founder-story video",
                root=root,
                adapter=MockModelAdapter(advisory_resp),
                config=EngineConfig.for_profile("flagship"),
                tier_override=2,
            ))
            self.assertEqual(out["status"], "completed")
            self.assertTrue(seen_builder_tools)
            self.assertNotIn("search_files", seen_builder_tools[0])
            self.assertNotIn("glob", seen_builder_tools[0])
            self.assertTrue(seen_phi_prompts)
            self.assertNotIn("Social Retention", seen_phi_prompts[0])
            self.assertNotIn("Cinematic Tension", seen_phi_prompts[0])

            # Contrast: coding bugfix task without filename retains search_files
            seen_coding_tools: List[List[str]] = []

            def coding_resp(msgs, kw):
                if "Builder" in msgs[0].content:
                    seen_coding_tools.append([t["function"]["name"] for t in (kw.get("tools") or [])])
                    return ModelResponse(content='{"final": "Done"}')
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            asyncio.run(run_task(
                "Fix the off-by-one bug in the pagination helper",
                root=root,
                adapter=MockModelAdapter(coding_resp),
                config=EngineConfig.for_profile("flagship"),
                tier_override=1,
            ))
            self.assertTrue(seen_coding_tools)
            self.assertIn("search_files", seen_coding_tools[0])

    def test_tier_policy_locks_default_4b_from_tier2_autoswap(self) -> None:
        cfg_4b = EngineConfig.for_profile("flagship")
        self.assertFalse(cfg_4b.is_tier2_configured())
        self.assertIsNone(cfg_4b.tier2_model_name())
        self.assertIsNotNone(cfg_4b.tier2_reason())

        cfg_heavy = EngineConfig(heavy=True, backend=BackendConfig(model="Qwen3.5-9B"))
        self.assertTrue(cfg_heavy.is_tier2_configured())
        self.assertEqual(cfg_heavy.tier2_model_name(), "Qwen3.5-9B")
        self.assertIsNone(cfg_heavy.tier2_reason())

    def test_budget_node_entry_allows_completion_over_900_and_stops_next_node(self) -> None:
        from advanced_analysis.reasoner.budget import BudgetTracker

        now = [0.0]
        bt = BudgetTracker(2, time_fn=lambda: now[0])
        now[0] = 824.0
        ok_enter, disc_enter = bt.check_boundary("Refiner", completed_nodes=["Builder", "BlindInspector"], remaining_nodes=["Refiner"])
        self.assertTrue(ok_enter)
        self.assertIsNone(disc_enter)
        # Last node runs to completion at 1043s; next boundary triggers abort cleanly
        now[0] = 1043.0
        ok_next, disc_next = bt.check_boundary("BlindInspector", completed_nodes=["Builder", "BlindInspector", "Refiner"], remaining_nodes=["BlindInspector"])
        self.assertFalse(ok_next)
        self.assertIsNotNone(disc_next)
        assert disc_next is not None
        self.assertTrue(disc_next["budget_exceeded"])


class TestStep6AServerAndUI(unittest.TestCase):
    def test_auth_host_origin_csp_and_health_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srv, _, port = _start_test_server(
                root,
                lambda m, k: ModelResponse(content="ok"),
                allowed_origins=("https://rengokusensei.github.io",),
            )
            try:
                tok = srv.state.token
                # 1. Missing, invalid, and query-param tokens rejected with 401
                for path, hdrs in [
                    ("/api/health", {}),
                    ("/api/health", {"Authorization": "Bearer wrong-token"}),
                    (f"/api/health?token={tok}", {}),
                    (f"/api/health?access_token={tok}", {"Authorization": f"Bearer {tok}"}),
                    (f"/api/status?bearer={tok}", {"Authorization": f"Bearer {tok}"}),
                ]:
                    st, _, _ = _http_call(port, "GET", path, headers=hdrs)
                    self.assertEqual(st, 401, f"Expected 401 for {path} with {hdrs}")

                # 2. Non-loopback Host header rejected with 403/421 (DNS rebinding guard)
                for bad_host in ("evil.com:8765", "127.0.0.1.evil.com", "localhost.attacker:80"):
                    st, _, _ = _http_call(
                        port,
                        "GET",
                        "/api/health",
                        headers={"Host": bad_host, "Authorization": f"Bearer {tok}"},
                    )
                    self.assertIn(st, (403, 421))

                # 3. Unauthorized Origin rejected with 403; allowlisted Origin echoed cleanly
                st_bad_org, _, _ = _http_call(
                    port,
                    "GET",
                    "/api/health",
                    headers={"Authorization": f"Bearer {tok}", "Origin": "https://evil.example"},
                )
                self.assertEqual(st_bad_org, 403)

                st_ok_org, hdr_ok_org, raw_health = _http_call(
                    port,
                    "GET",
                    "/api/health",
                    headers={"Authorization": f"Bearer {tok}", "Origin": "https://rengokusensei.github.io"},
                )
                self.assertEqual(st_ok_org, 200)
                self.assertEqual(hdr_ok_org.get("access-control-allow-origin"), "https://rengokusensei.github.io")
                health = json.loads(raw_health.decode("utf-8"))
                self.assertEqual(set(health.keys()), {"tier1", "tier2", "pauses", "active_run_id", "version"})
                self.assertTrue(health["tier1"]["available"])
                self.assertEqual(health["tier1"]["model"], "Jan-v3.5-4B")
                self.assertFalse(health["tier2"]["available"])
                self.assertIsNone(health["tier2"]["model"])
                self.assertTrue(health["tier2"]["reason"])
                self.assertEqual(health["version"], __version__)

                # 4. GET / returns strict CSP with per-response nonce matching inline style/script
                st1, hdr1, html1_b = _http_call(port, "GET", "/")
                st2, hdr2, _ = _http_call(port, "GET", "/")
                self.assertEqual(st1, 200)
                self.assertEqual(st2, 200)
                csp1 = hdr1.get("content-security-policy", "")
                csp2 = hdr2.get("content-security-policy", "")
                m1 = re.search(r"script-src 'nonce-([^']+)'", csp1)
                m2 = re.search(r"script-src 'nonce-([^']+)'", csp2)
                self.assertIsNotNone(m1)
                self.assertIsNotNone(m2)
                assert m1 and m2
                nonce1 = m1.group(1)
                self.assertNotEqual(nonce1, m2.group(1))
                self.assertIn("default-src 'none'", csp1)
                self.assertIn(f"style-src 'nonce-{nonce1}'", csp1)
                self.assertIn("connect-src 'self' https://rengokusensei.github.io", csp1)
                self.assertIn("frame-ancestors 'none'", csp1)
                html1 = html1_b.decode("utf-8")
                self.assertIn(f'<style nonce="{nonce1}">', html1)
                self.assertIn(f'<script nonce="{nonce1}">', html1)
            finally:
                srv.state.initiate_shutdown(1.0)
                srv.shutdown()
                srv.server_close()

    def test_sse_stream_replay_concurrency_429_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hold_gate = threading.Event()
            entered_gate = threading.Event()
            call_count = 0

            def staged_resp(msgs, kw):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    entered_gate.set()
                    hold_gate.wait(timeout=5.0)
                return ModelResponse(content="Quick answer 42", usage={"prompt_tokens": 5, "completion_tokens": 3})

            srv, _, port = _start_test_server(root, staged_resp, heartbeat_interval_s=0.1)
            try:
                tok = srv.state.token
                hdrs = {"Authorization": f"Bearer {tok}"}

                # Reject workspace override in POST /api/run
                st_ws, _, _ = _http_call(
                    port, "POST", "/api/run", headers=hdrs, body={"task": "Say hi", "workspace": "/etc"},
                )
                self.assertEqual(st_ws, 403)

                # Start run 1 (Tier 0, pauses inside Gate mock adapter)
                st_run, _, raw_run = _http_call(
                    port, "POST", "/api/run", headers=hdrs, body={"task": "Say hi", "tier": 0},
                )
                self.assertEqual(st_run, 202)
                run1 = json.loads(raw_run.decode("utf-8"))
                run_id = run1["run_id"]
                self.assertTrue(entered_gate.wait(timeout=4.0))

                # Concurrent POST /api/run returns 429 with active_run_id
                st_busy, _, raw_busy = _http_call(
                    port, "POST", "/api/run", headers=hdrs, body={"task": "Second task", "tier": 0},
                )
                self.assertEqual(st_busy, 429)
                busy = json.loads(raw_busy.decode("utf-8"))
                self.assertEqual(busy["error"], "run_in_progress")
                self.assertEqual(busy["active_run_id"], run_id)

                # Connect SSE BEFORE releasing gate to verify idle `: heartbeat\n\n` frame arrives
                sse_frames_box: List[List[Dict[str, Any]]] = []

                def _read_sse_live() -> None:
                    _, _, raw_live = _http_call(port, "GET", f"/api/stream/{run_id}", headers=hdrs)
                    sse_frames_box.append(_parse_sse_text(raw_live.decode("utf-8")))

                sse_th = threading.Thread(target=_read_sse_live, daemon=True)
                sse_th.start()
                threading.Event().wait(0.25)

                # Release gate so run1 completes cleanly
                hold_gate.set()
                sse_th.join(timeout=4.0)
                self.assertTrue(sse_frames_box)
                frames = sse_frames_box[0]
                self.assertTrue(any(f.get("event") == "heartbeat" for f in frames))
                self.assertGreaterEqual(len(frames), 3)
                ids = [f["id"] for f in frames if isinstance(f.get("id"), int)]
                self.assertEqual(ids, sorted(ids))
                self.assertEqual(frames[-1]["event"], "done")
                self.assertEqual(frames[-1]["data"]["outcome"]["answer"], "Quick answer 42")

                # Verify Last-Event-ID reconnect replays ONLY events after Last-Event-ID=1
                st_rep, _, raw_rep = _http_call(
                    port,
                    "GET",
                    f"/api/stream/{run_id}",
                    headers={**hdrs, "Last-Event-ID": "1"},
                )
                self.assertEqual(st_rep, 200)
                rep_frames = _parse_sse_text(raw_rep.decode("utf-8"))
                rep_ids = [f["id"] for f in rep_frames if isinstance(f.get("id"), int)]
                self.assertTrue(all(i > 1 for i in rep_ids))
                self.assertEqual(len(rep_ids), len(ids) - 1)

                # Test CancelToken cancellation while blocking in node 1 -> node 2 entry cancels
                hold_cancel = threading.Event()
                in_first = threading.Event()

                def cancel_resp(msgs, kw):
                    in_first.set()
                    hold_cancel.wait(timeout=5.0)
                    return ModelResponse(content='{"pattern": ""}')

                srv.state.adapter_factory = lambda _c: MockModelAdapter(cancel_resp)
                (root / "dummy.py").write_text("x = 1\n", encoding="utf-8")
                st_crun, _, raw_crun = _http_call(
                    port, "POST", "/api/run", headers=hdrs, body={"task": "Inspect dummy.py", "tier": 1},
                )
                self.assertEqual(st_crun, 202)
                crun_id = json.loads(raw_crun.decode("utf-8"))["run_id"]

                # Cancel immediately, wait briefly so cancel event + trace persistence finish
                st_cancel, _, _ = _http_call(port, "POST", f"/api/cancel/{crun_id}", headers=hdrs)
                self.assertEqual(st_cancel, 200)
                hold_cancel.set()

                st_csse, _, raw_csse = _http_call(port, "GET", f"/api/stream/{crun_id}", headers=hdrs)
                self.assertEqual(st_csse, 200)
                cframes = _parse_sse_text(raw_csse.decode("utf-8"))
                self.assertEqual(cframes[-1]["event"], "abort")
                self.assertEqual(cframes[-1]["data"]["reason"], "user_cancelled")
                self.assertEqual(cframes[-1]["data"]["status"], "interrupted")

                trace_files = list((root / ".aa_state" / "traces").glob("*.json"))
                interrupted_traces = [
                    json.loads(p.read_text(encoding="utf-8"))
                    for p in trace_files
                    if json.loads(p.read_text(encoding="utf-8")).get("status") == "interrupted"
                ]
                self.assertTrue(interrupted_traces)
            finally:
                hold_gate.set()
                srv.state.initiate_shutdown(1.0)
                srv.shutdown()
                srv.server_close()

    def test_pause_resume_circuit_breaker_shell_approval_and_undo_jail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = root / "app.py"
            app.write_text("VAL = 1\n", encoding="utf-8")
            phase = {"stage": "cb_pause"}

            def multi_resp(msgs, kw):
                sys_txt = msgs[0].content
                user_txt = msgs[1].content if len(msgs) > 1 else ""
                if phase["stage"] == "cb_pause":
                    if "Frame Flip Detector" in sys_txt:
                        return ModelResponse(content="Flip detected")
                    return ModelResponse(content=json.dumps({
                        "flip": True,
                        "expensive_irreversible": True,
                        "domain": "systems",
                        "question": "Pick latency vs throughput frame?",
                        "packets": [
                            {"axis": "Latency", "reading": "p99 bound", "claim": "Small batches", "breaks": "Drops peak throughput"},
                            {"axis": "Throughput", "reading": "Max rows/s", "claim": "Huge batches", "breaks": "Spikes p99 tail latency"},
                        ],
                    }))
                if phase["stage"] == "cb_done_or_shell":
                    if "Phi Compiler" in sys_txt:
                        return ModelResponse(content="Phi draft")
                    if kw.get("response_format") and "domain_levers" in user_txt:
                        return ModelResponse(content=json.dumps({
                            "domain": "systems",
                            "decision_rule": "Locked to Latency.",
                            "boundary_statement": "Holds under Latency; if you meant Throughput, tail latency exceeds SLA.",
                            "kill_gates": [{"name": "SyntaxCheck", "check_type": "executable", "command": "python3 -m py_compile app.py", "description": "Valid syntax"}],
                            "domain_levers": [
                                {"name": "BatchSize", "weight": 0.5, "high_anchor": "Single item", "low_anchor": "Unbounded"},
                                {"name": "Backpressure", "weight": 0.3, "high_anchor": "Bounded queue", "low_anchor": "Drop tail"},
                                {"name": "Serialization", "weight": 0.2, "high_anchor": "Binary", "low_anchor": "Verbose"},
                            ],
                            "anti_patterns": [{"name": "Buffering", "penalty": 0.5, "description": "Excess buffering"}],
                        }))
                    if "Builder" in sys_txt:
                        if "TOOL RESULT" not in user_txt and "run_shell" not in user_txt:
                            return ModelResponse(content=json.dumps({
                                "tool": "run_shell",
                                "args": {"command": "python3 -c 'print(123)'"},
                            }))
                        return ModelResponse(content='{"final": "Shell check complete."}')
                    if kw.get("response_format"):
                        return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                    return ModelResponse(content="Verified.")
                return ModelResponse(content='{"final": "Completed after shell approval."}')

            cfg_heavy = EngineConfig(heavy=True, backend=BackendConfig(model="Qwen3.5-9B"))
            srv, _, port = _start_test_server(root, multi_resp, config=cfg_heavy)
            try:
                tok = srv.state.token
                hdrs = {"Authorization": f"Bearer {tok}"}

                # Trigger circuit_breaker pause in Tier 2
                st1, _, r1_raw = _http_call(
                    port, "POST", "/api/run", headers=hdrs, body={"task": "Tune app.py latency vs throughput", "tier": 2},
                )
                self.assertEqual(st1, 202)
                rid1 = json.loads(r1_raw.decode("utf-8"))["run_id"]
                _, _, s1_raw = _http_call(port, "GET", f"/api/stream/{rid1}", headers=hdrs)
                f1 = _parse_sse_text(s1_raw.decode("utf-8"))
                self.assertEqual(f1[-1]["event"], "pause")
                cb_pause_id = f1[-1]["data"]["pause"]["pause_id"]
                self.assertEqual(f1[-1]["data"]["pause"]["kind"], "circuit_breaker")

                # /api/health reports the pending circuit_breaker pause
                _, _, h_raw = _http_call(port, "GET", "/api/health", headers=hdrs)
                health = json.loads(h_raw.decode("utf-8"))
                self.assertTrue(health["tier2"]["available"])
                self.assertEqual(health["pauses"][0]["id"], cb_pause_id)
                self.assertEqual(health["pauses"][0]["kind"], "circuit_breaker")

                # Resume circuit_breaker pause -> proceeds into Builder -> triggers shell_approval pause
                phase["stage"] = "cb_done_or_shell"
                st_res1, _, res1_raw = _http_call(
                    port, "POST", f"/api/resume/{cb_pause_id}", headers=hdrs, body={"answer": "Latency"},
                )
                self.assertEqual(st_res1, 202)
                rid2 = json.loads(res1_raw.decode("utf-8"))["run_id"]
                _, _, s2_raw = _http_call(port, "GET", f"/api/stream/{rid2}", headers=hdrs)
                f2 = _parse_sse_text(s2_raw.decode("utf-8"))
                self.assertEqual(f2[-1]["event"], "pause")
                sh_pause_id = f2[-1]["data"]["pause"]["pause_id"]
                self.assertEqual(f2[-1]["data"]["pause"]["kind"], "shell_approval")

                # Resume shell_approval with approve=True -> completes
                phase["stage"] = "done"
                st_res2, _, res2_raw = _http_call(
                    port, "POST", f"/api/resume/{sh_pause_id}", headers=hdrs, body={"approve": True},
                )
                self.assertEqual(st_res2, 202)
                rid3 = json.loads(res2_raw.decode("utf-8"))["run_id"]
                _, _, s3_raw = _http_call(port, "GET", f"/api/stream/{rid3}", headers=hdrs)
                f3 = _parse_sse_text(s3_raw.decode("utf-8"))
                self.assertEqual(f3[-1]["event"], "done")
                tx_run = f3[-1]["data"]["outcome"]["tx_id"]

                # GET /api/status returns Engine Receipt for completed run
                st_stat, _, stat_raw = _http_call(port, "GET", f"/api/status?tx_id={tx_run}", headers=hdrs)
                self.assertEqual(st_stat, 200)
                stat = json.loads(stat_raw.decode("utf-8"))
                self.assertIn("=== ENGINE RECEIPT ===", stat["receipt"])

                # Audit /api/undo jail enforcement (403 on path escape) and valid tx_id undo (200)
                audit = AuditStore(root)
                tx_edit = audit.new_tx_id("web")
                audit.snapshot_before(tx_edit, app, node="Builder")
                app.write_text("VAL = 999\n", encoding="utf-8")
                audit.finalize_tx_file(tx_edit, app, node="Builder")

                st_esc, _, _ = _http_call(
                    port, "POST", "/api/undo", headers=hdrs, body={"path": "../../etc/passwd"},
                )
                self.assertEqual(st_esc, 403)

                st_tx_esc, _, _ = _http_call(
                    port, "POST", "/api/undo", headers=hdrs, body={"tx_id": "../evil"},
                )
                self.assertEqual(st_tx_esc, 403)

                st_undo, _, undo_raw = _http_call(
                    port, "POST", "/api/undo", headers=hdrs, body={"tx_id": tx_edit},
                )
                self.assertEqual(st_undo, 200)
                self.assertTrue(json.loads(undo_raw.decode("utf-8"))["ok"])
                self.assertEqual(app.read_text(encoding="utf-8"), "VAL = 1\n")
            finally:
                srv.state.initiate_shutdown(1.0)
                srv.shutdown()
                srv.server_close()

    def test_web_ui_security_static_audit_and_js_syntax(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        html_path = repo_root / "advanced_analysis" / "web" / "index.html"
        self.assertTrue(html_path.is_file())
        content = html_path.read_text(encoding="utf-8")

        self.assertNotIn("localStorage", content)
        self.assertNotIn("innerHTML", content)
        self.assertNotIn("outerHTML", content)
        self.assertNotIn("insertAdjacentHTML", content)
        self.assertNotIn("document.write", content)
        self.assertIn("sessionStorage", content)
        self.assertIn("Last-Event-ID", content)
        self.assertIn("Tier 1 (Local 4B — Validated)", content)
        self.assertIn("Tier 2 (--heavy 9B / Cloud — Experimental on Local 4GB)", content)

        res = asyncio.run(diagnostics(repo_root, "advanced_analysis/web/index.html"))
        self.assertTrue(res.ok, f"index.html failed JS inline diagnostics: {res.data}")
        self.assertEqual(res.data["total_diagnostics"], 0)

    def test_cli_serve_help_and_graceful_shutdown(self) -> None:
        from advanced_analysis.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["serve", "--host", "127.0.0.1", "--port", "9001", "--workspace", "."])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 9001)
        self.assertEqual(args.workspace, ".")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate_ready = threading.Event()
            release = threading.Event()

            def slow_resp(msgs, kw):
                gate_ready.set()
                release.wait(timeout=4.0)
                return ModelResponse(content='{"pattern": ""}')

            srv, _, _ = _start_test_server(root, slow_resp)
            try:
                (root / "work.py").write_text("x = 1\n", encoding="utf-8")
                rs = srv.state.start_run("Inspect work.py", tier=1)
                self.assertTrue(gate_ready.wait(timeout=3.0))
                srv.state.initiate_shutdown(max_wait_s=2.0)
                release.set()
                if rs.thread:
                    rs.thread.join(timeout=2.0)
                self.assertIn(rs.status, ("interrupted", "completed"))
                self.assertTrue(rs.stream_closed)
                ev_names = [ev[1] for ev in rs.events]
                self.assertIn("shutdown", ev_names)
            finally:
                release.set()
                srv.shutdown()
                srv.server_close()
