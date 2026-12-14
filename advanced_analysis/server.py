"""Pure-stdlib local HTTP/SSE daemon for ADVANCED ANALYSIS (`aa serve`)."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import signal
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple
import urllib.parse

from advanced_analysis import __version__
from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.core import CancelToken, ProgressEvent, WorkspaceDaemonLock
from advanced_analysis.llm import ModelAdapter, OpenAICompatAdapter, probe_endpoint
from advanced_analysis.reasoner import (
    CheckpointStaleError,
    list_pauses,
    list_runs,
    load_pause,
    resume_task,
    run_task,
    verify_pause_freshness,
)
from advanced_analysis.safety.audit import AuditStore
from advanced_analysis.tools.fs_tools import resolve_in_workspace

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
QUERY_TOKEN_KEYS = frozenset({"token", "access_token", "api_token", "bearer", "auth"})
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
MAX_REQUEST_BODY_BYTES = 1024 * 1024
MAX_SSE_REPLAY_EVENTS = 200
DEFAULT_HEARTBEAT_S = 15.0


def normalize_origin(raw_origin: str) -> Optional[str]:
    """Validate and normalize an HTTP/HTTPS Origin header without path/query."""
    txt = (raw_origin or "").strip()
    if not txt or txt.lower() == "null":
        return None
    parsed = urllib.parse.urlparse(txt)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return None
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def extract_host_hostname(host_header: str) -> Optional[str]:
    """Extract lowercase hostname from HTTP Host header, rejecting malformed values."""
    raw = (host_header or "").strip()
    if not raw or any(ch.isspace() for ch in raw) or "@" in raw or "/" in raw or "\\" in raw:
        return None
    if raw.startswith("["):
        end = raw.find("]")
        if end <= 1:
            return None
        addr = raw[1:end].lower()
        rest = raw[end + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return None
        return addr
    if raw.count(":") > 1:
        return None
    if ":" in raw:
        host_part, port_part = raw.split(":", 1)
        if not host_part or not port_part.isdigit():
            return None
        port_num = int(port_part)
        if port_num < 1 or port_num > 65535:
            return None
        return host_part.lower()
    return raw.lower()


@dataclass
class RunSession:
    """In-memory handle + bounded SSE replay buffer for one background run/resume."""

    run_id: str
    task_text: str
    tier: Any
    status: str = "running"
    cancel_token: CancelToken = field(default_factory=CancelToken)
    events: Deque[Tuple[int, str, Dict[str, Any]]] = field(
        default_factory=lambda: deque(maxlen=MAX_SSE_REPLAY_EVENTS)
    )
    next_seq: int = 1
    cond: threading.Condition = field(default_factory=threading.Condition)
    outcome: Optional[Dict[str, Any]] = None
    pause_id: Optional[str] = None
    error: str = ""
    stream_closed: bool = False
    created_at: float = field(default_factory=time.time)
    thread: Optional[threading.Thread] = None

    def snapshot(
        self,
    ) -> Tuple[str, Optional[Dict[str, Any]], str, Optional[str], int, Optional[Dict[str, Any]]]:
        """Return a consistent lock-protected view of session status, outcome, pause_id, error, and events."""
        with self.cond:
            last_ev = self.events[-1][2] if self.events else None
            return self.status, self.outcome, self.pause_id, self.error, len(self.events), last_ev

    def append_event(self, event_name: str, payload: Dict[str, Any]) -> int:
        with self.cond:
            seq = self.next_seq
            self.next_seq += 1
            enriched = {"seq": seq, "run_id": self.run_id, **payload}
            self.events.append((seq, event_name, enriched))
            self.cond.notify_all()
            return seq

    def close_stream(
        self,
        event_name: str,
        payload: Dict[str, Any],
        *,
        status: Optional[str] = None,
        outcome: Optional[Dict[str, Any]] = None,
        pause_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> int:
        with self.cond:
            if outcome is not None:
                self.outcome = outcome
            if pause_id is not None:
                self.pause_id = pause_id
            if error is not None:
                self.error = error
            if status is not None:
                self.status = status
            seq = self.next_seq
            self.next_seq += 1
            enriched = {"seq": seq, "run_id": self.run_id, **payload}
            self.events.append((seq, event_name, enriched))
            self.stream_closed = True
            self.cond.notify_all()
            return seq


class ServerState:
    """Thread-safe coordinator owning fixed workspace_root, auth token, and active runs."""

    def __init__(
        self,
        workspace_root: Path,
        config: EngineConfig,
        *,
        token: Optional[str] = None,
        bind_host: str = "127.0.0.1",
        allowed_origins: Sequence[str] = (),
        max_concurrent_runs: Optional[int] = None,
        heartbeat_interval_s: float = DEFAULT_HEARTBEAT_S,
        adapter_factory: Optional[Callable[[EngineConfig], ModelAdapter]] = None,
        web_root: Optional[Path] = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.config = config
        self.token = (token or os.environ.get("AA_API_TOKEN", "")).strip() or secrets.token_urlsafe(32)
        self.bind_host = bind_host
        self.allowed_hosts = set(LOOPBACK_HOSTS)
        if bind_host and bind_host not in ("0.0.0.0", "::"):
            self.allowed_hosts.add(bind_host.strip("[]").lower())
        self.allowed_origins: List[str] = []
        for raw in allowed_origins:
            norm = normalize_origin(raw)
            if norm and norm not in self.allowed_origins:
                self.allowed_origins.append(norm)
        if max_concurrent_runs is None:
            max_concurrent_runs = int(os.environ.get("AA_MAX_CONCURRENT_RUNS", "1") or "1")
        self.max_concurrent_runs = max(1, int(max_concurrent_runs))
        self.heartbeat_interval_s = max(0.05, float(heartbeat_interval_s))
        self.adapter_factory = adapter_factory or (lambda cfg: OpenAICompatAdapter(cfg.backend))
        self.web_root = (web_root or (Path(__file__).resolve().parent / "web")).resolve()
        self.lock = threading.Lock()
        self.runs: Dict[str, RunSession] = {}
        self.shutting_down = threading.Event()
        self._port_hint: int = 8765

    def is_origin_allowed(self, raw_origin: str) -> Optional[str]:
        norm = normalize_origin(raw_origin)
        if not norm:
            return None
        parsed = urllib.parse.urlparse(norm)
        hostname = (parsed.hostname or "").lower()
        if hostname in LOOPBACK_HOSTS:
            return norm
        if norm in self.allowed_origins:
            return norm
        return None

    def active_run_ids(self) -> List[str]:
        with self.lock:
            return [rid for rid, r in self.runs.items() if r.status == "running"]

    def get_run(self, run_id: str) -> Optional[RunSession]:
        with self.lock:
            return self.runs.get(run_id)

    def _build_run_config(self, tier: Any, frontier: bool = False) -> EngineConfig:
        base_cfg = self.config
        backend = base_cfg.backend
        if tier == 2 and base_cfg.backend.tier2_base_url:
            tier2_mdl = base_cfg.backend.tier2_model or base_cfg.backend.heavy_model or base_cfg.backend.model
            backend = BackendConfig(
                preset=base_cfg.backend.preset,
                base_url=base_cfg.backend.tier2_base_url,
                model=tier2_mdl,
                heavy_model=base_cfg.backend.heavy_model,
                fast_base_url=base_cfg.backend.fast_base_url,
                fast_model=base_cfg.backend.fast_model,
                tier2_base_url=base_cfg.backend.tier2_base_url,
                tier2_model=base_cfg.backend.tier2_model,
                tier2_api_key=base_cfg.backend.tier2_api_key,
                api_key=base_cfg.backend.tier2_api_key or base_cfg.backend.api_key,
                timeout_seconds=base_cfg.backend.timeout_seconds,
                idle_timeout_seconds=base_cfg.backend.idle_timeout_seconds,
                supports_vision=base_cfg.backend.supports_vision,
                supports_tools=base_cfg.backend.supports_tools,
            )
        return EngineConfig(
            profile=base_cfg.profile,
            heavy=base_cfg.heavy or (tier == 2),
            builder_enable_thinking=base_cfg.builder_enable_thinking,
            max_council_steps=base_cfg.max_council_steps,
            max_tool_turns=base_cfg.max_tool_turns,
            max_frontier_hypotheses=base_cfg.max_frontier_hypotheses,
            candidate_branches_k=base_cfg.candidate_branches_k,
            max_concurrent_llm=base_cfg.max_concurrent_llm,
            parallel_slots=base_cfg.parallel_slots,
            enable_vision_checks=base_cfg.enable_vision_checks,
            enable_two_stage_json=base_cfg.enable_two_stage_json,
            enable_axiom_breaker=base_cfg.enable_axiom_breaker or frontier,
            allow_pairwise_llm=base_cfg.allow_pairwise_llm,
            stage_a_budgets=dict(base_cfg.stage_a_budgets),
            tier_budgets={k: dict(v) for k, v in base_cfg.tier_budgets.items()},
            skill_path=base_cfg.skill_path,
            backend=backend,
        )

    def start_run(self, task_text: str, *, tier: Any = "auto", frontier: bool = False) -> RunSession:
        run_id = f"run_{int(time.time() * 1000)}_{secrets.token_hex(3)}"
        session = RunSession(run_id=run_id, task_text=task_text, tier=tier)
        with self.lock:
            self.runs[run_id] = session

        def _worker() -> None:
            run_cfg = self._build_run_config(tier, frontier=frontier)
            adapter = self.adapter_factory(run_cfg)

            def _on_event(ev: ProgressEvent) -> None:
                session.append_event("progress", ev.to_dict())

            try:
                out = asyncio.run(
                    run_task(
                        task_text,
                        root=self.workspace_root,
                        adapter=adapter,
                        config=run_cfg,
                        tier_override=tier,
                        on_event=_on_event,
                        cancel_token=session.cancel_token,
                    )
                )
                self._finish_session(session, out)
            except Exception as exc:
                self._fail_session(session, exc)

        th = threading.Thread(target=_worker, name=f"aa-worker-{run_id}", daemon=True)
        session.thread = th
        th.start()
        return session

    def start_resume(
        self,
        pause_id: str,
        *,
        approve: bool = False,
        approve_for_run: bool = False,
        answer: Optional[str] = None,
        force: bool = False,
        paused_tier: Any = "auto",
    ) -> RunSession:
        run_id = f"run_{int(time.time() * 1000)}_{secrets.token_hex(3)}"
        session = RunSession(run_id=run_id, task_text=f"resume:{pause_id}", tier=paused_tier)
        with self.lock:
            self.runs[run_id] = session

        def _worker() -> None:
            run_cfg = self._build_run_config(paused_tier)
            adapter = self.adapter_factory(run_cfg)

            def _on_event(ev: ProgressEvent) -> None:
                session.append_event("progress", ev.to_dict())

            try:
                out = asyncio.run(
                    resume_task(
                        pause_id,
                        root=self.workspace_root,
                        adapter=adapter,
                        config=run_cfg,
                        approve=approve,
                        approve_for_run=approve_for_run,
                        answer=answer,
                        force=force,
                        on_event=_on_event,
                        cancel_token=session.cancel_token,
                    )
                )
                self._finish_session(session, out)
            except Exception as exc:
                self._fail_session(session, exc)

        th = threading.Thread(target=_worker, name=f"aa-resume-{run_id}", daemon=True)
        session.thread = th
        th.start()
        return session

    def _fail_session(self, session: RunSession, exc: Exception) -> None:
        err_msg = f"{type(exc).__name__}: {exc}"
        session.close_stream(
            "abort",
            {
                "event": "abort",
                "reason": err_msg,
                "status": "error",
                "run_status": "failed",
                "verification_status": "unverified",
                "budget_soft_overrun_s": 0.0,
                "skipped_nodes": [],
                "defects": [err_msg],
                "resumable": False,
                "checkpoint_id": None,
            },
            status="error",
            error=err_msg,
        )

    def _finish_session(self, session: RunSession, outcome: Dict[str, Any]) -> None:
        status = str(outcome.get("status", "completed"))
        ortho = {
            "run_status": outcome.get("run_status", "completed"),
            "verification_status": outcome.get("verification_status", "unverified"),
            "verification_note": str(outcome.get("verification_note") or ""),
            "budget_soft_overrun_s": outcome.get("budget_soft_overrun_s", 0.0),
            "skipped_nodes": list(outcome.get("skipped_nodes") or []),
            "defects": list(outcome.get("defects") or []),
        }
        if status == "paused":
            pause = outcome.get("pause") or {}
            pid = str(pause.get("pause_id", ""))
            session.close_stream(
                "pause",
                {
                    "event": "pause",
                    "status": "paused",
                    **ortho,
                    "run_status": "paused",
                    "pause": pause,
                    "outcome": outcome,
                },
                status="paused",
                outcome=outcome,
                pause_id=pid,
            )
            return
        if status == "interrupted" or session.cancel_token.is_cancelled:
            reason = str(outcome.get("cancel_reason") or session.cancel_token.reason or "user_cancelled")
            ckpt_id = outcome.get("checkpoint_id")
            session.close_stream(
                "abort",
                {
                    "event": "abort",
                    "reason": reason,
                    "status": "interrupted",
                    **ortho,
                    "resumable": bool(outcome.get("resumable", bool(ckpt_id))),
                    "checkpoint_id": ckpt_id,
                    "outcome": outcome,
                },
                status="interrupted",
                outcome=outcome,
                pause_id=str(ckpt_id) if ckpt_id else None,
            )
            return
        session.close_stream(
            "done",
            {
                "event": "done",
                "status": status,
                **ortho,
                "outcome": outcome,
            },
            status=status,
            outcome=outcome,
        )

    def build_health_payload(self) -> Dict[str, Any]:
        adapter = self.adapter_factory(self.config)
        is_http = isinstance(adapter, OpenAICompatAdapter)
        if is_http:
            t1_probe = probe_endpoint(self.config.backend.base_url, self.config.backend.api_key, timeout=1)
            t1_ok = bool(t1_probe.get("ok"))
        else:
            t1_ok = True

        tier2_ok = False
        tier2_model: Optional[str] = None
        tier2_reason = self.config.tier2_reason()
        if self.config.is_tier2_configured():
            tier2_model = self.config.tier2_model_name()
            t2_url = (self.config.backend.tier2_base_url or "").strip()
            if is_http and t2_url:
                t2_probe = probe_endpoint(
                    t2_url,
                    self.config.backend.tier2_api_key or self.config.backend.api_key,
                    timeout=1,
                )
                tier2_ok = bool(t2_probe.get("ok"))
                if not tier2_ok:
                    tier2_reason = f"Tier 2 backend unavailable: {t2_probe.get('error', 'unreachable')}"
            else:
                tier2_ok = t1_ok
                if not tier2_ok:
                    tier2_reason = "Configured heavy backend is unreachable."

        now = time.time()
        pauses = [
            {
                "id": p.pause_id,
                "kind": p.kind,
                "age_s": max(0, int(now - float(p.created_at))),
            }
            for p in list_pauses(self.workspace_root, unresolved_only=True)
        ]
        active = self.active_run_ids()
        return {
            "tier1": {"available": t1_ok, "model": self.config.backend.model},
            "tier2": {"available": tier2_ok, "model": tier2_model, "reason": tier2_reason},
            "pauses": pauses,
            "active_run_id": active[0] if active else None,
            "version": __version__,
        }

    def initiate_shutdown(self, max_wait_s: float = 5.0) -> None:
        self.shutting_down.set()
        with self.lock:
            sessions = list(self.runs.values())
        threads: List[threading.Thread] = []
        for rs in sessions:
            if rs.status == "running":
                rs.cancel_token.cancel("server_shutdown")
                rs.append_event("shutdown", {"event": "shutdown", "reason": "server_shutdown"})
                if rs.thread is not None and rs.thread.is_alive():
                    threads.append(rs.thread)
        deadline = time.monotonic() + max_wait_s
        for th in threads:
            rem = max(0.05, deadline - time.monotonic())
            th.join(timeout=rem)
        for rs in sessions:
            with rs.cond:
                if rs.status == "running":
                    rs.status = "interrupted"
                closed = rs.stream_closed
                cur_status = rs.status
            if not closed:
                rs.close_stream("shutdown", {"event": "shutdown", "reason": "server_shutdown", "status": cur_status})


class AdvancedAnalysisHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying shared ServerState and clean daemon threads."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], state: ServerState) -> None:
        self.state = state
        super().__init__(server_address, AdvancedAnalysisHandler)
        state._port_hint = int(self.server_address[1])


class AdvancedAnalysisHandler(BaseHTTPRequestHandler):
    """Stdlib request handler enforcing Host, Origin, CSP, and Bearer perimeter."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request stderr logs that interfere with terminal UX
        return

    @property
    def state(self) -> ServerState:
        return self.server.state  # type: ignore[attr-defined]

    def _security_check(self) -> Tuple[bool, Optional[str]]:
        host_val = self.headers.get("Host", "")
        hostname = extract_host_hostname(host_val)
        if not hostname or hostname not in self.state.allowed_hosts:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid_host"})
            return False, None

        raw_origin = self.headers.get("Origin")
        allowed_origin: Optional[str] = None
        if raw_origin is not None:
            allowed_origin = self.state.is_origin_allowed(raw_origin)
            if allowed_origin is None:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "origin_not_allowed"})
                return False, None
        return True, allowed_origin

    def _authenticate(self, parsed_url: urllib.parse.ParseResult, allowed_origin: Optional[str]) -> bool:
        qs = urllib.parse.parse_qs(parsed_url.query, keep_blank_values=True)
        if any(k.lower() in QUERY_TOKEN_KEYS for k in qs):
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "token_in_query_forbidden"},
                allowed_origin=allowed_origin,
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return False

        auth_hdr = self.headers.get("Authorization", "")
        scheme, _, token_val = auth_hdr.partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(token_val.strip(), self.state.token):
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "unauthorized"},
                allowed_origin=allowed_origin,
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return False
        return True

    def _write_cors_headers(self, allowed_origin: Optional[str]) -> None:
        if allowed_origin:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, Last-Event-ID")
            self.send_header("Access-Control-Expose-Headers", "Content-Type")
            if self.headers.get("Access-Control-Request-Private-Network", "").lower() == "true":
                self.send_header("Access-Control-Allow-Private-Network", "true")

    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        *,
        allowed_origin: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        raw = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self._write_cors_headers(allowed_origin)
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _read_json_body(self, allowed_origin: Optional[str]) -> Optional[Dict[str, Any]]:
        raw_len = self.headers.get("Content-Length", "0").strip()
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"}, allowed_origin=allowed_origin)
            return None
        if length < 0 or length > MAX_REQUEST_BODY_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body_too_large"}, allowed_origin=allowed_origin)
            return None
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8") if raw.strip() else "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"}, allowed_origin=allowed_origin)
            return None
        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "json_object_required"}, allowed_origin=allowed_origin)
            return None
        if "workspace" in data or "root" in data:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "workspace_override_forbidden"},
                allowed_origin=allowed_origin,
            )
            return None
        return data

    def do_OPTIONS(self) -> None:
        ok, allowed_origin = self._security_check()
        if not ok:
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._write_cors_headers(allowed_origin)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        ok, allowed_origin = self._security_check()
        if not ok:
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._serve_index_html(allowed_origin)
            return

        if not path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, allowed_origin=allowed_origin)
            return

        if not self._authenticate(parsed, allowed_origin):
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, self.state.build_health_payload(), allowed_origin=allowed_origin)
            return

        if path == "/api/status":
            self._handle_status(parsed, allowed_origin)
            return

        if path.startswith("/api/stream/"):
            run_id = urllib.parse.unquote(path[len("/api/stream/") :])
            self._handle_stream(run_id, allowed_origin)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, allowed_origin=allowed_origin)

    def do_POST(self) -> None:
        ok, allowed_origin = self._security_check()
        if not ok:
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if not path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, allowed_origin=allowed_origin)
            return
        if not self._authenticate(parsed, allowed_origin):
            return

        if path == "/api/run":
            self._handle_run(allowed_origin)
            return
        if path == "/api/undo":
            self._handle_undo(allowed_origin)
            return
        if path.startswith("/api/cancel/"):
            run_id = urllib.parse.unquote(path[len("/api/cancel/") :])
            self._handle_cancel(run_id, allowed_origin)
            return
        if path.startswith("/api/resume/"):
            pause_id = urllib.parse.unquote(path[len("/api/resume/") :])
            self._handle_resume(pause_id, allowed_origin)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, allowed_origin=allowed_origin)

    def _serve_index_html(self, allowed_origin: Optional[str]) -> None:
        index_path = self.state.web_root / "index.html"
        if not index_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "web_ui_missing"}, allowed_origin=allowed_origin)
            return
        nonce = secrets.token_urlsafe(18)
        html_txt = index_path.read_text(encoding="utf-8").replace("__AA_CSP_NONCE__", nonce)
        connect_sources = ["'self'"] + list(self.state.allowed_origins)
        csp = (
            f"default-src 'none'; "
            f"script-src 'nonce-{nonce}'; "
            f"style-src 'nonce-{nonce}'; "
            f"connect-src {' '.join(connect_sources)}; "
            f"img-src 'self' data:; "
            f"base-uri 'none'; "
            f"frame-ancestors 'none'"
        )
        raw = html_txt.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Content-Security-Policy", csp)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self._write_cors_headers(allowed_origin)
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _handle_run(self, allowed_origin: Optional[str]) -> None:
        body = self._read_json_body(allowed_origin)
        if body is None:
            return
        task_text = str(body.get("task", "")).strip()
        if not task_text:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "task_required"}, allowed_origin=allowed_origin)
            return
        raw_tier = body.get("tier", "auto")
        if raw_tier not in ("auto", 0, 1, 2, "0", "1", "2"):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_tier"}, allowed_origin=allowed_origin)
            return
        tier: Any = "auto" if raw_tier == "auto" else int(raw_tier)
        if tier == 2 and not self.state.config.is_tier2_configured():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "tier2_unavailable", "reason": self.state.config.tier2_reason()},
                allowed_origin=allowed_origin,
            )
            return

        with self.state.lock:
            active = [rid for rid, r in self.state.runs.items() if r.status == "running"]
            if len(active) >= self.state.max_concurrent_runs:
                self._send_json(
                    HTTPStatus.TOO_MANY_REQUESTS,
                    {"error": "run_in_progress", "active_run_id": active[0]},
                    allowed_origin=allowed_origin,
                )
                return

        frontier = bool(body.get("frontier", False))
        session = self.state.start_run(task_text, tier=tier, frontier=frontier)
        self._send_json(
            HTTPStatus.ACCEPTED,
            {
                "run_id": session.run_id,
                "status": session.status,
                "stream_url": f"/api/stream/{session.run_id}",
            },
            allowed_origin=allowed_origin,
        )

    def _handle_cancel(self, run_id: str, allowed_origin: Optional[str]) -> None:
        if not SAFE_ID_RE.match(run_id):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_run_id"}, allowed_origin=allowed_origin)
            return
        session = self.state.get_run(run_id)
        if session is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, allowed_origin=allowed_origin)
            return
        session.cancel_token.cancel("user_cancelled")
        with session.cond:
            session.cond.notify_all()
        self._send_json(
            HTTPStatus.OK,
            {"ok": True, "run_id": run_id, "status": session.status, "cancelling": True},
            allowed_origin=allowed_origin,
        )

    def _handle_resume(self, pause_id: str, allowed_origin: Optional[str]) -> None:
        if not SAFE_ID_RE.match(pause_id):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid_pause_id"}, allowed_origin=allowed_origin)
            return
        body = self._read_json_body(allowed_origin)
        if body is None:
            return

        with self.state.lock:
            active = [rid for rid, r in self.state.runs.items() if r.status == "running"]
            if len(active) >= self.state.max_concurrent_runs:
                self._send_json(
                    HTTPStatus.TOO_MANY_REQUESTS,
                    {"error": "run_in_progress", "active_run_id": active[0]},
                    allowed_origin=allowed_origin,
                )
                return

        force = bool(body.get("force", False))
        try:
            pause = load_pause(self.state.workspace_root, pause_id)
        except FileNotFoundError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "pause_not_found"}, allowed_origin=allowed_origin)
            return
        fresh, changed = verify_pause_freshness(self.state.workspace_root, pause, force=force)
        if not fresh:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": "checkpoint_stale", "changed_files": changed},
                allowed_origin=allowed_origin,
            )
            return

        approve = bool(body.get("approve", False))
        approve_for_run = bool(body.get("approve_for_run", False))
        raw_ans = body.get("answer")
        answer = str(raw_ans) if raw_ans is not None and str(raw_ans).strip() else None
        paused_tier = (pause.state_dict.get("namespaces", {}).get("gate", {}) or {}).get("tier", "auto")
        session = self.state.start_resume(
            pause_id,
            approve=approve,
            approve_for_run=approve_for_run,
            answer=answer,
            force=force,
            paused_tier=paused_tier,
        )
        self._send_json(
            HTTPStatus.ACCEPTED,
            {
                "run_id": session.run_id,
                "pause_id": pause_id,
                "status": session.status,
                "stream_url": f"/api/stream/{session.run_id}",
            },
            allowed_origin=allowed_origin,
        )

    def _handle_status(self, parsed: urllib.parse.ParseResult, allowed_origin: Optional[str]) -> None:
        from advanced_analysis.cli import format_stealth_output, render_engine_receipt

        qs = urllib.parse.parse_qs(parsed.query)
        req_tx = (qs.get("tx_id") or [""])[0].strip()
        req_run = (qs.get("run_id") or [""])[0].strip()

        detail_outcome: Optional[Dict[str, Any]] = None
        if req_run:
            if not SAFE_ID_RE.match(req_run):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid_run_id"}, allowed_origin=allowed_origin)
                return
            rs = self.state.get_run(req_run)
            if rs and rs.outcome:
                detail_outcome = rs.outcome
        elif req_tx:
            if not SAFE_ID_RE.match(req_tx):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid_tx_id"}, allowed_origin=allowed_origin)
                return
            trace_file = self.state.workspace_root / ".aa_state" / "traces" / f"{req_tx}.json"
            if trace_file.is_file():
                detail_outcome = json.loads(trace_file.read_text(encoding="utf-8"))

        runs = list_runs(self.state.workspace_root, limit=15)
        pauses = [p.to_dict() for p in list_pauses(self.state.workspace_root, unresolved_only=True)]
        audit = AuditStore(self.state.workspace_root)
        txs = audit.list_transactions()[:20]
        active = self.state.active_run_ids()
        payload: Dict[str, Any] = {
            "active_run_id": active[0] if active else None,
            "runs": [
                {
                    "tx_id": r.get("tx_id"),
                    "status": r.get("status"),
                    "tier": r.get("tier"),
                    "task_text": r.get("task_text"),
                    "timestamp": r.get("timestamp"),
                    "boundary_statement": r.get("boundary_statement", ""),
                    "budget": r.get("budget", {}),
                }
                for r in runs
            ],
            "pauses": [
                {
                    "pause_id": p.get("pause_id"),
                    "kind": p.get("kind"),
                    "prompt_to_user": p.get("prompt_to_user"),
                    "approval_details": p.get("approval_details", {}),
                    "resume_node": p.get("resume_node"),
                    "created_at": p.get("created_at"),
                }
                for p in pauses
            ],
            "transactions": txs,
        }
        if detail_outcome is not None:
            payload["detail"] = detail_outcome
            payload["stealth"] = format_stealth_output(detail_outcome)
            payload["receipt"] = render_engine_receipt(detail_outcome, model=self.state.config.backend.model)
        self._send_json(HTTPStatus.OK, payload, allowed_origin=allowed_origin)

    def _handle_undo(self, allowed_origin: Optional[str]) -> None:
        body = self._read_json_body(allowed_origin)
        if body is None:
            return
        raw_path = body["path"] if "path" in body and body["path"] is not None else None
        tx_id = str(body.get("tx_id") or "").strip()
        status, payload = safe_undo_in_workspace(
            self.state.workspace_root,
            tx_id=tx_id,
            path=None if raw_path is None else str(raw_path),
            force=bool(body.get("force", False)),
        )
        self._send_json(status, payload, allowed_origin=allowed_origin)

    def _handle_stream(self, run_id: str, allowed_origin: Optional[str]) -> None:
        if not SAFE_ID_RE.match(run_id):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_run_id"}, allowed_origin=allowed_origin)
            return
        session = self.state.get_run(run_id)
        if session is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, allowed_origin=allowed_origin)
            return

        raw_last_id = self.headers.get("Last-Event-ID", "0").strip()
        try:
            sent_seq = max(0, int(raw_last_id))
        except ValueError:
            sent_seq = 0

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._write_cors_headers(allowed_origin)
        self.end_headers()
        self.close_connection = True

        try:
            while True:
                pending: List[Tuple[int, str, Dict[str, Any]]] = []
                done = False
                with session.cond:
                    pending = [item for item in session.events if item[0] > sent_seq]
                    if not pending and not session.stream_closed and not self.state.shutting_down.is_set():
                        session.cond.wait(timeout=self.state.heartbeat_interval_s)
                        pending = [item for item in session.events if item[0] > sent_seq]
                    done = session.stream_closed and not pending

                if pending:
                    for seq, ev_name, payload in pending:
                        frame = f"id: {seq}\nevent: {ev_name}\ndata: {json.dumps(payload, default=str)}\n\n"
                        self.wfile.write(frame.encode("utf-8"))
                        sent_seq = seq
                    self.wfile.flush()
                elif not done:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()

                if done:
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def safe_undo_in_workspace(
    workspace_root: Path,
    *,
    tx_id: str = "",
    path: Optional[str] = None,
    force: bool = False,
) -> Tuple[HTTPStatus, Dict[str, Any]]:
    """Validate optional path/tx_id/manifest inside workspace_root before calling AuditStore.undo."""
    ws = workspace_root.resolve()
    if path is not None:
        try:
            resolve_in_workspace(ws, str(path))
        except PermissionError as exc:
            return HTTPStatus.FORBIDDEN, {"error": "path_outside_workspace", "detail": str(exc)}

    clean_tx = (tx_id or "").strip()
    if clean_tx and not SAFE_ID_RE.match(clean_tx):
        return HTTPStatus.FORBIDDEN, {"error": "invalid_tx_id"}

    audit = AuditStore(ws)
    # Enforce workspace jail across manifest entries before mutating anything
    txs = audit.list_transactions()
    target_tx = None
    for t in txs:
        if clean_tx and t.get("tx_id") == clean_tx:
            target_tx = t
            break
        if not clean_tx and not t.get("undone", False):
            target_tx = t
            break
    if target_tx is not None:
        for item in target_tx.get("files", []):
            try:
                resolve_in_workspace(ws, str(item.get("path", "")))
            except PermissionError as exc:
                return HTTPStatus.FORBIDDEN, {"error": "path_outside_workspace", "detail": str(exc)}

    res = audit.undo(clean_tx or None, force=bool(force))
    status = HTTPStatus.OK if res.ok else (HTTPStatus.CONFLICT if res.exit_code == 2 else HTTPStatus.BAD_REQUEST)
    return status, {"ok": res.ok, "data": res.data, "error": res.error, "tx_id": res.tx_id}


def _run_summary_from_session(rs: RunSession) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    st, outcome, rs_pause_id, err, ev_count, last_ev = rs.snapshot()
    pause_id = (
        rs_pause_id
        or ((outcome or {}).get("pause") or {}).get("pause_id")
        or (outcome or {}).get("checkpoint_id")
        or None
    )
    summary = {
        "run_id": rs.run_id,
        "status": st,
        "pause_id": pause_id,
        "checkpoint_id": pause_id if st == "interrupted" else None,
        "resumable": bool((outcome or {}).get("resumable", False)),
        "error": err,
        "event_count": ev_count,
        "last_event": last_ev,
    }
    return summary, outcome


def build_status_snapshot(
    state: ServerState,
    *,
    run_id: str = "",
    tx_id: str = "",
) -> Tuple[HTTPStatus, Dict[str, Any]]:
    """Collect runs, unresolved pauses, audited transactions, and optional run/tx detail."""
    from advanced_analysis.cli import format_stealth_output, render_engine_receipt

    clean_run = (run_id or "").strip()
    clean_tx = (tx_id or "").strip()
    target_rs: Optional[RunSession] = None
    detail_outcome: Optional[Dict[str, Any]] = None
    if clean_run:
        if not SAFE_ID_RE.match(clean_run):
            return HTTPStatus.FORBIDDEN, {"error": "invalid_run_id"}
        target_rs = state.get_run(clean_run)
        if target_rs is None:
            return HTTPStatus.NOT_FOUND, {"error": "run_not_found", "run_id": clean_run}
    elif clean_tx:
        if not SAFE_ID_RE.match(clean_tx):
            return HTTPStatus.FORBIDDEN, {"error": "invalid_tx_id"}
        trace_file = state.workspace_root / ".aa_state" / "traces" / f"{clean_tx}.json"
        if trace_file.is_file():
            detail_outcome = json.loads(trace_file.read_text(encoding="utf-8"))
        else:
            return HTTPStatus.NOT_FOUND, {"error": "tx_not_found", "tx_id": clean_tx}

    runs = list_runs(state.workspace_root, limit=15)
    pauses = [p.to_dict() for p in list_pauses(state.workspace_root, unresolved_only=True)]
    audit = AuditStore(state.workspace_root)
    txs = audit.list_transactions()[:20]
    active = state.active_run_ids()
    active_run_obj = state.get_run(active[0]) if active else None
    payload: Dict[str, Any] = {
        "active_run_id": active[0] if active else None,
        "runs": [
            {
                "tx_id": r.get("tx_id"),
                "status": r.get("status"),
                "tier": r.get("tier"),
                "task_text": r.get("task_text"),
                "timestamp": r.get("timestamp"),
                "boundary_statement": r.get("boundary_statement", ""),
                "budget": r.get("budget", {}),
            }
            for r in runs
        ],
        "pauses": [
            {
                "pause_id": p.get("pause_id"),
                "kind": p.get("kind"),
                "prompt_to_user": p.get("prompt_to_user"),
                "approval_details": p.get("approval_details", {}),
                "resume_node": p.get("resume_node"),
                "created_at": p.get("created_at"),
            }
            for p in pauses
        ],
        "transactions": txs,
    }
    snap_rs = target_rs or active_run_obj
    if snap_rs is not None:
        run_summary, rs_outcome = _run_summary_from_session(snap_rs)
        payload["run"] = run_summary
        if rs_outcome is not None and detail_outcome is None:
            detail_outcome = rs_outcome
    if detail_outcome is not None:
        payload["detail"] = detail_outcome
        payload["stealth"] = format_stealth_output(detail_outcome)
        payload["receipt"] = render_engine_receipt(detail_outcome, model=state.config.backend.model)
    return HTTPStatus.OK, payload


def serve_forever(
    *,
    workspace_root: Path,
    config: EngineConfig,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: Optional[str] = None,
    allowed_origins: Sequence[str] = (),
    err_stream: Any = None,
) -> int:
    """Start ThreadingHTTPServer with clean SIGINT/SIGTERM shutdown."""
    stream = err_stream if err_stream is not None else sys.stderr
    daemon_lock = WorkspaceDaemonLock(workspace_root, "http").acquire()
    if daemon_lock.recovered_stale is not None:
        stale_pid, stale_kind = daemon_lock.recovered_stale
        print(
            f"Recovered stale {stale_kind or 'daemon'} lockfile (dead PID {stale_pid}).",
            file=stream,
            flush=True,
        )
    server: Optional[AdvancedAnalysisHTTPServer] = None
    state: Optional[ServerState] = None
    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    try:
        state = ServerState(
            workspace_root=workspace_root,
            config=config,
            token=token,
            bind_host=host,
            allowed_origins=allowed_origins,
        )
        server = AdvancedAnalysisHTTPServer((host, port), state)
        actual_port = server.server_address[1]
        print(f"ADVANCED ANALYSIS daemon listening on http://{host}:{actual_port}/", file=stream, flush=True)
        print(f"Workspace (fixed): {state.workspace_root}", file=stream, flush=True)
        print(f"Bearer Token (copy once): {state.token}", file=stream, flush=True)

        stop_requested = threading.Event()

        def _sig_handler(signum: int, frame: Any) -> None:
            stop_requested.set()
            assert server is not None
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, _sig_handler)
        signal.signal(signal.SIGTERM, _sig_handler)
        server.serve_forever()
    finally:
        if state is not None:
            state.initiate_shutdown(max_wait_s=5.0)
        if server is not None:
            server.server_close()
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        daemon_lock.release()
    return 0
