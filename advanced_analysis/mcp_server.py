"""Pure-stdlib stdio MCP (JSON-RPC 2.0) server for ADVANCED ANALYSIS (`aa mcp`)."""

from __future__ import annotations

import asyncio
from http import HTTPStatus
import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple

from advanced_analysis import __version__
from advanced_analysis.config import EngineConfig
from advanced_analysis.core import WorkspaceDaemonLock
from advanced_analysis.memory import MemoryStore
from advanced_analysis.reasoner import load_pause, verify_pause_freshness
from advanced_analysis.server import (
    SAFE_ID_RE,
    ServerState,
    build_status_snapshot,
    safe_undo_in_workspace,
)
from advanced_analysis.tools.diagnostics import diagnostics
from advanced_analysis.tools.fs_tools import resolve_in_workspace

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603


class _JsonRpcParamsError(ValueError):
    """Raised when JSON-RPC method parameters fail schema/type validation."""


MCP_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "aa_run",
        "description": (
            "Start an asynchronous ADVANCED ANALYSIS run inside the fixed workspace. "
            "Returns immediately with run_id; poll progress and final outcome via aa_status."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Task prompt to execute."},
                "tier": {
                    "oneOf": [
                        {"type": "string", "enum": ["auto", "0", "1", "2"]},
                        {"type": "integer", "enum": [0, 1, 2]},
                    ],
                    "default": "auto",
                    "description": "Execution tier override (auto, 0, 1, or 2).",
                },
                "frontier": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enable bounded AxiomBreaker frontier escalation.",
                },
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    },
    {
        "name": "aa_status",
        "description": (
            "Inspect active and recent runs, unresolved HITL pauses, audited transactions, "
            "and optional run_id/tx_id details."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "In-memory daemon run_id to inspect."},
                "tx_id": {"type": "string", "description": "Persisted transaction trace ID to inspect."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "aa_resume",
        "description": (
            "Resume a checkpointed HITL pause (circuit_breaker, cancelled, or user_input). "
            "Refuses shell_approval pauses; humans must approve those out-of-band via CLI or Web UI."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pause_id": {"type": "string", "description": "Pause ID from .aa_state/checkpoints/."},
                "approve": {"type": "boolean", "default": False},
                "answer": {"type": "string", "description": "Clarifying answer for circuit_breaker pauses."},
                "force": {"type": "boolean", "default": False, "description": "Override stale workspace check."},
            },
            "required": ["pause_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "aa_diagnostics",
        "description": "Run workspace-jailed syntax and lint checks on one or more files inside the workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    ],
                    "description": "Relative file path(s) inside the fixed workspace.",
                },
                "baseline_id": {"type": "string", "description": "Optional diagnostic baseline ID to diff against."},
                "timeout_s": {"type": "number", "default": 8.0, "description": "Per-tool timeout in seconds."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "aa_undo",
        "description": "Revert an audited file transaction inside the fixed workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tx_id": {"type": "string", "description": "Transaction ID to revert (defaults to latest un-reverted)."},
                "path": {"type": "string", "description": "Optional workspace path check before reverting."},
                "force": {"type": "boolean", "default": False, "description": "Force revert even if files changed externally."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "aa_memory_search",
        "description": "Read-only search over workspace-scoped ReasoningBank memories (hybrid FTS5 BM25 + subword TF-IDF).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "namespaces": {"type": "array", "items": {"type": "string"}, "description": "Optional namespace filter."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                "min_confidence": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "aa_memory_stats",
        "description": "Return counts, namespaces, FTS5 status, and recorded trajectory pass rate.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "aa_memory_route",
        "description": "Advisory routing recommendation backed strictly by recorded trajectory outcomes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Task prompt to classify and match against past outcomes."},
                "min_samples": {"type": "integer", "minimum": 1, "maximum": 100, "default": 3},
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_ok(msg_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _jsonrpc_err(msg_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def _tool_result(payload: Dict[str, Any], *, is_error: bool = False) -> Dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, default=str)}],
        "structuredContent": payload,
        "isError": bool(is_error),
    }


def _is_valid_req_id(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    return val is None or isinstance(val, (str, int, float))


def _req_id_key(val: Any) -> Tuple[str, Any]:
    return (type(val).__name__, val)


def _require_bool(arguments: Dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in arguments or arguments[key] is None:
        return default
    val = arguments[key]
    if not isinstance(val, bool):
        raise _JsonRpcParamsError(f"Parameter '{key}' must be a boolean.")
    return val


def _require_opt_str(arguments: Dict[str, Any], key: str) -> Optional[str]:
    if key not in arguments or arguments[key] is None:
        return None
    val = arguments[key]
    if not isinstance(val, str):
        raise _JsonRpcParamsError(f"Parameter '{key}' must be a string.")
    return val


class McpStdioServer:
    """Thread-safe JSON-RPC 2.0 MCP server backed by a workspace ServerState."""

    def __init__(self, state: ServerState, *, err_stream: Optional[TextIO] = None) -> None:
        self.state = state
        self.err_stream: TextIO = err_stream if err_stream is not None else sys.stderr
        self._lock = threading.Lock()
        self._request_runs: Dict[Tuple[str, Any], str] = {}
        self.initialized = False

    def _log(self, msg: str) -> None:
        print(f"[aa-mcp] {msg}", file=self.err_stream, flush=True)

    def handle_line(self, line: str) -> Optional[Dict[str, Any]]:
        """Parse and dispatch one NDJSON line, returning a JSON-RPC response dict or None."""
        try:
            payload = json.loads(line)
        except Exception:
            return _jsonrpc_err(None, JSONRPC_PARSE_ERROR, "Parse error")

        if not isinstance(payload, dict):
            return _jsonrpc_err(None, JSONRPC_INVALID_REQUEST, "Invalid Request: expected JSON object")

        has_id = "id" in payload
        msg_id = payload.get("id")
        if has_id and not _is_valid_req_id(msg_id):
            return _jsonrpc_err(None, JSONRPC_INVALID_REQUEST, "Invalid Request: bad id type")

        if payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str) or not payload["method"]:
            return _jsonrpc_err(msg_id if has_id else None, JSONRPC_INVALID_REQUEST, "Invalid Request")

        method = payload["method"]
        if "params" in payload and payload["params"] is not None:
            if not isinstance(payload["params"], dict):
                return _jsonrpc_err(msg_id if has_id else None, JSONRPC_INVALID_PARAMS, "Invalid params: expected object")
            params: Dict[str, Any] = payload["params"]
        else:
            params = {}

        if not has_id:
            self._handle_notification(method, params)
            return None

        try:
            result = self._handle_request(method, params, msg_id)
            return _jsonrpc_ok(msg_id, result)
        except _JsonRpcParamsError as exc:
            return _jsonrpc_err(msg_id, JSONRPC_INVALID_PARAMS, str(exc))
        except KeyError as exc:
            return _jsonrpc_err(msg_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {exc.args[0]}")
        except Exception as exc:
            self._log(f"internal error in {method}: {type(exc).__name__}: {exc}")
            return _jsonrpc_err(msg_id, JSONRPC_INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")

    def _handle_notification(self, method: str, params: Dict[str, Any]) -> None:
        if method == "notifications/initialized":
            self.initialized = True
            return
        if method == "notifications/cancelled":
            self._cancel_from_params(params)
            return
        self._log(f"ignoring unknown notification: {method}")

    def _handle_request(self, method: str, params: Dict[str, Any], msg_id: Any) -> Dict[str, Any]:
        if method == "initialize":
            client_proto = params.get("protocolVersion")
            if client_proto is not None and not isinstance(client_proto, str):
                raise _JsonRpcParamsError("protocolVersion must be a string.")
            proto = client_proto if client_proto in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            return {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "advanced-analysis", "version": __version__},
                "instructions": (
                    "Workspace is fixed to the server's configured directory. "
                    "aa_run and aa_resume are asynchronous and return run_id; poll aa_status to inspect results. "
                    "MCP callers cannot approve shell_approval pauses."
                ),
            }
        if method == "notifications/initialized":
            self.initialized = True
            return {}
        if method == "notifications/cancelled":
            return self._cancel_from_params(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": MCP_TOOL_DEFINITIONS}
        if method == "tools/call":
            return self._call_tool(params, msg_id)
        raise KeyError(method)

    def _cancel_from_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        target_run_id = ""
        for key in ("run_id", "runId"):
            raw = params.get(key)
            if isinstance(raw, str) and raw.strip():
                target_run_id = raw.strip()
                break
        if not target_run_id and "requestId" in params and _is_valid_req_id(params["requestId"]):
            req_id = params["requestId"]
            with self._lock:
                target_run_id = self._request_runs.get(_req_id_key(req_id), "")
                if not target_run_id and isinstance(req_id, str):
                    for (_, orig), mapped in self._request_runs.items():
                        if str(orig) == req_id:
                            target_run_id = mapped
                            break
        if not target_run_id:
            return {"cancelled": False, "reason": "no_matching_run"}

        session = self.state.get_run(target_run_id)
        if session is None:
            return {"cancelled": False, "run_id": target_run_id, "reason": "run_not_found"}
        session.cancel_token.cancel("mcp_cancelled")
        with session.cond:
            session.cond.notify_all()
        self._log(f"cancelled run {target_run_id}")
        return {"cancelled": True, "run_id": target_run_id}

    def _call_tool(self, params: Dict[str, Any], msg_id: Any) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise _JsonRpcParamsError("tools/call requires non-empty string 'name'.")
        raw_args = params.get("arguments")
        if raw_args is None:
            arguments: Dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            arguments = raw_args
        else:
            raise _JsonRpcParamsError("tools/call 'arguments' must be an object.")

        if name == "aa_run":
            return self._tool_run(arguments, msg_id)
        if name == "aa_status":
            return self._tool_status(arguments)
        if name == "aa_resume":
            return self._tool_resume(arguments, msg_id)
        if name == "aa_diagnostics":
            return self._tool_diagnostics(arguments)
        if name == "aa_undo":
            return self._tool_undo(arguments)
        if name == "aa_memory_search":
            return self._tool_memory_search(arguments)
        if name == "aa_memory_stats":
            return self._tool_memory_stats(arguments)
        if name == "aa_memory_route":
            return self._tool_memory_route(arguments)
        raise _JsonRpcParamsError(f"Unknown tool: {name}")

    def _tool_run(self, arguments: Dict[str, Any], msg_id: Any) -> Dict[str, Any]:
        raw_task = arguments.get("task")
        if not isinstance(raw_task, str) or not raw_task.strip():
            raise _JsonRpcParamsError("aa_run requires a non-empty string 'task'.")
        task_text = raw_task.strip()

        raw_tier = arguments.get("tier", "auto")
        if isinstance(raw_tier, bool) or raw_tier not in ("auto", 0, 1, 2, "0", "1", "2"):
            raise _JsonRpcParamsError("aa_run 'tier' must be 'auto', 0, 1, or 2.")
        tier: Any = "auto" if raw_tier == "auto" else int(raw_tier)
        frontier = _require_bool(arguments, "frontier", False)

        if tier == 2 and not self.state.config.is_tier2_configured():
            return _tool_result(
                {"ok": False, "error": "tier2_unavailable", "reason": self.state.config.tier2_reason()},
                is_error=True,
            )

        with self.state.lock:
            active = [rid for rid, r in self.state.runs.items() if r.status == "running"]
            if len(active) >= self.state.max_concurrent_runs:
                return _tool_result(
                    {"ok": False, "error": "run_in_progress", "active_run_id": active[0]},
                    is_error=True,
                )

        session = self.state.start_run(task_text, tier=tier, frontier=frontier)
        with self._lock:
            self._request_runs[_req_id_key(msg_id)] = session.run_id
        return _tool_result(
            {
                "ok": True,
                "run_id": session.run_id,
                "status": session.status,
                "tier": session.tier,
                "poll_hint": f"Poll aa_status(run_id='{session.run_id}') until completion or pause.",
            }
        )

    def _tool_status(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        run_id = (_require_opt_str(arguments, "run_id") or "").strip()
        tx_id = (_require_opt_str(arguments, "tx_id") or "").strip()
        http_status, payload = build_status_snapshot(self.state, run_id=run_id, tx_id=tx_id)
        if http_status != HTTPStatus.OK:
            return _tool_result({"ok": False, **payload}, is_error=True)
        return _tool_result({"ok": True, **payload})

    def _tool_resume(self, arguments: Dict[str, Any], msg_id: Any) -> Dict[str, Any]:
        raw_pause_id = arguments.get("pause_id")
        if not isinstance(raw_pause_id, str) or not raw_pause_id.strip():
            raise _JsonRpcParamsError("aa_resume requires a non-empty string 'pause_id'.")
        pause_id = raw_pause_id.strip()
        if not SAFE_ID_RE.match(pause_id):
            return _tool_result({"ok": False, "error": "invalid_pause_id"}, is_error=True)

        _approve = _require_bool(arguments, "approve", False)
        raw_ans = _require_opt_str(arguments, "answer")
        answer = raw_ans.strip() if raw_ans is not None and raw_ans.strip() else None
        force = _require_bool(arguments, "force", False)

        try:
            pause = load_pause(self.state.workspace_root, pause_id)
        except FileNotFoundError:
            return _tool_result(
                {"ok": False, "error": "pause_not_found", "pause_id": pause_id},
                is_error=True,
            )

        if pause.kind == "shell_approval":
            return _tool_result(
                {
                    "ok": False,
                    "error": "mcp_shell_approval_forbidden",
                    "pause_id": pause_id,
                    "kind": pause.kind,
                    "approval_details": pause.approval_details,
                    "message": (
                        "MCP callers cannot approve shell_approval pauses. Approve out-of-band using "
                        f"`aa resume {pause_id} --root {self.state.workspace_root} --approve` in a local terminal or via the `aa serve` Web UI."
                    ),
                },
                is_error=True,
            )

        with self.state.lock:
            active = [rid for rid, r in self.state.runs.items() if r.status == "running"]
            if len(active) >= self.state.max_concurrent_runs:
                return _tool_result(
                    {"ok": False, "error": "run_in_progress", "active_run_id": active[0]},
                    is_error=True,
                )

        fresh, changed = verify_pause_freshness(self.state.workspace_root, pause, force=force)
        if not fresh:
            return _tool_result(
                {
                    "ok": False,
                    "error": "checkpoint_stale",
                    "pause_id": pause_id,
                    "changed_files": changed,
                },
                is_error=True,
            )

        paused_tier = (pause.state_dict.get("namespaces", {}).get("gate", {}) or {}).get("tier", "auto")
        session = self.state.start_resume(
            pause_id,
            approve=False,
            answer=answer,
            force=force,
            paused_tier=paused_tier,
        )
        with self._lock:
            self._request_runs[_req_id_key(msg_id)] = session.run_id
        return _tool_result(
            {
                "ok": True,
                "run_id": session.run_id,
                "pause_id": pause_id,
                "kind": pause.kind,
                "status": session.status,
            }
        )

    def _tool_diagnostics(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        raw_path = arguments.get("path")
        if isinstance(raw_path, str):
            if not raw_path.strip():
                raise _JsonRpcParamsError("aa_diagnostics 'path' cannot be empty.")
            paths: List[str] = [raw_path]
        elif isinstance(raw_path, list) and raw_path and all(isinstance(x, str) and x.strip() for x in raw_path):
            paths = list(raw_path)
        else:
            raise _JsonRpcParamsError("aa_diagnostics 'path' must be a non-empty string or list of strings.")

        baseline_id = _require_opt_str(arguments, "baseline_id")
        raw_timeout = arguments.get("timeout_s", 8.0)
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)) or float(raw_timeout) <= 0:
            raise _JsonRpcParamsError("aa_diagnostics 'timeout_s' must be a positive number.")
        timeout_s = float(raw_timeout)

        for p in paths:
            try:
                resolve_in_workspace(self.state.workspace_root, p)
            except PermissionError as exc:
                return _tool_result(
                    {"ok": False, "error": "path_outside_workspace", "detail": str(exc)},
                    is_error=True,
                )

        arg_path: str | Sequence[str] = raw_path if isinstance(raw_path, str) else paths
        res = asyncio.run(
            diagnostics(
                self.state.workspace_root,
                arg_path,
                baseline_id=baseline_id,
                timeout_s=timeout_s,
            )
        )
        is_tool_err = bool(res.error)
        return _tool_result(
            {
                "ok": not is_tool_err,
                "clean": res.ok,
                "data": res.data,
                "error": res.error,
                "exit_code": res.exit_code,
                "duration_ms": res.duration_ms,
            },
            is_error=is_tool_err,
        )

    def _tool_undo(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        tx_id = (_require_opt_str(arguments, "tx_id") or "").strip()
        path = _require_opt_str(arguments, "path")
        force = _require_bool(arguments, "force", False)
        http_status, payload = safe_undo_in_workspace(
            self.state.workspace_root,
            tx_id=tx_id,
            path=path,
            force=force,
        )
        return _tool_result(payload, is_error=(http_status != HTTPStatus.OK))

    def _tool_memory_search(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise _JsonRpcParamsError("aa_memory_search requires non-empty string 'query'.")
        raw_ns = arguments.get("namespaces")
        if raw_ns is not None and not (isinstance(raw_ns, list) and all(isinstance(x, str) for x in raw_ns)):
            raise _JsonRpcParamsError("aa_memory_search 'namespaces' must be an array of strings.")
        top_k = arguments.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 50:
            raise _JsonRpcParamsError("aa_memory_search 'top_k' must be an integer between 1 and 50.")
        min_c = arguments.get("min_confidence", 0.0)
        if isinstance(min_c, bool) or not isinstance(min_c, (int, float)) or not (0.0 <= float(min_c) <= 1.0):
            raise _JsonRpcParamsError("aa_memory_search 'min_confidence' must be between 0 and 1.")
        try:
            hits = MemoryStore(self.state.workspace_root).search(
                query, namespaces=raw_ns or None, top_k=top_k, min_confidence=float(min_c)
            )
            return _tool_result({"ok": True, "hits": [h.to_dict() for h in hits]})
        except ValueError as exc:
            return _tool_result({"ok": False, "error": str(exc)}, is_error=True)

    def _tool_memory_stats(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if arguments:
            raise _JsonRpcParamsError("aa_memory_stats takes no parameters.")
        return _tool_result({"ok": True, **MemoryStore(self.state.workspace_root).stats()})

    def _tool_memory_route(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        task = arguments.get("task")
        if not isinstance(task, str) or not task.strip():
            raise _JsonRpcParamsError("aa_memory_route requires non-empty string 'task'.")
        min_s = arguments.get("min_samples", 3)
        if isinstance(min_s, bool) or not isinstance(min_s, int) or min_s < 1 or min_s > 100:
            raise _JsonRpcParamsError("aa_memory_route 'min_samples' must be an integer between 1 and 100.")
        rec = MemoryStore(self.state.workspace_root).recommend_route(task, min_samples=min_s)
        return _tool_result({"ok": True, **rec})

    def serve(self, in_stream: TextIO, out_stream: TextIO) -> int:
        """Read NDJSON requests from *in_stream* and write pure NDJSON responses to *out_stream*."""
        write_lock = threading.Lock()
        for raw_line in in_stream:
            stripped = raw_line.strip()
            if not stripped:
                continue
            resp = self.handle_line(stripped)
            if resp is None:
                continue
            encoded = json.dumps(resp, ensure_ascii=False, separators=(",", ":"), default=str)
            with write_lock:
                out_stream.write(encoded + "\n")
                out_stream.flush()
        return 0


def serve_mcp_stdio(
    *,
    workspace_root: Path,
    config: EngineConfig,
    in_stream: Optional[TextIO] = None,
    out_stream: Optional[TextIO] = None,
    err_stream: Optional[TextIO] = None,
    adapter_factory: Any = None,
) -> int:
    """Acquire the workspace daemon lock and serve MCP JSON-RPC 2.0 over stdio."""
    err = err_stream if err_stream is not None else sys.stderr
    inp = in_stream if in_stream is not None else sys.stdin
    out = out_stream if out_stream is not None else sys.stdout

    daemon_lock = WorkspaceDaemonLock(workspace_root, "mcp").acquire()
    if daemon_lock.recovered_stale is not None:
        stale_pid, stale_kind = daemon_lock.recovered_stale
        print(
            f"[aa-mcp] Recovered stale {stale_kind or 'daemon'} lockfile (dead PID {stale_pid}).",
            file=err,
            flush=True,
        )

    state: Optional[ServerState] = None
    try:
        state = ServerState(
            workspace_root=workspace_root,
            config=config,
            adapter_factory=adapter_factory,
        )
        print(
            f"[aa-mcp] ready workspace={state.workspace_root} version={__version__}",
            file=err,
            flush=True,
        )
        mcp = McpStdioServer(state, err_stream=err)
        return mcp.serve(inp, out)
    except KeyboardInterrupt:
        return 0
    finally:
        if state is not None:
            state.initiate_shutdown(max_wait_s=5.0)
        daemon_lock.release()
