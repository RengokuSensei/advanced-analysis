"""Compact tool schemas, rolling history compression, fuzzy loop breaker, and dispatch."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from advanced_analysis.safety.audit import AuditStore
from advanced_analysis.safety.shellguard import ApprovalTokenStore, ShellGuard
from advanced_analysis.tools.base import ToolResult
from advanced_analysis.tools.diagnostics import _baseline_path, diagnostics
from advanced_analysis.tools.env_probe import EnvProbe
from advanced_analysis.tools.fs_tools import (
    ReadTracker,
    line_edit,
    read_file,
    resolve_in_workspace,
    search_files,
    write_file,
)
from advanced_analysis.tools.shell_tool import run_shell
from advanced_analysis.tools.vision_tool import extract_contact_sheet, media_probe

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a workspace file prefixed with 'L<num>: ' (required before write/edit).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "line_edit",
            "description": (
                "Apply exact line-range hunks to a file already read. "
                "NEVER include 'L<num>: ' prefixes from read_file in target_block or replacement."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "expected_hash": {
                        "type": "string",
                        "description": "Optional latest 12-char content_hash; omit when chaining edits.",
                    },
                    "hunks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "start_line": {"type": "integer"},
                                "end_line": {"type": "integer"},
                                "target_block": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["start_line", "end_line", "target_block", "replacement"],
                        },
                    },
                },
                "required": ["path", "hunks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or replace a workspace file cleanly without placeholders or 'L<num>: ' prefixes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "expected_hash": {
                        "type": "string",
                        "description": "Optional latest 12-char content_hash; omit when chaining edits.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Regex search across non-binary workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command or argv list under ShellGuard.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "argv": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnostics",
            "description": "Run syntax/lint checks on a file, optionally diffing against baseline_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "baseline_id": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "media_probe",
            "description": "Probe audio/video stream metadata via ffprobe/ffmpeg.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_contact_sheet",
            "description": "Extract a bounded JPEG contact sheet (only when vision_enabled and has_video).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "mode": {"type": "string"},
                    "num_frames": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
]

MEDIA_TOOL_NAMES = frozenset({"media_probe", "extract_contact_sheet"})
SEARCH_TOOL_NAMES = frozenset({"search_files", "glob"})


def get_scoped_tool_schemas(
    *,
    include_media: bool = False,
    exclude_search: bool = False,
    exclude_read: bool = False,
) -> List[Dict[str, Any]]:
    """Scope exposed tool schemas to task needs to save prompt tokens on 4B-9B models."""
    excluded = set()
    if not include_media:
        excluded.update(MEDIA_TOOL_NAMES)
    if exclude_search:
        excluded.update(SEARCH_TOOL_NAMES)
    if exclude_read:
        excluded.add("read_file")
    if not excluded:
        return list(TOOL_SCHEMAS)
    return [t for t in TOOL_SCHEMAS if t["function"]["name"] not in excluded]


class FuzzyCallBreaker:
    """Breaks infinite tool loops on 3 matching/overlapping calls within last 4 calls."""

    def __init__(self) -> None:
        self.recent: List[Tuple[Any, ...]] = []

    @staticmethod
    def fingerprint(tool_name: str, args: Dict[str, Any]) -> Tuple[Any, ...]:
        if tool_name == "read_file":
            p = Path(str(args.get("path", ""))).as_posix()
            s = int(args.get("start_line") or 1)
            raw_end = args.get("end_line")
            e = int(raw_end) if raw_end is not None else (s + 120)
            return ("read_file", p, min(s, e), max(s, e))
        if tool_name == "line_edit":
            p = Path(str(args.get("path", ""))).as_posix()
            hunks = args.get("hunks") or []
            starts = [int(h.get("start_line", 1)) for h in hunks if isinstance(h, dict)]
            ends = [int(h.get("end_line", 1)) for h in hunks if isinstance(h, dict)]
            hunk_sig = hashlib.sha256(json.dumps(hunks, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
            return (
                "line_edit",
                p,
                (min(starts) // 20) if starts else 0,
                (max(ends) // 20) if ends else 0,
                hunk_sig,
            )
        return (tool_name, json.dumps(args, sort_keys=True, default=str))

    @staticmethod
    def _matches(a: Tuple[Any, ...], b: Tuple[Any, ...]) -> bool:
        if a[0] == "read_file" and b[0] == "read_file":
            if a[1] != b[1]:
                return False
            # Actual line-range overlap instead of coarse //20 bucketing
            return not (a[3] < b[2] or b[3] < a[2])
        return a == b

    def record_and_check(self, tool_name: str, args: Dict[str, Any]) -> bool:
        fp = self.fingerprint(tool_name, args)
        self.recent.append(fp)
        window = self.recent[-4:]
        matches = sum(1 for item in window if self._matches(item, fp))
        return matches >= 3

    def clear_reads_for(self, path: str) -> None:
        norm = Path(path).as_posix()
        self.recent = [fp for fp in self.recent if not (fp[0] == "read_file" and fp[1] == norm)]

    def clear_all_reads(self) -> None:
        self.recent = [fp for fp in self.recent if fp[0] != "read_file"]


@dataclass
class ToolSession:
    root: Path
    profile: str = "flagship"
    tracker: ReadTracker = field(default_factory=ReadTracker)
    audit: Optional[AuditStore] = None
    env_probe: Optional[EnvProbe] = None
    token_store: ApprovalTokenStore = field(default_factory=ApprovalTokenStore)
    breaker: FuzzyCallBreaker = field(default_factory=FuzzyCallBreaker)
    edited_baselines: Dict[str, str] = field(default_factory=dict)  # rel_path -> first tx_id
    touched_files: List[str] = field(default_factory=list)
    approved_digests: set[str] = field(default_factory=set)
    active_tx_id: Optional[str] = None
    behavioral_checks: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.root = self.root.resolve()
        if self.audit is None:
            self.audit = AuditStore(self.root)
        if self.env_probe is None:
            self.env_probe = EnvProbe(self.root)


def compact_tool_summary(tool_name: str, res: ToolResult) -> str:
    summary = ""
    if res.ok and isinstance(res.data, dict):
        if "path" in res.data:
            summary = str(res.data["path"])
            if res.data.get("content_hash"):
                summary += f" (hash={res.data['content_hash']})"
            if res.data.get("note"):
                summary += f" [{res.data['note']}]"
            if res.data.get("syntax_error"):
                summary += f" [SYNTAX_ERROR: {res.data['syntax_error']}]"
        elif "matches" in res.data:
            n_m = len(res.data["matches"])
            m_paths = res.data.get("matching_paths")
            if n_m == 0 and m_paths:
                summary = f"0 content matches; paths={m_paths[:3]}"
            else:
                summary = f"{n_m} match(es)"
        elif "exit_code" in res.data or "stdout" in res.data:
            summary = str(res.data.get("stdout", ""))[:80].replace("\n", " ")
        elif "total_diagnostics" in res.data:
            summary = f"diags={res.data['total_diagnostics']}"
    elif not res.ok:
        summary = res.error[:100].replace("\n", " ")
    return f"(tool={tool_name}, ok={res.ok}, tx_id={res.tx_id or '-'}, summary={summary})"


def format_rolling_tool_history(records: List[Dict[str, Any]], *, keep_full: int = 3) -> str:
    if not records:
        return "None"
    cutoff = max(0, len(records) - keep_full)
    lines: List[str] = []
    for idx, rec in enumerate(records):
        if idx < cutoff:
            lines.append(f"[Turn {idx + 1}] {rec['compact']}")
        else:
            lines.append(f"[Turn {idx + 1}] {rec['tool']}({json.dumps(rec['args'], default=str)}) -> {rec['full']}")
    return "\n".join(lines)


async def execute_tool(
    tool_name: str,
    args: Dict[str, Any],
    session: ToolSession,
    *,
    node: str = "Builder",
    branch_id: str = "main",
) -> Tuple[ToolResult, bool]:
    """Execute one tool call, enforcing fuzzy duplicate breaker and vision/video guards.

    Returns (ToolResult, breaker_tripped).
    """
    if session.breaker.record_and_check(tool_name, args):
        return (
            ToolResult(
                ok=False,
                error=f"DUPLICATE_LOOP_BREAKER: repeated {tool_name} call in last 4 turns.",
                exit_code=1,
                retry_safe=True,
            ),
            True,
        )

    if tool_name == "read_file":
        res = await read_file(
            session.root,
            str(args.get("path", "")),
            start_line=int(args.get("start_line") or 1),
            end_line=int(args["end_line"]) if args.get("end_line") is not None else None,
            tracker=session.tracker,
        )
        return res, False

    if tool_name == "write_file":
        path_arg = str(args.get("path", ""))
        res = await write_file(
            session.root,
            path_arg,
            str(args.get("content", "")),
            expected_hash=args.get("expected_hash"),
            allow_shrink=bool(args.get("allow_shrink", False)),
            tracker=session.tracker,
            audit=session.audit,
            tx_id=session.active_tx_id,
            node=node,
            branch_id=branch_id,
        )
        if res.ok and isinstance(res.data, dict):
            rel = str(res.data["path"])
            session.breaker.clear_reads_for(path_arg)
            session.breaker.clear_reads_for(rel)
            session.behavioral_checks.clear()
            if rel not in session.edited_baselines and res.tx_id:
                session.edited_baselines[rel] = res.tx_id
            if rel not in session.touched_files:
                session.touched_files.append(rel)
        return res, False

    if tool_name == "line_edit":
        path_arg = str(args.get("path", ""))
        res = await line_edit(
            session.root,
            path_arg,
            list(args.get("hunks") or []),
            expected_hash=args.get("expected_hash"),
            tracker=session.tracker,
            audit=session.audit,
            tx_id=session.active_tx_id,
            node=node,
            branch_id=branch_id,
        )
        if res.ok and isinstance(res.data, dict):
            rel = str(res.data["path"])
            session.breaker.clear_reads_for(path_arg)
            session.breaker.clear_reads_for(rel)
            session.behavioral_checks.clear()
            if rel not in session.edited_baselines and res.tx_id:
                session.edited_baselines[rel] = res.tx_id
            if rel not in session.touched_files:
                session.touched_files.append(rel)
        return res, False

    if tool_name == "search_files":
        res = await search_files(
            session.root,
            str(args.get("pattern", "")),
            path=str(args.get("path", ".")),
        )
        return res, False

    if tool_name == "run_shell":
        cmd = args.get("command")
        argv = args.get("argv")
        approval_tok = args.get("approval_token")
        # Allow resumed pre-approved command digest once
        if not approval_tok and session.approved_digests:
            dec = ShellGuard.evaluate(command=cmd, argv=argv, cwd=str(session.root))
            if dec.verdict == "ASK" and dec.digest in session.approved_digests:
                session.approved_digests.remove(dec.digest)
                approval_tok = session.token_store.issue(dec, str(session.root))
        res = await run_shell(
            argv=argv,
            command=cmd,
            cwd=session.root,
            approval_token=approval_tok,
            token_store=session.token_store,
            audit=session.audit,
            env_probe=session.env_probe,
            node=node,
            branch_id=branch_id,
        )
        if node != "Scout" and res.exit_code != 126:
            session.breaker.clear_all_reads()
            cmd_label = " ".join(argv) if argv else str(cmd or "")
            is_behavioral = any(
                tok in cmd_label.lower()
                for tok in ("pytest", "unittest", "python", "node", "npm", "cargo", "go test", "./")
            )
            if is_behavioral:
                session.behavioral_checks.append({
                    "command": cmd_label,
                    "exit_code": res.exit_code,
                    "ok": res.ok,
                })
        return res, False

    if tool_name == "diagnostics":
        path_arg = str(args.get("path", ""))
        norm_rel = path_arg
        try:
            norm_rel = str(resolve_in_workspace(session.root, path_arg).relative_to(session.root))
        except Exception:
            pass
        raw_bid = str(args.get("baseline_id") or "").strip()
        fallback_note = ""
        if raw_bid and _baseline_path(session.root, raw_bid).is_file():
            bid: Optional[str] = raw_bid
        else:
            rec_bid = session.edited_baselines.get(norm_rel) or session.edited_baselines.get(path_arg)
            if rec_bid and _baseline_path(session.root, rec_bid).is_file():
                bid = rec_bid
            else:
                bid = None
            if raw_bid:
                fallback_note = (
                    f"Unrecognized baseline_id '{raw_bid}' ignored; "
                    f"fell back to {bid or 'current diagnostics without baseline'}."
                )
        res = await diagnostics(session.root, path_arg, baseline_id=bid)
        if fallback_note and isinstance(res.data, dict):
            res.data["baseline_note"] = fallback_note
        return res, False

    if tool_name == "media_probe":
        res = await media_probe(session.root, str(args.get("path", "")))
        return res, False

    if tool_name == "extract_contact_sheet":
        assert session.env_probe is not None
        st = session.env_probe.static()
        if not st.get("llm_server", {}).get("vision_enabled", False):
            return ToolResult(ok=False, error="VISION_DISABLED: llm_server.vision_enabled is False.", exit_code=1), False
        path_arg = str(args.get("path", ""))
        probe_res = await media_probe(session.root, path_arg, audio_metrics=False)
        if not probe_res.ok:
            return probe_res, False
        if not probe_res.data.get("has_video"):
            return ToolResult(ok=False, error="NO_VIDEO_STREAM: contact sheet requires has_video=True.", exit_code=1), False
        dyn = session.env_probe.dynamic()
        res = await extract_contact_sheet(
            session.root,
            path_arg,
            mode=str(args.get("mode", "uniform")),
            num_frames=int(args.get("num_frames") or 4),
            profile=session.profile,
            free_vram_mb=dyn.get("free_vram_mb"),
        )
        return res, False

    return ToolResult(ok=False, error=f"Unknown tool: {tool_name}", exit_code=1), False
