"""Workspace-jailed filesystem tools with optimistic locking, atomic writes, and truncation guards."""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from advanced_analysis.safety.audit import IGNORED_DIRS, AuditStore, sha256_short
from advanced_analysis.tools.base import ToolResult

PLACEHOLDER_PATTERNS = (
    r"\.\.\.\s*existing code\s*\.\.\.",
    r"\.\.\.\s*rest of (?:the )?file\s*\.\.\.",
    r"#\s*\.\.\.\s*(?:remaining|unchanged|omitted)",
    r"//\s*\.\.\.\s*(?:remaining|unchanged|omitted)",
)


class ReadTracker:
    """Tracks 12-char SHA-256 content hashes observed via read_file for optimistic locking."""

    def __init__(self) -> None:
        self._hashes: Dict[str, str] = {}

    def record(self, resolved_path: Path, content_hash: str) -> None:
        self._hashes[str(resolved_path)] = content_hash

    def get(self, resolved_path: Path) -> Optional[str]:
        return self._hashes.get(str(resolved_path))

    def paths(self) -> List[str]:
        return list(self._hashes.keys())


def resolve_in_workspace(root: Path, user_path: str, *, allow_internal: bool = False) -> Path:
    """Canonicalize path via Path.resolve() and enforce strict workspace-root jail."""
    root_res = root.resolve()
    raw = Path(user_path)
    target = (raw if raw.is_absolute() else (root_res / raw)).resolve()
    try:
        rel = target.relative_to(root_res)
    except ValueError as exc:
        raise PermissionError(f"Path escapes workspace root '{root_res}': {user_path}") from exc
    if not allow_internal and rel.parts and rel.parts[0] in (".aa_state", ".git"):
        raise PermissionError(f"Protected internal directory '{rel.parts[0]}' cannot be mutated directly.")
    return target


def is_binary_file(path: Path) -> bool:
    with path.open("rb") as f:
        return b"\x00" in f.read(8192)


async def _atomic_write_bytes(
    target: Path,
    payload: bytes,
    *,
    preserve_mode: Optional[int] = None,
) -> None:
    """Write via sibling temp file + fsync + os.replace; delete temp on CancelledError."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        def _sync_write() -> None:
            with tmp.open("wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            if preserve_mode is not None:
                os.chmod(tmp, preserve_mode)
            os.replace(tmp, target)

        await asyncio.to_thread(_sync_write)
    except asyncio.CancelledError:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        tmp.unlink(missing_ok=True)


def _check_expected_hash(
    target: Path,
    *,
    expected_hash: Optional[str],
    tracker: Optional[ReadTracker],
) -> Optional[str]:
    if not target.exists():
        return None
    live_hash = sha256_short(target.read_bytes())
    exp = expected_hash or (tracker.get(target) if tracker is not None else None)
    if exp is None:
        return "READ_REQUIRED: read_file must be called before editing an existing file."
    if exp != live_hash:
        return f"STALE_FILE: expected hash {exp}, found {live_hash} on disk."
    return None


def _has_placeholder(text: str) -> bool:
    return any(re.search(pat, text, re.IGNORECASE) for pat in PLACEHOLDER_PATTERNS)


async def read_file(
    root: Path,
    path: str,
    *,
    start_line: int = 1,
    end_line: Optional[int] = None,
    max_bytes: int = 65536,
    tracker: Optional[ReadTracker] = None,
) -> ToolResult:
    t0 = time.perf_counter()
    try:
        target = resolve_in_workspace(root, path)
    except PermissionError as exc:
        return ToolResult(ok=False, error=str(exc), exit_code=1)

    if not target.is_file():
        return ToolResult(ok=False, error=f"File not found: {path}", exit_code=1)
    if is_binary_file(target):
        return ToolResult(ok=False, error=f"BINARY_FILE: refusing binary read on {path}", exit_code=1)

    raw_bytes = target.read_bytes()
    content_hash = sha256_short(raw_bytes)
    if tracker is not None:
        tracker.record(target, content_hash)

    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    s_idx = max(1, start_line) - 1
    e_idx = len(lines) if end_line is None else min(len(lines), end_line)
    sliced = "\n".join(lines[s_idx:e_idx])
    truncated = False
    encoded = sliced.encode("utf-8")
    if len(encoded) > max_bytes:
        sliced = encoded[:max_bytes].decode("utf-8", errors="ignore")
        truncated = True

    return ToolResult(
        ok=True,
        data={
            "path": str(target.relative_to(root.resolve())),
            "content": sliced,
            "content_hash": content_hash,
            "total_lines": len(lines),
            "start_line": s_idx + 1,
            "end_line": e_idx,
        },
        truncated=truncated,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


async def write_file(
    root: Path,
    path: str,
    content: str,
    *,
    expected_hash: Optional[str] = None,
    allow_shrink: bool = False,
    tracker: Optional[ReadTracker] = None,
    audit: Optional[AuditStore] = None,
    tx_id: Optional[str] = None,
    node: str = "unknown",
    branch_id: str = "main",
) -> ToolResult:
    t0 = time.perf_counter()
    try:
        target = resolve_in_workspace(root, path)
    except PermissionError as exc:
        return ToolResult(ok=False, error=str(exc), exit_code=1)

    if _has_placeholder(content):
        return ToolResult(ok=False, error="PLACEHOLDER_REJECTED: lazy ellipsis placeholder detected.", exit_code=1)

    err = _check_expected_hash(target, expected_hash=expected_hash, tracker=tracker)
    if err:
        return ToolResult(ok=False, error=err, exit_code=1)

    old_mode: Optional[int] = None
    if target.exists():
        old_mode = target.stat().st_mode & 0o777
        old_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        new_lines = content.splitlines()
        if len(old_lines) > 30 and not allow_shrink and len(new_lines) < len(old_lines) * 0.60:
            return ToolResult(
                ok=False,
                error=f"TRUNCATION_GUARD: write shrinks {len(old_lines)} lines to {len(new_lines)} (>40% drop).",
                exit_code=1,
            )

    tx_id = tx_id or (audit.new_tx_id("wr") if audit is not None else AuditStore.new_tx_id("wr"))
    if audit is not None:
        audit.snapshot_before(tx_id, target, node=node, branch_id=branch_id)
        from advanced_analysis.tools.diagnostics import capture_baseline
        await capture_baseline(root, [target], baseline_id=tx_id)

    payload = content.encode("utf-8")
    await _atomic_write_bytes(target, payload, preserve_mode=old_mode)
    new_hash = sha256_short(payload)
    if tracker is not None:
        tracker.record(target, new_hash)
    if audit is not None:
        audit.finalize_tx_file(tx_id, target, node=node, branch_id=branch_id)

    return ToolResult(
        ok=True,
        data={"path": str(target.relative_to(root.resolve())), "content_hash": new_hash, "bytes": len(payload)},
        tx_id=tx_id,
        retry_safe=False,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


async def line_edit(
    root: Path,
    path: str,
    hunks: Sequence[Dict[str, Any]],
    *,
    expected_hash: Optional[str] = None,
    tracker: Optional[ReadTracker] = None,
    audit: Optional[AuditStore] = None,
    tx_id: Optional[str] = None,
    node: str = "unknown",
    branch_id: str = "main",
) -> ToolResult:
    """Validate all target_block anchors upfront, reject overlaps, and apply highest-to-lowest line."""
    t0 = time.perf_counter()
    try:
        target = resolve_in_workspace(root, path)
    except PermissionError as exc:
        return ToolResult(ok=False, error=str(exc), exit_code=1)

    if not target.is_file():
        return ToolResult(ok=False, error=f"File not found: {path}", exit_code=1)
    if is_binary_file(target):
        return ToolResult(ok=False, error=f"BINARY_FILE: refusing line_edit on {path}", exit_code=1)

    err = _check_expected_hash(target, expected_hash=expected_hash, tracker=tracker)
    if err:
        return ToolResult(ok=False, error=err, exit_code=1)
    if not hunks:
        return ToolResult(ok=False, error="No hunks provided.", exit_code=1)

    raw_text = target.read_text(encoding="utf-8", errors="replace")
    trailing_nl = raw_text.endswith("\n")
    orig_lines = raw_text.splitlines()

    validated: List[Dict[str, Any]] = []
    for idx, h in enumerate(hunks):
        s, e = int(h["start_line"]), int(h["end_line"])
        target_block = str(h["target_block"])
        replacement = str(h["replacement"])
        if _has_placeholder(replacement):
            return ToolResult(ok=False, error=f"PLACEHOLDER_REJECTED in hunk {idx}", exit_code=1)
        if s < 1 or e < s or e > len(orig_lines):
            return ToolResult(ok=False, error=f"Hunk {idx} range {s}-{e} out of bounds (1..{len(orig_lines)}).", exit_code=1)
        actual_block = "\n".join(orig_lines[s - 1 : e])
        if actual_block != target_block:
            return ToolResult(ok=False, error=f"ANCHOR_MISMATCH in hunk {idx} at lines {s}-{e}.", exit_code=1)
        validated.append({"start": s, "end": e, "rep_lines": replacement.splitlines()})

    # Check overlaps sorted ascending first
    asc = sorted(validated, key=lambda x: (x["start"], x["end"]))
    for i in range(len(asc) - 1):
        if asc[i]["end"] >= asc[i + 1]["start"]:
            return ToolResult(ok=False, error="OVERLAPPING_HUNKS rejected.", exit_code=1)

    # Apply bottom-up (highest line to lowest line)
    new_lines = list(orig_lines)
    for h in reversed(asc):
        new_lines[h["start"] - 1 : h["end"]] = h["rep_lines"]

    final_text = "\n".join(new_lines) + ("\n" if trailing_nl and new_lines else "")
    tx_id = tx_id or (audit.new_tx_id("ed") if audit is not None else AuditStore.new_tx_id("ed"))
    if audit is not None:
        audit.snapshot_before(tx_id, target, node=node, branch_id=branch_id)
        from advanced_analysis.tools.diagnostics import capture_baseline
        await capture_baseline(root, [target], baseline_id=tx_id)

    old_mode = target.stat().st_mode & 0o777
    payload = final_text.encode("utf-8")
    await _atomic_write_bytes(target, payload, preserve_mode=old_mode)
    new_hash = sha256_short(payload)
    if tracker is not None:
        tracker.record(target, new_hash)
    if audit is not None:
        audit.finalize_tx_file(tx_id, target, node=node, branch_id=branch_id)

    return ToolResult(
        ok=True,
        data={"path": str(target.relative_to(root.resolve())), "content_hash": new_hash, "hunks_applied": len(asc)},
        tx_id=tx_id,
        retry_safe=False,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


async def search_files(
    root: Path,
    pattern: str,
    *,
    path: str = ".",
    max_results: int = 100,
) -> ToolResult:
    t0 = time.perf_counter()
    try:
        base = resolve_in_workspace(root, path)
        regex = re.compile(pattern)
    except (PermissionError, re.error) as exc:
        return ToolResult(ok=False, error=str(exc), exit_code=1)

    root_res = root.resolve()
    matches: List[Dict[str, Any]] = []
    truncated = False

    for cur_dir, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for fname in sorted(filenames):
            fpath = Path(cur_dir) / fname
            try:
                resolved = fpath.resolve()
                resolved.relative_to(root_res)
            except (OSError, ValueError):
                continue
            if not resolved.is_file() or is_binary_file(resolved):
                continue
            rel = str(resolved.relative_to(root_res))
            for lineno, line in enumerate(resolved.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if regex.search(line):
                    matches.append({"path": rel, "line": lineno, "text": line[:300]})
                    if len(matches) >= max_results:
                        truncated = True
                        return ToolResult(
                            ok=True,
                            data={"matches": matches},
                            truncated=truncated,
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        )

    return ToolResult(
        ok=True,
        data={"matches": matches},
        truncated=truncated,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
