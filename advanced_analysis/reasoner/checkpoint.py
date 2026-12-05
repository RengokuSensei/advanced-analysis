"""Checkpointed HITL pause persistence and stale-safe resume."""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from advanced_analysis.core.store import unfreeze_readonly
from advanced_analysis.safety.audit import sha256_file


class CheckpointStaleError(RuntimeError):
    """Raised when workspace files changed externally while paused."""


@dataclass
class PauseRequest:
    pause_id: str
    kind: str  # "shell_approval" | "circuit_breaker" | "user_input" | "cancelled"
    prompt_to_user: str
    approval_token_id: str
    resume_node: str
    file_hashes: Dict[str, str]
    state_dict: Dict[str, Any]
    approval_details: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    resolved: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return unfreeze_readonly(asdict(self))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PauseRequest":
        clean = unfreeze_readonly(data)
        return cls(
            pause_id=str(clean["pause_id"]),
            kind=str(clean["kind"]),
            prompt_to_user=str(clean["prompt_to_user"]),
            approval_token_id=str(clean.get("approval_token_id", "")),
            resume_node=str(clean["resume_node"]),
            file_hashes=dict(clean.get("file_hashes", {})),
            state_dict=dict(clean.get("state_dict", {})),
            approval_details=dict(clean.get("approval_details", {})),
            created_at=float(clean.get("created_at", 0.0)),
            resolved=bool(clean.get("resolved", False)),
        )


def new_pause_id() -> str:
    return f"pause_{int(time.time() * 1000)}_{secrets.token_hex(3)}"


def compute_file_hashes(root: Path, paths: Sequence[str]) -> Dict[str, str]:
    root_res = root.resolve()
    hashes: Dict[str, str] = {}
    for p in paths:
        target = (root_res / p).resolve()
        try:
            rel = str(target.relative_to(root_res))
        except ValueError:
            continue
        hashes[rel] = sha256_file(target) if target.is_file() else ""
    return hashes


def _checkpoint_path(root: Path, pause_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", pause_id)
    return root.resolve() / ".aa_state" / "checkpoints" / f"{safe_id}.json"


def save_pause(root: Path, pause: PauseRequest) -> Path:
    path = _checkpoint_path(root, pause.pause_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        tmp.write_text(json.dumps(unfreeze_readonly(pause.to_dict()), indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_pause(root: Path, pause_id: str) -> PauseRequest:
    path = _checkpoint_path(root, pause_id)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint '{pause_id}' not found at {path}")
    return PauseRequest.from_dict(json.loads(path.read_text(encoding="utf-8")))


def mark_pause_resolved(root: Path, pause_id: str) -> None:
    path = _checkpoint_path(root, pause_id)
    if not path.is_file():
        return
    pause = PauseRequest.from_dict(json.loads(path.read_text(encoding="utf-8")))
    pause.resolved = True
    save_pause(root, pause)


def list_pauses(root: Path, *, unresolved_only: bool = True) -> List[PauseRequest]:
    ckpt_dir = root.resolve() / ".aa_state" / "checkpoints"
    if not ckpt_dir.is_dir():
        return []
    items: List[PauseRequest] = []
    for p in ckpt_dir.glob("*.json"):
        try:
            req = PauseRequest.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
        if unresolved_only and req.resolved:
            continue
        items.append(req)
    items.sort(key=lambda r: r.created_at, reverse=True)
    return items


def list_runs(root: Path, *, limit: int = 5) -> List[Dict[str, Any]]:
    traces_dir = root.resolve() / ".aa_state" / "traces"
    if not traces_dir.is_dir():
        return []
    runs: List[Dict[str, Any]] = []
    for p in traces_dir.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            data.setdefault("tx_id", p.stem)
            data["_trace_path"] = str(p)
            runs.append(data)
    runs.sort(key=lambda r: float(r.get("timestamp", 0.0)), reverse=True)
    return runs[:limit]


def verify_pause_freshness(
    root: Path,
    pause: PauseRequest,
    *,
    force: bool = False,
) -> Tuple[bool, List[str]]:
    if force:
        return True, []
    root_res = root.resolve()
    changed: List[str] = []
    for rel, recorded_hash in pause.file_hashes.items():
        target = (root_res / rel).resolve()
        current_hash = sha256_file(target) if target.is_file() else ""
        if current_hash != recorded_hash:
            changed.append(rel)
    return (len(changed) == 0), changed
