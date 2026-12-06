"""Append-only audit log, tx-grouped snapshots, budget pruning, and cross-FS safe /undo."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from advanced_analysis.tools.base import ToolResult

IGNORED_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", ".aa_state"})
MAX_SNAPSHOT_BLOB_BYTES = 20 * 1024 * 1024  # 20 MB cap per raw blob copy
KEEP_MIN_TRANSACTIONS = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def sha256_short(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


class AuditStore:
    """Manages .aa_state/audit.jsonl, file snapshots, budget pruning, and /undo."""

    def __init__(self, workspace_root: Path, *, budget_mb: Optional[int] = None) -> None:
        self.root = workspace_root.resolve()
        self.state_dir = self.root / ".aa_state"
        self.snapshots_dir = self.state_dir / "snapshots"
        self.audit_path = self.state_dir / "audit.jsonl"
        env_budget = os.environ.get("AA_SNAPSHOT_BUDGET_MB")
        self.budget_bytes = (budget_mb if budget_mb is not None else int(env_budget or 500)) * 1024 * 1024
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_tx_id(prefix: str = "tx") -> str:
        return f"{prefix}_{int(time.time() * 1000)}_{secrets.token_hex(3)}"

    def log_event(self, entry: Dict[str, Any]) -> None:
        record = {"ts": round(time.time(), 6), **entry}
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def snapshot_before(
        self,
        tx_id: str,
        target: Path,
        *,
        node: str = "unknown",
        branch_id: str = "main",
    ) -> Dict[str, Any]:
        """Capture pre-edit state under snapshots/<tx_id>/ (skipping raw blobs >20 MB)."""
        resolved = target.resolve()
        rel = str(resolved.relative_to(self.root))
        tx_dir = self.snapshots_dir / tx_id
        tx_dir.mkdir(parents=True, exist_ok=True)

        existed = resolved.exists()
        before_hash = ""
        before_mode = 0o644
        size_bytes = 0
        blob_name = ""
        skipped_blob = False

        if existed:
            st = resolved.stat()
            before_mode = st.st_mode & 0o777
            size_bytes = st.st_size
            before_hash = sha256_file(resolved)
            if size_bytes <= MAX_SNAPSHOT_BLOB_BYTES:
                blob_name = f"{len(list(tx_dir.iterdir()))}_{resolved.name}.bak"
                shutil.copy2(resolved, tx_dir / blob_name)
            else:
                skipped_blob = True

        entry = {
            "tx_id": tx_id,
            "path": rel,
            "before_existed": existed,
            "before_hash": before_hash,
            "before_mode": before_mode,
            "after_hash": "",
            "size_bytes": size_bytes,
            "blob_name": blob_name,
            "skipped_blob": skipped_blob,
            "node": node,
            "branch_id": branch_id,
            "undone": False,
            "ts": round(time.time(), 6),
        }
        manifest = self._load_manifest(tx_id)
        for existing in manifest.get("files", []):
            if existing["path"] == rel:
                return existing  # Preserve original pre-tx snapshot if edited multiple times under same tx_id
        manifest.setdefault("files", []).append(entry)
        manifest["tx_id"] = tx_id
        manifest["ts"] = entry["ts"]
        manifest["node"] = node
        manifest["branch_id"] = branch_id
        manifest["undone"] = False
        self._save_manifest(tx_id, manifest)
        return entry

    def finalize_tx_file(self, tx_id: str, target: Path, *, node: str = "unknown", branch_id: str = "main") -> None:
        resolved = target.resolve()
        rel = str(resolved.relative_to(self.root))
        after_hash = sha256_file(resolved) if resolved.exists() else ""
        manifest = self._load_manifest(tx_id)
        for item in manifest.get("files", []):
            if item["path"] == rel:
                item["after_hash"] = after_hash
                self.log_event({
                    "event": "file_mutation",
                    "tx_id": tx_id,
                    "path": rel,
                    "before_hash": item["before_hash"],
                    "after_hash": after_hash,
                    "skipped_blob": item["skipped_blob"],
                    "node": node,
                    "branch_id": branch_id,
                })
        self._save_manifest(tx_id, manifest)
        self.prune_snapshots()

    def _manifest_path(self, tx_id: str) -> Path:
        return self.snapshots_dir / tx_id / "manifest.json"

    def _load_manifest(self, tx_id: str) -> Dict[str, Any]:
        p = self._manifest_path(tx_id)
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        return {"tx_id": tx_id, "files": []}

    def _save_manifest(self, tx_id: str, data: Dict[str, Any]) -> None:
        p = self._manifest_path(tx_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.parent / f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)

    def list_transactions(self) -> List[Dict[str, Any]]:
        if not self.snapshots_dir.is_dir():
            return []
        txs: List[Dict[str, Any]] = []
        try:
            entries = list(self.snapshots_dir.iterdir())
        except OSError:
            return []
        for d in entries:
            try:
                if not d.is_dir():
                    continue
                mpath = d / "manifest.json"
                if mpath.is_file():
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        txs.append(data)
            except (OSError, json.JSONDecodeError, ValueError):
                continue
        txs.sort(key=lambda x: x.get("ts", 0), reverse=True)
        return txs

    def prune_snapshots(self) -> int:
        txs = self.list_transactions()
        if len(txs) <= KEEP_MIN_TRANSACTIONS:
            return 0

        def dir_size(path: Path) -> int:
            return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

        sizes = [(tx["tx_id"], dir_size(self.snapshots_dir / tx["tx_id"])) for tx in txs]
        total = sum(sz for _, sz in sizes)
        removed = 0
        # txs is newest-first; keep indices 0..KEEP_MIN_TRANSACTIONS-1 always
        for tx_id, sz in reversed(sizes[KEEP_MIN_TRANSACTIONS:]):
            if total <= self.budget_bytes:
                break
            shutil.rmtree(self.snapshots_dir / tx_id, ignore_errors=True)
            total -= sz
            removed += 1
        return removed

    def undo(self, tx_id: Optional[str] = None, *, force: bool = False) -> "ToolResult":
        """Restore pre-edit snapshot via sibling temp + hash verify + os.replace (cross-FS safe)."""
        from advanced_analysis.tools.base import ToolResult

        t0 = time.perf_counter()
        txs = self.list_transactions()
        target_tx = None
        if tx_id:
            for t in txs:
                if t["tx_id"] == tx_id:
                    target_tx = t
                    break
        else:
            for t in txs:
                if not t.get("undone", False):
                    target_tx = t
                    break

        if not target_tx:
            return ToolResult(ok=False, error="No matching transaction found to undo.", exit_code=1)
        if target_tx.get("undone"):
            return ToolResult(ok=False, error=f"Transaction {target_tx['tx_id']} was already undone.", exit_code=1)

        files = target_tx.get("files", [])
        # Pre-flight external modification check across ALL files in tx before mutating any
        for item in files:
            dest = (self.root / item["path"]).resolve()
            if item.get("skipped_blob"):
                return ToolResult(ok=False, error=f"Cannot undo {item['path']}: raw blob >20MB was skipped.", exit_code=1)
            if not force:
                cur_hash = sha256_file(dest) if dest.exists() else ""
                if cur_hash != item.get("after_hash", ""):
                    return ToolResult(
                        ok=False,
                        error=f"EXTERNAL_CHANGE: {item['path']} modified after tx {target_tx['tx_id']}. Re-run with --force.",
                        exit_code=2,
                        tx_id=target_tx["tx_id"],
                    )

        restored: List[str] = []
        tx_dir = self.snapshots_dir / target_tx["tx_id"]
        for item in files:
            dest = (self.root / item["path"]).resolve()
            if item["before_existed"]:
                blob = tx_dir / item["blob_name"]
                if not blob.is_file():
                    return ToolResult(ok=False, error=f"Missing snapshot blob: {blob}", exit_code=1)
                tmp = dest.parent / f".{dest.name}.undo.{os.getpid()}.tmp"
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(blob, tmp)
                    if sha256_file(tmp) != item["before_hash"]:
                        tmp.unlink(missing_ok=True)
                        return ToolResult(ok=False, error=f"Snapshot hash mismatch for {item['path']}", exit_code=1)
                    os.chmod(tmp, item.get("before_mode", 0o644))
                    with tmp.open("rb") as f:
                        os.fsync(f.fileno())
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
            else:
                if dest.exists():
                    dest.unlink()
            restored.append(item["path"])

        target_tx["undone"] = True
        self._save_manifest(target_tx["tx_id"], target_tx)
        self.log_event({"event": "undo", "tx_id": target_tx["tx_id"], "force": force, "files": restored})
        return ToolResult(
            ok=True,
            data={"tx_id": target_tx["tx_id"], "restored": restored, "forced": force},
            tx_id=target_tx["tx_id"],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
