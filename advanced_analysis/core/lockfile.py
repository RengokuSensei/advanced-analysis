"""Single-daemon workspace lockfile helper (.aa_state/.daemon_lock)."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import secrets
from typing import Optional, Tuple


class WorkspaceLockError(RuntimeError):
    """Raised when another live daemon already holds the workspace lock."""


def is_pid_alive(pid: int) -> bool:
    """Return True if *pid* appears to refer to an active non-zombie process."""
    if not isinstance(pid, int) or pid <= 0:
        return False

    if os.name == "nt":
        try:
            import ctypes

            process_query_limited = 0x1000
            synchronize = 0x00100000
            still_active = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(process_query_limited | synchronize, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == still_active
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    # Check Linux /proc/<pid>/stat for zombie ('Z') or dead ('X') states.
    proc_stat = Path(f"/proc/{pid}/stat")
    try:
        if proc_stat.is_file():
            raw = proc_stat.read_text(encoding="utf-8", errors="ignore")
            rparen = raw.rfind(")")
            if rparen != -1:
                after = raw[rparen + 1 :].lstrip()
                if after and after[0] in ("Z", "X"):
                    return False
    except OSError:
        pass
    return True


def _parse_lock_payload(raw: str) -> Tuple[Optional[int], str]:
    text = (raw or "").strip()
    if not text or ":" not in text:
        return None, ""
    pid_part, kind_part = text.split(":", 1)
    try:
        pid = int(pid_part.strip())
    except ValueError:
        return None, kind_part.strip()
    return pid, kind_part.strip()


def _create_exclusive_file(target: Path, payload: bytes) -> None:
    """Atomically create *target* only if absent, writing *payload*."""
    if hasattr(os, "link"):
        tmp = target.parent / f".daemon_lock.tmp.{os.getpid()}.{secrets.token_hex(4)}"
        fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)

        try:
            os.link(str(tmp), str(target))
            try:
                tmp.unlink()
            except OSError:
                pass
            return
        except FileExistsError:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        except OSError as exc:
            # Some filesystems disallow hardlinks; fall back to O_CREAT | O_EXCL.
            try:
                tmp.unlink()
            except OSError:
                pass
            if exc.errno not in (errno.EPERM, errno.EACCES, errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL):
                raise

    fd2 = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd2, payload)
    finally:
        os.close(fd2)


class WorkspaceDaemonLock:
    """Exclusive workspace lock guarding `aa serve` and `aa mcp` daemons."""

    def __init__(self, workspace_root: Path, kind: str, *, pid: Optional[int] = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.kind = (kind or "daemon").strip()
        self.pid = int(pid if pid is not None else os.getpid())
        self.lock_path = self.workspace_root / ".aa_state" / ".daemon_lock"
        self._owns_lock = False
        self._recovered_stale: Optional[Tuple[Optional[int], str]] = None

    @property
    def recovered_stale(self) -> Optional[Tuple[Optional[int], str]]:
        """Details of any stale lock `(pid, kind)` cleared during `acquire()`."""
        return self._recovered_stale

    @property
    def owns_lock(self) -> bool:
        return self._owns_lock

    def _allow_multi_daemon(self) -> bool:
        return os.environ.get("AA_ALLOW_MULTI_DAEMON", "").strip().lower() in ("1", "true", "yes")

    def acquire(self) -> "WorkspaceDaemonLock":
        """Acquire `.aa_state/.daemon_lock` or recover a stale dead-PID lock."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"{self.pid}:{self.kind}\n".encode("utf-8")

        for _attempt in range(4):
            try:
                _create_exclusive_file(self.lock_path, payload)
                self._owns_lock = True
                return self
            except FileExistsError:
                try:
                    raw = self.lock_path.read_text(encoding="utf-8", errors="ignore")
                except FileNotFoundError:
                    continue
                existing_pid, existing_kind = _parse_lock_payload(raw)
                if existing_pid is not None and is_pid_alive(existing_pid):
                    if self._allow_multi_daemon():
                        self._owns_lock = False
                        return self
                    kind_label = existing_kind or "daemon"
                    raise WorkspaceLockError(
                        f"Another {kind_label} daemon (PID {existing_pid}) is already running in "
                        f"{self.workspace_root} ({self.lock_path}). Stop it or set "
                        f"AA_ALLOW_MULTI_DAEMON=1 to bypass."
                    )

                # Dead PID or unparseable stale lockfile: clean up and retry.
                self._recovered_stale = (existing_pid, existing_kind)
                try:
                    self.lock_path.unlink()
                except FileNotFoundError:
                    pass

        raise WorkspaceLockError(f"Could not acquire workspace lock at {self.lock_path}")

    def release(self) -> None:
        """Remove `.aa_state/.daemon_lock` only if still owned by this PID/kind."""
        if not self._owns_lock:
            return
        try:
            raw = self.lock_path.read_text(encoding="utf-8", errors="ignore")
        except FileNotFoundError:
            self._owns_lock = False
            return
        existing_pid, existing_kind = _parse_lock_payload(raw)
        if existing_pid == self.pid and existing_kind == self.kind:
            try:
                self.lock_path.unlink()
            except FileNotFoundError:
                pass
        self._owns_lock = False

    def __enter__(self) -> "WorkspaceDaemonLock":
        return self.acquire()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()
