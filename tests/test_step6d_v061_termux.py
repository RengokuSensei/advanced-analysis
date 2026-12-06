"""Step 6D Regression Suite: v0.6.1 Android Termux SELinux, Lockfile, and W^X Fixes."""

from __future__ import annotations

import errno
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from advanced_analysis.config import EngineConfig, PlatformInfo, safe_path_exists
from advanced_analysis.core import CancelToken, lockfile
from advanced_analysis.core.lockfile import WorkspaceDaemonLock, WorkspaceLockError
from advanced_analysis.safety.audit import AuditStore
from advanced_analysis.server import RunSession, ServerState, build_status_snapshot
from advanced_analysis.tools.env_probe import EnvProbe
from advanced_analysis.tools.shell_tool import scrub_env


class TestStep6DV061Termux(unittest.TestCase):
    def test_env_probe_and_platform_survive_selinux_permission_error(self) -> None:
        orig_exists = Path.exists

        def guarded_exists(p: Path) -> bool:
            s = str(p)
            if s.startswith("/data/adb/") or s.startswith("/system/") or s == "/data/data/com.termux":
                raise PermissionError(errno.EACCES, "Permission denied", s)
            return orig_exists(p)

        with tempfile.TemporaryDirectory() as tmp:
            probe = EnvProbe(Path(tmp))
            with patch.object(Path, "exists", autospec=True, side_effect=guarded_exists):
                info = PlatformInfo.detect()
                self.assertEqual(info.cwd, str(Path.cwd()))
                st = probe.static(force_refresh=True)
                self.assertIn("binaries", st)
                self.assertFalse(safe_path_exists("/data/adb/magisk"))

    def test_lockfile_falls_back_cleanly_without_os_link(self) -> None:
        no_link_os = SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if k != "link"})
        self.assertFalse(hasattr(no_link_os, "link"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(lockfile, "os", no_link_os):
                first = WorkspaceDaemonLock(root, "mcp").acquire()
                try:
                    second = WorkspaceDaemonLock(root, "serve", pid=os.getpid() + 1)
                    with patch.object(lockfile, "is_pid_alive", return_value=True):
                        with self.assertRaises(WorkspaceLockError):
                            second.acquire()
                finally:
                    first.release()

                reacquired = WorkspaceDaemonLock(root, "serve").acquire()
                reacquired.release()

    def test_scrub_env_preserves_only_trusted_termux_exec_preload(self) -> None:
        with patch.dict(
            os.environ,
            {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "PREFIX": "",
                "TERMUX_VERSION": "",
                "LD_PRELOAD": "/tmp/evil.so",
            },
            clear=False,
        ):
            clean_linux = scrub_env()
            self.assertNotIn("LD_PRELOAD", clean_linux)

        with patch.dict(
            os.environ,
            {
                "PATH": "/data/data/com.termux/files/usr/bin:/system/bin",
                "PREFIX": "/data/data/com.termux/files/usr",
                "TERMUX_VERSION": "googleplay.2026.10.09",
                "LD_PRELOAD": "/data/data/com.termux/files/usr/lib/libtermux-exec.so:/tmp/evil.so",
            },
            clear=False,
        ):
            clean_termux = scrub_env()
            self.assertEqual(
                clean_termux.get("LD_PRELOAD"),
                "/data/data/com.termux/files/usr/lib/libtermux-exec.so",
            )

    def test_status_snapshot_never_observes_terminal_status_without_detail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = ServerState(Path(tmp), EngineConfig())
            for i in range(40):
                rid = f"run_{i}"
                rs = RunSession(run_id=rid, task_text="t", tier=1, cancel_token=CancelToken())
                with state.lock:
                    state.runs[rid] = rs

                outcome = {"status": "completed", "answer": f"ok_{i}", "run_status": "completed", "verification_status": "checks_passed"}
                stop_poll = threading.Event()
                torn_errors: list[str] = []

                def _poller(cur_id: str = rid) -> None:
                    while not stop_poll.is_set():
                        _, snap = build_status_snapshot(state, run_id=cur_id)
                        st = snap["run"]["status"]
                        if st == "completed" and "detail" not in snap:
                            torn_errors.append(f"Missing detail for completed {cur_id}")

                t = threading.Thread(target=_poller)
                t.start()
                state._finish_session(rs, outcome)
                _, final_snap = build_status_snapshot(state, run_id=rid)
                stop_poll.set()
                t.join(timeout=2.0)
                self.assertEqual(torn_errors, [])
                self.assertEqual(final_snap["run"]["status"], "completed")
                self.assertEqual(final_snap["detail"]["answer"], f"ok_{i}")

    def test_audit_store_concurrent_manifest_writes_never_crash_list_transactions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "work.py"
            target.write_text("v = 0\n", encoding="utf-8")
            audit = AuditStore(root)
            stop = threading.Event()
            read_errors: list[str] = []

            def _reader() -> None:
                while not stop.is_set():
                    try:
                        txs = audit.list_transactions()
                        for tx in txs:
                            if not isinstance(tx, dict) or "tx_id" not in tx:
                                read_errors.append(f"Corrupt tx payload: {tx!r}")
                    except Exception as exc:
                        read_errors.append(f"{type(exc).__name__}: {exc}")

            t = threading.Thread(target=_reader)
            t.start()
            try:
                for i in range(1, 80):
                    tx_id = audit.new_tx_id("wr")
                    audit.snapshot_before(tx_id, target, node="Builder")
                    target.write_text(f"v = {i}\n", encoding="utf-8")
                    audit.finalize_tx_file(tx_id, target, node="Builder")
            finally:
                stop.set()
                t.join(timeout=2.0)

            self.assertEqual(read_errors, [])


if __name__ == "__main__":
    unittest.main()
