"""Step 3A unit tests for ShellGuard, shell_tool, fs_tools, AuditStore /undo, and EnvProbe."""

import asyncio
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from advanced_analysis.core import Flow, Node, SharedStore
from advanced_analysis.safety import ApprovalTokenStore, AuditStore, ShellGuard
from advanced_analysis.tools import (
    EnvProbe,
    NonRetryableToolError,
    ReadTracker,
    line_edit,
    read_file,
    run_shell,
    search_files,
    write_file,
)


class TestShellGuardAndTokens(unittest.TestCase):
    def test_bypass_tricks_fail_closed(self) -> None:
        for cmd in (
            "r''m -rf /tmp/foo",
            'r""m -rf /tmp/foo',
            "cat ${IFS}/etc/passwd",
            "echo $IFS$PATH",
            "echo $(whoami)",
            "echo `id`",
            "find . -name '*.tmp' -delete",
        ):
            dec = ShellGuard.evaluate(command=cmd)
            self.assertNotEqual(dec.verdict, "ALLOW", f"Bypass allowed: {cmd}")

        pipe_block = ShellGuard.evaluate(command="echo ZWNobyAx | base64 -d | sh")
        self.assertEqual(pipe_block.verdict, "BLOCK")

    def test_android_protected_paths_and_commands(self) -> None:
        dd_blk = ShellGuard.evaluate(command="dd if=/dev/zero of=/dev/block/sda1")
        self.assertEqual(dd_blk.verdict, "BLOCK")

        adb_ask = ShellGuard.evaluate(command="ls /data/adb/modules")
        self.assertEqual(adb_ask.verdict, "ASK")
        self.assertTrue(adb_ask.requires_root)

        su_ask = ShellGuard.evaluate(command="su -c id")
        self.assertEqual(su_ask.verdict, "ASK")
        self.assertTrue(su_ask.requires_root)

        safe = ShellGuard.evaluate(command="ls -la | head -n 5")
        self.assertEqual(safe.verdict, "ALLOW")
        self.assertTrue(safe.is_readonly)

        interp = ShellGuard.evaluate(argv=["python3", "-c", "print(1)"])
        self.assertEqual(interp.verdict, "ASK")

    def test_single_use_approval_token_and_mismatch(self) -> None:
        store = ApprovalTokenStore()
        dec = ShellGuard.evaluate(command="touch a.txt", cwd="/tmp")
        tok = store.issue(dec, "/tmp")

        # Mismatched command or cwd fails and invalidates/does not match
        dec_other_cmd = ShellGuard.evaluate(command="touch b.txt", cwd="/tmp")
        ok_bad, _ = store.consume("wrong-tok", dec, "/tmp")
        self.assertFalse(ok_bad)

        # Issue fresh token for mismatch check (consume pops)
        tok2 = store.issue(dec, "/tmp")
        ok_diff, _ = store.consume(tok2, dec_other_cmd, "/tmp")
        self.assertFalse(ok_diff)

        # Valid single-use token succeeds once, then fails on replay
        tok3 = store.issue(dec, "/tmp")
        self.assertTrue(store.consume(tok3, dec, "/tmp")[0])
        self.assertFalse(store.consume(tok3, dec, "/tmp")[0])


class TestShellToolSandboxCheckpointAndCancel(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "git required")
    def test_sandbox_none_audit_git_checkpoint_and_env_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(root), check=True)
            (root / "a.txt").write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "add", "a.txt"], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(root), check=True)
            # Add a small untracked file, a >20MB untracked blob (skipped), and dirty tracked file
            (root / "a.txt").write_text("v2_dirty\n", encoding="utf-8")
            (root / "untracked.py").write_text("print('hi')\n", encoding="utf-8")
            with (root / "huge_media.mp4").open("wb") as hf:
                hf.truncate(21 * 1024 * 1024)

            audit = AuditStore(root)
            tokens = ApprovalTokenStore()
            probe = EnvProbe(root)
            probe._static_cache = {
                "binaries": {"bwrap": False, "firejail": False, "git": True},
                "llm_server": {"parallel_slots": 1, "vision_enabled": False, "vision_text_overlap": False},
            }

            with patch.dict(os.environ, {"AA_API_KEY": "SECRET_KEY_VALUE"}):
                # Mutating shell command needs approval token
                cmd = "python3 -c \"import os; print(os.environ.get('AA_API_KEY', 'SCRUBBED'))\""
                need_tok = asyncio.run(run_shell(command=cmd, cwd=root, token_store=tokens, audit=audit, env_probe=probe))
                self.assertFalse(need_tok.ok)
                tok = need_tok.data["approval_token"]

                res = asyncio.run(run_shell(
                    command=cmd, cwd=root, approval_token=tok, token_store=tokens,
                    audit=audit, env_probe=probe, node="Builder", branch_id="b1",
                ))
            self.assertTrue(res.ok, res.error)
            self.assertFalse(res.retry_safe)
            self.assertTrue(res.tx_id.startswith("sh_"))
            self.assertIn("SCRUBBED", res.data["stdout"])
            self.assertEqual(res.data["sandbox"], "none")
            chk_sha = res.data["git_checkpoint"]
            self.assertTrue(chk_sha)

            # Verify ref exists under refs/aa-checkpoints/<tx_id>, untracked file is inside it, and real index/stash untouched
            ref_sha = subprocess.run(
                ["git", "rev-parse", f"refs/aa-checkpoints/{res.tx_id}"],
                cwd=str(root), capture_output=True, text=True, check=True,
            ).stdout.strip()
            self.assertEqual(ref_sha, chk_sha)
            tree_files = subprocess.run(
                ["git", "ls-tree", "-r", "--name-only", ref_sha],
                cwd=str(root), capture_output=True, text=True, check=True,
            ).stdout.splitlines()
            self.assertIn("untracked.py", tree_files)
            self.assertNotIn("huge_media.mp4", tree_files)
            stash_list = subprocess.run(
                ["git", "stash", "list"], cwd=str(root), capture_output=True, text=True, check=True,
            ).stdout.strip()
            self.assertEqual(stash_list, "")
            staged = subprocess.run(
                ["git", "diff", "--cached", "--name-only"], cwd=str(root), capture_output=True, text=True, check=True,
            ).stdout.strip()
            self.assertEqual(staged, "")

            lines = [json.loads(l) for l in audit.audit_path.read_text().splitlines()]
            self.assertEqual(lines[-1]["sandbox"], "none")
            self.assertEqual(lines[-1]["node"], "Builder")
            self.assertEqual(lines[-1]["branch_id"], "b1")
            self.assertTrue(lines[-1]["git_checkpoint"])

    def test_cancelled_error_kills_process_group_and_stdout_stderr_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid_file = root / "child.pid"
            tokens = ApprovalTokenStore()
            probe = EnvProbe(root)
            probe._static_cache = {"binaries": {"bwrap": False, "firejail": False}}

            async def run_and_cancel() -> None:
                argv = [
                    "python3", "-c",
                    f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)",
                ]
                dec = ShellGuard.evaluate(argv=argv, cwd=str(root))
                tok = tokens.issue(dec, str(root))
                task = asyncio.create_task(
                    run_shell(argv=argv, cwd=root, approval_token=tok, token_store=tokens, env_probe=probe)
                )
                for _ in range(40):
                    if pid_file.exists():
                        break
                    await asyncio.sleep(0.05)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            asyncio.run(run_and_cancel())
            self.assertTrue(pid_file.exists())
            child_pid = int(pid_file.read_text())
            # Give OS a moment to reap; process must be dead
            time.sleep(0.05)
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

            # Separate head+tail stdout & stderr truncation flags
            argv_out = [
                "python3", "-c",
                "import sys; sys.stdout.write('A'*200); sys.stderr.write('B'*20)",
            ]
            dec2 = ShellGuard.evaluate(argv=argv_out, cwd=str(root))
            tok2 = tokens.issue(dec2, str(root))
            res2 = asyncio.run(run_shell(
                argv=argv_out, cwd=root, approval_token=tok2, token_store=tokens,
                env_probe=probe, max_stdout_bytes=40, max_stderr_bytes=100,
            ))
            self.assertTrue(res2.truncated)
            self.assertFalse(res2.stderr_truncated)
            self.assertIn("bytes omitted", res2.data["stdout"])


class TestFsToolsAuditUndoAndRetrySafety(unittest.TestCase):
    def test_symlink_escape_binary_sniff_stale_hash_and_bottom_up_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            outside = Path(tmp) / "outside.txt"
            root.mkdir()
            outside.write_text("secret", encoding="utf-8")
            (root / "link.txt").symlink_to(outside)
            (root / "bin.dat").write_bytes(b"\x00\x01\x02binary")

            # Symlink & ../ escape blocked
            r_sym = asyncio.run(read_file(root, "link.txt"))
            self.assertFalse(r_sym.ok)
            self.assertIn("escapes workspace", r_sym.error)
            r_dot = asyncio.run(read_file(root, "../outside.txt"))
            self.assertFalse(r_dot.ok)

            # Binary sniff blocked
            r_bin = asyncio.run(read_file(root, "bin.dat"))
            self.assertFalse(r_bin.ok)
            self.assertIn("BINARY_FILE", r_bin.error)

            # Write, read, stale hash check, and multi-hunk bottom-up edit
            tracker = ReadTracker()
            audit = AuditStore(root)
            w1 = asyncio.run(write_file(root, "app.py", "a = 1\nb = 2\nc = 3\nd = 4\n", tracker=tracker, audit=audit))
            self.assertTrue(w1.ok)
            self.assertFalse(w1.retry_safe)

            r1 = asyncio.run(read_file(root, "app.py", tracker=tracker))
            h1 = r1.data["content_hash"]

            # External modification triggers STALE_FILE
            (root / "app.py").write_text("a = 1\nb = 2\nc = 3\nd = 999\n", encoding="utf-8")
            stale = asyncio.run(line_edit(
                root, "app.py",
                [{"start_line": 1, "end_line": 1, "target_block": "a = 1", "replacement": "a = 10"}],
                expected_hash=h1, tracker=tracker, audit=audit,
            ))
            self.assertFalse(stale.ok)
            self.assertIn("STALE_FILE", stale.error)

            # Re-read and apply 2 non-overlapping hunks bottom-up
            r2 = asyncio.run(read_file(root, "app.py", tracker=tracker))
            e_ok = asyncio.run(line_edit(
                root, "app.py",
                [
                    {"start_line": 1, "end_line": 1, "target_block": "a = 1", "replacement": "a = 10\na2 = 11"},
                    {"start_line": 4, "end_line": 4, "target_block": "d = 999", "replacement": "d = 40"},
                ],
                expected_hash=r2.data["content_hash"], tracker=tracker, audit=audit, node="Builder", branch_id="main",
            ))
            self.assertTrue(e_ok.ok, e_ok.error)
            self.assertFalse(e_ok.retry_safe)
            self.assertEqual((root / "app.py").read_text(), "a = 10\na2 = 11\nb = 2\nc = 3\nd = 40\n")

            # Undo check: external change refuses without --force, succeeds with --force
            (root / "app.py").write_text("manual edit\n", encoding="utf-8")
            u_refuse = audit.undo(e_ok.tx_id, force=False)
            self.assertFalse(u_refuse.ok)
            self.assertIn("EXTERNAL_CHANGE", u_refuse.error)

            u_force = audit.undo(e_ok.tx_id, force=True)
            self.assertTrue(u_force.ok)
            self.assertEqual((root / "app.py").read_text(), "a = 1\nb = 2\nc = 3\nd = 999\n")

    def test_truncation_guard_placeholders_search_and_cancelled_tmp_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = ReadTracker()
            big = "\n".join(f"line_{i} = {i}" for i in range(40)) + "\n"
            asyncio.run(write_file(root, "big.py", big, tracker=tracker))
            r = asyncio.run(read_file(root, "big.py", tracker=tracker))

            # Placeholder blocked
            ph = asyncio.run(write_file(root, "big.py", "# ... existing code ...\nline_1 = 1\n", tracker=tracker))
            self.assertFalse(ph.ok)
            self.assertIn("PLACEHOLDER_REJECTED", ph.error)

            # Truncation guard (>40% shrink on >30-line file)
            shrunk = asyncio.run(write_file(root, "big.py", "line_0 = 0\n", expected_hash=r.data["content_hash"], tracker=tracker))
            self.assertFalse(shrunk.ok)
            self.assertIn("TRUNCATION_GUARD", shrunk.error)

            # Search skips binary & ignored dirs
            (root / ".git").mkdir()
            (root / ".git" / "ignored.py").write_text("line_0 = 0\n")
            sr = asyncio.run(search_files(root, r"line_0"))
            self.assertEqual(len(sr.data["matches"]), 1)

            # CancelledError removes sibling .tmp file cleanly
            async def cancel_write() -> None:
                with patch("os.replace", side_effect=asyncio.CancelledError):
                    with self.assertRaises(asyncio.CancelledError):
                        await write_file(root, "cancel.txt", "hello")

            asyncio.run(cancel_write())
            tmps = list(root.glob("*.tmp"))
            self.assertEqual(tmps, [])

    def test_node_respects_non_retryable_tool_error(self) -> None:
        attempts = 0

        class WriteNode(Node):
            async def exec(self, prep_res):
                nonlocal attempts
                attempts += 1
                raise NonRetryableToolError("mutation failed after tx", tx_id="wr_123")

        store = SharedStore()
        with self.assertRaises(NonRetryableToolError):
            Flow(WriteNode(max_retries=2, backoff_base_s=0.001)).run_sync(store)
        self.assertEqual(attempts, 1)

    def test_overlapping_hunks_bwrap_wrap_and_snapshot_pruning(self) -> None:
        from advanced_analysis.tools.shell_tool import _build_sandbox_argv

        cmd_bwrap, mode_b = _build_sandbox_argv({"bwrap": True, "firejail": False}, ["ls", "-la"], Path("/tmp"), allow_network=False)
        self.assertEqual(mode_b, "bwrap")
        self.assertIn("--unshare-net", cmd_bwrap)
        self.assertIn("--", cmd_bwrap)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = ReadTracker()
            audit = AuditStore(root, budget_mb=0)
            asyncio.run(write_file(root, "m.txt", "1\n2\n3\n4\n", tracker=tracker, audit=audit))
            r = asyncio.run(read_file(root, "m.txt", tracker=tracker))
            ov = asyncio.run(line_edit(
                root, "m.txt",
                [
                    {"start_line": 1, "end_line": 2, "target_block": "1\n2", "replacement": "a"},
                    {"start_line": 2, "end_line": 3, "target_block": "2\n3", "replacement": "b"},
                ],
                expected_hash=r.data["content_hash"], tracker=tracker, audit=audit,
            ))
            self.assertFalse(ov.ok)
            self.assertIn("OVERLAPPING_HUNKS", ov.error)

            # 6 more writes => 7 total tx; budget_mb=0 must still keep latest 5
            for i in range(6):
                cur = asyncio.run(read_file(root, "m.txt", tracker=tracker))
                asyncio.run(write_file(root, "m.txt", f"v{i}\n2\n3\n4\n", expected_hash=cur.data["content_hash"], tracker=tracker, audit=audit))
                time.sleep(0.002)
            self.assertEqual(len(audit.list_transactions()), 5)


class TestEnvProbe(unittest.TestCase):
    def test_static_dynamic_ttl_and_passive_su(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            probe = EnvProbe(Path(tmp), parallel_slots=2, vision_enabled=True, dynamic_ttl_s=60.0)
            with patch("subprocess.run", side_effect=AssertionError("su/sudo must never run")) as _:
                st = probe.static()
            self.assertTrue(st["llm_server"]["vision_text_overlap"])
            self.assertIn("bwrap", st["binaries"])

            with patch.object(EnvProbe, "_read_free_vram_mb", return_value=3500) as mock_vram:
                d1 = probe.dynamic()
                d2 = probe.dynamic()
                self.assertEqual(mock_vram.call_count, 1)
                self.assertEqual(d1["free_vram_mb"], d2["free_vram_mb"])
                _ = probe.dynamic(force_refresh=True)
                self.assertEqual(mock_vram.call_count, 2)


if __name__ == "__main__":
    unittest.main()
