"""Process-group isolated shell execution with ShellGuard, sandboxing, git checkpoints, and scrubbed env."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from advanced_analysis.safety.audit import AuditStore
from advanced_analysis.safety.shellguard import ApprovalTokenStore, ShellGuard
from advanced_analysis.tools.base import ToolResult
from advanced_analysis.tools.env_probe import EnvProbe

SAFE_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR", "USER", "LOGNAME", "PREFIX")
MAX_CHECKPOINT_FILE_BYTES = 20 * 1024 * 1024  # 20 MB cap matching AuditStore
KEEP_CHECKPOINT_REFS = 20


def _trusted_termux_ld_preload() -> str:
    """Preserve Termux libtermux-exec.so under $PREFIX/lib when running in Termux."""
    prefix = os.environ.get("PREFIX", "").strip()
    raw_preload = os.environ.get("LD_PRELOAD", "").strip()
    if not prefix or not raw_preload:
        return ""
    if not (os.environ.get("TERMUX_VERSION") or prefix.startswith("/data/data/com.termux")):
        return ""
    lib_dir = os.path.normpath(os.path.join(prefix, "lib"))
    kept: List[str] = []
    for entry in raw_preload.split(os.pathsep):
        cand = entry.strip()
        if not cand:
            continue
        norm = os.path.normpath(cand)
        base = os.path.basename(norm)
        if os.path.dirname(norm) == lib_dir and base.startswith("libtermux-exec") and base.endswith(".so"):
            kept.append(cand)
    return os.pathsep.join(kept)


def scrub_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    termux_preload = _trusted_termux_ld_preload()
    if termux_preload:
        env["LD_PRELOAD"] = termux_preload
    if extra:
        env.update(extra)
    return env


def cap_head_tail(raw: bytes, max_bytes: int) -> Tuple[str, bool]:
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", errors="replace"), False
    half = max_bytes // 2
    head = raw[:half].decode("utf-8", errors="replace")
    tail = raw[-half:].decode("utf-8", errors="replace")
    omitted = len(raw) - (2 * half)
    return f"{head}\n... [{omitted} bytes omitted] ...\n{tail}", True


def _prune_checkpoint_refs(cwd: Path, keep: int = KEEP_CHECKPOINT_REFS) -> None:
    """Keep only the latest `keep` refs under refs/aa-checkpoints/*."""
    lst = subprocess.run(
        ["git", "for-each-ref", "--sort=-committerdate", "--format=%(refname)", "refs/aa-checkpoints"],
        cwd=str(cwd), capture_output=True, text=True, timeout=3.0, check=False,
    )
    if lst.returncode != 0:
        return
    refs = [r.strip() for r in lst.stdout.splitlines() if r.strip()]
    # Tie-break refs within same second by sorting descending on tx_id suffix when needed
    for ref in refs[keep:]:
        subprocess.run(
            ["git", "update-ref", "-d", ref],
            cwd=str(cwd), capture_output=True, text=True, timeout=2.0, check=False,
        )


def _capture_git_checkpoint(cwd: Path, tx_id: str) -> str:
    """Create a non-invasive git plumbing checkpoint under refs/aa-checkpoints/<tx_id>.

    Stages tracked modifications (`git add -u`) plus untracked non-ignored files <= 20 MB
    using a temporary GIT_INDEX_FILE so huge media blobs are never copied into .git/objects/.
    """
    tmp_idx_path: Optional[str] = None
    try:
        chk = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree", "--git-dir"],
            cwd=str(cwd), capture_output=True, text=True, timeout=2.0, check=False,
        )
        lines = [ln.strip() for ln in chk.stdout.splitlines() if ln.strip()]
        if chk.returncode != 0 or len(lines) < 2 or lines[0] != "true":
            return ""
        git_dir = Path(lines[1])
        if not git_dir.is_absolute():
            git_dir = (cwd / git_dir).resolve()

        fd, tmp_idx_path = tempfile.mkstemp(prefix="aa_idx_", suffix=".tmp")
        os.close(fd)
        real_index = git_dir / "index"
        if real_index.is_file():
            shutil.copy2(real_index, tmp_idx_path)
        else:
            os.unlink(tmp_idx_path)  # Let git initialize a clean temp index

        git_env = {**os.environ, "GIT_INDEX_FILE": tmp_idx_path}
        # 1. Stage tracked modifications/deletions
        upd_proc = subprocess.run(
            ["git", "add", "-u"],
            cwd=str(cwd), env=git_env, capture_output=True, text=True, timeout=5.0, check=False,
        )
        if upd_proc.returncode != 0:
            return ""

        # 2. Stage only untracked non-ignored regular files <= 20 MB
        untracked_proc = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=str(cwd), capture_output=True, timeout=5.0, check=False,
        )
        if untracked_proc.returncode == 0 and untracked_proc.stdout:
            eligible: List[str] = []
            for raw_rel in untracked_proc.stdout.split(b"\x00"):
                if not raw_rel:
                    continue
                rel = raw_rel.decode("utf-8", errors="surrogateescape")
                fpath = cwd / rel
                try:
                    if fpath.is_file() and not fpath.is_symlink() and fpath.stat().st_size <= MAX_CHECKPOINT_FILE_BYTES:
                        eligible.append(rel)
                except OSError:
                    continue
            for idx in range(0, len(eligible), 100):
                batch = eligible[idx : idx + 100]
                add_u = subprocess.run(
                    ["git", "add", "--", *batch],
                    cwd=str(cwd), env=git_env, capture_output=True, text=True, timeout=5.0, check=False,
                )
                if add_u.returncode != 0:
                    return ""

        tree_proc = subprocess.run(
            ["git", "write-tree"],
            cwd=str(cwd), env=git_env, capture_output=True, text=True, timeout=3.0, check=False,
        )
        tree_sha = tree_proc.stdout.strip()
        if tree_proc.returncode != 0 or not tree_sha:
            return ""

        head_chk = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=str(cwd), capture_output=True, text=True, timeout=2.0, check=False,
        )
        commit_cmd = ["git", "commit-tree", tree_sha]
        if head_chk.returncode == 0 and head_chk.stdout.strip():
            commit_cmd.extend(["-p", head_chk.stdout.strip()])
        commit_cmd.extend(["-m", f"aa-checkpoint {tx_id}"])

        commit_proc = subprocess.run(
            commit_cmd, cwd=str(cwd), capture_output=True, text=True, timeout=3.0, check=False,
        )
        commit_sha = commit_proc.stdout.strip()
        if commit_proc.returncode != 0 or not commit_sha:
            return ""

        ref_name = f"refs/aa-checkpoints/{tx_id}"
        upd = subprocess.run(
            ["git", "update-ref", ref_name, commit_sha],
            cwd=str(cwd), capture_output=True, text=True, timeout=2.0, check=False,
        )
        if upd.returncode == 0:
            _prune_checkpoint_refs(cwd)
            return commit_sha
        return ""
    except Exception:
        return ""
    finally:
        if tmp_idx_path and os.path.exists(tmp_idx_path):
            try:
                os.unlink(tmp_idx_path)
            except OSError:
                pass


def _build_sandbox_argv(
    bins: Dict[str, bool],
    inner_argv: Sequence[str],
    cwd: Path,
    *,
    allow_network: bool,
) -> Tuple[List[str], str]:
    if bins.get("bwrap"):
        cmd = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--bind", str(cwd), str(cwd), "--dev", "/dev", "--proc", "/proc"]
        if not allow_network:
            cmd.append("--unshare-net")
        cmd.append("--")
        cmd.extend(inner_argv)
        return cmd, "bwrap"
    if bins.get("firejail"):
        cmd = ["firejail", "--quiet", "--noprofile"]
        if not allow_network:
            cmd.append("--net=none")
        cmd.append("--")
        cmd.extend(inner_argv)
        return cmd, "firejail"
    return list(inner_argv), "none"


async def run_shell(
    *,
    argv: Optional[Sequence[str]] = None,
    command: Optional[str] = None,
    cwd: Path = Path("."),
    timeout_s: float = 30.0,
    max_stdout_bytes: int = 32768,
    max_stderr_bytes: int = 16384,
    approval_token: Optional[str] = None,
    token_store: Optional[ApprovalTokenStore] = None,
    audit: Optional[AuditStore] = None,
    env_probe: Optional[EnvProbe] = None,
    use_sandbox: bool = True,
    allow_network: bool = False,
    node: str = "unknown",
    branch_id: str = "main",
) -> ToolResult:
    """Execute a command with ShellGuard checks, optional Linux sandbox, git checkpoint, and pgroup kill."""
    t0 = time.perf_counter()
    cwd_res = cwd.resolve()
    decision = ShellGuard.evaluate(command=command, argv=argv, cwd=str(cwd_res))

    if decision.verdict == "BLOCK":
        if audit is not None:
            audit.log_event({
                "event": "shell_blocked", "command": decision.normalized_command,
                "reason": decision.reason, "node": node, "branch_id": branch_id,
            })
        return ToolResult(ok=False, error=decision.reason, exit_code=126, retry_safe=True, cancel_policy="kill_pgroup")

    if decision.verdict == "ASK":
        store = token_store or ApprovalTokenStore()
        ok, msg = (False, "Missing approval token.")
        if approval_token:
            ok, msg = store.consume(approval_token, decision, str(cwd_res))
        if not ok:
            issued = store.issue(decision, str(cwd_res))
            return ToolResult(
                ok=False,
                error=f"APPROVAL_REQUIRED: {decision.reason} ({msg})",
                exit_code=126,
                data={
                    "approval_token": issued,
                    "digest": decision.digest,
                    "normalized_command": decision.normalized_command,
                    "cwd": str(cwd_res),
                    "requires_root": decision.requires_root,
                },
                retry_safe=True,
                cancel_policy="kill_pgroup",
            )

    probe = env_probe or EnvProbe(cwd_res)
    bins = probe.static().get("binaries", {})
    sh_bin = shutil.which("sh") or "sh"
    raw_argv = list(argv) if argv is not None else [sh_bin, "-c", decision.normalized_command]
    launch_argv, sandbox_used = (
        _build_sandbox_argv(bins, raw_argv, cwd_res, allow_network=allow_network)
        if use_sandbox else (raw_argv, "none")
    )

    tx_id = ""
    git_ref = ""
    retry_safe = True
    if not decision.is_readonly:
        tx_id = audit.new_tx_id("sh") if audit is not None else AuditStore.new_tx_id("sh")
        retry_safe = False
        git_ref = _capture_git_checkpoint(cwd_res, tx_id)

    proc = await asyncio.create_subprocess_exec(
        *launch_argv,
        cwd=str(cwd_res),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=scrub_env(),
        start_new_session=True,
    )

    async def _kill_pgroup() -> None:
        if proc.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except Exception:
            pass

    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        await _kill_pgroup()
        return ToolResult(
            ok=False, error=f"Command timed out after {timeout_s}s", exit_code=124,
            tx_id=tx_id, retry_safe=retry_safe, cancel_policy="kill_pgroup",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    except asyncio.CancelledError:
        await _kill_pgroup()
        raise

    out_str, out_trunc = cap_head_tail(out_b, max_stdout_bytes)
    err_str, err_trunc = cap_head_tail(err_b, max_stderr_bytes)
    exit_code = int(proc.returncode or 0)

    if audit is not None:
        audit.log_event({
            "event": "shell_exec",
            "tx_id": tx_id,
            "command": decision.normalized_command,
            "exit_code": exit_code,
            "sandbox": sandbox_used,
            "git_checkpoint": git_ref,
            "is_readonly": decision.is_readonly,
            "node": node,
            "branch_id": branch_id,
        })

    return ToolResult(
        ok=(exit_code == 0),
        data={"stdout": out_str, "stderr": err_str, "sandbox": sandbox_used, "git_checkpoint": git_ref},
        error="" if exit_code == 0 else (err_str or f"Exited with code {exit_code}"),
        exit_code=exit_code,
        truncated=out_trunc,
        stderr_truncated=err_trunc,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        tx_id=tx_id,
        retry_safe=retry_safe,
        cancel_policy="kill_pgroup",
    )
