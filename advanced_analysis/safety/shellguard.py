"""Fail-closed command inspection and single-use HITL approval tokens.

SCOPE & TRUST BOUNDARY:
ShellGuard inspects command strings and argv lists only. Launching an interpreter
(python3, node, sh, bash, perl, ruby) crosses a trust boundary that static string
inspection cannot audit (e.g., arbitrary script logic or dynamic imports). Such calls
therefore never auto-ALLOW and require sandboxing + explicit ASK confirmation.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Tuple

Verdict = Literal["ALLOW", "ASK", "BLOCK"]

SAFE_READONLY_BINS = frozenset({
    "ls", "cat", "head", "tail", "wc", "grep", "rg", "pwd", "which",
    "uname", "id", "whoami", "echo", "stat", "file", "df", "free", "ps", "ss",
})

SAFE_GIT_SUBCOMMANDS = frozenset({
    "status", "log", "diff", "show", "rev-parse", "branch", "ls-files",
})

INTERPRETER_BINS = frozenset({
    "sh", "bash", "dash", "zsh", "fish", "ksh",
    "python", "python3", "node", "perl", "ruby", "php", "pwsh", "powershell",
    "su", "sudo", "eval", "exec", "source",
})

# Unrecoverable / bricking patterns blocked outright
HARD_BLOCK_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", "fork bomb"),
    (r"(?:^|\s)mkfs(?:\.[a-zA-Z0-9_+-]+)?(?:\s|$)", "filesystem format (mkfs)"),
    (r"\bdd\b.*\bof=/dev/block/", "raw Android block device write (dd)"),
    (r"\bdd\b.*\bof=/dev/(?:sd|nvme|mmcblk|loop|vd)[a-z0-9]*", "raw block device write (dd)"),
    (r">\s*/dev/block/", "redirection to raw block device"),
    (r"/proc/sysrq-trigger\b", "sysrq trigger write"),
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(?:\s|$|\*)", "recursive root deletion"),
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(?:system|vendor|boot|recovery|data|etc|apex|product|system_ext|odm|metadata)\b", "critical OS partition deletion"),
    (r"\breboot\s+(?:bootloader|edl)\b", "bootloader/EDL reboot"),
    (r"\bchmod\s+-[a-zA-Z]*R[a-zA-Z]*\s+777\s+/", "recursive 777 on root path"),
    (r"\bformat\s+[a-zA-Z]:", "Windows drive format"),
)

# Protected Linux + Rooted Android (Magisk/KernelSU) paths and privileged tools
PROTECTED_PATHS: Tuple[str, ...] = (
    "/dev/block/", "/data/adb/", "/metadata/", "/apex/", "/product/",
    "/system_ext/", "/odm/", "/system", "/vendor", "/boot", "/etc",
    "/data/dalvik-cache", "/proc/sysrq-trigger",
)

PRIVILEGED_CMD_PATTERNS: Tuple[str, ...] = (
    r"(?:^|[\s;|&])(?:su|sudo)(?:\s|$)",
    r"/(?:system|vendor|sbin|magisk)/(?:x?bin/)?su(?:\s|$)",
    r"\b(?:magisk|ksud|resetprop|setprop|fastboot)\b",
    r"\bmount\b.*\brw\b.*\bremount\b|\bmount\b.*\bremount\b.*\brw\b",
    r"\bpm\s+(?:uninstall|disable(?:-user)?)\b",
    r"\bchmod\s+-[a-zA-Z]*R\s+777\b",
    r"\bdel\s+/[sS]\b|\brd\s+/[sS]\b|\bpowershell\b.*-enc",
)

# Expansion/obfuscation patterns rejected from ALLOW (fail-closed)
EXPANSION_OR_OBFUSCATION_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\$\(", "command substitution $()"),
    (r"`", "backtick substitution"),
    (r"[<>]\(", "process substitution"),
    (r"\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*", "shell variable / $IFS expansion"),
    (r"[\r\n]", "newline/CR injection"),
    (r"['\"][a-zA-Z0-9_]*['\"][a-zA-Z0-9_]|[a-zA-Z0-9_]['\"]{2}[a-zA-Z0-9_]", "empty-quote token splitting"),
    (r"\\[a-zA-Z]", "backslash-in-word obfuscation"),
    (r"\|\s*(?:env\s+)?(?:/[a-zA-Z0-9_./-]*/)?(?:sh|bash|dash|zsh|python3?|node|perl|ruby|su|sudo)\b", "pipe to interpreter/su"),
)


@dataclass(frozen=True)
class GuardDecision:
    verdict: Verdict
    reason: str
    normalized_command: str
    requires_root: bool
    digest: str = ""
    is_readonly: bool = False


class ApprovalTokenStore:
    """Single-use SHA-256 approval tokens bound to (normalized_command, cwd, requires_root)."""

    def __init__(self, ttl_s: float = 300.0) -> None:
        self.ttl_s = ttl_s
        self._pending: Dict[str, Tuple[str, float]] = {}  # token -> (digest, expires_at)

    @staticmethod
    def compute_digest(normalized_command: str, cwd: str, requires_root: bool) -> str:
        resolved_cwd = str(Path(cwd).resolve())
        payload = f"{normalized_command}\x00{resolved_cwd}\x00{int(requires_root)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def issue(self, decision: GuardDecision, cwd: str) -> str:
        digest = self.compute_digest(decision.normalized_command, cwd, decision.requires_root)
        token = secrets.token_urlsafe(24)
        self._pending[token] = (digest, time.monotonic() + self.ttl_s)
        return token

    def consume(self, token: str, decision: GuardDecision, cwd: str) -> Tuple[bool, str]:
        record = self._pending.pop(token, None)
        if record is None:
            return False, "Invalid or already-consumed approval token."
        expected_digest, expires_at = record
        if time.monotonic() > expires_at:
            return False, "Approval token expired."
        actual_digest = self.compute_digest(decision.normalized_command, cwd, decision.requires_root)
        if not secrets.compare_digest(expected_digest, actual_digest):
            return False, "Approval token mismatch (command, cwd, or root flag changed)."
        return True, "Approved"


class ShellGuard:
    """Fail-closed command evaluator with allowlist-first read-only checks."""

    @staticmethod
    def normalize_argv(argv: Sequence[str]) -> str:
        return " ".join(shlex.quote(arg) for arg in argv)

    @classmethod
    def _is_readonly_pipeline(cls, command: str) -> bool:
        if any(tok in command for tok in (">", ">>", "&&", "||", ";", "&")):
            return False
        segments = [seg.strip() for seg in command.split("|")]
        for seg in segments:
            if not seg:
                return False
            try:
                parts = shlex.split(seg)
            except ValueError:
                return False
            if not parts:
                return False
            base = Path(parts[0]).name
            if base in INTERPRETER_BINS:
                return False
            if base == "git":
                if len(parts) < 2 or parts[1] not in SAFE_GIT_SUBCOMMANDS:
                    return False
                continue
            if base == "find":
                if any(flag in parts[1:] for flag in ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf")):
                    return False
                continue
            if base not in SAFE_READONLY_BINS:
                return False
        return True

    @classmethod
    def evaluate(
        cls,
        command: Optional[str] = None,
        *,
        argv: Optional[Sequence[str]] = None,
        cwd: str = ".",
    ) -> GuardDecision:
        if argv is not None:
            cmd_str = cls.normalize_argv(argv)
        elif command is not None:
            cmd_str = command.strip()
        else:
            raise ValueError("Provide either command or argv to ShellGuard.evaluate().")

        if not cmd_str:
            return GuardDecision("BLOCK", "Empty command", "", False)

        # 1. Hard catastrophic blocks
        for pat, desc in HARD_BLOCK_PATTERNS:
            if re.search(pat, cmd_str, re.IGNORECASE):
                d = ApprovalTokenStore.compute_digest(cmd_str, cwd, True)
                return GuardDecision("BLOCK", f"Blocked catastrophic operation: {desc}", cmd_str, True, d)

        requires_root = any(re.search(pat, cmd_str) for pat in PRIVILEGED_CMD_PATTERNS)
        touches_protected = any(p in cmd_str for p in PROTECTED_PATHS)
        requires_root = requires_root or touches_protected
        digest = ApprovalTokenStore.compute_digest(cmd_str, cwd, requires_root)

        # 2. Fail-closed expansion / obfuscation checks (unless pure argv with shell=False)
        if argv is None:
            for pat, desc in EXPANSION_OR_OBFUSCATION_PATTERNS:
                if re.search(pat, cmd_str):
                    if "pipe to interpreter" in desc:
                        return GuardDecision("BLOCK", f"Blocked {desc}", cmd_str, True, digest)
                    return GuardDecision("ASK", f"Shell expansion/obfuscation detected ({desc})", cmd_str, requires_root, digest)

        # 3. Check explicit argv against protected/privileged/interpreter trust boundary
        if argv is not None and argv:
            base = Path(argv[0]).name
            if base in INTERPRETER_BINS or requires_root:
                return GuardDecision(
                    "ASK",
                    f"Trust boundary or privileged target ({base})",
                    cmd_str,
                    requires_root,
                    digest,
                    is_readonly=False,
                )
            if base == "git" and (len(argv) < 2 or argv[1] not in SAFE_GIT_SUBCOMMANDS):
                return GuardDecision("ASK", "Mutating or unallowlisted git subcommand", cmd_str, False, digest)
            if base == "find" and any(f in argv[1:] for f in ("-delete", "-exec", "-execdir", "-ok")):
                return GuardDecision("ASK", "Mutating find flag", cmd_str, False, digest)
            if base in SAFE_READONLY_BINS or base in ("git", "find"):
                return GuardDecision("ALLOW", "Allowlisted read-only argv", cmd_str, False, digest, is_readonly=True)
            return GuardDecision("ASK", f"Non-allowlisted binary '{base}'", cmd_str, requires_root, digest)

        # 4. Raw shell string: strict allowlist-first
        if not requires_root and cls._is_readonly_pipeline(cmd_str):
            return GuardDecision("ALLOW", "Allowlisted read-only pipeline", cmd_str, False, digest, is_readonly=True)

        reason = "Privileged/protected path command" if requires_root else "Command requires confirmation (not in read-only allowlist)"
        return GuardDecision("ASK", reason, cmd_str, requires_root, digest, is_readonly=False)

    @classmethod
    def is_recognized_test_runner(
        cls,
        command: Optional[str] = None,
        *,
        argv: Optional[Sequence[str]] = None,
    ) -> bool:
        """Return True only for pure, unchained recognized test-runner invocations."""
        dec = cls.evaluate(command=command, argv=argv, cwd=".")
        if dec.verdict == "BLOCK" or dec.requires_root:
            return False
        cmd_str = dec.normalized_command.strip()
        if not cmd_str:
            return False

        # Reject shell chaining, redirection, backgrounding, newlines, and expansions.
        if any(op in cmd_str for op in (";", "|", "&", ">", "<", "`", "$(", "${", "\n", "\r")):
            return False
        for pat, _ in EXPANSION_OR_OBFUSCATION_PATTERNS:
            if re.search(pat, cmd_str):
                return False

        try:
            tokens = shlex.split(cmd_str)
        except ValueError:
            return False
        if not tokens:
            return False

        # Reject inline code flags such as -c (e.g. python3 -c).
        if any(tok == "-c" or tok.startswith("-c=") for tok in tokens[1:]):
            return False

        bin_name = Path(tokens[0]).name.lower()
        if bin_name in ("python", "python3") or re.fullmatch(r"python3\.\d+", bin_name):
            return len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] in ("unittest", "pytest")
        if bin_name in ("pytest", "py.test"):
            return True
        if bin_name in ("npm", "pnpm", "yarn", "cargo", "go"):
            return len(tokens) >= 2 and tokens[1] == "test"
        return False
