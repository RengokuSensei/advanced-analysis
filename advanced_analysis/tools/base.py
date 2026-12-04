"""Unified tool result contract and retry-ownership marker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

CancelPolicy = Literal["kill_pgroup", "graceful"]


@dataclass
class ToolResult:
    """Atomic, buffered outcome returned by every Step 3 tool.

    RETRY OWNERSHIP:
    Tools NEVER retry internally. Retries are owned solely by core.Node.run_exec_with_retry().
    Tools that mutate state (write_file, line_edit, non-read-only shell_tool) MUST set
    retry_safe=False once a tx_id is created so Nodes never blindly replay partial mutations.
    """

    ok: bool
    data: Any = None
    error: str = ""
    exit_code: int = 0
    truncated: bool = False
    stderr_truncated: bool = False
    duration_ms: float = 0.0
    tx_id: str = ""
    retry_safe: bool = True
    cancel_policy: CancelPolicy = "graceful"


class NonRetryableToolError(RuntimeError):
    """Raised when a tool mutation failed after creating a transaction and must not retry."""

    retry_safe: bool = False

    def __init__(self, message: str, *, tx_id: str = "") -> None:
        super().__init__(message)
        self.tx_id = tx_id
