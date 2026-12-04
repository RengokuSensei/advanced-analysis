"""Structured ProgressEvent stream primitive and stderr step-ticker formatter."""

from __future__ import annotations

import inspect
import json
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, TextIO

PROGRESS_EVENT_TYPES = (
    "enter",
    "tool_call",
    "tool_result",
    "llm_call",
    "llm_result",
    "pause",
    "resume",
    "verify",
    "abort",
    "exit",
)


@dataclass(frozen=True)
class ProgressEvent:
    """JSON-serializable execution progress event emitted by nodes and flows."""

    ts: float
    node: str
    event_type: str
    detail: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    elapsed_s: float = 0.0
    budget_remaining_s: float = 0.0
    budget_remaining_calls: int = 0

    def __post_init__(self) -> None:
        if self.event_type not in PROGRESS_EVENT_TYPES:
            raise ValueError(f"Unsupported ProgressEvent type '{self.event_type}'.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


async def emit_progress_event(
    callback: Optional[Callable[[ProgressEvent], Any]],
    event: ProgressEvent,
) -> None:
    """Invoke sync or async `on_event` callback safely."""
    if callback is None:
        return
    res = callback(event)
    if inspect.isawaitable(res):
        await res


class StepTicker:
    """Coalesces tool_call + tool_result pairs into one concise stderr line per step."""

    def __init__(self, stream: Optional[TextIO] = None, *, enabled: bool = True) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = enabled
        self._pending_tool: Dict[str, ProgressEvent] = {}
        self.lines: list[str] = []

    def _write(self, line: str) -> None:
        self.lines.append(line)
        if self.enabled and self.stream is not None:
            print(line, file=self.stream, flush=True)

    def handle(self, event: ProgressEvent) -> None:
        if event.event_type == "tool_call":
            self._pending_tool[event.node] = event
            return
        if event.event_type == "tool_result":
            pending = self._pending_tool.pop(event.node, None)
            call_txt = pending.detail if pending else "tool"
            line = (
                f"[{event.elapsed_s:5.1f}s] {event.node}: {call_txt} -> {event.detail} "
                f"(rem: {event.budget_remaining_calls}c/{event.budget_remaining_s:.0f}s)"
            )
            self._write(line)
            return
        if event.event_type in ("enter", "pause", "resume", "verify", "abort"):
            extra = f" | {event.detail}" if event.detail else ""
            line = (
                f"[{event.elapsed_s:5.1f}s] {event.node} [{event.event_type}]{extra} "
                f"(rem: {event.budget_remaining_calls}c/{event.budget_remaining_s:.0f}s)"
            )
            self._write(line)
        elif event.event_type == "llm_result" and (event.tokens_in or event.tokens_out):
            line = (
                f"[{event.elapsed_s:5.1f}s] {event.node} [llm] {event.detail} "
                f"in={event.tokens_in} out={event.tokens_out}"
            )
            self._write(line)


def make_event(
    node: str,
    event_type: str,
    *,
    detail: str = "",
    tokens_in: int = 0,
    tokens_out: int = 0,
    elapsed_s: float = 0.0,
    budget_remaining_s: float = 0.0,
    budget_remaining_calls: int = 0,
    ts: Optional[float] = None,
) -> ProgressEvent:
    return ProgressEvent(
        ts=float(time.time() if ts is None else ts),
        node=node,
        event_type=event_type,
        detail=detail,
        tokens_in=int(tokens_in),
        tokens_out=int(tokens_out),
        elapsed_s=round(float(elapsed_s), 3),
        budget_remaining_s=round(float(budget_remaining_s), 3),
        budget_remaining_calls=int(budget_remaining_calls),
    )
