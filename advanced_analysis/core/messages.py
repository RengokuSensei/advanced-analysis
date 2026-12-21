"""Typed messages, MsgHub room broadcast, and fresh inspector prompt builder."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence

from advanced_analysis.llm.adapter import ChatMessage


@dataclass(frozen=True)
class Msg:
    """Universal immutable message exchanged between agents."""

    sender: str
    role: str
    content: str
    images: tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_chat_message(self) -> ChatMessage:
        return ChatMessage(role=self.role, content=self.content, images=list(self.images), name=self.sender)


class AgentParticipant(Protocol):
    """Minimal observe/reply contract inspired by AgentScope."""

    name: str
    async def observe(self, msg: Msg) -> None: ...
    async def reply(self, msg: Optional[Msg] = None) -> Msg: ...


class MsgHub:
    """Publish-subscribe room broadcasting replies to observe() without extra LLM calls."""

    def __init__(self, participants: Sequence[AgentParticipant]) -> None:
        self.participants: List[AgentParticipant] = list(participants)
        self.history: List[Msg] = []

    async def __aenter__(self) -> "MsgHub":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def broadcast(self, msg: Msg, *, exclude_sender: bool = True) -> None:
        self.history.append(msg)
        for p in self.participants:
            if not (exclude_sender and p.name == msg.sender):
                await p.observe(msg)


def build_fresh_inspector_messages(
    *, requirements: str, kill_gates: Sequence[str], artifact: str, telemetry: str = "",
) -> List[ChatMessage]:
    """Construct a brand-new LLM context for zero-context inspection (zero Builder trace)."""
    gates_txt = "\n".join(f"- {g}" for g in kill_gates) if kill_gates else "- (none specified)"
    return [
        ChatMessage(
            role="system",
            content=(
                "You are an independent Domain Inspector in a CLEAN ISOLATED CONTEXT. "
                "Audit strictly against requirements, kill-gates, and executed telemetry. "
                "Check affected callers outside the diff, trust boundaries, edge cases, and missing checks; "
                "for each defect state the concrete problem, impact, and minimal fix. "
                'Return JSON: {"passed": bool, "defects": [str], "missing_sensor": str}.'
            ),
        ),
        ChatMessage(
            role="user",
            content=(
                f"REQUIREMENTS:\n{requirements}\n\nKILL-GATES:\n{gates_txt}\n\n"
                f"ARTIFACT:\n{artifact}\n\nTELEMETRY:\n{telemetry or 'None'}"
            ),
        ),
    ]
