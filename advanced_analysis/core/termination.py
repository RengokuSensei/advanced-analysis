"""Composable termination algebra inspired by AutoGen v0.4+."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Optional, Set, Tuple

from advanced_analysis.core.store import ContextView


class TerminationCondition(ABC):
    """Predicate evaluated after each step; supports | and & composition."""

    @abstractmethod
    def should_stop(self, step: int, last_action: str, view: ContextView) -> Tuple[bool, str]: ...
    def __or__(self, other: "TerminationCondition") -> "TerminationCondition": return _CompositeTermination(self, other, "or")
    def __and__(self, other: "TerminationCondition") -> "TerminationCondition": return _CompositeTermination(self, other, "and")


class _CompositeTermination(TerminationCondition):
    def __init__(self, left: TerminationCondition, right: TerminationCondition, op: str) -> None:
        self.left, self.right, self.op = left, right, op

    def should_stop(self, step: int, last_action: str, view: ContextView) -> Tuple[bool, str]:
        s1, r1 = self.left.should_stop(step, last_action, view)
        if self.op == "or":
            return (True, r1) if s1 else self.right.should_stop(step, last_action, view)
        s2, r2 = self.right.should_stop(step, last_action, view)
        return (True, f"{r1} & {r2}") if (s1 and s2) else (False, "")


class MaxStepsTermination(TerminationCondition):
    def __init__(self, max_steps: int) -> None: self.max_steps = max_steps
    def should_stop(self, step: int, last_action: str, view: ContextView) -> Tuple[bool, str]:
        return (True, f"max_steps={self.max_steps} reached") if step >= self.max_steps else (False, "")


class ActionTermination(TerminationCondition):
    def __init__(self, actions: Iterable[str] = ("finish", "halt", "abort")) -> None: self.actions: Set[str] = set(actions)
    def should_stop(self, step: int, last_action: str, view: ContextView) -> Tuple[bool, str]:
        return (True, f"terminal action '{last_action}'") if last_action in self.actions else (False, "")


class KillGatePassedTermination(TerminationCondition):
    def __init__(self, namespace: str = "inspector", key: str = "passed") -> None: self.namespace, self.key = namespace, key
    def should_stop(self, step: int, last_action: str, view: ContextView) -> Tuple[bool, str]:
        try:
            passed = view.namespace(self.namespace).get(self.key) is True
        except PermissionError:
            return False, ""
        return (True, f"kill-gate {self.namespace}.{self.key} passed") if passed else (False, "")


class ManualInterruptTermination(TerminationCondition):
    def __init__(self) -> None: self._reason: Optional[str] = None
    def trigger(self, reason: str = "manual interrupt / HITL pause") -> None: self._reason = reason
    def should_stop(self, step: int, last_action: str, view: ContextView) -> Tuple[bool, str]:
        return (True, self._reason) if self._reason else (False, "")
