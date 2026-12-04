"""Async Node lifecycle (prep -> exec with retry/timeout -> post), routing DSL, and InspectorNode."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Iterable, List, Optional, Tuple

from advanced_analysis.core.messages import build_fresh_inspector_messages
from advanced_analysis.core.store import ContextView, SharedStore
from advanced_analysis.llm.adapter import ChatMessage

NON_TRANSIENT_ERRORS = (PermissionError, TypeError, ValueError, KeyError)


class ScopedCommit:
    """Restricts post() mutations to a node's designated write namespace."""

    def __init__(self, store: SharedStore, namespace: str) -> None:
        self._store, self.namespace = store, namespace

    async def __call__(self, updates: Dict[str, Any]) -> None:
        await self._store.commit(self.namespace, updates)


class _EdgeTransition:
    def __init__(self, source: "Node", action: str) -> None:
        self.source, self.action = source, action

    def __rshift__(self, target: "Node") -> "Node":
        self.source.edges[self.action] = target
        return target


class Node:
    """PocketFlow-derived execution unit with isolated ContextView and bounded exec()."""

    def __init__(
        self, name: Optional[str] = None, *, write_namespace: str = "default",
        read_namespaces: Optional[Iterable[str]] = None, allowed_keys: Optional[Iterable[str]] = None,
        denied_keys: Optional[Iterable[str]] = None, timeout_s: float = 120.0,
        max_retries: int = 2, backoff_base_s: float = 0.05, policy: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.name = name or self.__class__.__name__
        self.write_namespace = write_namespace
        self.read_namespaces = set(read_namespaces) if read_namespaces is not None else None
        self.allowed_keys = set(allowed_keys) if allowed_keys is not None else None
        self.denied_keys = set(denied_keys) if denied_keys is not None else set()
        self.timeout_s, self.max_retries, self.backoff_base_s = timeout_s, max_retries, backoff_base_s
        self.policy: Dict[str, Any] = dict(policy or {})
        self.edges: Dict[str, "Node"] = {}

    def __rshift__(self, other: "Node") -> "Node":
        self.edges["default"] = other
        return other

    def __sub__(self, action: str) -> _EdgeTransition:
        return _EdgeTransition(self, action)

    def make_view(self, store: SharedStore) -> ContextView:
        return store.view(allowed_namespaces=self.read_namespaces, allowed_keys=self.allowed_keys, denied_keys=self.denied_keys)

    async def prep(self, view: ContextView) -> Any: return view.materialize()
    async def exec(self, prep_res: Any) -> Any: return prep_res
    async def exec_fallback(self, prep_res: Any, exc: Exception) -> Any: raise exc
    async def post(self, commit: ScopedCommit, prep_res: Any, exec_res: Any) -> str: return "default"

    async def run_exec_with_retry(self, prep_res: Any) -> Tuple[Any, int]:
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 2):
            try:
                return await asyncio.wait_for(self.exec(prep_res), timeout=self.timeout_s), attempt
            except NON_TRANSIENT_ERRORS:
                raise
            except Exception as exc:
                if getattr(exc, "retry_safe", True) is False:
                    raise
                last_exc = exc
                if attempt <= self.max_retries:
                    await asyncio.sleep(self.backoff_base_s * (2 ** (attempt - 1)))
        assert last_exc is not None
        return await self.exec_fallback(prep_res, last_exc), self.max_retries + 1


class InspectorNode(Node):
    """Zero-context Inspector enforcing structural ContextView AND fresh ChatMessage list."""

    def __init__(self, name: str = "InspectorNode", **kwargs: Any) -> None:
        kwargs.setdefault("write_namespace", "inspector")
        denied = set(kwargs.pop("denied_keys", set())) | {"builder_thinking", "builder_history"}
        allowed = kwargs.pop("allowed_keys", {"requirements", "kill_gates", "artifact", "telemetry", "plan"})
        super().__init__(name=name, allowed_keys=allowed, denied_keys=denied, **kwargs)

    def build_messages(self, view: ContextView) -> List[ChatMessage]:
        return build_fresh_inspector_messages(
            requirements=str(view.get("requirements", "")),
            kill_gates=list(view.get("kill_gates", ())),
            artifact=str(view.get("artifact", "")),
            telemetry=str(view.get("telemetry", "")),
        )
