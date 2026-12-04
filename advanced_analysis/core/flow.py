"""Async Flow engine (Flow-as-Node), LLM concurrency semaphore, tracing, and parallel branches."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence, Tuple

from advanced_analysis.core.events import ProgressEvent, emit_progress_event, make_event
from advanced_analysis.core.node import Node, ScopedCommit
from advanced_analysis.core.store import SharedStore, hash_payload
from advanced_analysis.core.termination import MaxStepsTermination, TerminationCondition
from advanced_analysis.llm.adapter import ModelAdapter


class CancelledError(RuntimeError):
    """Raised when a CancelToken aborts execution cleanly at a node or step boundary."""

    retry_safe = False


_ACTIVE_CANCEL_TOKEN: contextvars.ContextVar[Optional["CancelToken"]] = contextvars.ContextVar(
    "aa_active_cancel_token", default=None
)


def get_active_cancel_token() -> Optional["CancelToken"]:
    return _ACTIVE_CANCEL_TOKEN.get()


def set_active_cancel_token(token: Optional["CancelToken"]) -> contextvars.Token[Optional["CancelToken"]]:
    return _ACTIVE_CANCEL_TOKEN.set(token)


class CancelToken:
    """Thread-safe cooperative + in-flight socket cancellation token."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason: str = "user_cancelled"
        self._abort_hooks: Dict[int, Callable[[], None]] = {}
        self._next_hook_id: int = 1

    def register_abort_hook(self, callback: Callable[[], None]) -> int:
        with self._lock:
            if self._event.is_set():
                raise CancelledError(self._reason)
            hid = self._next_hook_id
            self._next_hook_id += 1
            self._abort_hooks[hid] = callback
            return hid

    def unregister_abort_hook(self, hook_id: int) -> None:
        with self._lock:
            self._abort_hooks.pop(hook_id, None)

    def cancel(self, reason: str = "user_cancelled") -> None:
        with self._lock:
            self._reason = (reason or "user_cancelled").strip() or "user_cancelled"
            self._event.set()
            hooks = list(self._abort_hooks.values())
        for cb in hooks:
            try:
                cb()
            except Exception:
                pass

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise CancelledError(self.reason)


class RuntimeContext:
    """Shared execution context with per-loop LLM concurrency semaphore and event stream."""

    def __init__(
        self,
        adapter: Optional[ModelAdapter] = None,
        max_concurrent_llm: int = 1,
        on_event: Optional[Callable[[ProgressEvent], Any]] = None,
        budget_snapshot_fn: Optional[Callable[[], Tuple[float, float, int]]] = None,
        cancel_token: Optional[CancelToken] = None,
    ) -> None:
        self.adapter = adapter
        self.max_concurrent_llm = max(1, int(max_concurrent_llm))
        self.on_event = on_event
        self.budget_snapshot_fn = budget_snapshot_fn
        self.cancel_token = cancel_token
        self._semaphores: Dict[int, asyncio.Semaphore] = {}
        self.in_flight_usage: Dict[str, Dict[str, int]] = {}
        self.partial_node_state: Dict[str, Dict[str, Any]] = {}

    def check_cancelled(self) -> None:
        if self.cancel_token is not None:
            self.cancel_token.raise_if_cancelled()

    def reset_in_flight(self, node: str) -> None:
        self.in_flight_usage[node] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "llm_calls": 0,
            "thinking_tokens": 0,
        }

    def record_in_flight(
        self,
        node: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        llm_calls: int = 0,
        thinking_tokens: int = 0,
    ) -> None:
        bucket = self.in_flight_usage.setdefault(
            node,
            {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0, "thinking_tokens": 0},
        )
        bucket["prompt_tokens"] += int(prompt_tokens)
        bucket["completion_tokens"] += int(completion_tokens)
        bucket["llm_calls"] += int(llm_calls)
        bucket["thinking_tokens"] += int(thinking_tokens)

    @asynccontextmanager
    async def llm_slot(self) -> AsyncIterator[None]:
        sem = self._semaphores.setdefault(id(asyncio.get_running_loop()), asyncio.Semaphore(self.max_concurrent_llm))
        async with sem:
            self.check_cancelled()
            cv_tok = _ACTIVE_CANCEL_TOKEN.set(self.cancel_token)
            try:
                yield
            finally:
                _ACTIVE_CANCEL_TOKEN.reset(cv_tok)

    async def emit(
        self,
        node: str,
        event_type: str,
        *,
        detail: str = "",
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        if self.on_event is None:
            return
        elapsed_s, rem_s, rem_calls = (0.0, 0.0, 0)
        if self.budget_snapshot_fn is not None:
            elapsed_s, rem_s, rem_calls = self.budget_snapshot_fn()
        ev = make_event(
            node,
            event_type,
            detail=detail,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            elapsed_s=elapsed_s,
            budget_remaining_s=rem_s,
            budget_remaining_calls=rem_calls,
        )
        await emit_progress_event(self.on_event, ev)


class Flow(Node):
    """Composable graph runner that subclasses Node so sub-flows nest cleanly."""

    def __init__(
        self, start: Node, *, name: Optional[str] = None, termination: Optional[TerminationCondition] = None,
        max_steps: int = 25, runtime: Optional[RuntimeContext] = None, branch_id: str = "main", **kwargs: Any,
    ) -> None:
        super().__init__(name=name or f"Flow({start.name})", **kwargs)
        self.start, self.max_steps = start, max_steps
        self.termination = termination or MaxStepsTermination(max_steps)
        self.runtime = runtime or RuntimeContext()
        self.branch_id = branch_id

    async def _run_node(self, node: Node, store: SharedStore, branch_id: str) -> str:
        t0 = time.perf_counter()
        self.runtime.check_cancelled()
        self.runtime.reset_in_flight(node.name)
        self.runtime.partial_node_state.pop(node.name, None)
        prep_res = await node.prep(node.make_view(store))
        in_hash, attempt, err_msg, exec_res = hash_payload(prep_res), 1, "", None
        cv_tok = _ACTIVE_CANCEL_TOKEN.set(self.runtime.cancel_token)
        try:
            self.runtime.check_cancelled()
            exec_res, attempt = await node.run_exec_with_retry(prep_res)
            self.runtime.check_cancelled()
            return await node.post(ScopedCommit(store, node.write_namespace), prep_res, exec_res)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            _ACTIVE_CANCEL_TOKEN.reset(cv_tok)
            await store.append_trace({
                "node": node.name, "t": round(time.time(), 6), "input_hash": in_hash,
                "output_hash": hash_payload(exec_res) if not err_msg else "",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "tokens_in": int((
                    exec_res.get("_usage", {})
                    if isinstance(exec_res, dict)
                    else self.runtime.in_flight_usage.get(node.name, {})
                ).get("prompt_tokens", 0)),
                "tokens_out": int((
                    exec_res.get("_usage", {})
                    if isinstance(exec_res, dict)
                    else self.runtime.in_flight_usage.get(node.name, {})
                ).get("completion_tokens", 0)),
                "error": err_msg, "branch_id": branch_id, "attempt": attempt,
            })

    async def run_flow(self, store: SharedStore, *, branch_id: Optional[str] = None) -> Tuple[str, str]:
        bid, current, step, last_action = branch_id or self.branch_id, self.start, 0, "default"
        while current is not None:
            self.runtime.check_cancelled()
            stop, reason = self.termination.should_stop(step, last_action, store.view())
            if stop:
                return last_action, reason
            if isinstance(current, Flow):
                last_action, _ = await current.run_flow(store, branch_id=bid)
            else:
                last_action = await self._run_node(current, store, bid)
            step += 1
            current = current.edges.get(last_action)
        return last_action, "end_of_graph"

    async def exec(self, prep_res: Any) -> Any:
        raise RuntimeError("Call Flow.run_flow(store) or Flow.run_sync(store) to execute a Flow.")

    def run_sync(self, store: SharedStore, *, branch_id: Optional[str] = None) -> Tuple[str, str]:
        return asyncio.run(self.run_flow(store, branch_id=branch_id))


async def run_parallel_branches(branches: Sequence[Tuple[str, Flow]], store: SharedStore) -> List[Tuple[str, str, str]]:
    """Run candidate Flows concurrently; LLM calls serialize automatically when Semaphore=1."""
    async def _one(bid: str, fl: Flow) -> Tuple[str, str, str]:
        act, reason = await fl.run_flow(store, branch_id=bid)
        return bid, act, reason

    return list(await asyncio.gather(*(_one(bid, fl) for bid, fl in branches)))
