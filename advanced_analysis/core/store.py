"""Scoped SharedStore, zero-copy read-only ContextView, checkpointing, and trace log."""

from __future__ import annotations

import asyncio, copy, hashlib, json
from types import MappingProxyType
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Set

REQUIRED_TRACE_KEYS = (
    "node", "t", "input_hash", "output_hash", "latency_ms",
    "tokens_in", "tokens_out", "error", "branch_id", "attempt",
)


def hash_payload(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _freeze_readonly(value: Any) -> Any:
    """Wrap dict/list/set read-only; zero-copy for leaf str/bytes/scalars."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_readonly(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_readonly(v) for v in value)
    if isinstance(value, set):
        return frozenset(_freeze_readonly(v) for v in value)
    return value


def unfreeze_readonly(value: Any) -> Any:
    """Recursively convert MappingProxyType/tuple/frozenset into plain JSON-safe dict/list."""
    if isinstance(value, Mapping):
        return {str(k): unfreeze_readonly(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [unfreeze_readonly(v) for v in value]
    return value


class ContextView(Mapping[str, Any]):
    """Zero-copy read-only, namespace/key-filtered projection of SharedStore."""

    def __init__(
        self, snapshot: Mapping[str, Mapping[str, Any]], *,
        allowed_namespaces: Optional[Set[str]] = None,
        allowed_keys: Optional[Set[str]] = None, denied_keys: Optional[Set[str]] = None,
    ) -> None:
        self._snapshot, self._allowed_ns, self._allowed_keys = snapshot, allowed_namespaces, allowed_keys
        self._denied_keys = denied_keys or set()
        self._flat: Dict[str, Any] = {
            k: v
            for ns, data in snapshot.items() if self._allowed_ns is None or ns in self._allowed_ns
            for k, v in data.items()
            if k not in self._denied_keys and (self._allowed_keys is None or k in self._allowed_keys)
        }

    def _check_key(self, key: str) -> None:
        if key in self._denied_keys:
            raise PermissionError(f"Access denied to protected key '{key}'.")
        if self._allowed_keys is not None and key not in self._allowed_keys:
            raise PermissionError(f"Key '{key}' is outside this ContextView allowlist.")

    def __getitem__(self, key: str) -> Any:
        self._check_key(key)
        return _freeze_readonly(self._flat[key])

    def __setitem__(self, key: str, value: Any) -> None:
        raise TypeError("ContextView is read-only; mutations are forbidden.")

    def __delitem__(self, key: str) -> None:
        raise TypeError("ContextView is read-only; mutations are forbidden.")

    def __iter__(self) -> Iterator[str]: return iter(self._flat)
    def __len__(self) -> int: return len(self._flat)

    def namespace(self, name: str) -> Mapping[str, Any]:
        if self._allowed_ns is not None and name not in self._allowed_ns:
            raise PermissionError(f"Access denied to namespace '{name}'.")
        return _freeze_readonly({
            k: v for k, v in self._snapshot.get(name, {}).items()
            if k not in self._denied_keys and (self._allowed_keys is None or k in self._allowed_keys)
        })

    def materialize(self) -> Dict[str, Any]:
        return copy.deepcopy(self._flat)


class SharedStore:
    """Async-safe namespaced blackboard with atomic commits and immutable trace."""

    def __init__(self, initial: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self._namespaces: Dict[str, Dict[str, Any]] = copy.deepcopy(initial) if initial else {}
        self._trace: List[Dict[str, Any]] = []
        self._locks: Dict[int, asyncio.Lock] = {}

    def _get_lock(self) -> asyncio.Lock:
        return self._locks.setdefault(id(asyncio.get_running_loop()), asyncio.Lock())

    async def commit(self, namespace: str, updates: Dict[str, Any]) -> None:
        if not isinstance(updates, dict):
            raise TypeError("commit() updates must be a dict.")
        json.dumps(updates)
        async with self._get_lock():
            merged = dict(self._namespaces.get(namespace, {}))
            merged.update(updates)
            self._namespaces[namespace] = merged

    async def append_trace(self, entry: Dict[str, Any]) -> None:
        missing = [k for k in REQUIRED_TRACE_KEYS if k not in entry]
        if missing:
            raise ValueError(f"Trace entry missing required keys: {missing}")
        json.dumps(entry)
        async with self._get_lock():
            self._trace.append(dict(entry))

    def view(
        self, *, allowed_namespaces: Optional[Iterable[str]] = None,
        allowed_keys: Optional[Iterable[str]] = None, denied_keys: Optional[Iterable[str]] = None,
    ) -> ContextView:
        return ContextView(
            self._namespaces,
            allowed_namespaces=set(allowed_namespaces) if allowed_namespaces is not None else None,
            allowed_keys=set(allowed_keys) if allowed_keys is not None else None,
            denied_keys=set(denied_keys) if denied_keys is not None else None,
        )

    @property
    def trace(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(_freeze_readonly(e) for e in self._trace)

    def state_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(unfreeze_readonly({"namespaces": self._namespaces, "trace": self._trace}))

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        clean = unfreeze_readonly(state)
        self._namespaces = copy.deepcopy(clean.get("namespaces", {}))
        self._trace = copy.deepcopy(clean.get("trace", []))
