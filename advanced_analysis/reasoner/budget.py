"""Between-node BudgetTracker enforcing per-tier LLM call and active processing-time caps."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from advanced_analysis.config import DEFAULT_TIER_BUDGETS


class BudgetTracker:
    """Tracks cumulative calls, active processing time (excluding pause waits), and thinking caps at node boundaries."""

    def __init__(
        self,
        tier: int,
        tier_budgets: Optional[Dict[int, Dict[str, float]]] = None,
        *,
        time_fn: Callable[[], float] = time.monotonic,
        prior_processing_s: float = 0.0,
        prior_paused_s: float = 0.0,
        prior_llm_calls: int = 0,
        prior_tokens_in: int = 0,
        prior_tokens_out: int = 0,
        prior_node_records: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        table = tier_budgets or DEFAULT_TIER_BUDGETS
        limits = table.get(tier) or table.get(1) or DEFAULT_TIER_BUDGETS.get(tier, DEFAULT_TIER_BUDGETS[1])
        self.tier = tier
        self.max_llm_calls = int(limits.get("max_llm_calls", 6))
        self.max_wall_s = float(limits.get("max_wall_s", 540.0))
        self._time_fn = time_fn
        self.started_at = float(time_fn())
        self.prior_processing_s = float(prior_processing_s)
        self.paused_s = round(float(prior_paused_s), 3)
        self.llm_calls = int(prior_llm_calls)
        self.tokens_in = int(prior_tokens_in)
        self.tokens_out = int(prior_tokens_out)
        self.node_records: List[Dict[str, Any]] = list(prior_node_records or [])

    def processing_s(self) -> float:
        """Active execution seconds excluding human HITL pause wait time."""
        return round(self.prior_processing_s + max(0.0, float(self._time_fn()) - self.started_at), 3)

    def elapsed_s(self) -> float:
        """Alias for active processing_s() used for budget accounting."""
        return self.processing_s()

    def total_wall_s(self) -> float:
        """Total elapsed seconds including paused wait time."""
        return round(self.processing_s() + self.paused_s, 3)

    def remaining_s(self) -> float:
        return round(max(0.0, self.max_wall_s - self.processing_s()), 3)

    def remaining_calls(self) -> int:
        return max(0, self.max_llm_calls - self.llm_calls)

    def sync_tier(self, tier: int, tier_budgets: Optional[Dict[int, Dict[str, float]]] = None) -> None:
        table = tier_budgets or DEFAULT_TIER_BUDGETS
        limits = table.get(tier) or table.get(1) or DEFAULT_TIER_BUDGETS.get(tier, DEFAULT_TIER_BUDGETS[1])
        self.tier = int(tier)
        self.max_llm_calls = int(limits.get("max_llm_calls", self.max_llm_calls))
        self.max_wall_s = float(limits.get("max_wall_s", self.max_wall_s))

    def record_node(
        self,
        node: str,
        *,
        llm_calls: int = 0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        thinking_tokens: int = 0,
        stage_a_cap: int = 0,
    ) -> None:
        self.llm_calls += int(llm_calls)
        self.tokens_in += int(tokens_in)
        self.tokens_out += int(tokens_out)
        proc = self.processing_s()
        self.node_records.append({
            "node": node,
            "llm_calls": llm_calls,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "thinking_tokens": thinking_tokens,
            "stage_a_cap": stage_a_cap,
            "processing_s": proc,
            "paused_s": self.paused_s,
            "elapsed_s": proc,
        })

    def state_dict(self) -> Dict[str, Any]:
        proc = self.processing_s()
        return {
            "tier": self.tier,
            "max_llm_calls": self.max_llm_calls,
            "max_wall_s": self.max_wall_s,
            "processing_s": proc,
            "paused_s": self.paused_s,
            "total_wall_s": round(proc + self.paused_s, 3),
            "elapsed_s": proc,
            "llm_calls": self.llm_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "node_records": list(self.node_records),
        }

    @classmethod
    def from_state_dict(
        cls,
        data: Dict[str, Any],
        *,
        tier_budgets: Optional[Dict[int, Dict[str, float]]] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> "BudgetTracker":
        return cls(
            tier=int(data.get("tier", 1)),
            tier_budgets=tier_budgets,
            time_fn=time_fn,
            prior_processing_s=float(data.get("processing_s", 0.0)),
            prior_paused_s=float(data.get("paused_s", 0.0)),
            prior_llm_calls=int(data.get("llm_calls", 0)),
            prior_tokens_in=int(data.get("tokens_in", 0)),
            prior_tokens_out=int(data.get("tokens_out", 0)),
            prior_node_records=list(data.get("node_records", [])),
        )

    def check_boundary(
        self,
        next_node: str,
        *,
        completed_nodes: Sequence[str],
        remaining_nodes: Sequence[str],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Return (ok_to_proceed, disclosure_if_exceeded). Never aborts mid-node."""
        proc = self.processing_s()
        reason = ""
        if self.llm_calls >= self.max_llm_calls:
            reason = f"LLM call budget reached ({self.llm_calls}/{self.max_llm_calls}) before {next_node}."
        elif proc >= self.max_wall_s:
            reason = f"Processing wall-clock budget reached ({proc}s/{self.max_wall_s}s) before {next_node}."

        if not reason:
            return True, None
        return False, {
            "budget_exceeded": True,
            "reason": reason,
            "tier": self.tier,
            "llm_calls": self.llm_calls,
            "max_llm_calls": self.max_llm_calls,
            "processing_s": proc,
            "paused_s": self.paused_s,
            "total_wall_s": round(proc + self.paused_s, 3),
            "elapsed_s": proc,
            "max_wall_s": self.max_wall_s,
            "completed_nodes": list(completed_nodes),
            "skipped_nodes": list(remaining_nodes),
            "node_records": list(self.node_records),
        }
