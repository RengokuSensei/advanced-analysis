"""AxiomBreakerNode: Off-by-default Option 2 Frontier Discovery with 4 deterministic Python halts."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set

from advanced_analysis.config import EngineConfig
from advanced_analysis.core import Node, RuntimeContext
from advanced_analysis.core.store import ContextView
from advanced_analysis.llm.adapter import ChatMessage

VAGUE_TESTS = frozenset({"", "none", "n/a", "na", "unknown", "tbd", "think more"})


def _tokenize(text: str) -> Set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) > 1}


def jaccard_overlap(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass(frozen=True)
class HypothesisProbe:
    hypothesis: str
    breaks_assumption: str
    falsification_test: str
    required_sensor: str = ""

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def filter_and_halt_probes(
    raw_probes: Any,
    *,
    baseline_claim: str,
    available_binaries: Dict[str, bool],
    pass_cap: int = 2,
) -> Dict[str, Any]:
    """Apply all 4 deterministic halts: UNFALSIFIABLE, SENSOR_WALL, ZERO_NEW, PASS_CAP."""
    if not isinstance(raw_probes, list):
        return {"hypotheses": [], "halt_reasons": ["UNFALSIFIABLE"], "missing_sensors": []}

    accepted: List[HypothesisProbe] = []
    halt_reasons: List[str] = []
    missing_sensors: List[str] = []

    for item in raw_probes:
        if len(accepted) >= pass_cap:
            halt_reasons.append("PASS_CAP")
            break
        if not isinstance(item, dict):
            continue
        hyp = str(item.get("hypothesis", "")).strip()
        brk = str(item.get("breaks_assumption", "")).strip()
        test = str(item.get("falsification_test", "")).strip()
        sensor = str(item.get("required_sensor", "")).strip()

        # 1. UNFALSIFIABLE halt
        if not hyp or test.lower().strip(".!") in VAGUE_TESTS or len(test) < 8:
            halt_reasons.append("UNFALSIFIABLE")
            continue

        # 2. ZERO_NEW halt (normalized Jaccard token overlap > 0.85)
        dup_of_existing = any(jaccard_overlap(hyp, prev.hypothesis) > 0.85 for prev in accepted)
        dup_of_baseline = bool(baseline_claim) and jaccard_overlap(hyp, baseline_claim) > 0.85
        if dup_of_existing or dup_of_baseline:
            halt_reasons.append("ZERO_NEW")
            continue

        # 3. SENSOR_WALL halt (required binary/sensor absent from passive EnvProbe)
        if sensor and sensor in available_binaries and not available_binaries[sensor]:
            halt_reasons.append("SENSOR_WALL")
            missing_sensors.append(sensor)
            continue
        if sensor and sensor not in available_binaries and not any(
            sensor.lower() == b.lower() and avail for b, avail in available_binaries.items()
        ):
            # Treat explicitly named non-generic CLI sensor absent from EnvProbe as missing sensor
            if re.match(r"^[a-zA-Z0-9_.-]+$", sensor):
                halt_reasons.append("SENSOR_WALL")
                missing_sensors.append(sensor)
                continue

        accepted.append(HypothesisProbe(
            hypothesis=hyp,
            breaks_assumption=brk,
            falsification_test=test,
            required_sensor=sensor,
        ))

    if len(accepted) >= pass_cap and "PASS_CAP" not in halt_reasons:
        halt_reasons.append("PASS_CAP")

    return {
        "hypotheses": [h.to_dict() for h in accepted],
        "halt_reasons": list(dict.fromkeys(halt_reasons)),
        "missing_sensors": list(dict.fromkeys(missing_sensors)),
    }


class AxiomBreakerNode(Node):
    """Bounded Option 2 Frontier Discovery gated behind enable_axiom_breaker=True."""

    def __init__(self, runtime: RuntimeContext, config: EngineConfig) -> None:
        super().__init__(name="AxiomBreaker", write_namespace="frontier", timeout_s=240.0, max_retries=0)
        self.runtime = runtime
        self.config = config

    async def prep(self, view: ContextView) -> Dict[str, Any]:
        task_ns = view.namespace("task")
        scout_ns = view.namespace("scout")
        plan_ns = view.namespace("plan")
        return {
            "enabled": bool(self.config.enable_axiom_breaker or task_ns.get("enable_axiom_breaker", False)),
            "task_text": str(task_ns.get("task_text", "")),
            "baseline_claim": str(plan_ns.get("boundary_statement", "")),
            "available_binaries": dict(scout_ns.get("env_static", {}).get("binaries", {})),
        }

    async def exec(self, prep_res: Dict[str, Any]) -> Dict[str, Any]:
        if not prep_res["enabled"]:
            return {"skipped": True, "hypotheses": [], "halt_reasons": [], "missing_sensors": [], "_usage": {}}

        assert self.runtime.adapter is not None
        cap = int(self.config.stage_a_budgets.get("axiom_breaker", 512))
        msgs = [
            ChatMessage(
                role="system",
                content=(
                    "You are AxiomBreaker (Option 2 Frontier Discovery). Propose 1-2 counter-consensus "
                    "[HYPOTHESIS] probes that break a hidden assumption of the baseline view, each paired "
                    "with the cheapest falsification_test and any required_sensor binary name.\n"
                    'Return JSON: {"hypotheses": [{"hypothesis": str, "breaks_assumption": str, '
                    '"falsification_test": str, "required_sensor": str}]}.'
                ),
            ),
            ChatMessage(role="user", content=f"TASK:\n{prep_res['task_text']}\nBASELINE: {prep_res['baseline_claim']}"),
        ]
        async with self.runtime.llm_slot():
            parsed, _, resp = await self.runtime.adapter.atwo_stage_structured_call(
                msgs,
                schema_description='{"hypotheses": [{"hypothesis": str, "breaks_assumption": str, "falsification_test": str, "required_sensor": str}]}',
                temperature=0.4,
                stage_a_max_tokens=cap,
                stage_b_max_tokens=384,
            )
        raw_list = parsed.get("hypotheses", []) if isinstance(parsed, dict) else []
        filtered = filter_and_halt_probes(
            raw_list,
            baseline_claim=prep_res["baseline_claim"],
            available_binaries=prep_res["available_binaries"],
            pass_cap=self.config.max_frontier_hypotheses,
        )
        usage = dict(resp.usage or {})
        usage["llm_calls"] = 2
        usage["stage_a_cap"] = cap
        usage["thinking_tokens"] = int(usage.get("stage_a_completion_tokens", 0))
        return {"skipped": False, **filtered, "_usage": usage}

    async def post(self, commit, prep_res, exec_res) -> str:
        await commit(exec_res)
        return "proceed"
