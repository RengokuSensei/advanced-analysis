"""Two-call FrameAuditorNode: Flip Check (+ Circuit Breaker pause) -> PhiSpec Compilation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from advanced_analysis.config import EngineConfig
from advanced_analysis.core import Node, RuntimeContext
from advanced_analysis.core.store import ContextView
from advanced_analysis.llm.adapter import ChatMessage
from advanced_analysis.reasoner.phi_validate import (
    PhiSpec,
    fallback_generic_phi,
    validate_and_normalize_phi,
)

INVALID_BREAKS_TOKENS = frozenset({"", "none", "n/a", "na", "depends", "it depends", "varies", "unknown"})

FLIP_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "flip": {"type": "boolean"},
        "expensive_irreversible": {"type": "boolean"},
        "domain": {"type": "string"},
        "question": {"type": "string"},
        "packets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "axis": {"type": "string"},
                    "reading": {"type": "string"},
                    "claim": {"type": "string"},
                    "breaks": {"type": "string"},
                },
                "required": ["axis", "reading", "claim", "breaks"],
            },
        },
    },
    "required": ["flip", "expensive_irreversible", "domain", "question", "packets"],
}

PHI_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "domain": {"type": "string"},
        "decision_rule": {"type": "string"},
        "boundary_statement": {
            "type": "string",
            "description": (
                "Required when conflict exists: "
                "'Holds under <frame>; if you meant <other frame>, <consequence>.' "
                "Example: 'Holds under Low-Latency Caching; if you meant Strict Consistency, "
                "bypass the read cache and accept higher p99 latency.' Empty string when uncontested."
            ),
        },
        "kill_gates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "check_type": {"type": "string", "enum": ["executable", "diagnostic", "qualitative"]},
                    "command": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["name", "check_type", "command", "description"],
            },
        },
        "domain_levers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "weight": {"type": "number"},
                    "high_anchor": {"type": "string"},
                    "low_anchor": {"type": "string"},
                },
                "required": ["name", "weight", "high_anchor", "low_anchor"],
            },
        },
        "anti_patterns": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "penalty": {"type": "number"},
                    "description": {"type": "string"},
                },
                "required": ["name", "penalty", "description"],
            },
        },
    },
    "required": ["domain", "decision_rule", "boundary_statement", "kill_gates", "domain_levers", "anti_patterns"],
}


@dataclass(frozen=True)
class ConflictPacket:
    axis: str
    reading: str
    claim: str
    breaks: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def validate_conflict_packets(raw_packets: Any) -> Tuple[bool, List[ConflictPacket]]:
    """Require >=2 axes with concrete, falsifiable BREAKS conditions (rejecting 'depends')."""
    if not isinstance(raw_packets, list) or len(raw_packets) < 2:
        return False, []
    valid: List[ConflictPacket] = []
    for item in raw_packets[:3]:
        if not isinstance(item, dict):
            continue
        axis = str(item.get("axis", "")).strip()
        reading = str(item.get("reading", "")).strip()
        claim = str(item.get("claim", "")).strip()
        breaks = str(item.get("breaks", "")).strip()
        if not (axis and reading and claim):
            continue
        if breaks.lower().strip(".!") in INVALID_BREAKS_TOKENS or len(breaks) < 8:
            continue
        valid.append(ConflictPacket(axis=axis, reading=reading, claim=claim, breaks=breaks))
    return (len(valid) >= 2), valid


class FrameAuditorNode(Node):
    """Two-call Frame Gate & Domain-Calibrated Phi Compiler."""

    def __init__(self, runtime: RuntimeContext, config: EngineConfig) -> None:
        super().__init__(name="FrameAuditor", write_namespace="plan", timeout_s=480.0, max_retries=0)
        self.runtime = runtime
        self.config = config

    async def prep(self, view: ContextView) -> Dict[str, Any]:
        task_ns = view.namespace("task")
        gate_ns = view.namespace("gate")
        scout_ns = view.namespace("scout")
        existing_plan = view.namespace("plan")
        return {
            "task_text": str(task_ns.get("task_text", "")),
            "user_clarification": str(task_ns.get("user_clarification", "")),
            "tier": int(gate_ns.get("tier", 1)),
            "scout_summary": {
                "workspace_files": list(scout_ns.get("workspace_files", ()))[:15],
                "env_static": dict(scout_ns.get("env_static", {})),
            },
            "locked_packets": list(existing_plan.get("conflict_packets", ())),
            "locked_domain": str(existing_plan.get("domain", "")),
        }

    async def _run_flip_check(self, task_text: str) -> Tuple[bool, bool, str, str, List[ConflictPacket], Dict[str, int]]:
        assert self.runtime.adapter is not None
        flip_cap = int(self.config.stage_a_budgets.get("frame_auditor_flip", 512))
        msgs = [
            ChatMessage(
                role="system",
                content=(
                    "You are a Frame Flip Detector. Be concise (under 150 words, no JSON yet).\n"
                    "Evaluate TWO independent questions:\n"
                    "1) FLIP: Without unstated context, does a key term, notation, unit, data representation, "
                    "or success criterion invert between 2 incompatible practitioner readings where Axis A concretely BREAKS Axis B?\n"
                    "   - Flips (flip=true): ambiguous version-dot vs decimal ordering (without SemVer stated), "
                    "SI decimal vs binary IEC storage units, numeric value vs literal formatting in CSV/text, "
                    "undefined qualitative goals (e.g. 'engaging', 'fast', 'secure'), or speed-vs-RAM laptop tradeoffs.\n"
                    "   - Does NOT flip (flip=false): explicit standard stated (e.g. SemVer comparison), "
                    "exact SI unit conversion, fixed-length format regex, or single-equation bugfix.\n"
                    "2) EXPENSIVE_IRREVERSIBLE: true ONLY when picking the wrong reading wastes major build work "
                    "or alters files/media irreversibly (false for pure Q&A lookups).\n"
                    "State FLIP (true/false), EXPENSIVE_IRREVERSIBLE (true/false), Domain, clarifying Question, "
                    "and if FLIP=true give 2 Conflict Packets (Axis, Reading, Claim, concrete BREAKS condition)."
                ),
            ),
            ChatMessage(role="user", content=f"TASK:\n{task_text}"),
        ]
        async with self.runtime.llm_slot():
            parsed, _, resp = await self.runtime.adapter.atwo_stage_structured_call(
                msgs,
                schema_description='{"flip": bool, "expensive_irreversible": bool, "domain": str, "question": str, "packets": [{"axis": str, "reading": str, "claim": str, "breaks": str}]}',
                json_schema=FLIP_JSON_SCHEMA,
                temperature=0.1,
                stage_a_max_tokens=flip_cap,
                stage_b_max_tokens=384,
            )
        if not isinstance(parsed, dict) or not parsed.get("flip"):
            return False, False, str((parsed or {}).get("domain", "engineering")), "", [], dict(resp.usage)

        ok_packets, packets = validate_conflict_packets(parsed.get("packets"))
        if not ok_packets:
            return False, False, str(parsed.get("domain", "engineering")), "", [], dict(resp.usage)

        exp = bool(parsed.get("expensive_irreversible", False))
        domain = str(parsed.get("domain", "engineering")).strip() or "engineering"
        question = str(parsed.get("question", "")).strip()
        if not question and exp:
            axes_txt = " vs ".join(p.axis for p in packets[:2])
            question = f"Which optimization axis should govern this task: {axes_txt}?"
        return True, exp, domain, question, packets, dict(resp.usage)

    async def _compile_phi(
        self,
        task_text: str,
        clarification: str,
        domain: str,
        packets: List[ConflictPacket],
    ) -> Tuple[PhiSpec, Dict[str, int]]:
        assert self.runtime.adapter is not None
        phi_cap = int(self.config.stage_a_budgets.get("frame_auditor_phi", 1024))
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        schema_desc = (
            '{"domain": str, "decision_rule": str, '
            '"boundary_statement": str  // Required format when conflict exists: '
            '"Holds under <frame>; if you meant <other frame>, <consequence>." '
            'Example: "Holds under Low-Latency Caching; if you meant Strict Consistency, bypass the read cache and accept higher p99 latency." '
            'FORBIDDEN: bare threshold rules like "Always set TTL = 5s". Must be "" when uncontested., '
            '"kill_gates": [{"name": str, "check_type": "executable"|"diagnostic"|"qualitative", "command": str, "description": str}], '
            '"domain_levers": [{"name": str, "weight": float, "high_anchor": str, "low_anchor": str}], '
            '"anti_patterns": [{"name": str, "penalty": float, "description": str}]}'
        )
        pkt_txt = json.dumps([p.to_dict() for p in packets], indent=2) if packets else "None (uncontested)"
        boundary_rule = (
            "- boundary_statement MUST follow: \"Holds under <frame>; if you meant <other frame>, <consequence>.\"\n"
            "  Worked example: \"Holds under Low-Latency Caching; if you meant Strict Consistency, bypass the read cache and accept higher p99 latency.\"\n"
            "  FORBIDDEN: bare rules/thresholds like \"Always set TTL = 5s\"."
            if packets else "- boundary_statement MUST be empty string \"\" because frames did not conflict."
        )
        base_prompt = (
            f"TASK:\n{task_text}\n\n"
            f"USER CLARIFICATION / LOCKED FRAME: {clarification or 'None'}\n\n"
            f"CONFLICT PACKETS:\n{pkt_txt}\n\n"
            f"Draft a concise PhiSpec plan (under 200 words, short anchor phrases) for domain '{domain}':\n"
            "- 1-2 binary kill_gates (executable gates MUST name a real shell command).\n"
            "- EXACTLY 3 concrete field-specific domain_levers summing to 1.0 (NEVER use 'quality', 'clarity', 'completeness', 'goodness', 'usefulness', 'accuracy').\n"
            "- Short high_anchor and low_anchor strings for every lever.\n"
            "- 1-2 named anti_patterns with penalties >= 0.\n"
            f"- 1-line decision_rule.\n{boundary_rule}"
        )

        validation_errors: List[str] = []
        for attempt in range(2):
            prompt = base_prompt
            if validation_errors:
                prompt += f"\n\nPREVIOUS PHI VALIDATION ERRORS TO FIX:\n{json.dumps(validation_errors)}"
            async with self.runtime.llm_slot():
                parsed, _, resp = await self.runtime.adapter.atwo_stage_structured_call(
                    [
                        ChatMessage(role="system", content="You are the Domain-Calibrated Phi Compiler. Be concise."),
                        ChatMessage(role="user", content=prompt),
                    ],
                    schema_description=schema_desc,
                    json_schema=PHI_JSON_SCHEMA,
                    temperature=0.1,
                    stage_a_max_tokens=phi_cap,
                    stage_b_max_tokens=768,
                )
            for k in ("prompt_tokens", "completion_tokens"):
                total_usage[k] += int(resp.usage.get(k, 0))
            self.runtime.record_in_flight(
                self.name,
                prompt_tokens=int(resp.usage.get("prompt_tokens", 0)),
                completion_tokens=int(resp.usage.get("completion_tokens", 0)),
                llm_calls=2,
                thinking_tokens=int(resp.usage.get("stage_a_completion_tokens", 0)),
            )
            spec, errs = validate_and_normalize_phi(parsed)
            if spec is not None:
                if not packets:
                    spec.boundary_statement = ""
                return spec, total_usage
            validation_errors = errs

        if not packets:
            boundary = ""
        else:
            ax0 = packets[0].axis
            ax1 = packets[1].axis if len(packets) > 1 else "alternative interpretation"
            boundary = f"Holds under {ax0}; if you meant {ax1}, outputs must be re-framed before use."
        return fallback_generic_phi(domain=domain, boundary_statement=boundary, notes=validation_errors), total_usage

    async def exec(self, prep_res: Dict[str, Any]) -> Dict[str, Any]:
        total_usage: Dict[str, Any] = {
            "prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0,
            "thinking_tokens": 0, "stage_a_cap": int(self.config.stage_a_budgets.get("frame_auditor_phi", 1024)),
        }
        clarification = prep_res["user_clarification"]

        if clarification and prep_res["locked_packets"]:
            packets = [ConflictPacket(**p) for p in prep_res["locked_packets"]]
            domain = prep_res["locked_domain"] or "engineering"
            flip = True
        else:
            flip, exp, domain, question, packets, f_usage = await self._run_flip_check(prep_res["task_text"])
            for k in ("prompt_tokens", "completion_tokens"):
                total_usage[k] += int(f_usage.get(k, 0))
            total_usage["llm_calls"] += 2
            total_usage["thinking_tokens"] += int(f_usage.get("stage_a_completion_tokens", 0))
            self.runtime.record_in_flight(
                self.name,
                prompt_tokens=int(f_usage.get("prompt_tokens", 0)),
                completion_tokens=int(f_usage.get("completion_tokens", 0)),
                llm_calls=2,
                thinking_tokens=int(f_usage.get("stage_a_completion_tokens", 0)),
            )
            # Sequencing rule: pause BEFORE Call 2 when axes conflict on expensive/irreversible task
            if flip and exp and not clarification:
                total_usage["stage_a_cap"] = int(self.config.stage_a_budgets.get("frame_auditor_flip", 512))
                return {
                    "paused": True,
                    "flip": True,
                    "domain": domain,
                    "conflict_packets": [p.to_dict() for p in packets],
                    "pause_info": {
                        "kind": "circuit_breaker",
                        "prompt_to_user": question,
                        "resume_node": "FrameAuditor",
                    },
                    "_usage": total_usage,
                }

        phi_spec, p_usage = await self._compile_phi(prep_res["task_text"], clarification, domain, packets)
        for k in ("prompt_tokens", "completion_tokens"):
            total_usage[k] += int(p_usage.get(k, 0))
        total_usage["llm_calls"] += 2

        return {
            "paused": False,
            "flip": flip,
            "domain": phi_spec.domain,
            "conflict_packets": [p.to_dict() for p in packets],
            "phi_spec": phi_spec.to_dict(),
            "boundary_statement": phi_spec.boundary_statement,
            "pause_info": None,
            "_usage": total_usage,
        }

    async def post(self, commit, prep_res, exec_res) -> str:
        await commit({k: v for k, v in exec_res.items() if k != "paused"})
        return "paused" if exec_res.get("paused") else "proceed"
