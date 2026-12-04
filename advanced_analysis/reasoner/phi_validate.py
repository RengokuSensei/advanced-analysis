"""PhiSpec schema, domain lever validation, weight auto-normalization, and generic fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

BANNED_LEVER_NAMES = frozenset({
    "quality", "clarity", "completeness", "goodness", "usefulness", "accuracy",
})
COARSE_ANCHORS = (0.0, 0.25, 0.50, 0.75, 1.0)


def snap_anchor(value: float) -> float:
    """Snap any scalar score onto the 5-point coarse anchor scale."""
    return min(COARSE_ANCHORS, key=lambda a: abs(a - float(value)))


def is_banned_lever_name(name: str) -> bool:
    low = " ".join(name.lower().replace("_", " ").replace("-", " ").split())
    if not low:
        return True
    for banned in BANNED_LEVER_NAMES:
        if low == banned or low.startswith(f"{banned} ") or low.endswith(f" {banned}"):
            return True
    return False


@dataclass(frozen=True)
class KillGate:
    name: str
    check_type: str  # "executable" | "diagnostic" | "qualitative"
    command: str = ""
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DomainLever:
    name: str
    weight: float
    high_anchor: str
    low_anchor: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AntiPattern:
    name: str
    penalty: float
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PhiSpec:
    domain: str
    decision_rule: str
    kill_gates: List[KillGate]
    domain_levers: List[DomainLever]
    anti_patterns: List[AntiPattern]
    boundary_statement: str = ""
    generic_rubric_fallback: bool = False
    validation_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "decision_rule": self.decision_rule,
            "kill_gates": [g.to_dict() for g in self.kill_gates],
            "domain_levers": [l.to_dict() for l in self.domain_levers],
            "anti_patterns": [p.to_dict() for p in self.anti_patterns],
            "boundary_statement": self.boundary_statement,
            "generic_rubric_fallback": self.generic_rubric_fallback,
            "validation_notes": list(self.validation_notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PhiSpec":
        return cls(
            domain=str(data.get("domain", "general")),
            decision_rule=str(data.get("decision_rule", "")),
            kill_gates=[KillGate(**g) for g in data.get("kill_gates", [])],
            domain_levers=[DomainLever(**l) for l in data.get("domain_levers", [])],
            anti_patterns=[AntiPattern(**p) for p in data.get("anti_patterns", [])],
            boundary_statement=str(data.get("boundary_statement", "")),
            generic_rubric_fallback=bool(data.get("generic_rubric_fallback", False)),
            validation_notes=list(data.get("validation_notes", [])),
        )


def validate_and_normalize_phi(raw: Any) -> Tuple[Optional[PhiSpec], List[str]]:
    """Validate raw Phi JSON, rejecting generic levers/missing anchors, and auto-normalize weights."""
    errors: List[str] = []
    if not isinstance(raw, dict):
        return None, ["Phi output must be a JSON object."]

    domain = str(raw.get("domain", "")).strip() or "engineering"
    rule = str(raw.get("decision_rule", "")).strip() or "Pass all binary kill-gates, then optimize domain levers."

    raw_gates = raw.get("kill_gates")
    gates: List[KillGate] = []
    if not isinstance(raw_gates, list) or not (1 <= len(raw_gates) <= 3):
        errors.append("kill_gates must contain 1 to 3 entries.")
    else:
        for idx, item in enumerate(raw_gates):
            if not isinstance(item, dict):
                errors.append(f"kill_gates[{idx}] must be an object.")
                continue
            gname = str(item.get("name", "")).strip()
            ctype = str(item.get("check_type", "qualitative")).strip().lower()
            cmd = str(item.get("command", "")).strip()
            desc = str(item.get("description", "")).strip()
            if not gname:
                errors.append(f"kill_gates[{idx}] missing name.")
            if ctype not in ("executable", "diagnostic", "qualitative"):
                errors.append(f"kill_gates[{idx}] invalid check_type '{ctype}'.")
            if ctype == "executable" and not cmd:
                errors.append(f"kill_gates[{idx}] '{gname}' is executable (Class-1) and requires a non-empty command.")
            gates.append(KillGate(name=gname, check_type=ctype, command=cmd, description=desc))

    raw_levers = raw.get("domain_levers")
    parsed_levers: List[Tuple[str, float, str, str]] = []
    if not isinstance(raw_levers, list):
        errors.append("domain_levers must contain exactly 3 concrete domain levers.")
    else:
        if len(raw_levers) != 3:
            errors.append("domain_levers must contain exactly 3 concrete domain levers.")
        for idx, item in enumerate(raw_levers):
            if not isinstance(item, dict):
                errors.append(f"domain_levers[{idx}] must be an object.")
                continue
            lname = str(item.get("name", "")).strip()
            high_a = str(item.get("high_anchor", "")).strip()
            low_a = str(item.get("low_anchor", "")).strip()
            if is_banned_lever_name(lname):
                errors.append(f"domain_levers[{idx}] name '{lname}' is a banned generic term.")
            if not high_a or not low_a:
                errors.append(f"domain_levers[{idx}] '{lname}' must define both high_anchor and low_anchor.")
            try:
                weight = float(item.get("weight", 0.0))
            except (TypeError, ValueError):
                weight = 0.0
            if weight <= 0.0:
                errors.append(f"domain_levers[{idx}] '{lname}' weight must be > 0.")
            parsed_levers.append((lname, weight, high_a, low_a))

    raw_antis = raw.get("anti_patterns")
    antis: List[AntiPattern] = []
    if not isinstance(raw_antis, list) or not (1 <= len(raw_antis) <= 3):
        errors.append("anti_patterns must contain 1 to 3 entries.")
    else:
        for idx, item in enumerate(raw_antis):
            if not isinstance(item, dict):
                errors.append(f"anti_patterns[{idx}] must be an object.")
                continue
            aname = str(item.get("name", "")).strip()
            desc = str(item.get("description", "")).strip()
            try:
                pen = float(item.get("penalty", 0.3))
            except (TypeError, ValueError):
                pen = -1.0
            if not aname:
                errors.append(f"anti_patterns[{idx}] missing name.")
            if pen < 0.0:
                errors.append(f"anti_patterns[{idx}] penalty must be >= 0.")
            antis.append(AntiPattern(name=aname, penalty=round(pen, 4), description=desc))

    if errors:
        return None, errors

    # Auto-normalize positive lever weights to sum strictly to 1.0
    total_w = sum(w for _, w, _, _ in parsed_levers)
    norm_levers: List[DomainLever] = []
    for idx, (lname, w, ha, la) in enumerate(parsed_levers):
        if idx == len(parsed_levers) - 1:
            nw = round(1.0 - sum(x.weight for x in norm_levers), 6)
        else:
            nw = round(w / total_w, 6)
        norm_levers.append(DomainLever(name=lname, weight=nw, high_anchor=ha, low_anchor=la))

    return (
        PhiSpec(
            domain=domain,
            decision_rule=rule,
            kill_gates=gates,
            domain_levers=norm_levers,
            anti_patterns=antis,
            boundary_statement=str(raw.get("boundary_statement", "")).strip(),
        ),
        [],
    )


def fallback_generic_phi(domain: str = "general", boundary_statement: str = "", notes: Optional[List[str]] = None) -> PhiSpec:
    """Fallback rubric emitted only after 2 PhiSpec validation failures, flagged explicitly."""
    return PhiSpec(
        domain=domain or "general",
        decision_rule="Satisfy verifiable constraints and diagnostics; disclose generic fallback rubric.",
        kill_gates=[
            KillGate(name="no_diagnostic_regressions", check_type="diagnostic", description="Zero new syntax/lint errors"),
        ],
        domain_levers=[
            DomainLever(name="constraint_adherence", weight=0.4, high_anchor="Meets all stated constraints", low_anchor="Misses key constraint"),
            DomainLever(name="execution_verification", weight=0.35, high_anchor="Empirically verified via tools", low_anchor="Unverified claims"),
            DomainLever(name="minimal_footprint", weight=0.25, high_anchor="Surgical minimal diff", low_anchor="Bloated invasive edit"),
        ],
        anti_patterns=[
            AntiPattern(name="unverified_claim", penalty=0.5, description="Asserts unexecuted result as verified"),
        ],
        boundary_statement=boundary_statement,
        generic_rubric_fallback=True,
        validation_notes=list(notes or ["Fell back to generic rubric after Phi validation failure."]),
    )
