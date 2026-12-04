"""Lexicographic Phi(x|W) selector, K=1 local default, and mechanical tie-breaker."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from advanced_analysis.reasoner.phi_validate import PhiSpec, snap_anchor


@dataclass
class CandidateEval:
    candidate_id: str
    artifact: str
    kill_gate_passed: bool
    new_errors: int = 0
    behavioral_passed: Optional[bool] = None
    lever_anchors: Dict[str, float] = field(default_factory=dict)
    anti_pattern_hits: List[str] = field(default_factory=list)
    diff_lines: int = 0
    tool_calls: int = 0
    bytes_written: int = 0
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SelectionRecord:
    candidates: List[Dict[str, Any]]
    survivor_count: int
    selection_method: str  # "single_candidate" | "all_eliminated" | "mechanical_tiebreak" | "pairwise_llm"
    winner_idx: int
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def decide_branch_count(
    tier: int,
    *,
    parallel_slots: int = 1,
    requested_k: int = 1,
    disk_mutating: bool = True,
) -> int:
    """Preserve K_disk=1 for workspace mutations and K=1 default on single-slot local servers."""
    if disk_mutating:
        return 1
    if parallel_slots < 2 and requested_k <= 1:
        return 1
    if tier >= 2 and (parallel_slots >= 2 or requested_k >= 2):
        return max(1, min(int(requested_k), 3))
    return 1


def score_candidate_phi(cand: CandidateEval, phi: PhiSpec) -> float:
    """Compute coarse anchor Phi(x|W) score for Class-1 surviving candidates."""
    if not cand.kill_gate_passed or cand.new_errors > 0 or cand.behavioral_passed is False:
        return 0.0
    pos = 0.0
    for lever in phi.domain_levers:
        raw_val = cand.lever_anchors.get(lever.name, 0.5)
        pos += lever.weight * snap_anchor(raw_val)
    pen_map = {ap.name: ap.penalty for ap in phi.anti_patterns}
    neg = sum(pen_map.get(hit, 0.25) for hit in cand.anti_pattern_hits)
    return round(pos - neg, 6)


def select_candidate(
    candidates: Sequence[CandidateEval],
    phi: PhiSpec,
    *,
    parallel_slots: int = 1,
    allow_pairwise_llm: bool = False,
    pairwise_fn: Optional[Callable[[CandidateEval, CandidateEval, PhiSpec], int]] = None,
) -> Tuple[Optional[CandidateEval], SelectionRecord]:
    """Lexicographically filter Class-1 gates, then rank survivors deterministically or via gated pairwise."""
    if not candidates:
        rec = SelectionRecord(candidates=[], survivor_count=0, selection_method="all_eliminated", winner_idx=-1, rationale="No candidates supplied.")
        return None, rec

    cand_dicts: List[Dict[str, Any]] = []
    survivors: List[Tuple[int, CandidateEval, float]] = []
    for idx, c in enumerate(candidates):
        class1_ok = c.kill_gate_passed and c.new_errors == 0 and (c.behavioral_passed is not False)
        sc = score_candidate_phi(c, phi) if class1_ok else 0.0
        d = c.to_dict()
        d["class1_ok"] = class1_ok
        d["phi_score"] = sc
        cand_dicts.append(d)
        if class1_ok:
            survivors.append((idx, c, sc))

    if not survivors:
        rec = SelectionRecord(
            candidates=cand_dicts,
            survivor_count=0,
            selection_method="all_eliminated",
            winner_idx=-1,
            rationale="All candidates failed Class-1 kill-gates or diagnostic/behavioral checks.",
        )
        return None, rec

    if len(survivors) == 1:
        idx, win, sc = survivors[0]
        rec = SelectionRecord(
            candidates=cand_dicts,
            survivor_count=1,
            selection_method="single_candidate",
            winner_idx=idx,
            rationale=f"Single Class-1 survivor '{win.candidate_id}' (phi={sc}).",
        )
        return win, rec

    # Sort descending by phi_score, then mechanical simplicity (fewer diff_lines, tool_calls, bytes)
    ranked = sorted(
        survivors,
        key=lambda item: (-item[2], item[1].diff_lines, item[1].tool_calls, item[1].bytes_written, item[0]),
    )
    top_score = ranked[0][2]
    tied = [item for item in ranked if abs(item[2] - top_score) < 1e-6]

    if len(tied) > 1 and parallel_slots >= 2 and allow_pairwise_llm and pairwise_fn is not None:
        win_idx, win_c, win_sc = tied[0]
        for cand_item in tied[1:]:
            choice = pairwise_fn(win_c, cand_item[1], phi)
            if choice == 1:
                win_idx, win_c, win_sc = cand_item
        rec = SelectionRecord(
            candidates=cand_dicts,
            survivor_count=len(survivors),
            selection_method="pairwise_llm",
            winner_idx=win_idx,
            rationale=f"Pairwise LLM broke tie among {len(tied)} candidates (winner={win_c.candidate_id}, phi={win_sc}).",
        )
        return win_c, rec

    win_idx, win_c, win_sc = ranked[0]
    rec = SelectionRecord(
        candidates=cand_dicts,
        survivor_count=len(survivors),
        selection_method="mechanical_tiebreak",
        winner_idx=win_idx,
        rationale=(
            f"Mechanical tie-break selected '{win_c.candidate_id}' "
            f"(phi={win_sc}, diff_lines={win_c.diff_lines}, tool_calls={win_c.tool_calls}, bytes={win_c.bytes_written})."
        ),
    )
    return win_c, rec
