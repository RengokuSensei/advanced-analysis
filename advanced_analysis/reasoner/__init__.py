"""Reasoner package: Core loop, FrameAuditor, PhiSpec, Selector, BudgetTracker, AxiomBreaker."""

from advanced_analysis.reasoner.axiom_breaker import AxiomBreakerNode, HypothesisProbe, filter_and_halt_probes
from advanced_analysis.reasoner.budget import BudgetTracker
from advanced_analysis.reasoner.checkpoint import (
    CheckpointStaleError,
    PauseRequest,
    compute_file_hashes,
    list_pauses,
    list_runs,
    load_pause,
    mark_pause_resolved,
    save_pause,
    verify_pause_freshness,
)
from advanced_analysis.reasoner.council import (
    BlindInspectorNode,
    BuilderNode,
    MetacognitiveGateNode,
    RefinerNode,
    ScoutNode,
    build_step4a_flow,
    resume_task,
    run_task,
)
from advanced_analysis.reasoner.frame_auditor import ConflictPacket, FrameAuditorNode, validate_conflict_packets
from advanced_analysis.reasoner.phi_validate import (
    AntiPattern,
    BANNED_LEVER_NAMES,
    DomainLever,
    KillGate,
    PhiSpec,
    fallback_generic_phi,
    validate_and_normalize_phi,
)
from advanced_analysis.reasoner.selector import (
    CandidateEval,
    SelectionRecord,
    decide_branch_count,
    score_candidate_phi,
    select_candidate,
)
from advanced_analysis.reasoner.tool_dispatch import (
    FuzzyCallBreaker,
    TOOL_SCHEMAS,
    ToolSession,
    execute_tool,
    get_scoped_tool_schemas,
)

__all__ = [
    "AntiPattern",
    "AxiomBreakerNode",
    "BANNED_LEVER_NAMES",
    "BlindInspectorNode",
    "BudgetTracker",
    "BuilderNode",
    "CandidateEval",
    "CheckpointStaleError",
    "ConflictPacket",
    "DomainLever",
    "FrameAuditorNode",
    "FuzzyCallBreaker",
    "HypothesisProbe",
    "KillGate",
    "MetacognitiveGateNode",
    "PauseRequest",
    "PhiSpec",
    "RefinerNode",
    "ScoutNode",
    "SelectionRecord",
    "TOOL_SCHEMAS",
    "ToolSession",
    "build_step4a_flow",
    "compute_file_hashes",
    "decide_branch_count",
    "execute_tool",
    "fallback_generic_phi",
    "filter_and_halt_probes",
    "get_scoped_tool_schemas",
    "load_pause",
    "resume_task",
    "run_task",
    "save_pause",
    "score_candidate_phi",
    "select_candidate",
    "validate_and_normalize_phi",
    "validate_conflict_packets",
    "verify_pause_freshness",
]
