"""Command-line entry point for ADVANCED ANALYSIS."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from advanced_analysis import __version__
from advanced_analysis.config import BACKEND_DEFAULT_URLS, EngineConfig, PlatformInfo
from advanced_analysis.core import StepTicker, WorkspaceLockError
from advanced_analysis.llm import ModelAdapter, OpenAICompatAdapter, probe_endpoint
from advanced_analysis.reasoner import (
    CheckpointStaleError,
    list_pauses,
    list_runs,
    resume_task,
    run_task,
)
from advanced_analysis.safety.audit import AuditStore
from advanced_analysis.memory import DEFAULT_NAMESPACE, MemoryStore
from advanced_analysis.tools.repo_map import HEAVY_MODEL_MAX_CHARS, SMALL_MODEL_MAX_CHARS, build_repo_map

EXIT_SUCCESS = 0
EXIT_ERROR = 1
EXIT_PAUSED = 75
EXIT_STALE = 2

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def sanitize_terminal_text(text: str) -> str:
    """Escape ANSI/control characters before rendering untrusted commands or paths in terminal prompts."""
    if not text:
        return ""
    return _CTRL_RE.sub(lambda m: f"\\x{ord(m.group(0)):02x}", text)


def _derive_confidence(out: Dict[str, Any]) -> str:
    status = out.get("status", "")
    insp = out.get("inspector") or {}
    ref = out.get("refiner") or {}
    plan = out.get("plan") or {}
    phi = plan.get("phi_spec") or {}
    if status == "budget_exceeded":
        return "LOW / PARTIAL (budget cap reached before full pipeline verification)"
    if ref.get("unresolved_defects") or ref.get("regression_reverted"):
        return "LOW / PARTIAL (unresolved defects or refiner regression reverted)"
    if phi.get("generic_rubric_fallback"):
        return "MEDIUM (PhiSpec used generic fallback rubric)"
    if int(out.get("tier", 1)) == 0:
        return "MEDIUM (Tier 0 direct fast path; no sandbox verification)"
    if insp and insp.get("passed"):
        mode = insp.get("inspector_mode", "tier2_full")
        if mode == "tier1_fast":
            return "HIGH (diagnostics clean + behavioral test passed + tier1_fast inspector verified)"
        return "HIGH (blind inspector verified against PhiSpec/diagnostics)"
    if insp and insp.get("passed") is False:
        return "LOW (inspector reported defects)"
    return "MEDIUM (completed without full inspector verdict)"


def render_engine_receipt(out: Dict[str, Any], *, model: str = "") -> str:
    """Render a concise 20-30 line Engine Receipt strictly from recorded run telemetry."""
    plan = out.get("plan") or {}
    phi = plan.get("phi_spec") or {}
    insp = out.get("inspector") or {}
    ref = out.get("refiner") or {}
    sel = out.get("selection") or {}
    budget = out.get("budget") or {}
    trace = out.get("trace") or []

    flip = bool(plan.get("flip", False))
    tier = out.get("tier", 1)
    if tier == 0:
        frames_line = "Tier 0 direct (no frame audit)"
    elif flip:
        pkts = plan.get("conflict_packets") or []
        axes = " vs ".join(str(p.get("axis", "")) for p in pkts[:2]) or "contested axes"
        frames_line = f"Frame Flip -> locked ({axes})"
    else:
        frames_line = "Uncontested single-frame"

    if insp:
        ruling_line = (
            f"mode={insp.get('inspector_mode', 'n/a')} passed={insp.get('passed')} "
            f"defects={len(insp.get('defects', []))}"
        )
        if ref:
            ruling_line += f" | refiner_pass={ref.get('refine_pass', 0)} reverted={ref.get('regression_reverted', False)}"
    else:
        ruling_line = "Not executed"

    levers = ", ".join(
        f"{l.get('name')}({float(l.get('weight', 0.0)):.2f})"
        for l in (phi.get("domain_levers") or [])
    ) or "None"
    gates = ", ".join(str(g.get("name", "")) for g in (phi.get("kill_gates") or [])) or "None"
    boundary = out.get("boundary_statement") or phi.get("boundary_statement") or "None (uncontested)"

    node_lines: List[str] = []
    recs = budget.get("node_records") or []
    lat_map = {str(e.get("node", "")): float(e.get("latency_ms", 0.0)) for e in trace}
    if recs:
        for r in recs:
            nm = str(r.get("node", ""))
            node_lines.append(
                f"  - {nm}: calls={r.get('llm_calls', 0)} lat={lat_map.get(nm, 0.0):.0f}ms "
                f"in={r.get('tokens_in', 0)} out={r.get('tokens_out', 0)}"
            )
    else:
        for e in trace:
            node_lines.append(
                f"  - {e.get('node')}: lat={float(e.get('latency_ms', 0.0)):.0f}ms "
                f"in={e.get('tokens_in', 0)} out={e.get('tokens_out', 0)}"
            )
    if not node_lines:
        node_lines.append("  - (none)")

    assumptions: List[str] = []
    if budget.get("budget_exceeded"):
        assumptions.append(f"budget_exceeded; skipped={budget.get('skipped_nodes', [])}")
    if insp.get("missing_sensor"):
        assumptions.append(f"missing_sensor={insp.get('missing_sensor')}")
    if phi.get("generic_rubric_fallback"):
        assumptions.append("generic_rubric_fallback=true")
    if out.get("verification_note"):
        assumptions.append(sanitize_terminal_text(str(out["verification_note"])))
    if ref.get("unresolved_defects"):
        assumptions.append(f"unresolved={ref.get('unresolved_defects')}")

    run_approvals = [a for a in (out.get("run_approvals") or ()) if isinstance(a, dict)]
    run_app_parts = [
        f"approval_scope={a.get('approval_scope', 'run')} used={a.get('used_count', 0)}/{a.get('max_uses', 5)} rem={a.get('remaining_uses', 0)} cmd={sanitize_terminal_text(str(a.get('normalized_command', '')))}"
        for a in run_approvals
    ]

    proc_s = float(budget.get("processing_s", budget.get("elapsed_s", 0.0)))
    paused_s = float(budget.get("paused_s", 0.0))
    total_s = float(budget.get("total_wall_s", round(proc_s + paused_s, 3)))

    if run_approvals:
        lines_extra = [f"Run Approvals   : {'; '.join(run_app_parts)}"]
    else:
        lines_extra = []
    mem_info = out.get("memory") or {}
    if isinstance(mem_info, dict) and mem_info.get("recorded"):
        lines_extra.append(
            f"Memory          : cat={mem_info.get('category')} judged={mem_info.get('judged_memories', 0)} "
            f"distilled={mem_info.get('distilled_key') or 'none'}"
        )

    lines = [
        "=== ENGINE RECEIPT ===",
        f"Run ID          : {out.get('tx_id', 'n/a')} | Status: {out.get('status')} | Tier: {tier}" + (f" | Model: {model}" if model else ""),
        f"Mode / Frames   : {frames_line}",
        f"Auditor Ruling  : {ruling_line}",
        f"Confidence      : {_derive_confidence(out)}",
        f"PhiSpec         : domain={phi.get('domain', 'general')} | gates=[{gates}]",
        f"Domain Levers   : {levers}",
        f"Boundary        : {sanitize_terminal_text(str(boundary))}",
        f"SelectionRecord : method={sel.get('selection_method', 'n/a')} survivors={sel.get('survivor_count', 0)} winner_idx={sel.get('winner_idx', 0)}",
        "Per-Node Metrics:",
        *node_lines[:7],
        f"Timing          : processing_s={proc_s:.2f}s | paused_s={paused_s:.2f}s | total_wall_s={total_s:.2f}s (calls={budget.get('llm_calls', 0)})",
        f"Assumptions/Unv : {'; '.join(assumptions) if assumptions else 'None'}",
        *lines_extra,
        f"Trace File      : {out.get('trace_path', 'n/a')}",
    ]
    return "\n".join(lines)


def format_stealth_output(out: Dict[str, Any]) -> str:
    """Default concise output: final artifact + 1-line boundary statement + any disclosure."""
    parts: List[str] = [str(out.get("answer") or "").strip()]
    boundary = str(out.get("boundary_statement") or "").strip()
    if boundary:
        parts.append(f"Boundary: {sanitize_terminal_text(boundary)}")
    if out.get("verification_note"):
        parts.append(f"Verification: {sanitize_terminal_text(str(out['verification_note']))}")
    budget = out.get("budget") or {}
    if out.get("status") == "budget_exceeded":
        parts.append(
            f"Disclosure: stopped at node boundary ({budget.get('reason', 'budget exceeded')}); "
            f"skipped={budget.get('skipped_nodes', [])}"
        )
    elif out.get("status") == "timeout":
        parts.append(
            f"Timeout: {budget.get('reason') or out.get('reason') or 'request timed out'}"
        )
    ref = out.get("refiner") or {}
    if ref.get("unresolved_defects"):
        parts.append(f"Unresolved: {ref['unresolved_defects']}")
    phi = (out.get("plan") or {}).get("phi_spec") or {}
    if phi.get("generic_rubric_fallback"):
        parts.append("Notice: PhiSpec fell back to generic rubric after validation retry.")
    return "\n".join(p for p in parts if p)


def _format_pause_hint(pause: Dict[str, Any], root: str) -> str:
    pid = str(pause.get("pause_id", ""))
    kind = str(pause.get("kind", ""))
    if kind == "shell_approval":
        return f"python3 -m advanced_analysis.cli resume {pid} --root {root} --approve"
    return f"python3 -m advanced_analysis.cli resume {pid} --root {root} --answer \"<your decision>\""


def _emit_pause_stderr(pause: Dict[str, Any], root: str, err_stream: Any = None) -> None:
    stream = err_stream if err_stream is not None else sys.stderr
    pid = sanitize_terminal_text(str(pause.get("pause_id", "")))
    kind = sanitize_terminal_text(str(pause.get("kind", "")))
    print(f"PAUSED: kind={kind}, pause_id={pid}", file=stream)
    print(f"Resume: {_format_pause_hint(pause, root)}", file=stream)


def _prompt_inline_hitl(
    pause: Dict[str, Any],
    *,
    input_fn: Callable[[str], str] = input,
    err_stream: Any = None,
) -> Dict[str, Any]:
    """Prompt user on interactive TTY for shell approval or circuit breaker clarification."""
    stream = err_stream if err_stream is not None else sys.stderr
    kind = str(pause.get("kind", ""))
    if kind == "shell_approval":
        details = pause.get("approval_details") or {}
        cmd = sanitize_terminal_text(str(details.get("normalized_command") or pause.get("prompt_to_user", "")))
        cwd = sanitize_terminal_text(str(details.get("cwd") or ""))
        digest = sanitize_terminal_text(str(details.get("digest") or ""))
        print("\n--- SHELL APPROVAL REQUIRED ---", file=stream)
        print(f"Command : {cmd}", file=stream)
        print(f"CWD     : {cwd}", file=stream)
        print(f"Digest  : sha256:{digest}", file=stream)
        if details.get("is_recognized_test_runner"):
            print(
                "Note    : Test runner eligible for run-scoped reuse (max 5 uses; re-runs execute edited workspace code).",
                file=stream,
            )
            ans = input_fn("Approve execution? [y] once / [r] this run / [N] deny: ").strip().lower()
            if ans in ("r", "run"):
                return {"approve": False, "approve_for_run": True, "cancelled": False}
            return {"approve": ans in ("y", "yes"), "approve_for_run": False, "cancelled": ans not in ("y", "yes")}
        ans = input_fn("Approve execution? [y/N]: ").strip().lower()
        return {"approve": ans in ("y", "yes"), "approve_for_run": False, "cancelled": ans not in ("y", "yes")}

    q = sanitize_terminal_text(str(pause.get("prompt_to_user", "Clarification needed:")))
    print("\n--- CIRCUIT BREAKER: FRAME CONFLICT ---", file=stream)
    print(f"Question: {q}", file=stream)
    ans = input_fn("Choose frame / clarification (blank to cancel): ").strip()
    if not ans:
        return {"cancelled": True}
    return {"answer": ans, "cancelled": False}


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = EngineConfig.for_profile(args.profile)
    info = PlatformInfo.detect()
    skill_exists = cfg.skill_path.is_file()
    jan_probe = probe_endpoint(cfg.backend.base_url, cfg.backend.api_key, timeout=2)

    report = {
        "framework": "ADVANCED ANALYSIS",
        "version": __version__,
        "profile": cfg.profile,
        "platform": info.to_dict(),
        "skill_file": {"path": str(cfg.skill_path), "found": skill_exists},
        "backend_probe": jan_probe,
    }
    print(json.dumps(report, indent=2))
    return EXIT_SUCCESS


def cmd_probe(args: argparse.Namespace) -> int:
    url = args.url or BACKEND_DEFAULT_URLS.get(args.preset, BACKEND_DEFAULT_URLS["jan"])
    result = probe_endpoint(url, args.api_key, timeout=args.timeout)
    print(json.dumps(result, indent=2))
    return EXIT_SUCCESS if result["ok"] else EXIT_ERROR


def cmd_undo(args: argparse.Namespace) -> int:
    audit = AuditStore(Path(args.root) if hasattr(args, "root") and args.root else Path.cwd())
    if args.list:
        print(json.dumps(audit.list_transactions(), indent=2))
        return EXIT_SUCCESS
    res = audit.undo(args.tx_id or None, force=args.force)
    print(json.dumps({"ok": res.ok, "data": res.data, "error": res.error, "tx_id": res.tx_id}, indent=2))
    return EXIT_SUCCESS if res.ok else EXIT_ERROR


def cmd_status(args: argparse.Namespace) -> int:
    root = Path(args.root)
    pauses = list_pauses(root, unresolved_only=True)
    if args.last_pause:
        if not pauses:
            if not args.id_only:
                print("No unresolved pauses.", file=sys.stderr)
            return EXIT_ERROR
        latest = pauses[0]
        if args.id_only:
            print(latest.pause_id)
        else:
            print(f"{latest.pause_id}  kind={latest.kind}  resume_node={latest.resume_node}")
        return EXIT_SUCCESS

    runs = list_runs(root, limit=5)
    print("TX_ID                  STATUS           TIER  PROC_S   PAUSED_S  CALLS  TASK")
    print("-" * 88)
    for r in runs:
        b = r.get("budget") or {}
        proc_s = float(b.get("processing_s", b.get("elapsed_s", 0.0)))
        paused_s = float(b.get("paused_s", 0.0))
        calls = int(b.get("llm_calls", 0))
        task_preview = sanitize_terminal_text(str(r.get("task_text", "")).replace("\n", " "))[:32]
        print(
            f"{str(r.get('tx_id', ''))[:22]:22} "
            f"{str(r.get('status', ''))[:16]:16} "
            f"{str(r.get('tier', '')):<5} "
            f"{proc_s:7.2f}  {paused_s:8.2f}  {calls:5}  {task_preview}"
        )
    if pauses:
        print(f"\nPending pauses ({len(pauses)}): latest={pauses[0].pause_id} ({pauses[0].kind})")
    return EXIT_SUCCESS


def _make_cfg(
    profile: str,
    base_url: str,
    model: str,
    max_concurrent_llm: int,
    frontier: bool = False,
    fast_url: str = "",
    fast_model: str = "",
    heavy: bool = False,
    builder_thinking: bool = False,
    tier2_url: str = "",
    tier2_model: str = "",
    enable_memory: bool = False,
) -> EngineConfig:
    cfg = EngineConfig.for_profile(profile)  # type: ignore[arg-type]
    if base_url:
        cfg.backend.base_url = base_url
    if heavy:
        cfg.heavy = True
        if not model:
            cfg.backend.model = cfg.backend.heavy_model or "Qwen3.5-9B"
    if model:
        cfg.backend.model = model
    if fast_url:
        cfg.backend.fast_base_url = fast_url
    if fast_model:
        cfg.backend.fast_model = fast_model
    if tier2_url:
        cfg.backend.tier2_base_url = tier2_url
    if tier2_model:
        cfg.backend.tier2_model = tier2_model
    if max_concurrent_llm > 0:
        cfg.max_concurrent_llm = max_concurrent_llm
    if frontier:
        cfg.enable_axiom_breaker = True
    if builder_thinking:
        cfg.builder_enable_thinking = True
    if enable_memory:
        cfg.enable_memory = True
    cfg.apply_heavy_defaults()
    return cfg


def _cfg_from_args(args: argparse.Namespace) -> EngineConfig:
    return _make_cfg(
        args.profile,
        args.url,
        args.model,
        args.max_concurrent_llm,
        getattr(args, "frontier", False),
        getattr(args, "fast_url", ""),
        getattr(args, "fast_model", ""),
        getattr(args, "heavy", False),
        getattr(args, "builder_thinking", False),
        getattr(args, "tier2_url", ""),
        getattr(args, "tier2_model", ""),
        getattr(args, "memory", False),
    )


def _finalize_cli_output(out: Dict[str, Any], args: argparse.Namespace, cfg: EngineConfig) -> int:
    status = out.get("status")
    if status == "paused":
        _emit_pause_stderr(out.get("pause") or {}, args.root)
        if getattr(args, "json", False):
            print(json.dumps(out, indent=2, default=str))
        return EXIT_PAUSED

    if getattr(args, "json", False):
        print(json.dumps(out, indent=2, default=str))
    elif getattr(args, "receipt", False):
        stealth = format_stealth_output(out)
        if stealth:
            print(stealth)
            print()
        print(render_engine_receipt(out, model=cfg.backend.model))
    else:
        print(format_stealth_output(out))

    return EXIT_SUCCESS if status == "completed" else EXIT_ERROR


def _drive_hitl_loop(
    out: Dict[str, Any],
    args: argparse.Namespace,
    cfg: EngineConfig,
    use_adapter: ModelAdapter,
    ticker: StepTicker,
    *,
    input_fn: Callable[[str], str] = input,
    is_tty: Optional[bool] = None,
) -> int:
    can_prompt = (not getattr(args, "non_interactive", False)) and (sys.stdin.isatty() if is_tty is None else is_tty)
    while out.get("status") == "paused" and can_prompt:
        pause = out.get("pause") or {}
        choice = _prompt_inline_hitl(pause, input_fn=input_fn)
        if choice.get("cancelled"):
            _emit_pause_stderr(pause, args.root)
            return EXIT_PAUSED
        out = asyncio.run(
            resume_task(
                pause["pause_id"],
                root=Path(args.root),
                adapter=use_adapter,
                config=cfg,
                approve=bool(choice.get("approve", False)),
                approve_for_run=bool(choice.get("approve_for_run", False)),
                answer=choice.get("answer"),
                on_event=ticker.handle,
            )
        )
    return _finalize_cli_output(out, args, cfg)


def execute_cli_run(
    args: argparse.Namespace,
    *,
    adapter: Optional[ModelAdapter] = None,
    input_fn: Callable[[str], str] = input,
    is_tty: Optional[bool] = None,
) -> int:
    cfg = _cfg_from_args(args)
    use_adapter = adapter or OpenAICompatAdapter(cfg.backend)
    tier_ov = int(args.tier) if args.tier in ("0", "1", "2") else "auto"
    ticker = StepTicker(enabled=(not getattr(args, "quiet", False) and not getattr(args, "json", False)))

    out = asyncio.run(
        run_task(
            args.task,
            root=Path(args.root),
            adapter=use_adapter,
            config=cfg,
            tier_override=tier_ov,
            on_event=ticker.handle,
        )
    )
    return _drive_hitl_loop(out, args, cfg, use_adapter, ticker, input_fn=input_fn, is_tty=is_tty)


def cmd_run(args: argparse.Namespace) -> int:
    return execute_cli_run(args)


def execute_cli_resume(
    args: argparse.Namespace,
    *,
    adapter: Optional[ModelAdapter] = None,
    input_fn: Callable[[str], str] = input,
    is_tty: Optional[bool] = None,
) -> int:
    cfg = _cfg_from_args(args)
    use_adapter = adapter or OpenAICompatAdapter(cfg.backend)
    ticker = StepTicker(enabled=(not getattr(args, "quiet", False) and not getattr(args, "json", False)))
    raw_tier = getattr(args, "tier", "auto")
    tier_ov = int(raw_tier) if raw_tier in ("0", "1", "2") else None
    try:
        out = asyncio.run(
            resume_task(
                args.pause_id,
                root=Path(args.root),
                adapter=use_adapter,
                config=cfg,
                approve=args.approve,
                approve_for_run=bool(getattr(args, "approve_for_run", False)),
                answer=args.answer or None,
                force=args.force,
                tier_override=tier_ov,
                on_event=ticker.handle,
            )
        )
    except CheckpointStaleError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return EXIT_STALE

    return _drive_hitl_loop(out, args, cfg, use_adapter, ticker, input_fn=input_fn, is_tty=is_tty)


def cmd_resume(args: argparse.Namespace) -> int:
    return execute_cli_resume(args)


def cmd_serve(args: argparse.Namespace) -> int:
    from advanced_analysis.server import serve_forever

    cfg = _cfg_from_args(args)
    ws = Path(args.workspace or args.root).resolve()
    try:
        return serve_forever(
            workspace_root=ws,
            config=cfg,
            host=args.host,
            port=args.port,
            token=args.token or None,
            allowed_origins=list(args.allow_origin or ()),
        )
    except WorkspaceLockError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERROR


def cmd_mcp(args: argparse.Namespace) -> int:
    from advanced_analysis.mcp_server import serve_mcp_stdio

    cfg = _cfg_from_args(args)
    ws = Path(args.workspace or args.root).resolve()
    try:
        return serve_mcp_stdio(workspace_root=ws, config=cfg)
    except WorkspaceLockError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERROR


def _add_shared_run_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--root", default=".", help="Workspace root directory.")
    p.add_argument("--profile", choices=("flagship", "edge_android"), default="flagship")
    p.add_argument("--url", default="")
    p.add_argument("--model", default="")
    p.add_argument("--fast-url", default="", help="Optional separate fast-model endpoint URL.")
    p.add_argument("--fast-model", default="", help="Optional fast model name.")
    p.add_argument("--tier2-url", default="", help="Optional dedicated Tier 2 endpoint URL.")
    p.add_argument("--tier2-model", default="", help="Optional dedicated Tier 2 model name.")
    p.add_argument("--heavy", action="store_true", help="Use heavy_model (Qwen3.5-9B) instead of 4B default.")
    p.add_argument("--builder-thinking", action="store_true", help="Enable thinking mode on Builder tool turns.")
    p.add_argument("--max-concurrent-llm", type=int, default=0)
    p.add_argument("--frontier", action="store_true", help="Enable bounded Option 2 AxiomBreaker.")
    p.add_argument("--non-interactive", action="store_true", help="Never prompt; return exit code 75 on pause.")
    p.add_argument("--receipt", action="store_true", help="Print structured Engine Receipt below final output.")
    p.add_argument("--json", action="store_true", help="Print full JSON result instead of stealth text.")
    p.add_argument("--quiet", action="store_true", help="Suppress stderr progress ticker.")
    p.add_argument("--memory", action="store_true", help="Opt-in: enable ReasoningBank persistent memory retrieval/learning for this run (default OFF).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="advanced-analysis",
        description="ADVANCED ANALYSIS — Multi-agent environment-aware reasoning framework.",
    )
    sub = parser.add_subparsers(dest="command")

    p_doc = sub.add_parser("doctor", help="Inspect host OS, tools, skill file, and backend connectivity.")
    p_doc.add_argument("--profile", choices=("flagship", "edge_android"), default="flagship")
    p_doc.set_defaults(func=cmd_doctor)

    p_probe = sub.add_parser("probe", help="Check an OpenAI-compatible local/cloud endpoint (e.g. Jan).")
    p_probe.add_argument("--preset", choices=tuple(BACKEND_DEFAULT_URLS.keys()), default="jan")
    p_probe.add_argument("--url", default="", help="Explicit base URL (e.g. http://127.0.0.1:1337/v1)")
    p_probe.add_argument("--api-key", default="local")
    p_probe.add_argument("--timeout", type=int, default=4)
    p_probe.set_defaults(func=cmd_probe)

    p_undo = sub.add_parser("undo", help="List or revert audited file transactions.")
    p_undo.add_argument("tx_id", nargs="?", default="", help="Transaction ID to undo (defaults to latest).")
    p_undo.add_argument("--root", default=".", help="Workspace root directory.")
    p_undo.add_argument("--list", action="store_true", help="List recorded transactions.")
    p_undo.add_argument("--force", action="store_true", help="Force undo even if externally modified.")
    p_undo.set_defaults(func=cmd_undo)

    p_stat = sub.add_parser("status", help="Show recent runs and unresolved HITL pauses.")
    p_stat.add_argument("--root", default=".", help="Workspace root directory.")
    p_stat.add_argument("--last-pause", action="store_true", help="Show latest unresolved pause.")
    p_stat.add_argument("--id-only", action="store_true", help="Print only the latest unresolved pause ID.")
    p_stat.set_defaults(func=cmd_status)

    p_run = sub.add_parser("run", help="Run a task through the multi-agent council loop.")
    p_run.add_argument("task", help="Task prompt to execute.")
    p_run.add_argument("--tier", choices=("auto", "0", "1", "2"), default="auto")
    _add_shared_run_flags(p_run)
    p_run.set_defaults(func=cmd_run)

    p_res = sub.add_parser("resume", help="Resume a checkpointed HITL pause.")
    p_res.add_argument("pause_id", help="Pause ID from .aa_state/checkpoints/")
    p_res.add_argument("--tier", choices=("auto", "0", "1", "2"), default="auto", help="Optional tier override on resume.")
    p_res.add_argument("--approve", action="store_true", help="Approve pending ShellGuard command once.")
    p_res.add_argument(
        "--approve-for-run",
        action="store_true",
        help="Opt-in: reuse exact test-runner command + CWD within this run (max 5 uses; re-runs execute edited workspace code).",
    )
    p_res.add_argument("--answer", default="", help="Clarifying answer for Circuit Breaker pauses.")
    p_res.add_argument("--force", action="store_true", help="Force resume even if workspace files changed.")
    _add_shared_run_flags(p_res)
    p_res.set_defaults(func=cmd_resume)

    p_srv = sub.add_parser("serve", help="Start local HTTP/SSE daemon + offline Web UI.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default 8765).")
    p_srv.add_argument("--workspace", default="", help="Fixed workspace root (defaults to --root/cwd).")
    p_srv.add_argument("--token", default="", help="Optional Bearer token override (default random or AA_API_TOKEN).")
    p_srv.add_argument("--allow-origin", action="append", default=[], help="Extra allowed CORS Origin (e.g. GitHub Pages URL).")
    _add_shared_run_flags(p_srv)
    p_srv.set_defaults(func=cmd_serve)

    p_mcp = sub.add_parser("mcp", help="Start pure-stdlib stdio MCP server for agent clients.")
    p_mcp.add_argument("--workspace", default="", help="Fixed workspace root (defaults to --root/cwd).")
    _add_shared_run_flags(p_mcp)
    p_mcp.set_defaults(func=cmd_mcp)

    p_map = sub.add_parser("map", help="Inspect the pure-stdlib AST/Personalized PageRank repo map.")
    p_map.add_argument("task", nargs="?", default="", help="Optional task query for Personalized PageRank focus.")
    p_map.add_argument("--root", default=".", help="Workspace root directory.")
    p_map.add_argument("--max-chars", type=int, default=0, help="Character budget override (default 900, or 1800 with --heavy).")
    p_map.add_argument("--heavy", action="store_true", help="Use heavy character budget (1800 chars).")
    p_map.add_argument("--probed", action="append", default=[], help="Mark relative path as already probed/read (repeatable).")
    p_map.add_argument("--json", action="store_true", help="Print JSON output.")
    p_map.set_defaults(func=cmd_map)

    p_mem = sub.add_parser("memory", help="Manage workspace-scoped ReasoningBank memory & routing outcomes.")
    mem_sub = p_mem.add_subparsers(dest="memory_cmd")

    pm_store = mem_sub.add_parser("store", help="Store or update a secret-redacted memory entry.")
    pm_store.add_argument("key")
    pm_store.add_argument("value")
    pm_store.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    pm_store.add_argument("--tags", default="", help="Comma-separated tags.")
    pm_store.add_argument("--confidence", type=float, default=0.8)
    pm_store.add_argument("--ttl-days", type=float, default=0.0)
    pm_store.add_argument("--root", default=".")
    pm_store.add_argument("--json", action="store_true")

    pm_search = mem_sub.add_parser("search", help="Hybrid FTS5 + subword/char-ngram TF-IDF search.")
    pm_search.add_argument("query")
    pm_search.add_argument("--namespace", action="append", default=[])
    pm_search.add_argument("--top-k", type=int, default=5)
    pm_search.add_argument("--min-confidence", type=float, default=0.0)
    pm_search.add_argument("--root", default=".")
    pm_search.add_argument("--json", action="store_true")

    pm_list = mem_sub.add_parser("list", help="List recent non-expired memories.")
    pm_list.add_argument("--namespace", default="")
    pm_list.add_argument("--limit", type=int, default=25)
    pm_list.add_argument("--root", default=".")
    pm_list.add_argument("--json", action="store_true")

    pm_del = mem_sub.add_parser("delete", help="Delete a memory entry by key.")
    pm_del.add_argument("key")
    pm_del.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    pm_del.add_argument("--root", default=".")

    pm_stats = mem_sub.add_parser("stats", help="Show memory counts, namespaces, and trajectory pass rate.")
    pm_stats.add_argument("--root", default=".")
    pm_stats.add_argument("--json", action="store_true")

    pm_route = mem_sub.add_parser("route", help="Advisory routing recommendation from recorded trajectories.")
    pm_route.add_argument("task")
    pm_route.add_argument("--min-samples", type=int, default=3)
    pm_route.add_argument("--root", default=".")
    pm_route.add_argument("--json", action="store_true")

    pm_cons = mem_sub.add_parser("consolidate", help="Expire TTLs, decay stale items, dedup, and enforce caps.")
    pm_cons.add_argument("--root", default=".")
    pm_cons.add_argument("--json", action="store_true")

    pm_xfer = mem_sub.add_parser("transfer", help="Read-only import of high-confidence patterns from another repo.")
    pm_xfer.add_argument("--from", dest="source_root", required=True)
    pm_xfer.add_argument("--namespace", action="append", default=[])
    pm_xfer.add_argument("--min-confidence", type=float, default=0.7)
    pm_xfer.add_argument("--root", default=".")
    pm_xfer.add_argument("--json", action="store_true")

    p_mem.set_defaults(func=cmd_memory)

    return parser


def cmd_memory(args: argparse.Namespace) -> int:
    subcmd = getattr(args, "memory_cmd", "") or ""
    if not subcmd:
        print("Error: specify a memory subcommand (store|search|list|delete|stats|route|consolidate|transfer).", file=sys.stderr)
        return EXIT_ERROR
    root = Path(args.root).resolve()
    store = MemoryStore(root)
    try:
        if subcmd == "store":
            tags = [t.strip() for t in str(args.tags).split(",") if t.strip()]
            ttl_s = float(args.ttl_days) * 86400.0 if float(args.ttl_days) > 0 else None
            entry = store.store(
                args.key,
                args.value,
                namespace=args.namespace,
                tags=tags,
                confidence=args.confidence,
                ttl_seconds=ttl_s,
            )
            if args.json:
                print(json.dumps(entry.to_dict(), indent=2))
            else:
                print(f"Stored [{entry.namespace}] {entry.key} (id={entry.id}, c={entry.confidence:.2f})")
            return EXIT_SUCCESS
        if subcmd == "search":
            nss = list(args.namespace) if args.namespace else None
            hits = store.search(args.query, namespaces=nss, top_k=args.top_k, min_confidence=args.min_confidence)
            if args.json:
                print(json.dumps([h.to_dict() for h in hits], indent=2))
            elif not hits:
                print("(no matching memories)")
            else:
                for h in hits:
                    val = sanitize_terminal_text(" ".join(h.value.split()))
                    print(f"[{h.namespace}] {h.key} (score={h.score:.3f} c={h.confidence:.2f} {h.evidence_level}): {val[:180]}")
            return EXIT_SUCCESS
        if subcmd == "list":
            entries = store.list_entries(namespace=(args.namespace or None), limit=args.limit)
            if args.json:
                print(json.dumps([e.to_dict() for e in entries], indent=2))
            elif not entries:
                print("(memory store empty)")
            else:
                for e in entries:
                    val = sanitize_terminal_text(" ".join(e.value.split()))
                    print(f"[{e.namespace}] {e.key} (c={e.confidence:.2f} uses={e.uses} {e.evidence_level}): {val[:140]}")
            return EXIT_SUCCESS
        if subcmd == "delete":
            removed = store.delete(args.key, namespace=args.namespace)
            print(f"Deleted: {removed}")
            return EXIT_SUCCESS if removed else EXIT_ERROR
        if subcmd == "stats":
            st = store.stats()
            if args.json:
                print(json.dumps(st, indent=2))
            else:
                print(
                    f"Memory DB: {st['db_path']} (exists={st['exists']}, fts5={st['fts5_enabled']})\n"
                    f"Entries: {st['total_memories']} | Trajectories: {st['total_trajectories']} | Pass rate: {st['pass_rate']}"
                )
                for ns, info in st["namespaces"].items():
                    print(f"  - {ns}: count={info['count']} avg_confidence={info['avg_confidence']:.3f}")
            return EXIT_SUCCESS
        if subcmd == "route":
            rec = store.recommend_route(args.task, min_samples=args.min_samples)
            if args.json:
                print(json.dumps(rec, indent=2))
            else:
                print(
                    f"Category: {rec['category']} | Confidence: {rec['confidence']} (samples={rec['samples']}) | "
                    f"Recommended: {rec.get('recommendation') or 'none'}"
                )
                for rt in rec["routes"]:
                    print(
                        f"  - {rt['route']}: n={rt['samples']} pass={rt['pass_rate']:.2f} "
                        f"avg_lat={rt['avg_latency_ms']:.0f}ms avg_tok={rt['avg_tokens']:.0f}"
                    )
            return EXIT_SUCCESS
        if subcmd == "consolidate":
            res = store.consolidate()
            print(json.dumps(res, indent=2))
            return EXIT_SUCCESS
        if subcmd == "transfer":
            nss = list(args.namespace) if args.namespace else ["patterns"]
            res = store.transfer_from(Path(args.source_root), namespaces=nss, min_confidence=args.min_confidence)
            print(json.dumps(res, indent=2))
            return EXIT_SUCCESS
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(f"Error: unknown memory subcommand: {subcmd}", file=sys.stderr)
    return EXIT_ERROR


def cmd_map(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"Error: workspace root is not a directory: {root}", file=sys.stderr)
        return EXIT_ERROR
    budget = int(args.max_chars) if int(args.max_chars) > 0 else (HEAVY_MODEL_MAX_CHARS if args.heavy else SMALL_MODEL_MAX_CHARS)
    rm = build_repo_map(
        root,
        task_text=str(args.task or ""),
        probed_files=list(args.probed or ()),
        max_chars=budget,
    )
    if args.json:
        print(json.dumps(rm.to_dict(), indent=2))
    else:
        print(rm.text if rm.text else "(repo map empty: fewer than 2 supported source files)")
    return EXIT_SUCCESS


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return EXIT_SUCCESS
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
