"""Step 4B unit tests for token summing, Fast Inspector gate, PhiSpec, FrameAuditor, Selector, Budget, Refiner guard, and AxiomBreaker."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from advanced_analysis.config import BackendConfig, EngineConfig
from advanced_analysis.core import RuntimeContext, SharedStore
from advanced_analysis.llm import ChatMessage, MockModelAdapter, ModelResponse
from advanced_analysis.reasoner import (
    AxiomBreakerNode,
    BlindInspectorNode,
    BudgetTracker,
    CandidateEval,
    FrameAuditorNode,
    PhiSpec,
    decide_branch_count,
    filter_and_halt_probes,
    resume_task,
    run_task,
    select_candidate,
    validate_and_normalize_phi,
)


class TestTokenSummingAndFastInspectorGate(unittest.TestCase):
    def test_two_stage_sums_stage_a_and_b_tokens(self) -> None:
        calls = 0

        def resp_fn(msgs, kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(
                    content="Stage A reasoning",
                    thinking="deep thought",
                    usage={"prompt_tokens": 100, "completion_tokens": 250, "total_tokens": 350},
                )
            return ModelResponse(
                content='{"ok": true}',
                usage={"prompt_tokens": 300, "completion_tokens": 20, "total_tokens": 320},
            )

        adapter = MockModelAdapter(resp_fn)
        parsed, _, combined = asyncio.run(
            adapter.atwo_stage_structured_call(
                [ChatMessage(role="user", content="check")],
                schema_description='{"ok": bool}',
                json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
            )
        )
        self.assertEqual(parsed, {"ok": True})
        self.assertEqual(combined.usage["prompt_tokens"], 400)
        self.assertEqual(combined.usage["completion_tokens"], 270)
        self.assertEqual(combined.usage["total_tokens"], 670)
        self.assertEqual(combined.usage["stage_a_completion_tokens"], 250)
        self.assertEqual(combined.usage["stage_b_completion_tokens"], 20)

    def test_tier1_fast_inspector_requires_both_diagnostics_and_behavioral_check(self) -> None:
        clean_diags = {"calc.py": {"total_diagnostics": 0, "diff": {"counts": {"new": 0}}}}

        # Case 1: Diagnostics clean ONLY (no behavioral check) -> must stay FULL (2 calls)
        full_calls = 0

        def full_resp(m, kw):
            nonlocal full_calls
            full_calls += 1
            if full_calls == 1:
                return ModelResponse(content="Syntax looks clean, but no behavioral run observed.", usage={"prompt_tokens": 10, "completion_tokens": 8})
            return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}', usage={"prompt_tokens": 15, "completion_tokens": 5})

        adapter_full = MockModelAdapter(full_resp)
        cfg = EngineConfig(profile="flagship")
        insp_full = BlindInspectorNode(RuntimeContext(adapter=adapter_full), cfg)
        store_no_behav = SharedStore({
            "builder": {
                "requirements": "Fix calc.py",
                "kill_gates": ["ast"],
                "artifact": "Fixed",
                "telemetry": "ok",
                "per_file_diagnostics": clean_diags,
                "behavioral_checks": [],
                "tier": 1,
            }
        })
        prep1 = asyncio.run(insp_full.prep(insp_full.make_view(store_no_behav)))
        res1 = asyncio.run(insp_full.exec(prep1))
        self.assertEqual(res1["inspector_mode"], "tier2_full")
        self.assertEqual(len(adapter_full.calls), 2)

        # Case 1b: Diagnostics clean + unittest exited 1 -> fail closed to tier2_full (2 calls)
        fail_calls = 0

        def fail_behav_resp(m, kw):
            nonlocal fail_calls
            fail_calls += 1
            if fail_calls == 1:
                return ModelResponse(content="Diagnostics clean but unittest failed (exit_code=1).", usage={"prompt_tokens": 10, "completion_tokens": 8})
            return ModelResponse(content='{"passed": false, "defects": ["unittest failed"], "missing_sensor": ""}', usage={"prompt_tokens": 15, "completion_tokens": 5})

        adapter_behav_fail = MockModelAdapter(fail_behav_resp)
        insp_behav_fail = BlindInspectorNode(RuntimeContext(adapter=adapter_behav_fail), cfg)
        store_behav_fail = SharedStore({
            "builder": {
                "requirements": "Fix calc.py",
                "kill_gates": ["unittest"],
                "artifact": "Fixed",
                "telemetry": "FAIL",
                "per_file_diagnostics": clean_diags,
                "behavioral_checks": [{"command": "python3 -m unittest", "exit_code": 1, "ok": False}],
                "tier": 1,
            }
        })
        prep_bf = asyncio.run(insp_behav_fail.prep(insp_behav_fail.make_view(store_behav_fail)))
        res_bf = asyncio.run(insp_behav_fail.exec(prep_bf))
        self.assertEqual(res_bf["inspector_mode"], "tier2_full")
        self.assertEqual(len(adapter_behav_fail.calls), 2)

        # Case 2: Diagnostics clean AND behavioral check passed -> uses TIER1_FAST (1 call, enable_thinking=False)
        adapter_fast = MockModelAdapter(
            lambda m, kw: ModelResponse(
                content='{"passed": true, "defects": [], "missing_sensor": ""}',
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            )
        )
        insp_fast = BlindInspectorNode(RuntimeContext(adapter=adapter_fast), cfg)
        store_with_behav = SharedStore({
            "builder": {
                "requirements": "Fix calc.py",
                "kill_gates": ["unittest"],
                "artifact": "Fixed",
                "telemetry": "ok",
                "per_file_diagnostics": clean_diags,
                "behavioral_checks": [{"command": "python3 -m unittest", "exit_code": 0, "ok": True}],
                "tier": 1,
            }
        })
        prep2 = asyncio.run(insp_fast.prep(insp_fast.make_view(store_with_behav)))
        res2 = asyncio.run(insp_fast.exec(prep2))
        self.assertEqual(res2["inspector_mode"], "tier1_fast")
        self.assertEqual(len(adapter_fast.calls), 1)
        self.assertIs(adapter_fast.calls[0]["kwargs"]["enable_thinking"], False)
        sent_roles = [m.role for m in adapter_fast.calls[0]["messages"]]
        self.assertEqual(sent_roles[0], "system")
        self.assertNotIn("system", sent_roles[1:])


class TestPhiSpecAndFrameAuditor(unittest.TestCase):
    def test_phi_validation_banned_levers_anchors_normalization_and_fallback(self) -> None:
        bad_raw = {
            "domain": "video",
            "kill_gates": [{"name": "run_render", "check_type": "executable", "command": ""}],
            "domain_levers": [
                {"name": "quality", "weight": 0.5, "high_anchor": "", "low_anchor": ""},
                {"name": "cut_cadence", "weight": 0.5, "high_anchor": "tight", "low_anchor": "drag"},
            ],
            "anti_patterns": [{"name": "dead_air", "penalty": 0.5}],
        }
        spec, errs = validate_and_normalize_phi(bad_raw)
        self.assertIsNone(spec)
        self.assertTrue(any("banned generic" in e for e in errs))
        self.assertTrue(any("requires a non-empty command" in e for e in errs))
        self.assertTrue(any("exactly 3" in e for e in errs))

        # Valid qualitative levers + auto-normalized float weights (0.33 + 0.33 + 0.33 -> 1.0)
        good_raw = {
            "domain": "video",
            "decision_rule": "Pass gates then optimize retention cadence.",
            "kill_gates": [{"name": "hook_3s", "check_type": "qualitative", "description": "Visual hook <3s"}],
            "domain_levers": [
                {"name": "cut_cadence", "weight": 0.33, "high_anchor": "1.5-2.5s cuts", "low_anchor": "static >6s"},
                {"name": "bezier_motion", "weight": 0.33, "high_anchor": "C2 easing", "low_anchor": "linear steps"},
                {"name": "sound_layering", "weight": 0.33, "high_anchor": "riser+hit sync", "low_anchor": "dry single track"},
            ],
            "anti_patterns": [{"name": "dead_air", "penalty": 0.5}],
        }
        spec2, errs2 = validate_and_normalize_phi(good_raw)
        self.assertEqual(errs2, [])
        assert spec2 is not None
        self.assertAlmostEqual(sum(l.weight for l in spec2.domain_levers), 1.0, places=6)

        # FrameAuditor 1-retry recompile fallback disclosure when 2 attempts both fail
        always_bad = MockModelAdapter(
            lambda m, kw: ModelResponse(content='{"domain": "x", "domain_levers": [{"name": "clarity", "weight": 1}]}')
        )
        cfg = EngineConfig(profile="flagship")
        aud = FrameAuditorNode(RuntimeContext(adapter=always_bad), cfg)
        phi_res, _ = asyncio.run(aud._compile_phi("Edit doc", "", "video", []))
        self.assertTrue(phi_res.generic_rubric_fallback)
        # 2 attempts * 2 stages = 4 calls
        self.assertEqual(len(always_bad.calls), 4)

    def test_two_call_frame_auditor_pause_resume_and_negative_controls(self) -> None:
        # 1. Positive flip -> pauses BEFORE Call 2 -> aa resume --answer completes Call 2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_count = 0

            def flip_then_phi(msgs, kw):
                nonlocal call_count
                call_count += 1
                sys_txt = msgs[0].content
                user_txt = msgs[-1].content
                if "Frame Flip Detector" in sys_txt:
                    return ModelResponse(content="Detected Social Retention vs Cinematic Tension flip.")
                if "Domain-Calibrated Phi Compiler" in sys_txt:
                    return ModelResponse(content="Compiling Phi for locked frame.")
                if "Extract and format" in sys_txt and "packets" in user_txt:
                    return ModelResponse(content=json.dumps({
                        "flip": True,
                        "expensive_irreversible": True,
                        "domain": "video_editing",
                        "question": "Optimize for Social Retention or Cinematic Tension?",
                        "packets": [
                            {"axis": "Social Retention", "reading": "1.5-3s ASL", "claim": "Fast hook", "breaks": "Ruins contemplative pacing"},
                            {"axis": "Cinematic Tension", "reading": "6-10s holds", "claim": "Slow build", "breaks": "High 3s drop-off on feeds"},
                        ],
                    }))
                if "Extract and format" in sys_txt and "kill_gates" in user_txt:
                    return ModelResponse(content=json.dumps({
                        "domain": "video_editing",
                        "decision_rule": "Locked to Social Retention.",
                        "boundary_statement": "Optimized for short-form retention; switch to slow holds for festival cut.",
                        "kill_gates": [{"name": "hook_under_3s", "check_type": "qualitative", "description": "Hook within 3s"}],
                        "domain_levers": [
                            {"name": "cut_cadence", "weight": 0.5, "high_anchor": "2s cuts", "low_anchor": "8s holds"},
                            {"name": "audio_ducking", "weight": 0.3, "high_anchor": "clean VO", "low_anchor": "clipping"},
                            {"name": "caption_pacing", "weight": 0.2, "high_anchor": "beat sync", "low_anchor": "lag"},
                        ],
                        "anti_patterns": [{"name": "dead_air", "penalty": 0.5}],
                    }))
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}')
                return ModelResponse(content="Cut sheet built for Social Retention.")

            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=True))
            adapter = MockModelAdapter(flip_then_phi)
            paused = asyncio.run(run_task(
                "Make my 45-second documentary intro edit more engaging.",
                root=root, adapter=adapter, config=cfg, tier_override=2,
            ))
            self.assertEqual(paused["status"], "paused")
            self.assertEqual(paused["pause"]["kind"], "circuit_breaker")
            self.assertEqual(paused["pause"]["resume_node"], "FrameAuditor")
            # Call 2 (Phi Compiler) must NOT have run before the Circuit Breaker pause!
            self.assertFalse(any("Phi Compiler" in c["messages"][0].content for c in adapter.calls))

            resumed = asyncio.run(resume_task(
                paused["pause"]["pause_id"], root=root, adapter=adapter, config=cfg, answer="Social Retention",
            ))
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["plan"]["phi_spec"]["domain"], "video_editing")
            self.assertIn("Social Retention", resumed["plan"]["phi_spec"]["decision_rule"])
            self.assertIn("short-form retention", resumed["plan"]["boundary_statement"])

        # 2. Negative controls: vague "depends" and "2.0.10 vs 2.0.9" return no_flip (0 pauses)
        def neg_responder(msgs, kw):
            sys_txt = msgs[0].content
            user_txt = msgs[-1].content
            if "Extract and format" in sys_txt and "packets" in user_txt:
                if "2.0.10" in user_txt:
                    return ModelResponse(content='{"flip": false, "expensive_irreversible": false, "domain": "semver", "question": "", "packets": []}')
                # Even if LLM says flip=true with vague "depends", Python validator rejects to no_flip!
                return ModelResponse(content=json.dumps({
                    "flip": True,
                    "expensive_irreversible": True,
                    "domain": "general",
                    "question": "Which?",
                    "packets": [
                        {"axis": "A", "reading": "r1", "claim": "c1", "breaks": "depends"},
                        {"axis": "B", "reading": "r2", "claim": "c2", "breaks": "none"},
                    ],
                }))
            return ModelResponse(content="Checked.")

        aud = FrameAuditorNode(RuntimeContext(adapter=MockModelAdapter(neg_responder)), EngineConfig())
        for prompt in ("Compare version 2.0.10 vs 2.0.9 in SemVer.", "Print hello world"):
            flip, _, _, _, pkts, _ = asyncio.run(aud._run_flip_check(prompt))
            self.assertFalse(flip)
            self.assertEqual(pkts, [])


class TestSelectorBudgetRefinerGuardAndAxiomBreaker(unittest.TestCase):
    def test_selector_lexicographic_k1_and_mechanical_tiebreak(self) -> None:
        self.assertEqual(decide_branch_count(2, parallel_slots=1, disk_mutating=False), 1)
        self.assertEqual(decide_branch_count(2, parallel_slots=4, requested_k=3, disk_mutating=True), 1)
        self.assertEqual(decide_branch_count(2, parallel_slots=4, requested_k=2, disk_mutating=False), 2)

        phi, _ = validate_and_normalize_phi({
            "domain": "code",
            "kill_gates": [{"name": "tests_pass", "check_type": "executable", "command": "pytest"}],
            "domain_levers": [
                {"name": "time_complexity", "weight": 0.5, "high_anchor": "O(N)", "low_anchor": "O(N^2)"},
                {"name": "memory_cap", "weight": 0.3, "high_anchor": "<100MB", "low_anchor": "OOM"},
                {"name": "edge_safety", "weight": 0.2, "high_anchor": "handles empty", "low_anchor": "crashes"},
            ],
            "anti_patterns": [{"name": "boilerplate", "penalty": 0.25}],
        })
        assert phi is not None

        # c1 fails Class-1 gate -> eliminated despite high lever scores!
        c1 = CandidateEval("c1", "art1", kill_gate_passed=False, lever_anchors={"time_complexity": 1.0, "memory_cap": 1.0, "edge_safety": 1.0}, diff_lines=2)
        # c2 & c3 tie on anchor score -> mechanical_tiebreak picks smaller diff_lines (c3)
        c2 = CandidateEval("c2", "art2", kill_gate_passed=True, new_errors=0, lever_anchors={"time_complexity": 0.75, "memory_cap": 0.75, "edge_safety": 0.75}, diff_lines=20, tool_calls=3, bytes_written=400)
        c3 = CandidateEval("c3", "art3", kill_gate_passed=True, new_errors=0, lever_anchors={"time_complexity": 0.75, "memory_cap": 0.75, "edge_safety": 0.75}, diff_lines=5, tool_calls=1, bytes_written=100)

        pairwise_called = False

        def never_called(a, b, p):
            nonlocal pairwise_called
            pairwise_called = True
            return 0

        winner, rec = select_candidate([c1, c2, c3], phi, parallel_slots=1, allow_pairwise_llm=True, pairwise_fn=never_called)
        self.assertFalse(pairwise_called)
        self.assertIsNotNone(winner)
        assert winner is not None
        self.assertEqual(winner.candidate_id, "c3")
        self.assertEqual(rec.survivor_count, 2)
        self.assertEqual(rec.selection_method, "mechanical_tiebreak")

    def test_budget_tracker_aborts_at_node_boundary_with_disclosure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            # Tier 1 budget capped to 2 LLM calls with supports_tools=False (2 calls in Builder step 1) -> hits boundary before BlindInspector
            cfg = EngineConfig(
                profile="flagship",
                backend=BackendConfig(supports_tools=False),
                tier_budgets={1: {"max_llm_calls": 2, "max_wall_s": 120.0}},
            )
            adapter = MockModelAdapter(lambda m, kw: ModelResponse(content='{"final": "Builder finished a.py"}', usage={"prompt_tokens": 10, "completion_tokens": 5}))
            out = asyncio.run(run_task("Inspect a.py", root=root, adapter=adapter, config=cfg, tier_override=1))
            self.assertEqual(out["status"], "budget_exceeded")
            self.assertIn("Builder", out["budget"]["completed_nodes"])
            self.assertIn("BlindInspector", out["budget"]["skipped_nodes"])

    def test_wall_time_budget_excludes_pause_wait_and_aborts_over_900s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            mono_t = [100.0]
            wall_t = [1_700_000_000.0]

            def responder(msgs, kw):
                sys_txt = msgs[0].content
                if "You are Builder" in sys_txt:
                    # Simulate long 950s processing inside Builder without hitting max_llm_calls
                    mono_t[0] += 950.0
                    return ModelResponse(content="Builder completed edit cleanly.")
                if "Frame Flip Detector" in sys_txt:
                    mono_t[0] += 30.0
                    return ModelResponse(content="Detected conflict.")
                if "Extract and format" in sys_txt and "packets" in msgs[-1].content:
                    return ModelResponse(content=json.dumps({
                        "flip": True,
                        "expensive_irreversible": True,
                        "domain": "code",
                        "question": "Mode A or Mode B?",
                        "packets": [
                            {"axis": "Mode A", "reading": "fast", "claim": "speed", "breaks": "Breaks memory ceiling"},
                            {"axis": "Mode B", "reading": "stream", "claim": "low ram", "breaks": "Breaks latency target"},
                        ],
                    }))
                if "Domain-Calibrated Phi Compiler" in sys_txt:
                    mono_t[0] += 40.0
                    return ModelResponse(content="Phi compiled")
                if "Extract and format" in sys_txt and "kill_gates" in msgs[-1].content:
                    return ModelResponse(content=json.dumps({
                        "domain": "code",
                        "decision_rule": "Lock Mode B.",
                        "boundary_statement": "Holds under Mode B; Mode A raises peak RAM.",
                        "kill_gates": [{"name": "pass", "check_type": "qualitative", "command": "", "description": "ok"}],
                        "domain_levers": [
                            {"name": "peak_rss_mb", "weight": 0.5, "high_anchor": "<100MB", "low_anchor": ">2GB"},
                            {"name": "throughput_mb_s", "weight": 0.3, "high_anchor": ">200MB/s", "low_anchor": "<10MB/s"},
                            {"name": "error_handling", "weight": 0.2, "high_anchor": "typed errs", "low_anchor": "silent"},
                        ],
                        "anti_patterns": [{"name": "oom_read", "penalty": 0.5, "description": "loads whole file"}],
                    }))
                return ModelResponse(content='{"passed": true, "defects": [], "missing_sensor": ""}')

            cfg = EngineConfig(profile="flagship", backend=BackendConfig(supports_tools=True))
            adapter = MockModelAdapter(responder)
            paused = asyncio.run(run_task(
                "Optimize parser",
                root=root,
                adapter=adapter,
                config=cfg,
                tier_override=2,
                time_fn=lambda: mono_t[0],
                wall_clock_fn=lambda: wall_t[0],
            ))
            self.assertEqual(paused["status"], "paused")

            # Human waits 3600s before resuming -> excluded from active processing_s (budget not exceeded on resume!)
            wall_t[0] += 3600.0
            resumed = asyncio.run(resume_task(
                paused["pause"]["pause_id"],
                root=root,
                adapter=adapter,
                config=cfg,
                answer="Mode B",
                time_fn=lambda: mono_t[0],
                wall_clock_fn=lambda: wall_t[0],
            ))
            self.assertEqual(resumed["status"], "budget_exceeded")
            self.assertGreaterEqual(resumed["budget"]["processing_s"], 900.0)
            self.assertEqual(resumed["budget"]["paused_s"], 3600.0)
            self.assertIn("Builder", resumed["budget"]["completed_nodes"])
            self.assertIn("BlindInspector", resumed["budget"]["skipped_nodes"])
            self.assertTrue(resumed["trace_path"])
            persisted = json.loads(Path(resumed["trace_path"]).read_text(encoding="utf-8"))
            self.assertIn("selection", persisted)
            self.assertEqual(persisted["selection"]["winner_idx"], 0)
            self.assertEqual(persisted["selection"]["candidates"][0]["candidate_id"], "main")
            self.assertEqual(persisted["budget"]["paused_s"], 3600.0)

    def test_refiner_regression_guard_reverts_only_refiner_tx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "calc.py").write_text("def sq(x):\n    return x\n", encoding="utf-8")
            b_step = 0
            r_step = 0

            def responder(msgs, kw):
                nonlocal b_step, r_step
                sys_txt = msgs[0].content
                if "You are Builder" in sys_txt:
                    b_step += 1
                    if b_step == 1:
                        return ModelResponse(
                            content="Builder fixes calc.py",
                            tool_calls=[{"function": {"name": "write_file", "arguments": json.dumps({"path": "calc.py", "content": "def sq(x):\n    return x * x\n"})}}],
                        )
                    return ModelResponse(content="Builder done: x * x")
                if "CLEAN ISOLATED CONTEXT" in sys_txt:
                    return ModelResponse(content="Missing docstring.")
                if "Extract and format" in sys_txt:
                    return ModelResponse(content='{"passed": false, "defects": ["Add docstring to sq"], "missing_sensor": ""}')
                if "You are Refiner" in sys_txt:
                    r_step += 1
                    if r_step == 1:
                        # Refiner introduces a syntax error!
                        return ModelResponse(
                            content="Broken refine edit",
                            tool_calls=[{"function": {"name": "write_file", "arguments": json.dumps({"path": "calc.py", "content": "def sq(x):\n    return x * (\n"})}}],
                        )
                    return ModelResponse(content="Refiner finished")
                return ModelResponse(content="ok")

            cfg = EngineConfig(
                profile="flagship",
                backend=BackendConfig(supports_tools=True),
                tier_budgets={1: {"max_llm_calls": 20, "max_wall_s": 540.0}},
            )
            out = asyncio.run(run_task("Fix calc.py", root=root, adapter=MockModelAdapter(responder), config=cfg, tier_override=1))
            self.assertEqual(out["status"], "completed")
            # Refiner's broken edit was undone, preserving Builder's valid edit!
            self.assertEqual((root / "calc.py").read_text(), "def sq(x):\n    return x * x\n")
            self.assertTrue(out["refiner"]["regression_reverted"])
            self.assertIn("REFINER_REGRESSION_REVERTED", out["refiner"]["unresolved_defects"][0])

    def test_axiom_breaker_off_by_default_and_all_4_halts(self) -> None:
        # 1. Off-by-default skips without calling LLM
        adapter_unused = MockModelAdapter(lambda m, kw: (_ for _ in ()).throw(AssertionError("Must not call LLM")))
        ab_node = AxiomBreakerNode(RuntimeContext(adapter=adapter_unused), EngineConfig(enable_axiom_breaker=False))
        store = SharedStore({"task": {"task_text": "Optimize loop"}})
        res_off = asyncio.run(ab_node.exec(asyncio.run(ab_node.prep(ab_node.make_view(store)))))
        self.assertTrue(res_off["skipped"])

        # 2. All 4 halts: UNFALSIFIABLE, SENSOR_WALL, ZERO_NEW (>0.85 Jaccard), PASS_CAP
        probes = [
            {"hypothesis": "Magic invisible force", "breaks_assumption": "x", "falsification_test": "none", "required_sensor": ""},
            {"hypothesis": "EC firmware PROCHOT thermal throttling causes 400ms latency spikes", "breaks_assumption": "CPU metric", "falsification_test": "Run turbostat package throttle counter", "required_sensor": "turbostat"},
            {"hypothesis": "NVMe APST power state transition stalls IO latency for 400ms", "breaks_assumption": "CPU idle", "falsification_test": "Inspect nvme power state via python script", "required_sensor": "python3"},
            {"hypothesis": "NVMe APST power state transition stalls IO latency for 400ms!", "breaks_assumption": "CPU idle", "falsification_test": "Inspect nvme power state via python script", "required_sensor": "python3"},
            {"hypothesis": "Kernel tickless timer wake latency stalls short bursts", "breaks_assumption": "Scheduler", "falsification_test": "Measure wakeup histogram via python3 timer", "required_sensor": "python3"},
            {"hypothesis": "Third extra hypothesis beyond pass cap", "breaks_assumption": "y", "falsification_test": "Run benchmark comparison test", "required_sensor": "python3"},
        ]
        out = filter_and_halt_probes(
            probes,
            baseline_claim="Application GC pauses cause latency",
            available_binaries={"python3": True, "turbostat": False},
            pass_cap=2,
        )
        self.assertEqual(len(out["hypotheses"]), 2)
        self.assertIn("UNFALSIFIABLE", out["halt_reasons"])
        self.assertIn("SENSOR_WALL", out["halt_reasons"])
        self.assertIn("ZERO_NEW", out["halt_reasons"])
        self.assertIn("PASS_CAP", out["halt_reasons"])
        self.assertEqual(out["missing_sensors"], ["turbostat"])


if __name__ == "__main__":
    unittest.main()
