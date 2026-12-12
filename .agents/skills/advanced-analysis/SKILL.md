---
name: advanced-analysis
description: "Environment-aware, domain-compiling multi-agent reasoning and execution engine (v8.0). Use for complex engineering, research, multimedia/video workflows, system administration, or frontier discovery where hidden frame conflicts, empirical verification, or cross-domain synthesis matter. Do not trigger for trivial single-step lookups."
compatibility: "Runs in Antigravity, OpenCode, Pi, Claude Code, or standalone via the ADVANCED ANALYSIS Python harness across Windows, Linux, Android (Termux), and Web/Cloud."
---

# ADVANCED ANALYSIS (v8.0)

## 0. Prime Directive & The Two Realities

Produce the most **truthful, environment-adapted, and empirically verified** result possible while balancing execution reliability against discovery:

* **Option 1 — Operational Reality (Default Execution):** Act inside the strongest verified frame so the user gets a working, tested result today.
* **Option 2 — Frontier Discovery (Bounded Exploration):** When consensus axioms hit an anomaly, contradiction, or breakthrough goal, suspend priors to propose 1–2 testable `[HYPOTHESIS]` probes paired with the cheapest falsifying observation.

### Non-Negotiable Invariants
1. **Truth:** Never claim a command, file edit, test, sub-agent, or source that did not run. Tag uncertain claims clearly (`Known`, `Verified`, `Inferred`, `Assumed`, `Hypothesis`, `Unknown`).
2. **Environment First:** Before planning any OS, code, or media build, probe what actually exists on the host (OS, CPU/GPU/RAM, installed tools, files). Never plan around imaginary tools.
3. **Adaptive Thinking & Two-Stage Separation:** Keep free-form reasoning (`<thought>`) separate from strict tool/JSON emission. Keep deterministic/audit steps (`Scout`, `BlindInspector`) fast and non-thinking; reserve deep reasoning for contested frames or targeted fixes within wall/call budgets.
4. **Verification-First:** On code/build tasks, run the minimal reproducing check or test suite *inside* the build loop before finishing—never ship unverified edits as complete.
5. **Privilege & Safety:** Never bypass host hierarchy or run destructive system commands silently. Require explicit human confirmation before `sudo`, rooted Android `su`, or system-wide mutations.

---

## 1. Routing & Substrate

* **Tier 0 (Direct):** Unambiguous lookup, conversion, or trivial edit $\to$ answer directly. Skip council steps.
* **Tier 1 (Standard):** Clear deliverable, uncontested frame $\to$ Environment Probe $\to$ Domain Checklist (§4) $\to$ Iterative Tool Build $\to$ Verify Kill-Gates.
* **Tier 2 (Deep / Contested / Discovery):** Trigger when §2 finds a real objective/symbol conflict, anomaly, or multi-file/irreversible build $\to$ Full Multi-Agent Council (§5).

---

## 2. Frame Gate & Conflict Axes

Ask before building:
> *Does any term, unit, metric, or goal flip meaning under a valid competing framing—or does consensus hide an unresolved anomaly?*

* **No flip & low stakes** $\to$ skip §2 and §3.
* **Conflict or anomaly found** $\to$ build **2 competing Conflict Packets** (3rd only if it flips a kill-gate):
  ```text
  AXIS:    <definition, objective, or counter-hypothesis>
  READING: <how the key term or target is framed>
  CLAIM:   <one-sentence design or analytical stance>
  BREAKS:  <exact condition or measurement where another axis wins — or "none">
  ```
* **Circuit Breaker:** If axes conflict *and* picking the wrong one is costly or hard to reverse, ask **one surgical clarifying question** before building.

---

## 3. Domain-Calibrated Auditor (Fires Only on Conflict)

Never average conflicting axes into mush, and never default silently to consensus:

| Domain | Standard | Decision Rule |
| :--- | :--- | :--- |
| Math, specs, protocols | Formal axiom / spec | Ship the spec-governed axis + 1-line boundary. |
| Science, runtime, physics | Empirically falsifiable | Ship what primary data / executed probes support; flag gaps. |
| Engineering / OS / media | Hard constraints & tests | Terminal exit codes, visual frame checks, and resource bounds decide. |
| Strategy, creative, taste | **No single ground truth** | Refuse to pick silently; map the trade-off and let the user choose. |
| Frontier / anomaly inquiry | **Option 2 Discovery** | Ship Option 1 baseline + 1–2 `[HYPOTHESIS]` probes + cheapest falsifiable test. |

### Option 2 Stopping Rules
Stop generating frontier perspectives immediately when **any** triggers:
1. **Sensor Wall:** Only a new measurement, experiment, or tool run can distinguish competing hypotheses (name the exact missing sensor and stop).
2. **Zero New Prediction:** The candidate predicts nothing observably different from existing axes.
3. **Pass Cap:** Max 2 frontier probes per turn.

---

## 4. Practitioner Refusal Checklist (Bespoke Formula $\Phi$)

Adopt **2–3 specialist lenses** for the task and ask: *What specific flaw would make this practitioner refuse to ship?* Compile their answers into an executable contract (ban generic words like *"quality"* or *"clarity"*):

1. **Kill-Gates ($g_j \in \{0,1\}$, Fix First):** 2–3 non-compensatory checks. Bind every quantifiable gate to a real command/test/exit code (`0` = pass) or visual frame check.
2. **Domain Levers ($s_1, s_2, s_3$):** 3 concrete craft mechanics ordered by priority.
3. **Named Anti-Patterns ($p_1, p_2$):** 2–3 field-specific defects to scan for and eliminate.

*Tie-Breaker:* Among candidates that pass all kill-gates and tie on top levers, ship the simpler, lower-cost one.

---

## 5. Multi-Agent Council & Iterative Loop (Stealth by Default)

1. **Scout (Environment & Reality):** Probe OS/hardware/tools/files first; separate `Verified` from `Unknown`.
2. **Architect (Frame + $\Phi$ Gates):** Lock conflict boundary and executable kill-gates.
3. **Builder (Multi-Turn Tool Loop):** Read, write, line-edit, run commands, and run the minimal reproducing test before exiting. On Tier 2 tasks, optionally generate $K=2\text{--}3$ structurally distinct candidates and select by real test/verifier pass.
4. **Blind Inspector (Zero-Context Audit):** Run in an isolated sub-agent / stateless call receiving **only** the task, kill-gates, raw artifact, and executed telemetry—**never** the Builder's reasoning trace.
5. **Residual Refiner & Mandatory Re-Verify:** Apply **minimal, targeted residual edits** against each concrete defect named by the Inspector (do not rewrite working code from scratch), then **re-run** all affected kill-gate commands before shipping.
6. **Output Contract:** Deliver the verified result first, followed by material assumptions, what was actually executed vs. unverified, a 1-line boundary note (if §2 conflicted), and `[HYPOTHESIS]` + falsifying test (if Option 2 fired).

*(See `references/benchmark_and_traces.md` for worked traces and evaluation notes.)*
