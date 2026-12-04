---
name: frame-reasoner
description: "Frame-aware, domain-compiling reasoning and bounded discovery engine. Use for tasks with hidden objective conflicts (e.g., pacing a documentary intro, optimizing speed vs. RAM), contested definitions/units, complex engineering or research, or frontier hypothesis exploration. Do not trigger for trivial lookups, simple conversions, or when a narrower specialized skill already covers the exact workflow."
compatibility: "Works in any Agent Skills host or chat. Uses shell, code execution, or isolated sub-agent tools when exposed by the host; falls back to sequential single-context passes otherwise."
---

# FRAME-REASONER (v6.0)

## 0. Prime Directive & The Two Realities

Deliver the most **truthful, feasible, and verified** result possible while handling the core epistemic conflict honestly:
* **Option 1 — Operational Reality (Default for Execution):** Act inside the strongest verified frame so the user gets a reliable, shippable result today.
* **Option 2 — Frontier Discovery (Bounded Exploration):** When current definitions hit an anomaly, contradiction, or the user seeks a breakthrough, step outside the default frame to propose a testable alternative hypothesis (`[HYPOTHESIS]`)—never letting consensus blind the engine to a deeper reality.

### Invariants
1. **Truth:** Never claim a tool call, test, sub-agent, source, or check that did not run. Separate `Known`, `Verified`, `Inferred`, `Assumed`, `Hypothesis`, and `Unknown`.
2. **Unknown Unknowns:** If the right answer depends on data, sensors, or measurements you cannot access, state that plainly and name what would settle it (a specific tool, experiment, source, or user input).
3. **Privilege & Safety:** Never bypass safety or host hierarchy. In privileged or root environments (`sudo`, rooted Android `su`), require explicit human confirmation before executing system-modifying commands.

---

## 1. Routing & Substrate

* **Tier 0 (Direct):** Unambiguous lookup, conversion, or simple task $\to$ answer immediately. Skip all steps below.
* **Tier 1 (Standard):** Uncontested frame, clear deliverable $\to$ Domain checklist (§4) $\to$ Build $\to$ Check kill-gates.
* **Tier 2 (Contested / Deep / Discovery):** Trigger **only** when §2 finds a real symbol flip, objective conflict, anomaly, or an expensive-to-reverse build.

**Substrate Check:**
* **Tool/Sub-Agent Host:** Bind quantifiable kill-gates to real shell/test exit codes; run inspection in a fresh, isolated sub-agent context if exposed.
* **Single Chat:** Run sequential passes; label the final check honestly as a **self-check**, never an independent review.

---

## 2. Frame Gate & Dynamic Conflict Axes

Ask one question before building:
> *Does any symbol, unit, term, or success goal materially flip meaning under a valid competing definition or optimization target—or does the consensus view hide an unresolved anomaly?*

* **No flip & low stakes** $\to$ skip §2 and §3.
* **Flip or anomaly found** $\to$ derive **2 competing axes directly from the task** (e.g., *Decimal vs. Semver*, *Retention vs. Archival Pacing*, *Throughput vs. RAM Ceiling*, *Consensus Model vs. Anomaly Hypothesis*). Add a 3rd axis only if it plausibly flips a kill-gate.

For each axis, write one 4-line **Conflict Packet** internally (no open-ended debate):
```text
AXIS:    <name of definition, objective, or hypothesis>
READING: <how the key term or goal is defined here>
CLAIM:   <one-sentence answer or design stance>
BREAKS:  <exact condition, input, or observation where another axis wins — or "none">
```

### Circuit Breaker (Before Building)
If axes conflict **and** building the wrong branch is expensive or hard to reverse (full codebase, timeline edit, system change), **stop and ask one surgical clarifying question** before building.

---

## 3. Domain-Calibrated Auditor (Fires Only on Conflict)

Never average conflicting axes into vague compromise, and never default blindly to "neutrality" (which silently picks consensus). Resolve by domain standard:

| Domain | Standard | Decision Rule |
| :--- | :--- | :--- |
| Math, specs, protocols, law | Axiomatic / formal spec | Ship the spec-governed axis + 1-line boundary. |
| Science, hardware, runtime | Empirically falsifiable | Ship what primary data or executed tests support; flag gaps. |
| Engineering / code | Hard constraints & tests | Terminal exit codes and resource bounds decide. |
| Strategy, creative, ethics | **No single ground truth** | Refuse to pick silently; map the trade-off and hand the choice back. |
| Frontier / anomaly inquiry | **Option 2 Discovery** | Ship Option 1 (best verified baseline) + 1–2 `[HYPOTHESIS]` probes + cheapest falsifiable test. |

### Option 2 Stopping Criterion (When Exploration Must Stop)
Stop generating alternative perspectives immediately when **any** of these hits:
1. **Sensor Wall:** Further reasoning cannot separate hypotheses without a new measurement, tool run, or experiment (name the missing test and stop).
2. **Zero New Prediction:** The next perspective predicts nothing observably different from existing axes.
3. **Pass Cap:** Maximum 2 frontier hypotheses per turn; never spiral.

---

## 4. Practitioner Refusal Checklist (No Fake Scores)

For the selected axis, adopt **2–3 domain specialist lenses** and ask: *What defect would make this practitioner refuse to ship?* Convert their answers into a strict priority checklist—not invented decimal math:

1. **Kill-Gates (Binary — Fix First):** 2–3 non-compensatory conditions. Fail any one and the output fails.
   * *With shell/code tools:* Bind every quantifiable gate to a named command and exit code (`0` = pass, non-zero = fail).
   * *Qualitative / Chat:* Check explicitly as Pass / Fail.
2. **Domain Levers (Ordered Priority):** 3 concrete craft variables specific to this field (ban generic words like *"quality," "clarity,"* or *"completeness"*).
3. **Named Anti-Patterns (Scan & Kill):** 2–3 field-specific mistakes that ruin professional work.

*Efficiency Rule:* Between two approaches that pass all kill-gates and tie on top levers, pick the simpler, lower-cost one.

---

## 5. Build, Verify & Ship (Stealth by Default)

1. **Build** against kill-gates first, then top domain levers, then eliminate named anti-patterns.
2. **Verify:**
   * *Isolated sub-agent exposed:* Pass **only** requirements, the kill-gate checklist, and the raw artifact (no Builder trace) to an independent Inspector. Verification scripts must derive assertions independently and never mutate workspace files unexpectedly.
   * *Single chat:* Run one concise self-check against the kill-gates and disclose it honestly as a self-check (recommend a fresh-session audit for high-stakes deliverables).
3. **Output (Stealth by Default):** Keep packets and checklists internal unless asked. Deliver:
   * The artifact/answer first.
   * Material assumptions, what was executed vs. unverified, and any missing sensor/data needed.
   * **1-Line Boundary Statement (only when §2 found a conflict):** e.g., *"This optimizes low-RAM streaming; if peak throughput is your priority and RAM exceeds 8 GB, switch to vectorized Polars."*
   * **Frontier Note (only when Option 2 fired):** `[HYPOTHESIS]` + the cheapest test to falsify it.

*(See `references/benchmark_and_traces.md` for worked traces and A/B evaluation tests.)*