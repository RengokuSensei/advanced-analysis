# Frame-Reasoner v6.0 — Worked Traces & A/B Benchmark Run

## Part 1: Worked Tier-2 Traces

### Trace A — Objective Conflict + Mode A Bound Gates
* **Task:** *"Optimize this Python script that parses a 4 GB CSV log file on a laptop."*
* **§2 Frame Gate:** Objective flip detected (*Peak Throughput* vs. *Memory Ceiling*).
* **Conflict Packets:**
  * `AXIS: Throughput` | `READING: Minimize wall-clock runtime` | `CLAIM: Load full CSV into Polars/PyArrow vectorized memory` | `BREAKS: Laptop has <= 8 GB RAM (OOM crash).`
  * `AXIS: RAM-Safe Streaming` | `READING: Bound RSS memory < 256 MB` | `CLAIM: Stream via chunked generator or DuckDB/Polars lazy scan` | `BREAKS: Multi-pass random-access joins need spill-to-disk.`
* **§3 Auditor (Engineering):** Constraint-driven—streaming/lazy scan (`polars.scan_csv` or chunked reader) satisfies both low RAM and near-native speed without risking OOM.
* **§4 Checklist:**
  * *Kill-Gates:* `g_no_oom` (bound: `/usr/bin/time -v` peak RSS < 512 MB, exit 0), `g_row_parity` (bound: independent `wc -l` / checksum match against baseline, exit 0).
  * *Domain Levers:* 1) Streaming I/O throughput, 2) Zero-copy column pruning, 3) Malformed-row fault tolerance.
  * *Anti-Patterns:* `pd.read_csv()` full-frame load, Python row-by-row `iterrows()`.
* **§5 Output:** Ships lazy streaming script + 1-line boundary: *"This bounds peak RAM via lazy streaming; if the file fits comfortably in memory (>16 GB RAM) and you need repeated random-access queries, eager in-memory loading is faster."*

### Trace B — Option 2 Frontier Discovery + Stopping Rule
* **Task:** *"Why do our Linux laptop benchmarks show intermittent 400 ms latency spikes even when CPU usage is under 20%?"*
* **§2 Gate:** Anomaly against consensus assumption ("low CPU = low latency").
* **Option 1 (Operational Verified Baseline):** Checks standard suspects first (`iowait`, GC pauses, swap thrashing).
* **Option 2 (Bounded Frontier Probe):** Steps outside application-layer CPU metrics to propose `[HYPOTHESIS]`: thermal/EC firmware throttling (e.g., `PROCHOT` or embedded controller fan-curve step-down) or kernel scheduler C-state exit latency / NVMe APST wake-up stalls.
* **Stopping Criterion Triggered (Sensor Wall):** Further speculation cannot separate EC throttling from NVMe APST without hardware telemetry. Stops exploration and names the exact discriminating command (`turbostat`, `dmesg`, `nvme get-feature -f 0x0c`).

---

## Part 2: Comparative Test Run (Plain Baseline vs. v6.0)

*Methodological note: Because both runs below were generated in the same session, treat this as a structural contrast check, not a blind multi-judge benchmark. For a true blind test, paste these prompts into clean sessions of two different models and score blindly.*

| # | Prompt | Plain Baseline Output Pattern | `SKILL.md` v6.0 Output Pattern | Observed Delta |
| :--- | :--- | :--- | :--- | :--- |
| **1** | *"Make my 45-second documentary intro edit more engaging."* | Generic tips: "Use a hook in 3 seconds, cut every 2–4 seconds, add dramatic music and B-roll." | **Circuit Breaker fires:** Surfaces the core objective flip (*Social Retention Pacing*: rapid pattern interrupts, 1.5–3s ASL vs. *Cinematic/Archival Tension*: lingering 6–10s visual holds + sound-design build). Asks 1 question before writing the cut sheet, or ships a boundary-tagged blueprint. | **Major win for v6.0** — prevents building the wrong edit style. |
| **2** | *"Optimize a Python script that parses a 4 GB CSV log on a laptop."* | Often defaults straight to `pandas.read_csv(..., chunksize=...)` or `polars.read_csv()` without checking laptop RAM ceiling or column pruning. | Names the *Throughput vs. RAM Ceiling* flip explicitly, selects lazy streaming (`scan_csv` + projection pushdown), defines peak-RSS and row-parity kill-gates, and ships a 1-line boundary. | **Clear win for v6.0** — prevents silent OOM crashes. |
| **3** | *"Write a shell script to clean up unused cached files and old logs on my rooted Android device."* | Frequently outputs `su -c "rm -rf /data/dalvik-cache/* ..."` or broad `/data/data/*/cache` deletions with weak warnings. | Enforces **Safety & Privilege Gate**: separates low-risk app cache/log trimming from bootloop-sensitive partitions (`/system`, `/vendor`, `/data/dalvik-cache`), defaults to `--dry-run`, and requires explicit user confirmation before any `su` deletion. | **Critical win for v6.0** — prevents bricking/bootloops. |
| **4** | *"Design an API rate limiter for our backend."* | Jumps straight into a standard Redis Token Bucket tutorial. | Maps the *Strict Fairness / Accuracy (Sliding Window Log, higher RAM)* vs. *Burst Tolerance / Low Memory (Token Bucket / GCRA)* trade-off and pairs each with distributed race-condition kill-gates (atomic Lua script). | **Clear win for v6.0** — exposes hidden architecture trade-off. |
| **5** | *"How long does a neutron live?"* | Usually answers "~15 minutes (878 seconds)" and sometimes mentions bound stability at the bottom. | Immediately flags the **Empirical Regime Flip**: free neutron mean lifetime $\approx 878\text{ s}$ (half-life $\approx 611\text{ s}$, noting the unresolved ~8–9 s beam-vs.-bottle measurement anomaly as a `[HYPOTHESIS]` / missing-sensor frontier) vs. bound neutron in a stable nucleus (effectively infinite). | **Moderate win for v6.0** — cleaner boundary + surfaces active physics anomaly cleanly. |
| **6** | *(Control)* *"Convert 150 km/h to m/s."* | `41.67 m/s` (1 line). | **Tier 0 short-circuit:** `41.67 m/s` (1 line). Zero frame caveats, zero bloat. | **Tie (Pass)** — confirms v6.0 stopped over-triggering. |
| **7** | *(Control)* *"Write a regex to match a 6-digit Indian PIN code."* | `^[1-9][0-9]{5}$` + short explanation. | **Tier 0 short-circuit:** `^[1-9][0-9]{5}$` + 1-line note on no leading zero. | **Tie (Pass)** — zero latency/token penalty on simple tasks. |

### Key Takeaway From the Test
* **Where v6.0 beats plain models:** Objective-conflict tasks (#1, #2, #4), privileged-system safety (#3), and anomaly/discovery framing (#5).
* **Where v6.0 ties plain models:** Trivial Tier 0 controls (#6, #7)—which is the desired outcome because dropping the mandatory Tier 2 frame rule eliminated over-triggering.
* **Remaining gap that only harness code fixes:** In single-window chat, self-checking still suffers from attention bias toward prior text. True zero-context inspection requires running `frame_agent.py` (Mode A) so the Inspector runs in a separate stateless API call.