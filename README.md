# ADVANCED ANALYSIS

An environment-aware, domain-compiling multi-agent reasoning and execution framework designed for **Linux, macOS, Android (Termux), Web, and Cloud** (released under the [MIT License](LICENSE)).

> **Experimental Software Notice:** ADVANCED ANALYSIS is experimental and executes real workspace file edits and shell commands (`ShellGuard`-gated, with `/undo` snapshots). Always run it inside **version-controlled directories** and inspect changes before committing.

**Core principle:** Zero mandatory third-party dependencies (`dependencies = []` in [pyproject.toml](pyproject.toml), pure Python `>=3.10` stdlib across core orchestration, HTTP/SSE server, security perimeter, and workspace tools) with single-file offline web control and modular OpenAI-compatible adapters (`Jan`, `llama-server`, `Ollama`, or Cloud endpoints).

---

## Architecture Highlights

* **Async Core Kernel (`advanced_analysis/core/`):**
  * `Flow` / `Node` / `RuntimeContext` with per-loop `asyncio.Semaphore(max_concurrent_llm)` (default `1` for local single-slot servers) and cooperative `CancelToken` cancellation.
  * `SharedStore`: per-namespace atomic commits, JSON-serializable state checkpointing (`state_dict()` / `load_state_dict()`), and immutable append-only trace entries (`node`, `t`, `input_hash`, `output_hash`, `latency_ms`, `tokens_in`, `tokens_out`, `error`, `branch_id`, `attempt`).
  * **Zero-Context `BlindInspector` (`InspectorNode`):** structural `ContextView` allow/deny key filtering guarantees auditors never see `Builder` chain-of-thought or raw tool history.
  * `ProgressEvent` + coalesced stderr `StepTicker` for live telemetry.
* **Safety & Reversible Workspace Substrate (`advanced_analysis/safety/`, `advanced_analysis/tools/`):**
  * **`ShellGuard`:** fail-closed command & `argv` static analyzer (`ALLOW` / `ASK` / `BLOCK`) with interpreter boundary enforcement, OS/Android protected path guards, and single-use SHA-256 approval tokens bound to `(normalized_command, cwd, requires_root)`.
  * **Workspace-Jailed Filesystem & `/undo` (`fs_tools`, `audit.py`):** `Path.resolve()` canonical workspace confinement, optimistic `content_hash` locking, atomic temp-write + `fsync` + `os.replace`, `<=20 MB` per-file snapshot backups, non-invasive git plumbing checkpoints (`refs/aa-checkpoints/*`), and cross-FS-safe `undo`.
  * **Baseline-Diffing Diagnostics (`diagnostics.py`):** deterministic issue identity normalization + `collections.Counter` diffing across Python (`ast`, `ruff`, `pyright`), JavaScript (`node --check`), inline `<script>` blocks in `.html`, JSON, TOML, and shell scripts.
* **Domain-Compiling Council (`advanced_analysis/reasoner/`):**
  * **Tier 0 (`MetacognitiveGateNode`):** single-call fast path (supports optional `--fast-url` / `--fast-model` with 2s fallback probe).
  * **Tier 1 (`Scout` → `Builder` → `BlindInspector` → `Refiner`):** deterministic workspace/media probing, fail-open single-shot advisory bypass (`tools=[]` direct completion when zero filenames, paths, backtick code refs, or mutation cues appear), `10`-call / `420s` budget, fuzzy duplicate-call breaker, numbered `L<num>: ` `read_file` + unambiguous `+/-5`-line `line_edit` anchor fallback, recursive checkpoint state unfreezing, and strict fail-closed `BlindInspector` verification (refuses `checks_passed` when workspace `test_*.py`/`*_test.py` suites go unexecuted or any explicitly named mutation target stays unchanged).
  * **Tier 2 (`FrameAuditor` → optional `AxiomBreaker`):** detects hidden frame conflicts, triggers pre-compile **Circuit Breaker** human clarification on expensive/irreversible conflicts, compiles validated domain `PhiSpec` rubrics (`domain_levers` summing to `1.0`, `kill_gates`, `"Holds under <frame>; if you meant <other frame>, <consequence>."` boundary statements), and scores deterministically via lexicographic `Selector`.
  * **`BudgetTracker` (Node-Entry Enforcement + Soft Overrun):** enforces per-tier LLM call and active processing-time limits strictly at node entry boundaries so edits never abort mid-flight while excluding human HITL pause wait time (`processing_s` vs `paused_s`). Confirmed on Step 5.6 `conflict_1_doc`: `Refiner` legitimately entered at `824.089s < 900.0s` before finishing at `1043.253s`; any overrun beyond `max_wall_s` is surfaced explicitly via `budget_soft_overrun_s` and amber UI warnings.

---

## Quick Start & CLI (`aa`)

Run directly from the repository root (`python3 -m advanced_analysis.cli ...`) or install in editable mode (`pip install -e . --no-build-isolation`) to use the `aa` entrypoint:

```bash
# Check OS environment, available tools, and backend connectivity
python3 -m advanced_analysis.cli doctor

# Probe an OpenAI-compatible inference server (Jan default: http://127.0.0.1:1337/v1)
python3 -m advanced_analysis.cli probe --url http://127.0.0.1:1337/v1

# Run the offline unit test suite (pure stdlib)
python3 -m unittest discover -s tests -v
```

### Running & Resuming Tasks

```bash
# Tier 1 default (stealth output + optional 1-line Boundary statement)
python3 -m advanced_analysis.cli run "Fix calc.py and run unittest" --root .

# Include a structured Engine Receipt with per-node metrics and Confidence rating
python3 -m advanced_analysis.cli run "Fix calc.py" --root . --receipt

# Non-interactive CI/script mode (returns exit code 75 on HITL pause)
python3 -m advanced_analysis.cli run "Check app.py" --root . --non-interactive

# Inspect recent runs / unresolved pauses and resume cleanly
python3 -m advanced_analysis.cli status --root .
python3 -m advanced_analysis.cli resume "$(python3 -m advanced_analysis.cli status --root . --last-pause --id-only)" --root . --approve

# Tier 2 / Heavy mode (requires Qwen3.5-9B+ loaded or dedicated --tier2-url)
python3 -m advanced_analysis.cli run "Design streaming CSV aggregator agg.py" --root . --heavy --tier 2 --receipt

# List or revert audited file mutations
python3 -m advanced_analysis.cli undo --root . --list
python3 -m advanced_analysis.cli undo --root .
```

---

## Local HTTP/SSE Daemon & Offline Web UI (`aa serve`)

Start the stdlib `ThreadingHTTPServer` control plane and single-file Web UI ([advanced_analysis/web/index.html](advanced_analysis/web/index.html)):

```bash
python3 -m advanced_analysis.cli serve --workspace . --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/` and paste the one-time Bearer token printed to `stderr` (or configured via `AA_API_TOKEN`).

---

## MCP Server Integration (`aa mcp`)

Start a pure-stdlib stdio MCP (`JSON-RPC 2.0` NDJSON) server pinned to a fixed workspace directory:

```bash
python3 -m advanced_analysis.cli mcp --workspace /path/to/repo
```

Example MCP client configuration (Antigravity / Claude Code):

```json
{
  "mcpServers": {
    "advanced-analysis": {
      "command": "python3",
      "args": [
        "-m",
        "advanced_analysis.cli",
        "mcp",
        "--workspace",
        "/path/to/your/repo"
      ]
    }
  }
}
```

* **Exposed tools:** `aa_run`, `aa_status`, `aa_resume`, `aa_diagnostics`, and `aa_undo`. `aa_run` and `aa_resume` start asynchronously and return `run_id`; poll `aa_status` or abort in-flight work via `notifications/cancelled` (producing a resumable checkpoint).
* **Single-daemon lockfile:** `aa serve` and `aa mcp` acquire `<workspace>/.aa_state/.daemon_lock` (`<pid>:<kind>`). Stale locks from exited processes are recovered automatically; concurrent live daemons on the same workspace are rejected unless `AA_ALLOW_MULTI_DAEMON=1` is set.
* **Out-of-band shell approval policy:** `aa_resume` refuses `shell_approval` pauses (even when `approve=true`) so an untrusted MCP caller can never self-approve arbitrary shell commands. Approve those manually in a local terminal (`aa resume <pause_id> --approve`) or via the `aa serve` Web UI.

### Security Perimeter

* **Loopback-Locked by Default:** binds strictly to `127.0.0.1:8765` unless `--host` is explicitly overridden. Fixed `workspace_root` is bound at startup and rejected (`403`) if passed in any HTTP request body.
* **DNS Rebinding & Origin Protection:** validates `Host` against loopback hosts (`403` on mismatch) and checks `Origin` against loopback origins plus explicit `--allow-origin <url>` flags (for connecting static web frontends such as GitHub Pages).
* **Bearer Token Discipline:** required on all `/api/*` routes (`Authorization: Bearer <token>`), forbidden in URL query strings (`401`), stored in browser `sessionStorage` only (zero `localStorage`, zero cookies), and cleared automatically on any `401`.
* **Strict CSP & XSS-Safe DOM:** every `GET /` response generates a unique cryptographic nonce (`default-src 'none'; script-src 'nonce-<n>'; style-src 'nonce-<n>'; connect-src 'self' ...; base-uri 'none'; frame-ancestors 'none'`). All model/tool outputs render via `textContent` and DOM nodes (zero `innerHTML` sinks).
* **Operational Guardrails:** single-run default concurrency (`AA_MAX_CONCURRENT_RUNS=1`, `429 run_in_progress`), cooperative + in-flight socket cancellation (`CancelToken` closes active HTTP/LLM connections immediately, persists `PauseRequest(kind="cancelled")`, and emits `{event: "abort", resumable: true, checkpoint_id}`), orthogonal terminal fields (`run_status`, `verification_status`, `budget_soft_overrun_s`, `defects`, `skipped_nodes`), `Last-Event-ID` SSE replay buffer (200 events + 15s keepalive heartbeats), workspace-jailed `/api/undo` (`403` on path escape), and `SIGINT`/`SIGTERM` graceful shutdown.

### HTTP / SSE Endpoints

| Endpoint | Auth | Purpose |
| :--- | :---: | :--- |
| `GET /` | Public | Serves `web/index.html` with per-response CSP nonce |
| `GET /api/health` | Bearer | Reports `tier1`, `tier2` availability/reason, pending `pauses`, `active_run_id`, `version` |
| `POST /api/run` | Bearer | Starts a background council run (`202`), or returns `429` if busy |
| `GET /api/stream/<run_id>` | Bearer | Streams `progress`, `pause`, `abort`, `done`, `shutdown` SSE events + `Last-Event-ID` replay |
| `POST /api/cancel/<run_id>` | Bearer | Aborts active LLM socket immediately, saves resumable checkpoint, and closes SSE cleanly |
| `POST /api/resume/<pause_id>` | Bearer | Resumes a `circuit_breaker` (`answer`), `shell_approval` (`approve` or opt-in `approve_for_run`), or `cancelled` checkpoint |
| `GET /api/status` | Bearer | Returns recent runs, pending pauses, `/undo` transactions, and optional `receipt`/`stealth` |
| `POST /api/undo` | Bearer | Reverts audited workspace transaction (`403` on any escaped path) |

---

## Platform Support & Verified Model Tiering

* **Tier 1 (`Jan-v3.5-4B` — Validated `v0.6.0` Capability Envelope on Local 4 GB VRAM):**
  * **Verified end-to-end on local `NVIDIA GeForce GTX 1650 Max-Q (4 GB)`:** pure advisory (single-shot `reviewed_only`, zero tool calls, `3` total LLM calls), single-file bugfixes + `unittest` passes, **multi-pause sequential Web UI `shell_approval` resumes** (`2` consecutive approvals with zero `mappingproxy` serialization errors → `checks_passed`), MCP out-of-band `shell_approval` refusal (`mcp_shell_approval_forbidden` with `--root` CLI hint), single-daemon `.aa_state/.daemon_lock` + stale-PID recovery, workspace-jailed `/undo`, strict CSP + live DOM XSS escaping, and honest fail-closed `unverified` reporting.
  * **Verification Honesty (`reviewed_only`):** `reviewed_only` verifies syntax and file mutations, not prose facts. `4B` advisory answers require human fact-checking; `passed=True` does not imply factual correctness on `reviewed_only` runs.
  * **Known 4B envelope limits:** coordinated multi-file edits hit a local 4B reasoning/turn ceiling and fail honestly as `verification_status="unverified"` listing any untouched target or skipped test execution (`"Syntax checked only; workspace test suite was not executed"`). Confirmed in `v0.6.0` across 5 checks (`2/2` `Task 1b` unverified, `2/2` `Task 4b` partial naming `test_service.py`, `1/1` 2-pause Web UI `Task 3` `checks_passed`), and in the **`v0.7.0-rc1` 10-task live gate**: **98/98** offline unit tests green (`0` skips on Linux), **`0 / 10` false `checks_passed`**, **2/10 live gate passes** (`D1-T2` `log_stats.py` 3/3 external tests on `Jan-v3.5-4B` in `128.93s`; `D2-T4` `kv_store.py` 2-file edit + `aa resume --approve --tier 1` on `Qwen3.5-9B --heavy --tier 1` in `754.03s`, passing external tests). Remaining 8/10 `Jan-v3.5-4B` runs failed honestly (`unverified`): `D1-T3a` timeout cleanly disclosed untouched `test_kv_store.py`, `D2-T2` passed CLI flags before timing out on unit tests, `D2-T3`/`D3-T2`/`Unseen-2` had `BlindInspector` catch test failures, `Unseen-1` hit `cli_rc_1`, and `D1-T1`/`Unseen-3` hit `budget_exceeded`.
* **`v0.7.0-rc1` Harness Upgrades (Pure Stdlib):** Safe multi-line `L<num>:` prefix stripping + immediate `ast.parse()` Python syntax feedback in `write_file`/`line_edit`; `search_files`/`read_file` scoping on small (`<= 25` files) and empty workspaces; streaming SSE idle-timeout (`120s` per-chunk after TTFT) + fail-closed `LLMTimeoutError` persistence; `--heavy` Tier 1 wall (`900s`) and socket (`420s`) scaling; zero-LLM post-approval `aa resume --approve` past `max_wall_s` with conditional grace `BlindInspector` on exit `0`; unambiguous `aa resume --tier`; and explicit `"Reviewed only (not fact-checked)"` UI labeling.
* **Context Window Sizing (`--ctx-size`):** Observed single-turn peak KV usage at `--ctx-size 4096` was **`2,085 / 4,096` (`50.9%`, `0` truncations)** across **70** `Jan-v3.5-4B` requests in the `v0.6.0-rc1` gate and **`1,682 / 4,096` (`41.1%`, `0` truncations)** across **8** `Qwen3.5-9B` requests. Because those measurements come from small test workspaces, keep `CTX_SIZE` configurable in [serve_jan.sh](scripts/serve_jan.sh) and [serve_termux.sh](scripts/serve_termux.sh).
* **Tier 2 (`--heavy` `Qwen3.5-9B` or Dedicated Tier 2 Backend):** `Jan-v3.5-4B` scored **0/4** recall on Table B silent frame-flip probes and is locked out of Tier 2 on default 4B configs (never hot-swaps models mid-request on single-slot 4 GB servers). On `Qwen3.5-9B`, Tier 2 achieved **2/2** valid `frame_flip_correct` + non-fallback `boundary_statement` outputs on concrete conflicting prompts, including a streaming CSV aggregator passing independent `tracemalloc` verification (`1.066 MB` peak < `5 MB` cap, `max_diff=0.0` on a 200k-row synthetic CSV). **Live local latency & quality caveats:** `FrameAuditor` is safe and cooperatively cancellable (`815ms` → resumable checkpoint, `unverified`), **but exceeds interactive latency on local 4 GB VRAM** (`409.88s` for 2 calls) — route Tier 2 to a fast or cloud `--tier2-url` endpoint for real interactive use. Soft-adjective prompts (such as `"more readable"`) also do not yet reliably trigger `flip_detected=true` locally.
* **OS / CI Support (`Linux` & `macOS` CI vs. `Windows` Experimental):** Unit tests run via GitHub Actions on `ubuntu-latest` and `macos-latest` (Python `3.11` and `3.12`). **Windows is experimental**, as process-group isolation and shell execution rely on POSIX `killpg`/`sh`.
* **Android (`edge_android` / Termux `v0.6.2` Verified):** Verified on-device (`Android 16` `aarch64`, `Termux` `googleplay.2026.10.09`, `Python 3.13.13`, `llama-cpp` `b9590`): **91/91** unit tests pass (`2` optional `node`/`ffmpeg` skips), `doctor --profile edge_android` and `aa serve --profile edge_android` pass (`401` unauth / `200` Bearer `/api/health`), and `Jan-v3.5-4B` `Q4_K_M` runs via [serve_termux.sh](scripts/serve_termux.sh) (`8080`, `--jinja`) at **~7.0 tok/s prompt eval / ~2.2–2.4 tok/s generation** on mobile CPU (`70.64s` single-shot advisory completion; multi-turn coding edits can hit the `600s` `Builder` timeout on-device CPU). Includes SELinux `PermissionError` path guards, `O_CREAT | O_EXCL` lockfile fallback when `os.link` is unavailable, scoped `$PREFIX/lib/libtermux-exec*.so` preservation in `scrub_env()`, atomic `AuditStore` manifest writes/reads, and atomic `RunSession` status/outcome snapshots.
* **Loopback Proxy Handling:** `open_url_loopback_safe` automatically bypasses container/host `HTTP_PROXY` / `HTTPS_PROXY` environment variables on loopback endpoints (`127.0.0.1`, `localhost`, `::1`).
* **`v0.8.0-rc3` Verification & Approval Guardrails (Pure Stdlib):**
  * **Opt-In Run-Scoped Test Approvals (`--approve-for-run`):** Single-use approval (`--approve`) remains the default so modified workspace files are never silently re-executed. An explicit `"Approve for this run"` choice (`aa resume --approve-for-run`, interactive CLI `[r] this run`, Web UI button with edited-code warning) reuses approval strictly within the same `run_id`, exact normalized command string + normalized CWD, non-root recognized test runners (`unittest`, `pytest`, `npm/pnpm/yarn test`, `cargo test`, `go test`) up to a hard cap of `5` uses per run, stays forbidden over MCP (`mcp_shell_approval_forbidden`), and logs `approval_scope="run"` in `.aa_state/audit.jsonl` and engine receipts.
  * **Honest Agent-Authored Test Provenance (`self_tests_passed`):** When passing `run_shell` checks executed only tests created or edited during the current run (no untouched pre-existing test suite verified, e.g. `Unseen-2`), the engine emits `verification_status="self_tests_passed"` with an explicit verification note instead of `checks_passed`.
  * **Latest Raw 10-Task Live Gate Snapshots (strictly per commit; separate from the pre-registered release bar in [docs/V08_GATE_PREREG.md](docs/V08_GATE_PREREG.md)):**
    * `Jan-v3.5-4B` (`bdf1cf5`, with `D2-T4` on `Qwen3.5-9B --heavy`): **2/10** full passes (`D1-T2`, `D3-T2`), `0` crashes, `0` timeouts, **`1` `false_checks_passed`** (`Unseen-2` passed agent-authored test only before `self_tests_passed` was added in `v0.8.0-rc3`).
    * `v0.8.0-rc2` (`03c7018`): `Jan-v3.5-4B` `D1-T1` standalone **`PASS`** (`reviewed_only`, `113.73s`, `no_breaker=True`); `Qwen3.5-9B --heavy` **4/10** full passes (`D1-T2`, `D1-T3a`, `Unseen-1`, `Unseen-3`), **2/10** paused at `max_resumes=4` (`D2-T3`, `D3-T2`; `ext_ok=True` externally, `unverified` in engine prior to `--approve-for-run`), **2/10** timeouts (`D2-T2`, `Unseen-2`), **2/10** completed `unverified` (`D1-T1`, `D2-T4`), `0` crashes, `0` false `checks_passed`.
    * `v0.8.0-rc3` (`823530f`, targeted `--approve-for-run` on `Qwen3.5-9B --heavy`): `D3-T2` **`PASS`** (`checks_passed`, `ext_ok=True`, `104.16s`, `1` resume, `2/5` uses); `D2-T3` **`TIMEOUT`** (`unverified`, `ext_ok=False`, `953.57s`, `1` resume, `4/5` uses).
* **Pure-Stdlib AST / Personalized PageRank Repo Map (`v0.9.0-rc1`):** `ScoutNode` builds a query-personalized, import-and-symbol dependency map ([repo_map.py](advanced_analysis/tools/repo_map.py)) using Python `ast` (with `@dataclass` field extraction, shortest unique trailing dependency labels, and lightweight JS/TS/Go/Rust fallback) and damped Personalized PageRank (`max_chars=900` for small 4B models, `1800` for `--heavy`/Tier 2; skipped on empty, single-file, and pure advisory tasks). Injected into `BuilderNode` and `RefinerNode` with zero extra LLM calls or tool-schema bloat while keeping `BlindInspectorNode` isolated; probed files render as concise `[read] -> deps` headers and public symbols are prioritized over private `_` helpers. **Validation status:** passed unit tests (`118/118`, CI green on Ubuntu/macOS) and showed no regressions on 2-file smoke checks (`40b86c1`, `repo_map_chars=174`, `0` false `checks_passed`: `D1-T3a` on `Jan-v3.5-4B` `budget_exceeded`/`unverified` in `282.37s`; `D2-T4` on `Qwen3.5-9B --heavy` `completed`/`unverified` in `712.7s`, `ext_rc=0 own_ok=False`). **Multi-file ranking accuracy remains unbenchmarked live** (those smoke tasks contain only `kv_store.py` and `test_kv_store.py`).
* **`v0.9.0-rc2` (`ParseCache`, Prompt Discipline, Opt-In ReasoningBank & `python_cmd` Hint):** Adds thread-safe mtime+size `ParseCache` in [repo_map.py](advanced_analysis/tools/repo_map.py), minimal-complete-change / outside-the-diff review prompts in [council.py](advanced_analysis/reasoner/council.py) and [messages.py](advanced_analysis/core/messages.py), opt-in (`--memory`, default OFF) pure-stdlib SQLite FTS5 + TF-IDF ReasoningBank in [memory.py](advanced_analysis/memory.py) (structured-only `DISTILL`, `<untrusted_memory_data>` XML escaping, `checks_passed`-only routing & retrieval, symlink-safe `transfer_from`, read-only MCP `aa_memory_search|stats|route`), and resolved `python_cmd` hint + persisted `memory` trace summary (`fc1d141`). **Validation status (not a stable release; `v0.9.0` requires a new pre-registered bar on fresh tasks):** full 4B/9B gates were **not** re-run. `Jan-v3.5-4B` spot checks (`fc1d141`, memory OFF): `D1-T1` **`PASS`** (`reviewed_only`, `195.95s`, `3` calls, `no_breaker=True`); `Unseen-2` `budget_exceeded`/`unverified` (`315.54s`, `0` false `checks_passed`, `ext_rc=1 own_ok=False`; `self_tests_passed` path was not triggered live in this run). Separate live `--memory` check (`243e857`, `Qwen3.5-9B --heavy`, scratch workspace): 2/2 `checks_passed` (`math_utils.py` `533.9s`, `stats_utils.py` `287.6s`, `POISON_MARKER` stripped from `memory.db`, `BlindInspector` isolated, `JUDGE` updated `c=0.78 -> 0.7976`). On-device Termux `FTS5` check remains pending.
* **Current Scope Boundaries:** `advanced_analysis` keeps pure Python stdlib (`dependencies = []`) and intentionally does **not** include live LSP symbol resolution (static AST + linters only), kernel Landlock/Seatbelt sandboxing (`ShellGuard` + optional `bwrap` only), or an outbound MCP client (inbound `aa mcp` server only).

---

## Repository Layout

* [advanced_analysis/](advanced_analysis/) — Pure-stdlib framework (`config`, `core`, `llm`, `tools`, `safety`, `reasoner`, `server`, `cli`, `web/index.html`).
* [.agents/skills/advanced-analysis/](.agents/skills/advanced-analysis/) — Installable v7.0 orchestration skill (`SKILL.md`) and trace references.
* [scripts/](scripts/) — Local `llama-server` / Termux launch helpers (`serve_jan.sh`, `serve_termux.sh`) and verification harnesses.
* [tests/](tests/) — Offline unit & regression suites (`python3 -m unittest discover -s tests -v`) + `tests/fixtures/` captures.
* [examples/](examples/) — Reference deliverables (including `neutron_capture_microdosimetry.html`).
* [archive/](archive/) — Earlier v0.1 / v6.0 drafts kept for architectural reference.
