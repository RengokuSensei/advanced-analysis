# Core Orchestration Kernel (`advanced_analysis/core`)

## Adapter / Kernel Contract
1. **Thinking vs. Body Ownership:** `<think>...</think>` extraction belongs strictly to `advanced_analysis.llm.adapter`. `core/` nodes **never** parse `<think>` tags from response text. Nodes consume `resp.content` (or structured output from `two_stage_structured_call` / `atwo_stage_structured_call`), and only inspect `resp.reasoning` (alias for `resp.thinking`) when a reasoning-aware node explicitly asks for it.
2. **Async & Socket Safety:** All blocking `urllib.request.urlopen` calls in `OpenAICompatAdapter` run inside `asyncio.to_thread()` via `acomplete()` / `atwo_stage_structured_call()`, with `timeout_s` propagated directly to `urlopen(timeout=...)` so cancelled/timed-out calls close their sockets instead of leaking threads or wedging Jan's inference slot.
3. **LLM Concurrency (`Semaphore`):** `RuntimeContext(max_concurrent_llm=1)` defaults to `1` for local Jan and `edge_android`. At `Semaphore=1`, `run_parallel_branches()` provides **I/O concurrency** (file checks, shell probes, timing) while LLM generation calls serialize cleanly across `runtime.llm_slot()`. Increase `max_concurrent_llm` only for cloud APIs or multi-slot servers.

## Node Lifecycle & Isolation
* `prep(view: ContextView)`: Reads from a zero-copy read-only `ContextView` (`MappingProxyType` / `tuple` for nested dicts/lists; `PermissionError` on denied/unlisted keys). Call `view.materialize()` only when a mutable copy is required.
* `exec(prep_res)`: Side-effect-free on `SharedStore`. Runs under `asyncio.wait_for(..., timeout=timeout_s)` with `max_retries=2` and exponential backoff on transient errors (failing fast on `PermissionError`, `TypeError`, `ValueError`, `KeyError`).
* `post(commit: ScopedCommit, prep_res, exec_res)`: Performs one atomic, JSON-validated `await commit(updates)` into the node's `write_namespace`.
* `InspectorNode`: Enforces dual isolation—`ContextView` blocks `builder_thinking` / `builder_history`, and `build_fresh_inspector_messages()` creates a brand-new `messages=[...]` list from `(requirements, kill_gates, artifact, telemetry)` only.

## Checkpointing & Policy Extensibility
* `SharedStore.state_dict()` and `load_state_dict()` produce pure JSON-serializable checkpoints for Circuit Breaker / `su` pauses and Termux Android resume.
* Every node execution appends a trace record containing: `node`, `t`, `input_hash`, `output_hash`, `latency_ms`, `tokens_in`, `tokens_out`, `error`, `branch_id`, `attempt`.
* `Node.policy` and the `plan` namespace provide clean hooks for Step 4's $\Phi(x|W)$ formulas without modifying `core/`.
