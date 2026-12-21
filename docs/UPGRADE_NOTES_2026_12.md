# Upgrade Notes — December 2026

Durable record of the 13-repo survey (recovered from session `8c5c881f-5f9a-4849-8e57-76af53977405`), empirical hardware probes, `freebuff` comparison, and the pure-stdlib `ruvnet/ruflo` ReasoningBank integration.

## 1. Host Reality Check (Dec 21, 2026)

- **RAM:** `15Gi` total (`6.6Gi` available during check, `19Gi` swap)
- **GPU:** `GTX 1650 Max-Q`, `4096 MiB` VRAM (`3704 MiB` free)
- **Disk:** `/` has `50G` free (`78%` used); `/mnt/adi` has `26G` free (`98%` used — avoid storing large model weights here)
- **GPU Build Tools Present:** `g++`, `pkg-config` (`nvcc` and `vulkaninfo` are **not** installed)

## 2. Prompt & Review Loop Upgrade (`ponytail` MIT + Karpathy Principles)

- Ported minimal-complete-change ladder (reuse existing helpers → stdlib → minimum code; never cut validation, data-loss guards, or security), caller-check-before-edit, root-cause-once, small-check requirement, and assumption surfacing into `BuilderNode` and `RefinerNode` (`advanced_analysis/reasoner/council.py`).
- Upgraded `BlindInspectorNode` (`council.py`) and `build_fresh_inspector_messages` (`advanced_analysis/core/messages.py`) to check affected callers *outside* the diff, trust boundaries, edge cases, and missing checks, and state concrete problem + impact + minimal fix per defect.

## 3. `JustVugg/colibri` Read-Only Hardware Probe

Shallow-cloned to `~/colibri` (`84M`, zero model downloads, zero system packages installed). Output of `python3 ~/colibri/c/coli setup --list --all`:

| Model | Download | Predicted Speed | Fit Note |
| :--- | ---: | :--- | :--- |
| `inkling2-mini-iq2` *(default rec)* | 9 GB | `~5.7 tok/s CPU` | Every weight in RAM (9 of 13 GB) |
| `bonsai-4b` | 1 GB | `~14.5 tok/s CPU` | Every weight in RAM (1 of 13 GB) |
| `bonsai-9b` | 3 GB | `~7.7 tok/s CPU` | Every weight in RAM (3 of 13 GB) |
| `qwen38-27b-iq2` | 9 GB | `~5.1 tok/s CPU` | Every weight in RAM (9 of 13 GB) |
| `qwen3-coder-q3` | 14 GB | `~6.09 tok/s CPU` | Dense + 12 GB experts in RAM, rest disk |
| `bonsai-27b` | 8 GB | `~2.3 tok/s CPU` | Every weight in RAM (8 of 13 GB) |

**Verdict:** Because neither `nvcc` nor `vulkaninfo` is installed, colibri's estimator only modeled CPU speeds, where `bonsai-27b` (`~2.3 tok/s`) and `inkling2-mini-iq2` (`~5.7 tok/s`) are slower than local `Qwen3.5-9B` (`~9.4 tok/s`). Install Vulkan dev headers or CUDA toolkit before downloading an 8–14 GB model if you want to test GPU-accelerated colibri.

## 4. `CodebuffAI/freebuff` `packages/code-map/` Comparison

- `freebuff` uses WASM `web-tree-sitter` across 10 languages with per-file `ParseCache`, `tokenCallers`, and `1 + log(1 + externalCalls)` boosting.
- `advanced_analysis/tools/repo_map.py` uses richer pure-stdlib Python `ast` (signatures, return types, dataclass fields, decorators, relative imports) with zero Node/WASM dependencies.
- **Kept:** Bounded in-process mtime+size `ParseCache` (`MAX_PARSE_CACHE_ENTRIES = 1024`, `clear_parse_cache()`), cutting the 12-query `scripts/eval_repo_map.py` runtime from **`4521.2ms` → `495.8ms`** (`~9x` faster; `~112–135ms` warm).
- **Rejected (empirical):** On the 12-query benchmark, adding symbol-ref reverse edges tied baseline (`R@5=0.812, MRR=0.958, Hit@1=0.917`), `ext_call_log` regressed `MRR` (`0.958 → 0.917`) and `Hit@1` (`0.917 → 0.833`), and `hub_damp` regressed `R@5` (`0.812 → 0.771`).

## 5. `ruvnet/ruflo` ReasoningBank Integration (Pure Stdlib)

Ported the core cross-session intelligence layer into `advanced_analysis/memory.py` (`<workspace>/.aa_state/memory.db`, SQLite WAL + FTS5 BM25 + subword/char-3gram TF-IDF cosine hybrid search, zero external dependencies):

- **Trust-boundary secret redaction** before any write or cross-project import.
- **4-step self-learning loop (hardened, default OFF):**
  - `RETRIEVE` (`ScoutNode` → `BuilderNode` wrapped in `<untrusted_memory_data>` with `html.escape` XML escaping and control-char stripping, strictly gated to `evidence_level == "verified"` by default, bounded to `500` chars small / `1000` chars heavy; **strictly isolated from `BlindInspectorNode`**). Read-only calls never create `.aa_state/`.
  - `JUDGE` (end of terminal Tier 1/2 runs updates retrieved memory `confidence`, `successes`, and `failures` strictly from `checks_passed` / `unverified` outcomes — `self_tests_passed` never counts as a pass).
  - `DISTILL` (**structured metadata only** — category, tier, model, normalized filenames, recognized test runner, defect codes; **zero raw `task_text` or raw `defects[0]` prose** — writes `verified` patterns on `checks_passed` or 30-day TTL `errors` warnings on `unverified`; skips `self_tests_passed`, paused/aborted runs, and Tier 0 chat).
  - `CONSOLIDATE` (expires TTLs, decays stale untouched entries, prunes repeatedly failing low-confidence entries, deduplicates Jaccard ≥ 0.85, caps rows; auto-runs every 25 trajectories).
- **No-FTS5 fallback:** renormalizes weights to `0.80 * sem + 0.20 * trust` when SQLite lacks FTS5 (tested).
- **Outcome-backed advisory routing** (`recommend_route`): classifies task category and recommends a `(tier, model)` route only once `>= 3` `checks_passed` / recorded trajectories exist (`insufficient_data` otherwise; `self_tests_passed` scores `0.0`).
- **Read-only cross-project transfer** (`transfer_from`): rejects symlinked `memory.db`, imports `evidence_level == "verified"` entries only via SQLite read-only URI, re-redacts secrets, never overwrites higher-confidence local entries.
- **CLI & MCP:** `aa memory store|search|list|delete|stats|route|consolidate|transfer`, **`--memory` opt-in / `AA_MEMORY=1`** (default **OFF**), and **read-only** MCP tools `aa_memory_search`, `aa_memory_stats`, `aa_memory_route` (`aa_memory_store` removed to match `mcp_shell_approval_forbidden`).
- **Thread-safe `ParseCache`:** guarded with `_PARSE_CACHE_LOCK` (`threading.Lock`) in `advanced_analysis/tools/repo_map.py`.

**Intentionally skipped from `ruflo`:** Node/WASM `@ruvector/*` runtimes, MicroLoRA weights, HNSW (SQLite FTS5 + TF-IDF handles small/medium workspaces without ANN overhead), 314-tool plugin marketplace, phone relay, and multi-machine federation. Parallel git-worktree swarms can be added later if multi-slot cloud endpoints are configured (`max_concurrent_llm = 1` on local 4 GiB VRAM).

## 5b. `freellmapi.service` Second-Opinion Review (Dec 21, 2026)

Queried local `freellmapi.service` (`http://127.0.0.1:3001/v1`, 354 routed models; third-party free endpoints — never send secrets/private repos):
- **Succeeded:** `DeepSeek-V4.1-Flash-1017` and `gpt-oss-120b` (caught XML delimiter breakout escaping -> applied `html.escape`, and `transfer_from` symlink/verified-only gating -> applied; `gpt-oss-120b`'s SQL-injection warning was already mitigated by parameterized `?` queries + `_safe_fts_query`).
- **Unavailable / slow during check:** `nemotron-3-ultra-550b` (`400 DEGRADED` on NVIDIA & Kilo), `glm-5.3-flash` & `minimax-m3.1-flash` (`>40s` timeout), `auto` & `fusion` (`>55s` timeout). Use generous timeouts (`>=60s`) + response size caps when routing through `freellmapi`.

## 6. 13-Repo Survey Reference (from Dec 20)

- **High:** `JustVugg/colibri` (probed above), `DietrichGebert/ponytail` (principles ported above).
- **Medium:** `magnitudedev/magnitude`, `CodebuffAI/freebuff` (compared above), `ShinMegamiBoson/lookatmyquant` (watch list).
- **Low / Skip:** `andrej-karpathy-skills` (no license; concepts only), `Nemotron`, `antialgorithm`, `happy-skills`, `awesome-claude-skills`, `UniRig`, `nedo`, `bondery`.
