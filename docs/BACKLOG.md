# Engineering Backlog & Saved Repo Registry

## Standing Stop Rule

Stop when the assigned task completes and its tests pass. **Do not `git push`, `git tag`, clone repos, port features, or start exploratory work without explicit user approval.** Record ideas in `docs/BACKLOG.md` and mention them in the report instead of implementing them.

## External Model Advice Rule (`freellmapi.service`)

Always seek second-opinion advice from the shortlisted `freellmapi.service` models on non-trivial design/security/review decisions — **never take their output at face value**. Independently verify every claim against the codebase, tests, and host reality; local evidence-backed judgment always wins. (See [.agents/rules/external-model-advice.md](../.agents/rules/external-model-advice.md).)

- **Shortlist (query 1–2 sequentially; never fan out in parallel to avoid `429`):**
  - Fast check: `llama-3.3-70b` (`Meta-Llama-3_3-70B-Instruct`, `~390ms`)
  - Deep reasoning: `qwen3.5-397b` (`Qwen3.5-397B-A17B`, `~1.6s`, `max_tokens >= 700`)
  - Backup code/security: `deepseek-v4.1-flash-1017`, `gpt-oss-120b`
  - Skip for routine calls: `nemotron-3-ultra-550b` (`400 DEGRADED`), `auto`/`fusion` (`>55s`), `glm-5.3-flash`/`minimax-m3.1-flash` (`>40s`), `llama-3.3-70b-fp8-fast`/`qwen3-coder`/`qwen3-235b-a22b-instruct-2507` (`503`).

---

## Current Baseline Status (Strictly Per Commit)

Never combine results across commits into a single blended score:

- **`v0.7.0-rc1` (`e7aa4c4`):** `2/10` (`D1-T2`, `D2-T4`), `0/10` false `checks_passed`, `1` crash (`Unseen-1` `cli_rc_1`).
- **`bdf1cf5` (`Jan-v3.5-4B`, `D2-T4` on `9B`):** `2/10` (`D1-T2`, `D3-T2`), `1` false pass (`Unseen-2`, pre-`self_tests_passed`).
- **`v0.8.0-rc2` (`03c7018`):** `D1-T1` passed standalone on `Jan-v3.5-4B` (`113.73s`, `reviewed_only`, `no_breaker=True`); `Qwen3.5-9B --heavy` `4/10` (`D1-T2`, `D1-T3a`, `Unseen-1`, `Unseen-3`), `0` false passes.
- **`v0.8.0-rc3` (`823530f`, targeted `--approve-for-run` on `9B`):** `D3-T2` `PASS` (`104.16s`), `D2-T3` `TIMEOUT` (`953.57s`).
- **`v0.9.0-rc1` / `a812d1c` (`repo_map`):** `119/119` offline tests on `main`; 2-file live smoke `0/2` (`D1-T3a`, `D2-T4`); unmeasured on a full 4B gate.
- **`v0.9.0-rc2` (`fc1d141`, repo map + `ParseCache` + `ponytail` prompts + hardened opt-in memory + `python_cmd` hint):** `133/133` offline tests on `main`. Full 4B/9B gates were **not** re-run. Spot checks (memory OFF, `Jan-v3.5-4B`): `D1-T1` `PASS` (`195.95s`, `reviewed_only`, `3` calls, `no_breaker=True`); `Unseen-2` `budget_exceeded`/`unverified` (`315.54s`, `0` false `checks_passed`, `ext_rc=1 own_ok=False` — note `self_tests_passed` path itself was not triggered live in this run). Separate live `--memory` smoke on `Qwen3.5-9B` (`243e857`, scratch workspace): 2/2 `checks_passed` (`math_utils.py` `533.9s`, `stats_utils.py` `287.6s`, `POISON_MARKER` stripped, `BlindInspector` isolated, `JUDGE` updated `c=0.78 -> 0.7976`).

---

## Quarantined Experiment Branch: `experiment/memory-prompts` (`98d1250`, local only)

All 8 hardening fixes were completed on `98d1250` and stage-landed locally onto `main` in 3 separate revertible commits (not pushed; `experiment/memory-prompts` kept intact as archive):

- [x] Make memory opt-in / default-OFF (`--memory` / `AA_MEMORY=1`; gates always run with memory off).
- [x] Drop `aa_memory_store` from MCP (keep MCP memory strictly read-only: `aa_memory_search`, `aa_memory_stats`, `aa_memory_route`, matching `mcp_shell_approval_forbidden`).
- [x] Eliminate self-poisoning structurally: `DISTILL` stores structured metadata only (category, tier, model, normalized filenames, recognized test runner, deterministic defect codes) — no raw `task_text` or raw `defects[0]` free text.
- [x] Fence injected hints inside `<untrusted_memory_data>` with `html.escape` XML escaping and control-char stripping.
- [x] Enforce `checks_passed`-only trust-tier gating in BOTH `recommend_route` (`verified_passes >= min_samples` and `pass_rate > 0.0`) AND `retrieve_context` (`evidence_level == "verified"`).
- [x] Enforce `evidence_level == "verified"` and reject symlinked `memory.db` in `transfer_from`.
- [x] Renormalize hybrid search weights (`0.80 * sem + 0.20 * trust`) when SQLite FTS5 is unavailable + unit test.
- [x] Guard `_PARSE_CACHE` with `threading.Lock` in `advanced_analysis/tools/repo_map.py`.
- [x] **Staged landing order onto `main` (completed locally, revertible per commit):**
  1. Thread-safe `ParseCache` (`a59fa8f`, `repo_map.py` + `test_step9_repo_map.py`).
  2. `ponytail` prompt/review edits (`0eccd5b`, `core/messages.py`, `reasoner/council.py`).
  3. Hardened `memory.py` + opt-in CLI + read-only MCP (`HEAD`, committed after this note).

---

## Saved Repository Registry (14 Repos)

Keep `advanced-analysis` pure Python stdlib (`dependencies = []`). Revisit each parked/watched repo only when the unlock condition is met.

### High Priority / Active Ideas
| Repository | License | Status | Useful Features & Unlock Condition |
| :--- | :--- | :--- | :--- |
| [ruvnet/ruflo](https://github.com/ruvnet/ruflo.git) | `MIT` | **Ported (hardened on `experiment/memory-prompts`)** | Pure-stdlib ReasoningBank (`RETRIEVE -> JUDGE -> DISTILL -> CONSOLIDATE`), hybrid SQLite FTS5 + subword/char-3gram TF-IDF, secret redaction, outcome-backed routing, read-only transfer. **Later:** parallel git-worktree swarms only when using multi-slot/cloud endpoints (`max_concurrent_llm > 1`). **Skip:** `@ruvector/*` Node/WASM, MicroLoRA, HNSW, 314-tool plugin marketplace, phone relay, multi-machine federation. |
| [DietrichGebert/ponytail](https://github.com/DietrichGebert/ponytail.git) | `MIT` | **Ported (on `experiment/memory-prompts`)** | Minimal-complete-change ladder (reuse → stdlib → minimum code; never cut validation/security/data-loss guards), grep callers before editing, root-cause-once, small check for non-trivial logic, outside-the-diff review. |
| [JustVugg/colibri](https://github.com/JustVugg/colibri.git) | `Apache-2.0` | **Probed read-only (`~/colibri`, 84M kept on `/`)** | Pure-C MoE/GGUF engine (`bonsai-27b`, `inkling2-mini-iq2`, `qwen3-coder-q3`). CPU-only estimates (`bonsai-27b` ~2.3 tok/s, `inkling2-mini-iq2` ~5.7 tok/s) were slower than local `Qwen3.5-9B` (~9.4 tok/s). **Unlock:** install CUDA toolkit (`nvcc`) or Vulkan dev headers, re-run `./start-here.sh --list`, and download onto `/` (never `/mnt/adi`) only if GPU speeds beat `~9.4 tok/s`. |

### Medium / Watch List
| Repository | License | Status | Notes |
| :--- | :--- | :--- | :--- |
| [CodebuffAI/freebuff](https://github.com/CodebuffAI/freebuff.git) | `Apache-2.0` | **Compared (`ParseCache` kept on branch)** | Kept bounded mtime+size `ParseCache` (`~9x` faster `eval_repo_map.py`: `4521ms → ~496ms`, `~112–135ms` warm). Rejected `sym_rev` (tied), `ext_call_log` (regressed MRR/Hit@1), and `hub_damp` (regressed R@5). Do not use hosted CLI on private repos (ad-funded cloud). |
| [magnitudedev/magnitude](https://github.com/magnitudedev/magnitude.git) | `Apache-2.0` | **Watch list** | Rust GPU/RAM/SSD streaming engine. Benchmark only after `colibri` GPU check; do not double-download large weights (`50G` free on `/`). |
| [ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant.git) | `MIT` | **Watch list** | Trellis quantization compiler. Watch for `<3.5 GB` CUDA Qwen3.5 checkpoints. |

### Low / Skip
| Repository | License | Status | Reason |
| :--- | :--- | :--- | :--- |
| [multica-ai/andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills.git) | None | Concept only | No license (do not copy text); principles largely covered by MIT `ponytail`. |
| [NVIDIA-NeMo/Nemotron](https://github.com/NVIDIA-NeMo/Nemotron.git) | `Apache-2.0` | Skip locally | 30B–550B models exceed 4 GiB VRAM natively (usable only via remote API / MoE streaming). |
| [mankidev/antialgorithm](https://github.com/mankidev/antialgorithm.git) | `MIT` | Separate use only | Creative ideation skill; not for coding/bugfix harness. |
| [notedit/happy-skills](https://github.com/notedit/happy-skills.git) | `MIT` | Skip | Overlaps existing skills. |
| [ComposioHQ/awesome-claude-skills](https://github.com/ComposioHQ/awesome-claude-skills.git) | Missing / inconsistent | Skip | Pushes external SaaS MCP auth; unclear license metadata. |
| [VAST-AI-Research/UniRig](https://github.com/VAST-AI-Research/UniRig.git) | `MIT` | Skip | Unrelated 3D auto-rigging. |
| [zhojyu/nedo](https://github.com/zhojyu/nedo) | `Apache-2.0` | Skip | Unrelated cloth/physics solver (RTX 4090 / CUDA 12). |
| [usebondery/bondery](https://github.com/usebondery/bondery.git) | `AGPL-3.0` | Skip | Unrelated TypeScript CRM + AGPL-3.0. |

---

## `freellmapi.service` Operational Notes (Dec 21, 2026)

- Local OpenAI-compatible router active at `http://127.0.0.1:3001/v1` (354 routed models, free third-party providers).
- **Privacy rule:** never send secrets, API keys, or private repo code through free third-party endpoints. Use strictly for public/open-source design review or non-sensitive tests.
- **Observed health during Dec 21 review:** `DeepSeek-V4.1-Flash-1017` and `gpt-oss-120b` responded cleanly (caught XML delimiter breakout escaping and `transfer_from` symlink/verified-only gating). `nemotron-3-ultra-550b` returned `400 DEGRADED` on NVIDIA & Kilo; `glm-5.3-flash`, `minimax-m3.1-flash`, `auto`, and `fusion` timed out at `40–55s`. Use `>= 60s` timeouts and response-size caps (`urllib`, stdlib only).

---

## Next Practical Steps (Before Touching More Repos)

- Run **5 real tasks** through `aa serve` on `main` (or return to FrameForge on tablet) so future engineering choices come from real friction, not READMEs.
- Keep Termux Python `sqlite3` / `FTS5` verification on the list when next running on-device tests (CI covers Linux/macOS Python 3.11–3.12 only).
