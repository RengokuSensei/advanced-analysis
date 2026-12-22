# External Model Advice Rule (`freellmapi.service`)

- **Rule:** Seek second-opinion advice from the shortlisted `freellmapi.service` models (`http://127.0.0.1:3001/v1`) on non-trivial architectural, security, or debugging decisions — **never take their output at face value**. Every claim, bug report, or fix suggestion must be independently verified against the actual codebase, tests, and host constraints before acting. Your own evidence-backed judgment takes priority.
- **Privacy & approval:** Only send public or already-pushed code to `freellmapi.service` endpoints — never send secrets, API keys, tokens, proprietary code, or private workspace files. Free third-party endpoints may log prompts; require explicit user approval before sending any prompt outside this machine.
- **Query discipline:** Query **1–2 shortlisted models sequentially** (never fan out 4–5 in parallel, which trips free-tier `429` cooldowns). Use `>= 60s` timeout if calling deep/reasoning models and cap response size.
- **Project shortlist (probed Dec 21, 2026):**
  - Primary fast check: `llama-3.3-70b` (`Meta-Llama-3_3-70B-Instruct`, `~390ms`)
  - Deep reasoning: `qwen3.5-397b` (`Qwen3.5-397B-A17B`, `~1.6s`, set `max_tokens >= 700` for thinking)
  - Backup security/code review: `deepseek-v4.1-flash-1017` or `gpt-oss-120b` (may hit brief `429` cooldowns)
  - Avoid for routine checks: `nemotron-3-ultra-550b` (`400 DEGRADED`), `auto`/`fusion` (`>55s` timeout), `glm-5.3-flash`/`minimax-m3.1-flash` (`>40s` timeout), `llama-3.3-70b-fp8-fast`/`qwen3-coder`/`qwen3-235b-a22b-instruct-2507` (`503`).
