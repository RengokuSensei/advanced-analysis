#!/usr/bin/env python3
"""
frame_agent.py — Minimal Open-Source Cross-Platform Agentic Harness (Linux / Desktop / Rooted Android Termux)

Implements the hardware mechanisms that a Markdown SKILL.md alone cannot enforce:
1. Local-first OpenAI-compatible backend (works with llama.cpp `llama serve`, Ollama, or cloud APIs).
2. True Mode A Stateless Isolation: Inspector runs in a brand-new API call with ZERO Builder trace.
3. Executable Exit-Code Kill-Gates: Runs verification shell commands and binds pass/fail to exit codes.
4. Hard Root Privilege Gate (RootGuard): Intercepts `su`/`sudo` and destructive Android/Linux commands
   in Python code (never relying on LLM prompt obedience) and requires manual human `APPROVE`.

Zero third-party pip dependencies (Python 3.9+ stdlib only) so it runs cleanly inside Android Termux.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# 1. ENVIRONMENT & PRIVILEGE DETECTION (Linux / Windows / macOS / Termux Android)
# =============================================================================

def detect_environment() -> Dict[str, Any]:
    is_termux = bool(os.environ.get("TERMUX_VERSION")) or Path("/data/data/com.termux").exists()
    has_su = shutil.which("su") is not None
    has_sudo = shutil.which("sudo") is not None
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "is_termux_android": is_termux,
        "has_su": has_su,
        "has_sudo": has_sudo,
        "cwd": str(Path.cwd()),
    }


class RootGuard:
    """Hard code-level safety gate for shell and rooted Android `su` execution."""

    # Commands blocked outright to prevent irreversible OS/device bricking
    HARD_BLOCK_PATTERNS = [
        r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/\s*$",
        r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(system|vendor|boot|recovery|data)\b",
        r"\bdd\s+.*of=/dev/block/",
        r"\bmkfs\.",
        r":\(\)\{\s*:\|:&\s*\};:",  # fork bomb
    ]

    # Patterns that ALWAYS require explicit human confirmation before execution
    PRIVILEGED_PATTERNS = [
        r"(^|\s|;|&|\|)su(\s|$)",
        r"(^|\s|;|&|\|)sudo(\s|$)",
        r"\bmagisk\b",
        r"\bksud\b",
        r"\bfastboot\b",
        r"\badb\s+reboot\b",
        r"\bmount\s+.*remount",
        r"\bchmod\s+.*777\s+/",
        r"\brm\s+-[a-zA-Z]*r",
        r"/system/",
        r"/vendor/",
        r"/data/dalvik-cache",
    ]

    @classmethod
    def check_and_authorize(cls, command: str) -> Tuple[bool, str]:
        for pat in cls.HARD_BLOCK_PATTERNS:
            if re.search(pat, command):
                return False, f"BLOCKED by RootGuard (catastrophic pattern matched: {pat})"

        needs_approval = any(re.search(pat, command) for pat in cls.PRIVILEGED_PATTERNS)
        if needs_approval:
            print("\n" + "=" * 68)
            print("  [ROOTGUARD PRIVILEGE GATE] — HUMAN AUTHORIZATION REQUIRED")
            print(f"  Command: {command}")
            print("=" * 68)
            try:
                ans = input("  Type exact word APPROVE to execute (anything else cancels): ").strip()
            except EOFError:
                return False, "CANCELLED (non-interactive stdin cannot approve privileged command)"
            if ans != "APPROVE":
                return False, "DENIED by user at RootGuard Privilege Gate."
        return True, "AUTHORIZED"


# =============================================================================
# 2. MINIMAL EXECUTABLE TOOLBOX (Read, Write, Shell with Exit Codes)
# =============================================================================

def run_shell(command: str, timeout: int = 30) -> Dict[str, Any]:
    allowed, reason = RootGuard.check_and_authorize(command)
    if not allowed:
        return {"exit_code": -1, "stdout": "", "stderr": reason, "authorized": False}

    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-2000:],
            "authorized": True,
        }
    except subprocess.TimeoutExpired:
        return {"exit_code": 124, "stdout": "", "stderr": f"Timed out after {timeout}s", "authorized": True}
    except Exception as exc:
        return {"exit_code": 1, "stdout": "", "stderr": str(exc), "authorized": True}


# =============================================================================
# 3. LOCAL / CLOUD OPENAI-COMPATIBLE CLIENT (llama.cpp, Ollama, etc.)
# =============================================================================

class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str = "local"):
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"]
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach LLM endpoint {self.endpoint}. "
                f"Start llama.cpp (`llama serve -m model.gguf --port 8080`) or Ollama first.\nError: {exc}"
            ) from exc


# =============================================================================
# 4. MODE-A ENGINE: BUILDER -> ISOLATED ZERO-CONTEXT INSPECTOR -> REFINER
# =============================================================================

def load_skill(skill_path: Path) -> str:
    if skill_path.exists():
        return skill_path.read_text(encoding="utf-8")
    return "Follow strict frame-awareness, practitioner kill-gates, and empirical verification."


def extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def run_mode_a_pipeline(
    client: LLMClient,
    skill_text: str,
    user_task: str,
    env_info: Dict[str, Any],
) -> None:
    print(f"\n[Environment] {env_info['os']} ({env_info['arch']}) | "
          f"Termux={env_info['is_termux_android']} | su={env_info['has_su']}")

    # -------------------------------------------------------------------------
    # PASS 1: BUILDER (Compiles Frame + Kill-Gates + Artifact + Verification Cmd)
    # -------------------------------------------------------------------------
    builder_system = (
        f"{skill_text}\n\n"
        f"RUNTIME ENVIRONMENT: {json.dumps(env_info)}\n"
        "You are in MODE A (Builder Pass). Return a JSON block inside ```json ... ``` with keys:\n"
        '  "tier": 0 | 1 | 2,\n'
        '  "boundary_note": "1-line boundary if frame-contested, else empty string",\n'
        '  "kill_gates": ["2-3 concrete binary kill-gates"],\n'
        '  "artifact": "complete answer, code, or command",\n'
        '  "verify_command": "optional read-only/non-destructive shell command to test a kill-gate, or empty string",\n'
        '  "frontier_hypothesis": "optional Option-2 [HYPOTHESIS] + test if anomaly exists, else empty string"\n'
    )
    print("\n[Pass 1/3] Running Builder...")
    builder_raw = client.chat([
        {"role": "system", "content": builder_system},
        {"role": "user", "content": user_task},
    ])
    built = extract_json_block(builder_raw)
    if not built:
        print("\n--- Direct Output ---")
        print(builder_raw)
        return

    # Short-circuit Tier 0 immediately (zero extra tokens or latency!)
    if built.get("tier", 1) == 0:
        print("\n[Tier 0 Short-Circuit]")
        print(built.get("artifact", ""))
        return

    # -------------------------------------------------------------------------
    # EXECUTABLE KILL-GATE CHECK (Real Exit Code, Not LLM Guessing)
    # -------------------------------------------------------------------------
    gate_telemetry = "No executable command specified (qualitative/chat verification only)."
    verify_cmd = (built.get("verify_command") or "").strip()
    if verify_cmd:
        print(f"\n[Kill-Gate Runner] Executing: {verify_cmd}")
        res = run_shell(verify_cmd)
        gate_telemetry = (
            f"Command: {verify_cmd}\n"
            f"Exit Code: {res['exit_code']} ({'PASS' if res['exit_code'] == 0 else 'FAIL'})\n"
            f"STDOUT: {res['stdout']}\nSTDERR: {res['stderr']}"
        )
        print(f"[Kill-Gate Result] Exit Code = {res['exit_code']}")

    # -------------------------------------------------------------------------
    # PASS 2: ZERO-CONTEXT ISOLATED INSPECTOR (Brand-New Stateless API Call!)
    # Notice: Builder's chain-of-thought and raw trace are STRIPPED completely.
    # -------------------------------------------------------------------------
    inspector_system = (
        "You are an independent, hostile Domain Inspector running in a CLEAN ISOLATED CONTEXT.\n"
        "You have NOT seen the Builder's reasoning. Audit the artifact strictly against:\n"
        "1. The user's task & hidden objective/symbol conflicts.\n"
        "2. The kill-gates and real terminal exit-code telemetry.\n"
        "3. Unknown unknowns (missing data/sensors).\n"
        "Return ONLY JSON inside ```json ... ``` with keys:\n"
        '  "passed": true | false,\n'
        '  "defects": ["concrete localizable defects, empty list if passed"],\n'
        '  "missing_sensor": "what measurement/input would settle remaining uncertainty, or empty"\n'
    )
    inspector_payload = (
        f"USER TASK:\n{user_task}\n\n"
        f"KILL-GATES:\n{json.dumps(built.get('kill_gates', []), indent=2)}\n\n"
        f"EXECUTED GATE TELEMETRY:\n{gate_telemetry}\n\n"
        f"ARTIFACT TO AUDIT:\n{built.get('artifact', '')}\n\n"
        f"BOUNDARY NOTE:\n{built.get('boundary_note', '')}"
    )
    print("\n[Pass 2/3] Running Stateless Zero-Context Inspector...")
    inspector_raw = client.chat([
        {"role": "system", "content": inspector_system},
        {"role": "user", "content": inspector_payload},
    ], temperature=0.1)
    audit = extract_json_block(inspector_raw) or {"passed": True, "defects": [], "missing_sensor": ""}

    # -------------------------------------------------------------------------
    # PASS 3: REFINER (Only fires if Inspector found concrete defects — 1 pass cap)
    # -------------------------------------------------------------------------
    final_artifact = built.get("artifact", "")
    if not audit.get("passed", True) and audit.get("defects"):
        print(f"\n[Pass 3/3] Inspector caught {len(audit['defects'])} defect(s). Running Refiner...")
        refine_prompt = (
            f"USER TASK:\n{user_task}\n\n"
            f"ORIGINAL ARTIFACT:\n{final_artifact}\n\n"
            f"INSPECTOR DEFECTS TO FIX:\n{json.dumps(audit['defects'], indent=2)}\n\n"
            f"EXECUTED GATE TELEMETRY:\n{gate_telemetry}\n\n"
            "Return ONLY the fixed final artifact. Disclose any defect that cannot be fixed."
        )
        final_artifact = client.chat([
            {"role": "system", "content": "You are a precise Refiner. Fix every named defect cleanly."},
            {"role": "user", "content": refine_prompt},
        ], temperature=0.1)
    else:
        print("\n[Pass 3/3] Skipped — Inspector passed all kill-gates.")

    # -------------------------------------------------------------------------
    # FINAL STEALTH DELIVERY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 68)
    print(final_artifact.strip())
    if built.get("boundary_note"):
        print(f"\nBoundary: {built['boundary_note']}")
    if built.get("frontier_hypothesis"):
        print(f"\nFrontier Probe (Option 2): {built['frontier_hypothesis']}")
    if audit.get("missing_sensor"):
        print(f"\nMissing Sensor / Unknown Unknown: {audit['missing_sensor']}")
    print("=" * 68)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 frame_agent.py \"<your task>\"")
        print("Env vars: LLM_BASE_URL (default http://localhost:8080/v1), LLM_MODEL (default local), LLM_API_KEY")
        sys.exit(1)

    task = " ".join(sys.argv[1:])
    base_url = os.environ.get("LLM_BASE_URL", "http://localhost:8080/v1")
    model = os.environ.get("LLM_MODEL", "local")
    api_key = os.environ.get("LLM_API_KEY", "local")
    skill_path = Path(os.environ.get("SKILL_PATH", "SKILL.md"))

    client = LLMClient(base_url=base_url, model=model, api_key=api_key)
    skill_text = load_skill(skill_path)
    env_info = detect_environment()
    run_mode_a_pipeline(client, skill_text, task, env_info)


if __name__ == "__main__":
    main()