#!/usr/bin/env python3
"""Run aa probe + 1 live two_stage_structured_call against Qwen3.5-9B and save tests/fixtures/jan_smoke.json."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from advanced_analysis.config import BackendConfig
from advanced_analysis.llm import ChatMessage, OpenAICompatAdapter, probe_endpoint


class RecordingAdapter(OpenAICompatAdapter):
    """Captures raw request/response exchanges for fixture regression tests."""

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.exchanges: List[Dict[str, Any]] = []

    def complete(self, messages, *, model=None, temperature=0.2, max_tokens=None, tools=None, response_format=None, enable_thinking=None, timeout_s=None):
        resp = super().complete(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            response_format=response_format,
            enable_thinking=enable_thinking,
            timeout_s=timeout_s,
        )
        self.exchanges.append({
            "request": {
                "model": model or self.config.model,
                "messages": [m.to_openai_dict() for m in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
            },
            "response": resp.raw,
            "parsed_fields": {
                "content": resp.content,
                "thinking": resp.thinking,
                "usage": resp.usage,
            },
        })
        return resp


def wait_for_ready(url: str, timeout_s: int = 90) -> Dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        probe = probe_endpoint(url, timeout=2)
        if probe["ok"]:
            return probe
        time.sleep(1.5)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout_s}s")


def main() -> int:
    base_url = "http://127.0.0.1:1337/v1"
    already_up = probe_endpoint(base_url, timeout=2)["ok"]
    proc = None
    log_file = None

    try:
        if not already_up:
            log_path = ROOT / "tests" / "fixtures" / "jan_server_smoke.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                ["bash", str(ROOT / "scripts" / "serve_jan.sh"), "Qwen3.5-9B"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            print("Waiting for Jan llama-server (Qwen3.5-9B) to load on 127.0.0.1:1337...")
            probe_res = wait_for_ready(base_url, timeout_s=120)
        else:
            probe_res = probe_endpoint(base_url, timeout=3)

        print("PROBE RESULT:", json.dumps(probe_res, indent=2))

        cli_probe = subprocess.run(
            [sys.executable, "-m", "advanced_analysis.cli", "probe", "--url", base_url],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        print("AA PROBE STDOUT:", cli_probe.stdout.strip())

        cfg = BackendConfig(preset="jan", base_url=base_url, model="Qwen3.5-9B", timeout_seconds=180)
        adapter = RecordingAdapter(cfg)

        schema_desc = '{"axis_a": str, "axis_b": str, "selected_strategy": str, "kill_gates": [str]}'
        json_schema = {
            "type": "object",
            "properties": {
                "axis_a": {"type": "string"},
                "axis_b": {"type": "string"},
                "selected_strategy": {"type": "string"},
                "kill_gates": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["axis_a", "axis_b", "selected_strategy", "kill_gates"],
        }
        prompt_msgs = [
            ChatMessage(
                role="system",
                content="You are an analytical systems engineer. Think carefully before answering.",
            ),
            ChatMessage(
                role="user",
                content=(
                    "Task: Parse a 6 GB CSV log file on a laptop with 8 GB RAM. "
                    "Briefly identify the two competing optimization axes, pick the right strategy, "
                    "and list 2 binary kill-gates."
                ),
            ),
        ]

        parsed, reasoning_text, final_resp = adapter.two_stage_structured_call(
            prompt_msgs,
            schema_description=schema_desc,
            json_schema=json_schema,
            temperature=0.2,
            stage_a_max_tokens=768,
            stage_b_max_tokens=384,
            timeout_s=180.0,
        )

        fixture = {
            "probe": probe_res,
            "aa_probe_cli": json.loads(cli_probe.stdout),
            "exchanges": adapter.exchanges,
            "reasoning_text": reasoning_text,
            "parsed_output": parsed,
            "final_model": final_resp.model,
        }
        out_path = ROOT / "tests" / "fixtures" / "jan_smoke.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
        print(f"Saved fixture to {out_path}")
        print("PARSED OUTPUT:", json.dumps(parsed, indent=2))
        return 0 if isinstance(parsed, dict) else 1
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_file is not None:
            log_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
