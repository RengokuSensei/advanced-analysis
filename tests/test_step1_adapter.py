"""Step 1 unit tests for ADVANCED ANALYSIS config, LLM adapter, and CLI."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from advanced_analysis.config import EngineConfig, PlatformInfo
from advanced_analysis.llm import (
    ChatMessage,
    MockModelAdapter,
    ModelResponse,
    extract_json_resilient,
    extract_thinking_and_body,
)


class TestThinkingAndJsonParsing(unittest.TestCase):
    def test_extract_thinking_closed_and_unclosed(self) -> None:
        raw = "<think>First check constraints.\nThen compare axes.</think>\nFinal answer here."
        thought, body = extract_thinking_and_body(raw)
        self.assertIn("First check constraints.", thought)
        self.assertEqual(body, "Final answer here.")

        truncated = "Prefix.<think>Incomplete chain of thought"
        thought2, body2 = extract_thinking_and_body(truncated)
        self.assertEqual(thought2, "Incomplete chain of thought")
        self.assertEqual(body2, "Prefix.")

    def test_extract_json_with_nested_braces_and_fences(self) -> None:
        raw = (
            "<think>Thinking with {fake: brace} inside.</think>\n"
            "Here is the output:\n"
            "```json\n"
            "{\n"
            '  "tier": 2,\n'
            '  "artifact": "def foo():\\n    return {1: 2}",\n'
            '  "kill_gates": ["g_compile", "g_test",],\n'
            "}\n"
            "```\n"
        )
        parsed = extract_json_resilient(raw)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed["tier"], 2)
        self.assertEqual(parsed["kill_gates"], ["g_compile", "g_test"])
        self.assertIn("return {1: 2}", parsed["artifact"])

    def test_extract_json_balanced_without_fences(self) -> None:
        raw = 'Sure! Result: {"passed": false, "nested": {"x": [1, 2]}, "defects": ["line 4"]}'
        parsed = extract_json_resilient(raw)
        self.assertEqual(parsed["passed"], False)
        self.assertEqual(parsed["nested"]["x"], [1, 2])


class TestMessagesAndTwoStageAdapter(unittest.TestCase):
    def test_vision_image_message_encoding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "frame.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            msg = ChatMessage(role="user", content="Inspect this frame.", images=[str(img)])
            payload = msg.to_openai_dict()
            self.assertEqual(payload["role"], "user")
            self.assertIsInstance(payload["content"], list)
            self.assertEqual(payload["content"][0]["type"], "text")
            self.assertEqual(payload["content"][1]["type"], "image_url")
            self.assertTrue(payload["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_two_stage_structured_call(self) -> None:
        call_idx = 0

        def responder(messages, kwargs):
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                return ModelResponse(
                    content="We should use lazy streaming because file > RAM.",
                    thinking="RAM is 8GB, CSV is 12GB. Streaming wins.",
                )
            return ModelResponse(content='{"selected": "streaming", "kill_gates": ["rss < 512MB"]}')

        adapter = MockModelAdapter(responder)
        parsed, reasoning, _ = adapter.two_stage_structured_call(
            [ChatMessage(role="user", content="Parse 12GB CSV")],
            schema_description='{"selected": str, "kill_gates": [str]}',
            json_schema={
                "type": "object",
                "properties": {
                    "selected": {"type": "string"},
                    "kill_gates": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["selected", "kill_gates"],
            },
        )
        self.assertEqual(len(adapter.calls), 2)
        self.assertIn("RAM is 8GB", reasoning)
        self.assertEqual(parsed["selected"], "streaming")
        self.assertEqual(parsed["kill_gates"], ["rss < 512MB"])


class TestConfigAndCli(unittest.TestCase):
    def test_profiles(self) -> None:
        flagship = EngineConfig.for_profile("flagship")
        edge = EngineConfig.for_profile("edge_android")
        self.assertTrue(flagship.enable_vision_checks)
        self.assertEqual(flagship.candidate_branches_k, 3)
        self.assertFalse(edge.enable_vision_checks)
        self.assertEqual(edge.candidate_branches_k, 1)

    def test_platform_and_cli_doctor(self) -> None:
        info = PlatformInfo.detect()
        self.assertTrue(info.os_name)
        proc = subprocess.run(
            [sys.executable, "-m", "advanced_analysis.cli", "doctor"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["framework"], "ADVANCED ANALYSIS")
        self.assertTrue(data["skill_file"]["found"])


if __name__ == "__main__":
    unittest.main()
