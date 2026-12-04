"""Regression test replaying the captured live Jan Qwen3.5-9B fixture."""

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from advanced_analysis.config import BackendConfig
from advanced_analysis.llm import ChatMessage, OpenAICompatAdapter

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "jan_smoke.json"


class TestJanSmokeFixture(unittest.TestCase):
    def test_replay_two_stage_jan_qwen35_fixture(self) -> None:
        fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        exchanges = fixture["exchanges"]
        self.assertEqual(len(exchanges), 2)

        resp_iter = iter(exchanges)
        captured_payloads = []

        def fake_urlopen(req, timeout=None):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            ex = next(resp_iter)
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(ex["response"]).encode("utf-8")
            mock_resp.__enter__.return_value = mock_resp
            return mock_resp

        adapter = OpenAICompatAdapter(
            BackendConfig(preset="jan", base_url="http://127.0.0.1:1337/v1", model="Qwen3.5-9B")
        )
        req0 = exchanges[0]["request"]
        msgs = [ChatMessage(role=m["role"], content=m["content"]) for m in req0["messages"]]
        schema = exchanges[1]["request"]["response_format"]["json_schema"]["schema"]

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            parsed, reasoning, final_resp = adapter.two_stage_structured_call(
                msgs,
                schema_description='{"axis_a": str, "axis_b": str, "selected_strategy": str, "kill_gates": [str]}',
                json_schema=schema,
                stage_a_max_tokens=768,
                stage_b_max_tokens=384,
            )

        self.assertEqual(len(captured_payloads), 2)
        self.assertEqual(captured_payloads[1].get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertEqual(parsed, fixture["parsed_output"])
        self.assertIn("Memory Footprint", reasoning)
        self.assertEqual(final_resp.usage.get("total_tokens"), 837 + 912)
        self.assertEqual(final_resp.usage.get("stage_a_completion_tokens"), 768)
        self.assertEqual(final_resp.usage.get("stage_b_completion_tokens"), 66)


if __name__ == "__main__":
    unittest.main()
