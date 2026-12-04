"""Step 2 unit tests for ADVANCED ANALYSIS core kernel and adapter concurrency."""

import asyncio
import json
import unittest
from unittest.mock import MagicMock, patch

from advanced_analysis.config import BackendConfig
from advanced_analysis.core import (
    ActionTermination,
    Flow,
    InspectorNode,
    KillGatePassedTermination,
    ManualInterruptTermination,
    MaxStepsTermination,
    Msg,
    MsgHub,
    Node,
    REQUIRED_TRACE_KEYS,
    RuntimeContext,
    SharedStore,
    run_parallel_branches,
)
from advanced_analysis.llm import ChatMessage, MockModelAdapter, ModelResponse, OpenAICompatAdapter


class TestConcurrencyAndAdapterContract(unittest.TestCase):
    def test_acomplete_propagates_timeout_and_reasoning_alias(self) -> None:
        cfg = BackendConfig(base_url="http://127.0.0.1:1337/v1", model="Qwen3.5-9B", timeout_seconds=180)
        adapter = OpenAICompatAdapter(cfg)

        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps({
            "model": "Qwen3.5-9B",
            "choices": [{"message": {"content": "<think>internal plan</think>Clean answer"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp

        with patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
            resp = asyncio.run(adapter.acomplete([ChatMessage(role="user", content="Hi")], timeout_s=7.5))

        self.assertEqual(mock_open.call_args.kwargs["timeout"], 7.5)
        self.assertEqual(resp.content, "Clean answer")
        self.assertEqual(resp.thinking, "internal plan")
        self.assertEqual(resp.reasoning, "internal plan")

    def test_semaphore_serializes_llm_while_branches_run_io(self) -> None:
        active_llm = 0
        max_seen_llm = 0

        class BranchNode(Node):
            def __init__(self, name: str, runtime: RuntimeContext) -> None:
                super().__init__(name=name, write_namespace=name)
                self.runtime = runtime

            async def exec(self, prep_res):
                nonlocal active_llm, max_seen_llm
                async with self.runtime.llm_slot():
                    active_llm += 1
                    max_seen_llm = max(max_seen_llm, active_llm)
                    await asyncio.sleep(0.02)
                    active_llm -= 1
                return {"done": self.name}

            async def post(self, commit, prep_res, exec_res):
                await commit(exec_res)
                return "default"

        runtime = RuntimeContext(max_concurrent_llm=1)
        store = SharedStore()
        branches = [
            ("b1", Flow(BranchNode("n1", runtime), runtime=runtime)),
            ("b2", Flow(BranchNode("n2", runtime), runtime=runtime)),
            ("b3", Flow(BranchNode("n3", runtime), runtime=runtime)),
        ]
        results = asyncio.run(run_parallel_branches(branches, store))
        self.assertEqual(max_seen_llm, 1)
        self.assertEqual([r[0] for r in results], ["b1", "b2", "b3"])
        self.assertEqual({e["branch_id"] for e in store.trace}, {"b1", "b2", "b3"})


class TestContextIsolationAndInspector(unittest.TestCase):
    def test_zero_copy_readonly_and_inspector_isolation(self) -> None:
        big_artifact = "x" * 50000
        builder_history = [{"role": "assistant", "content": "SECRET_COT"}]
        store = SharedStore({
            "task": {"requirements": "Sort ints", "kill_gates": ["pytest exits 0"]},
            "builder": {
                "artifact": big_artifact,
                "telemetry": "exit_code=0",
                "builder_thinking": "SECRET_BUILDER_THOUGHT",
                "builder_history": builder_history,
                "nested": {"deep": [1, 2, 3]},
            },
            "plan": {"phi_weights": {"correctness": 1.0}},
        })

        inspector = InspectorNode(policy={"strict": True})
        view = inspector.make_view(store)

        # Zero-copy leaf string check
        self.assertIs(view["artifact"], big_artifact)

        # Structural isolation: reading builder_thinking / builder_history / unlisted nested raises PermissionError
        with self.assertRaises(PermissionError):
            _ = view["builder_thinking"]
        with self.assertRaises(PermissionError):
            _ = view["builder_history"]
        with self.assertRaises(PermissionError):
            _ = view["nested"]

        # Read-only mutation checks raise TypeError on direct and nested containers
        with self.assertRaises(TypeError):
            view["artifact"] = "tampered"  # type: ignore[index]
        plain_view = store.view()
        with self.assertRaises(TypeError):
            plain_view["nested"]["deep"] = []
        with self.assertRaises(TypeError):
            plain_view["nested"]["deep"][0] = 99

        # Materialize yields a mutable copy of ONLY allowed keys
        mat = view.materialize()
        self.assertNotIn("builder_thinking", mat)
        self.assertNotIn("builder_history", mat)
        mat["artifact"] = "local_copy_edit"
        self.assertEqual(store.view()["artifact"], big_artifact)

        # Fresh messages=[...] list contains zero Builder history or thinking
        msgs = inspector.build_messages(view)
        self.assertEqual(len(msgs), 2)
        joined = "\n".join(m.content for m in msgs)
        self.assertIn("Sort ints", joined)
        self.assertIn("pytest exits 0", joined)
        self.assertNotIn("SECRET_BUILDER_THOUGHT", joined)
        self.assertNotIn("SECRET_COT", joined)


class TestNodeLifecycleAtomicityAndTrace(unittest.TestCase):
    def test_retries_do_not_double_write_and_trace_schema(self) -> None:
        store = SharedStore({"plan": {"weights": [0.6, 0.4]}})
        post_calls = 0

        class FlakyNode(Node):
            def __init__(self) -> None:
                super().__init__(
                    name="Flaky",
                    write_namespace="work",
                    max_retries=2,
                    backoff_base_s=0.005,
                    policy={"rubric": "phi_v1"},
                )
                self.attempts = 0

            async def exec(self, prep_res):
                self.attempts += 1
                if self.attempts < 3:
                    raise TimeoutError("transient stall")
                return {"ok": True, "_usage": {"prompt_tokens": 12, "completion_tokens": 4}}

            async def post(self, commit, prep_res, exec_res):
                nonlocal post_calls
                post_calls += 1
                await commit({"result": exec_res["ok"], "policy": self.policy})
                return "done"

        flow = Flow(FlakyNode())
        action, reason = flow.run_sync(store)
        self.assertEqual(action, "done")
        self.assertEqual(reason, "end_of_graph")
        self.assertEqual(post_calls, 1)
        self.assertEqual(store.view().namespace("work")["result"], True)
        self.assertEqual(len(store.trace), 1)
        entry = store.trace[0]
        for key in REQUIRED_TRACE_KEYS:
            self.assertIn(key, entry)
        self.assertEqual(entry["attempt"], 3)
        self.assertEqual(entry["tokens_in"], 12)
        self.assertEqual(entry["tokens_out"], 4)
        self.assertEqual(entry["error"], "")

    def test_failing_post_and_non_json_commit_leave_store_unchanged(self) -> None:
        store = SharedStore({"work": {"stable": 42}})

        class BadPostNode(Node):
            def __init__(self) -> None:
                super().__init__(name="BadPost", write_namespace="work")

            async def post(self, commit, prep_res, exec_res):
                raise RuntimeError("boom before commit")

        with self.assertRaises(RuntimeError):
            Flow(BadPostNode()).run_sync(store)
        self.assertEqual(store.view().namespace("work")["stable"], 42)
        self.assertIn("RuntimeError: boom before commit", store.trace[0]["error"])

        # Non-JSON-serializable commit fails atomically without mutating store
        with self.assertRaises(TypeError):
            asyncio.run(store.commit("work", {"bad": object(), "stable": 99}))
        self.assertEqual(store.view().namespace("work")["stable"], 42)

    def test_timeout_triggers_exec_fallback(self) -> None:
        store = SharedStore()

        class SlowNode(Node):
            def __init__(self) -> None:
                super().__init__(name="Slow", write_namespace="work", timeout_s=0.02, max_retries=0)

            async def exec(self, prep_res):
                await asyncio.sleep(0.5)
                return {"ok": True}

            async def exec_fallback(self, prep_res, exc):
                return {"fallback": type(exc).__name__}

            async def post(self, commit, prep_res, exec_res):
                await commit(exec_res)
                return "recovered"

        act, _ = Flow(SlowNode()).run_sync(store)
        self.assertEqual(act, "recovered")
        self.assertEqual(store.view().namespace("work")["fallback"], "TimeoutError")


class TestCheckpointTerminationMsgHubAndNestedFlow(unittest.TestCase):
    def test_checkpoint_roundtrip_and_termination_algebra(self) -> None:
        store = SharedStore({"inspector": {"passed": False}})
        manual = ManualInterruptTermination()
        cond = (MaxStepsTermination(3) | KillGatePassedTermination()) | manual
        stop, _ = cond.should_stop(1, "default", store.view())
        self.assertFalse(stop)

        asyncio.run(store.commit("inspector", {"passed": True}))
        stop2, reason2 = cond.should_stop(1, "default", store.view())
        self.assertTrue(stop2)
        self.assertIn("passed", reason2)

        manual.trigger("su gate")
        stop3, reason3 = (ActionTermination({"finish"}) & manual).should_stop(1, "finish", store.view())
        self.assertTrue(stop3)
        self.assertIn("su gate", reason3)

        blob = json.dumps(store.state_dict())
        restored = SharedStore()
        restored.load_state_dict(json.loads(blob))
        self.assertEqual(restored.view().namespace("inspector")["passed"], True)

    def test_msghub_and_nested_flow_with_mock_adapter(self) -> None:
        observed = []

        class Participant:
            def __init__(self, name: str) -> None:
                self.name = name

            async def observe(self, msg: Msg) -> None:
                observed.append((self.name, msg.sender, msg.content))

            async def reply(self, msg=None) -> Msg:
                return Msg(sender=self.name, role="assistant", content="ack")

        async def run_hub():
            a, b = Participant("scout"), Participant("builder")
            async with MsgHub([a, b]) as hub:
                await hub.broadcast(Msg(sender="scout", role="assistant", content="found ffmpeg"))

        asyncio.run(run_hub())
        self.assertEqual(observed, [("builder", "scout", "found ffmpeg")])

        adapter = MockModelAdapter(lambda msgs, kw: ModelResponse(content='{"ok": true}', thinking="t"))
        self.assertEqual(asyncio.run(adapter.acomplete([ChatMessage(role="user", content="x")])).reasoning, "t")

        class StepA(Node):
            async def post(self, commit, prep_res, exec_res):
                await commit({"a": 1})
                return "go"

        class StepB(Node):
            async def post(self, commit, prep_res, exec_res):
                await commit({"b": 2})
                return "done"

        a, b = StepA(write_namespace="sub"), StepB(write_namespace="main")
        sub = Flow(a)
        sub - "go" >> b
        parent = Flow(sub)
        store = SharedStore()
        act, _ = parent.run_sync(store)
        self.assertEqual(act, "done")
        self.assertEqual(store.view().namespace("sub")["a"], 1)
        self.assertEqual(store.view().namespace("main")["b"], 2)


if __name__ == "__main__":
    unittest.main()
