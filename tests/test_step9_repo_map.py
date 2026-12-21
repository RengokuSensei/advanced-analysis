"""Offline unit & integration tests for pure-stdlib AST + Personalized PageRank repo map."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import advanced_analysis  # noqa: E402
from advanced_analysis.cli import EXIT_SUCCESS, main as cli_main  # noqa: E402
from advanced_analysis.config import BackendConfig, EngineConfig  # noqa: E402
from advanced_analysis.llm import MockModelAdapter, ModelResponse  # noqa: E402
from advanced_analysis.reasoner import run_task  # noqa: E402
from advanced_analysis.tools.repo_map import (  # noqa: E402
    HEAVY_MODEL_MAX_CHARS,
    SMALL_MODEL_MAX_CHARS,
    build_repo_map,
)


class TestRepoMap(unittest.TestCase):
    def test_empty_and_single_file_return_empty_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rm0 = build_repo_map(root, task_text="anything")
            self.assertEqual(rm0.text, "")
            self.assertEqual(rm0.total_files_scanned, 0)

            (root / "solo.py").write_text("def hello():\n    return 'hi'\n", encoding="utf-8")
            rm1 = build_repo_map(root, task_text="Fix hello in solo.py")
            self.assertEqual(rm1.text, "")
            self.assertEqual(rm1.total_files_scanned, 1)

    def test_python_ast_imports_relative_src_and_pagerank_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "src" / "shop"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "models.py").write_text(
                "class Order:\n"
                "    def __init__(self, amount: float, discount: float = 0.0) -> None:\n"
                "        self.amount = amount\n"
                "        self.discount = discount\n"
                "    def _secret(self):\n"
                "        return 0\n"
                "    def net_amount(self) -> float:\n"
                "        return self.amount - self.discount\n",
                encoding="utf-8",
            )
            (pkg / "pricing.py").write_text(
                "from .models import Order\n\n"
                "def _internal_round(x: float) -> float:\n"
                "    return round(x, 2)\n"
                "def compute_tax(order: Order, rate: float = 0.1) -> float:\n"
                "    return _internal_round(order.net_amount() * rate)\n",
                encoding="utf-8",
            )
            (pkg / "service.py").write_text(
                "from shop.models import Order\n"
                "from .pricing import compute_tax\n\n"
                "async def final_total(order: Order, rate: float = 0.1) -> float:\n"
                "    return order.net_amount() + compute_tax(order, rate)\n",
                encoding="utf-8",
            )
            (pkg / "unrelated.py").write_text(
                "def export_csv(rows):\n    return '\\n'.join(rows)\n",
                encoding="utf-8",
            )
            (root / "test_service.py").write_text(
                "from shop.service import final_total\n"
                "def test_ok():\n    assert final_total is not None\n",
                encoding="utf-8",
            )

            rm = build_repo_map(
                root,
                task_text="Fix final_total in service.py",
                probed_files=["src/shop/service.py"],
                max_chars=1200,
            )
            rm_repeat = build_repo_map(
                root,
                task_text="Fix final_total in service.py",
                probed_files=["src/shop/service.py"],
                max_chars=1200,
            )
            self.assertEqual(rm.text, rm_repeat.text)
            self.assertEqual(rm.ranked_files, rm_repeat.ranked_files)

            # Dependency edges resolved across both relative imports and src/ layout
            self.assertIn("src/shop/models.py", rm.edges["src/shop/service.py"])
            self.assertIn("src/shop/pricing.py", rm.edges["src/shop/service.py"])
            self.assertIn("src/shop/models.py", rm.edges["src/shop/pricing.py"])

            ranked_paths = [p for p, _ in rm.ranked_files]
            self.assertEqual(ranked_paths[0], "src/shop/service.py")
            # Directly imported models/pricing must outrank unrelated.py and test_service.py
            self.assertLess(ranked_paths.index("src/shop/models.py"), ranked_paths.index("src/shop/unrelated.py"))
            self.assertLess(ranked_paths.index("src/shop/pricing.py"), ranked_paths.index("src/shop/unrelated.py"))

            # Probed file gets concise [read] header with shortest unique dep labels and no duplicated body
            self.assertIn("src/shop/service.py [read] -> models.py, pricing.py", rm.text)
            self.assertNotIn("async def final_total", rm.text)
            # Unprobed dependency exposes exact constructor + public method (private _secret hidden, self stripped)
            self.assertIn("class Order: __init__(amount, discount=0.0), net_amount()", rm.text)
            self.assertNotIn("_secret", rm.text)
            self.assertIn("def compute_tax(order, rate=0.1) -> float", rm.text)
            self.assertLess(rm.text.index("def compute_tax"), rm.text.index("def _internal_round"))
            self.assertLessEqual(len(rm.text), 1200)

    def test_char_budget_truncation_and_safety_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            secret = Path(outside) / "escape.py"
            secret.write_text("def leak_secret(): return 'nope'\n", encoding="utf-8")

            for i in range(12):
                (root / f"mod_{i:02d}.py").write_text(
                    f"def func_{i}(alpha, beta, gamma=1):\n    return alpha + beta + gamma\n"
                    f"def helper_{i}(x):\n    return x * 2\n",
                    encoding="utf-8",
                )
            # Syntax error, binary file, oversized file, ignored dir, and symlink escape
            (root / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
            (root / "bin.py").write_bytes(b"\x00\x01\x02def nope(): pass")
            (root / "huge.py").write_text("x = 1\n" * 60000, encoding="utf-8")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "cached.py").write_text("def ign(): pass\n", encoding="utf-8")
            try:
                os.symlink(str(secret), str(root / "sym_escape.py"))
            except OSError:
                pass

            for budget in (120, 300, SMALL_MODEL_MAX_CHARS):
                rm = build_repo_map(root, task_text="Update mod_03.py", max_chars=budget)
                self.assertLessEqual(len(rm.text), budget)
                self.assertNotIn("leak_secret", rm.text)
                self.assertNotIn("cached.py", rm.text)
                self.assertNotIn("broken.py", rm.text)
                self.assertNotIn("bin.py", rm.text)
                self.assertNotIn("huge.py", rm.text)
            rm_small = build_repo_map(root, task_text="Update mod_03.py", max_chars=300)
            self.assertIn("more files)", rm_small.text)

    def test_generic_js_ts_go_rust_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "util.ts").write_text(
                "export function formatPrice(n: number): string { return String(n); }\n",
                encoding="utf-8",
            )
            (root / "app.ts").write_text(
                "import { formatPrice } from './util';\n"
                "export class Cart { total() { return formatPrice(10); } }\n",
                encoding="utf-8",
            )
            (root / "worker.go").write_text(
                "type Job struct { ID string }\nfunc RunJob(j Job) error { return nil }\n",
                encoding="utf-8",
            )
            (root / "lib.rs").write_text(
                "mod helper;\npub struct Engine {}\npub fn start() {}\n",
                encoding="utf-8",
            )
            (root / "helper.rs").write_text("pub fn ping() {}\n", encoding="utf-8")

            rm = build_repo_map(root, task_text="Fix Cart in app.ts", max_chars=1200)
            self.assertIn("util.ts", rm.edges["app.ts"])
            self.assertIn("helper.rs", rm.edges["lib.rs"])
            self.assertIn("function formatPrice", rm.text)
            self.assertIn("class Cart", rm.text)
            self.assertIn("struct Engine", rm.text)
            self.assertIn("func RunJob", rm.text)

    def test_scout_builder_refiner_wiring_and_blind_inspector_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models.py").write_text(
                "class Order:\n"
                "    def __init__(self, amount: float, discount: float = 0.0):\n"
                "        self.amount = amount\n"
                "        self.discount = discount\n",
                encoding="utf-8",
            )
            (root / "service.py").write_text(
                "from models import Order\n\n"
                "def final_total(order: Order) -> float:\n"
                "    return order.amount\n",
                encoding="utf-8",
            )
            (root / "unrelated.py").write_text("def noop():\n    return None\n", encoding="utf-8")
            (root / "test_service.py").write_text(
                "import unittest\nfrom models import Order\nfrom service import final_total\n"
                "class T(unittest.TestCase):\n"
                "    def test_d(self): self.assertEqual(final_total(Order(100, 15)), 85)\n",
                encoding="utf-8",
            )

            seen = {"builder": "", "inspector": "", "refiner": ""}
            counts = {"insp": 0}

            def handler(msgs, kw):
                sys_txt = msgs[0].content
                user_txt = msgs[1].content if len(msgs) > 1 else ""
                if "Builder" in sys_txt:
                    if not seen["builder"]:
                        seen["builder"] = user_txt
                    return ModelResponse(content='{"final": "Attempted edit."}')
                if "Refiner" in sys_txt:
                    if not seen["refiner"]:
                        seen["refiner"] = user_txt
                    return ModelResponse(content='{"final": "Refined edit."}')
                if "blind" in sys_txt.lower() or kw.get("response_format"):
                    counts["insp"] += 1
                    if not seen["inspector"]:
                        seen["inspector"] = user_txt
                    if counts["insp"] == 1:
                        return ModelResponse(content=json.dumps({
                            "passed": False,
                            "defects": ["Discount not subtracted in final_total"],
                            "missing_sensor": "",
                        }))
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            cfg = EngineConfig(
                backend=BackendConfig(base_url="http://127.0.0.1:0/v1", model="Jan-v3.5-4B", supports_tools=False),
                enable_two_stage_json=False,
            )
            asyncio.run(
                run_task(
                    "Fix final_total in service.py to subtract discount",
                    root=root,
                    adapter=MockModelAdapter(handler),
                    config=cfg,
                    tier_override=1,
                )
            )
            self.assertIn("REPO MAP (ranked by task relevance & imports):", seen["builder"])
            self.assertIn("service.py [read] -> models.py", seen["builder"])
            self.assertIn("class Order: __init__(amount, discount=0.0)", seen["builder"])
            self.assertIn("REPO MAP:", seen["refiner"])
            self.assertIn("models.py", seen["refiner"])
            # BlindInspector must remain isolated from Scout's repo map
            self.assertNotIn("REPO MAP", seen["inspector"])

    def test_dataclass_fields_and_colliding_dep_disambiguation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "b").mkdir()
            (root / "a" / "utils.py").write_text(
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class Item:\n"
                "    sku: str\n"
                "    qty: int = 1\n"
                "    _cache: str = ''\n"
                "    def label(self) -> str:\n"
                "        return self.sku\n",
                encoding="utf-8",
            )
            (root / "b" / "utils.py").write_text("def fmt(x):\n    return str(x)\n", encoding="utf-8")
            (root / "main.py").write_text(
                "from a.utils import Item\nfrom b.utils import fmt\n"
                "def run():\n    return fmt(Item('x'))\n",
                encoding="utf-8",
            )
            rm = build_repo_map(root, task_text="Fix run in main.py", probed_files=["main.py"], max_chars=900)
            self.assertIn("main.py [read] -> a/utils.py, b/utils.py", rm.text)
            self.assertIn("class Item: sku: str, qty: int=1; label()", rm.text)
            self.assertNotIn("_cache", rm.text)

    def test_reverse_caller_edge_idf_token_cli_map_and_version_sync(self) -> None:
        self.assertEqual(advanced_analysis.__version__, "0.9.0rc1")
        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "0.9.0rc1"', pyproject_txt)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "leaf.py").write_text("def check_token():\n    return 'magic_sentinel_xyz'\n", encoding="utf-8")
            (root / "orchestrator.py").write_text(
                "from leaf import check_token\ndef dispatch():\n    return check_token()\n",
                encoding="utf-8",
            )
            (root / "noise.py").write_text("def unrelated():\n    return 0\n", encoding="utf-8")

            # Probing callee surfaces caller via asymmetric reverse edge; IDF matches literal sentinel
            rm = build_repo_map(root, task_text="Fix magic_sentinel_xyz bug", probed_files=["leaf.py"], max_chars=900)
            ranked = [p for p, _ in rm.ranked_files]
            self.assertEqual(ranked[0], "leaf.py")
            self.assertEqual(ranked[1], "orchestrator.py")

            # CLI `aa map` text & --json output
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["map", "Fix magic_sentinel_xyz", "--root", str(root), "--json"])
            self.assertEqual(rc, EXIT_SUCCESS)
            payload = json.loads(buf.getvalue())
            self.assertIn("leaf.py", payload["repo_map_files"][:2])
            self.assertIn("orchestrator.py", payload["repo_map_files"][:2])

            err_buf = io.StringIO()
            with patch("sys.stderr", err_buf):
                rc_bad = cli_main(["map", "--root", str(root / "missing_dir")])
            self.assertNotEqual(rc_bad, EXIT_SUCCESS)

    def test_advisory_task_skips_repo_map_and_real_repo_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
            (root / "b.py").write_text("from a import a\ndef b(): return a()\n", encoding="utf-8")
            seen = {"builder": ""}

            def adv_handler(msgs, kw):
                if "Builder" in msgs[0].content:
                    seen["builder"] = msgs[1].content
                    return ModelResponse(content="Compare tradeoffs directly.")
                if kw.get("response_format"):
                    return ModelResponse(content=json.dumps({"passed": True, "defects": [], "missing_sensor": ""}))
                return ModelResponse(content="ok")

            cfg = EngineConfig(
                backend=BackendConfig(base_url="http://127.0.0.1:0/v1", model="Jan-v3.5-4B", supports_tools=False),
                enable_two_stage_json=False,
            )
            out = asyncio.run(
                run_task(
                    "Compare tradeoffs between event-driven and polling architectures",
                    root=root,
                    adapter=MockModelAdapter(adv_handler),
                    config=cfg,
                    tier_override=1,
                )
            )
            self.assertEqual(out["verification_status"], "reviewed_only")
            self.assertNotIn("REPO MAP", seen["builder"])

        rm_real = build_repo_map(
            REPO_ROOT,
            task_text="Update register_run_scoped_approval in tool_dispatch.py",
            probed_files=["advanced_analysis/reasoner/tool_dispatch.py"],
            max_chars=HEAVY_MODEL_MAX_CHARS,
        )
        self.assertGreater(rm_real.total_files_scanned, 10)
        self.assertLessEqual(len(rm_real.text), HEAVY_MODEL_MAX_CHARS)
        top_5 = [p for p, _ in rm_real.ranked_files[:5]]
        self.assertIn("advanced_analysis/reasoner/tool_dispatch.py", top_5)
        self.assertIn("advanced_analysis/safety/shellguard.py", rm_real.edges["advanced_analysis/reasoner/tool_dispatch.py"])

    def test_parse_cache_invalidates_on_edit(self) -> None:
        import os
        from advanced_analysis.tools.repo_map import clear_parse_cache

        clear_parse_cache()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "alpha.py"
            b = root / "beta.py"
            a.write_text("def old_symbol():\n    return 1\n", encoding="utf-8")
            b.write_text("from alpha import old_symbol\ndef use():\n    return old_symbol()\n", encoding="utf-8")
            rm1 = build_repo_map(root, task_text="old_symbol")
            self.assertIn("old_symbol", rm1.text)
            a.write_text("def brand_new_symbol_xyz():\n    return 2\n", encoding="utf-8")
            os.utime(a, ns=(a.stat().st_atime_ns, a.stat().st_mtime_ns + 10_000_000))
            rm2 = build_repo_map(root, task_text="brand_new_symbol_xyz")
            self.assertIn("brand_new_symbol_xyz", rm2.text)


if __name__ == "__main__":
    unittest.main()
