"""Zero-GPU offline evaluation harness for advanced_analysis.tools.repo_map (Recall@5, MRR, Hit@1)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
QUERIES_PATH = Path(__file__).resolve().with_name("eval_repo_map_queries.json")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from advanced_analysis.tools.repo_map import (  # noqa: E402
    HEAVY_MODEL_MAX_CHARS,
    SMALL_MODEL_MAX_CHARS,
    build_repo_map,
)


def _score_query(ranked_paths: Sequence[str], expected: Sequence[str], k: int = 5) -> Dict[str, float]:
    exp_set = set(expected)
    top_k = ranked_paths[:k]
    hits = sum(1 for p in top_k if p in exp_set)
    recall_k = hits / len(exp_set) if exp_set else 1.0
    hit_1 = 1.0 if (ranked_paths and ranked_paths[0] in exp_set) else 0.0
    rr = 0.0
    for idx, p in enumerate(ranked_paths, start=1):
        if p in exp_set:
            rr = 1.0 / idx
            break
    return {"recall_at_5": recall_k, "mrr": rr, "hit_at_1": hit_1}


def evaluate_repo(root: Path, *, max_chars: int = SMALL_MODEL_MAX_CHARS) -> Dict[str, object]:
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []
    for item in queries:
        qid = str(item["id"])
        query = str(item["task_text"])
        probed = tuple(str(p) for p in item.get("probed_files", ()))
        expected = tuple(str(p) for p in item["expected_files"])
        rm = build_repo_map(
            root,
            task_text=query,
            probed_files=probed,
            max_chars=max_chars,
        )
        ranked = [p for p, _ in rm.ranked_files]
        scores = _score_query(ranked, expected, k=5)
        rows.append({
            "id": qid,
            "probed": bool(probed),
            "recall_at_5": round(scores["recall_at_5"], 3),
            "mrr": round(scores["mrr"], 3),
            "hit_at_1": round(scores["hit_at_1"], 3),
            "chars": len(rm.text),
            "expected": list(expected),
            "top_5": ranked[:5],
        })
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    n = len(rows) or 1
    return {
        "repo": str(root),
        "max_chars": max_chars,
        "queries": len(rows),
        "elapsed_ms": elapsed_ms,
        "mean_recall_at_5": round(sum(float(r["recall_at_5"]) for r in rows) / n, 3),
        "mean_mrr": round(sum(float(r["mrr"]) for r in rows) / n, 3),
        "hit_at_1": round(sum(float(r["hit_at_1"]) for r in rows) / n, 3),
        "rows": rows,
    }


def main() -> int:
    as_json = "--json" in sys.argv
    max_chars = HEAVY_MODEL_MAX_CHARS if "--heavy" in sys.argv else SMALL_MODEL_MAX_CHARS
    report = evaluate_repo(REPO_ROOT, max_chars=max_chars)
    if as_json:
        print(json.dumps(report, indent=2))
        return 0
    print(
        f"RepoMap Eval | queries={report['queries']} max_chars={report['max_chars']} "
        f"elapsed={report['elapsed_ms']}ms | "
        f"Mean Recall@5={report['mean_recall_at_5']:.3f} | "
        f"Mean MRR={report['mean_mrr']:.3f} | Hit@1={report['hit_at_1']:.3f}"
    )
    for row in report["rows"]:  # type: ignore[union-attr]
        tag = "P" if row["probed"] else "C"
        top5_short = [Path(p).name for p in row["top_5"]]
        miss = [Path(p).name for p in row["expected"] if p not in row["top_5"]]
        miss_s = f" miss={miss}" if miss else ""
        print(
            f"  [{tag}] {row['id']:22s} R@5={row['recall_at_5']:.2f} MRR={row['mrr']:.2f} "
            f"chars={row['chars']:4d} top5={top5_short}{miss_s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
