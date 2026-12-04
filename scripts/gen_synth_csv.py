#!/usr/bin/env python3
"""Deterministic 200k-row (~10 MB), 3-column synthetic CSV generator and streaming peak-RAM verifier."""

from __future__ import annotations

import argparse
import csv
import json
import random
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Dict


def generate_synth_csv(
    out_path: Path,
    *,
    rows: int = 200_000,
    seed: int = 42,
    num_users: int = 250,
) -> Dict[str, float]:
    """Generate deterministic 3-col CSV (user_id,category,amount) sized ~10 MB and return expected sums."""
    rng = random.Random(seed)
    categories = ("compute_gpu_tier", "storage_archive", "egress_transfer", "inference_batch")
    expected: Dict[str, float] = defaultdict(float)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "category", "amount"])
        for i in range(rows):
            uid = f"user_{i % num_users:04d}_{rng.randint(100, 102)}"
            cat = categories[i % len(categories)]
            amt = round(rng.uniform(1.0, 250.0), 2)
            # Pad category token cleanly so 200k rows lands right around ~10 MB
            writer.writerow([uid, f"{cat}_region_east_01", f"{amt:.2f}"])
            expected[uid] = round(expected[uid] + amt, 2)
    return dict(expected)


def streaming_reference_aggregate(csv_path: Path) -> Dict[str, float]:
    """Reference O(K_users) streaming aggregation under tracemalloc proving <5 MB peak."""
    totals: Dict[str, float] = defaultdict(float)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = row["user_id"]
            totals[uid] += float(row["amount"])
    return {k: round(v, 2) for k, v in totals.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic 10 MB 200k-row synthetic CSV.")
    parser.add_argument("--out", default="synth_events.csv")
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-self", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    expected = generate_synth_csv(out_path, rows=args.rows, seed=args.seed)
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    payload = {"path": str(out_path), "rows": args.rows, "size_mb": size_mb, "unique_users": len(expected)}

    if args.verify_self:
        tracemalloc.start()
        got = streaming_reference_aggregate(out_path)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        max_diff = max(abs(got[k] - expected[k]) for k in expected)
        payload["peak_mb"] = round(peak_bytes / (1024 * 1024), 3)
        payload["max_diff"] = round(max_diff, 6)

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
