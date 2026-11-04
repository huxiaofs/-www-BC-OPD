#!/usr/bin/env python3
"""Analyze blind paired future-support and redundancy judgments."""
from __future__ import annotations

import argparse
import json
import statistics

import numpy as np


def system_metrics(row: dict, prefix: str) -> dict[str, float]:
    ids = row[f"{prefix}_ids"]
    judged = row["judge"]
    if not ids:
        return {
            "count": 0.0,
            "mean_support": 0.0,
            "weak_precision": 0.0,
            "strong_precision": 0.0,
            "any_weak_hit": 0.0,
            "any_strong_hit": 0.0,
            "supported_cluster_count": 0.0,
            "semantic_redundancy": 0.0,
        }
    supports = [judged[cid]["support"] for cid in ids]
    clusters = [judged[cid]["cluster"] for cid in ids]
    supported_clusters = {
        judged[cid]["cluster"] for cid in ids if judged[cid]["support"] >= 1
    }
    return {
        "count": float(len(ids)),
        "mean_support": statistics.mean(supports),
        "weak_precision": statistics.mean(value >= 1 for value in supports),
        "strong_precision": statistics.mean(value >= 2 for value in supports),
        "any_weak_hit": float(any(value >= 1 for value in supports)),
        "any_strong_hit": float(any(value >= 2 for value in supports)),
        "supported_cluster_count": float(len(supported_clusters)),
        "semantic_redundancy": 1.0 - len(set(clusters)) / len(clusters),
    }


def bootstrap_ci(values: list[float], rng: np.random.Generator, n_boot: int) -> list[float]:
    data = np.asarray(values, dtype=np.float64)
    chunks = []
    for start in range(0, n_boot, 1000):
        batch = min(1000, n_boot - start)
        idx = rng.integers(0, len(data), size=(batch, len(data)))
        chunks.append(data[idx].mean(axis=1))
    boot = np.concatenate(chunks)
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    rows = []
    seen = set()
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["row_id"] not in seen:
                seen.add(row["row_id"])
                rows.append(row)
    if not rows:
        raise RuntimeError("No judge rows")
    per = {
        name: [system_metrics(row, name) for row in rows]
        for name in ("sft", "bc")
    }
    keys = list(per["sft"][0])
    result = {
        "n_paired": len(rows),
        "sft": {key: statistics.mean(item[key] for item in per["sft"]) for key in keys},
        "bc": {key: statistics.mean(item[key] for item in per["bc"]) for key in keys},
        "paired": {},
    }
    rng = np.random.default_rng(args.seed)
    for key in keys:
        diffs = [b[key] - a[key] for a, b in zip(per["sft"], per["bc"])]
        result["paired"][key] = {
            "mean_diff": statistics.mean(diffs),
            "bootstrap_95ci": bootstrap_ci(diffs, rng, args.n_boot),
            "bc_win_rate": statistics.mean(value > 0 for value in diffs),
            "tie_rate": statistics.mean(value == 0 for value in diffs),
        }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
