#!/usr/bin/env python3
"""Analyze blind paired user-specific support judgments."""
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
            "mean_behavioral_support": 0.0,
            "grounded_precision": 0.0,
            "strong_grounded_precision": 0.0,
            "mean_specificity": 0.0,
            "prior_only_rate": 0.0,
            "historical_overlap_rate": 0.0,
            "prospective_grounded_precision": 0.0,
            "cited_evidence_rate": 0.0,
        }
    values = [judged[cid] for cid in ids]
    return {
        "count": float(len(ids)),
        "mean_behavioral_support": statistics.mean(
            value["behavioral_support"] for value in values
        ),
        "grounded_precision": statistics.mean(
            value["behavioral_support"] >= 1 for value in values
        ),
        "strong_grounded_precision": statistics.mean(
            value["behavioral_support"] >= 2 for value in values
        ),
        "mean_specificity": statistics.mean(value["specificity"] for value in values),
        "prior_only_rate": statistics.mean(value["prior_only"] for value in values),
        "historical_overlap_rate": statistics.mean(
            value.get("historical_overlap", False) for value in values
        ),
        "prospective_grounded_precision": statistics.mean(
            value["behavioral_support"] >= 1
            and not value.get("historical_overlap", False)
            for value in values
        ),
        "cited_evidence_rate": statistics.mean(bool(value["evidence"]) for value in values),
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


def summarize(rows: list[dict], seed: int, n_boot: int) -> dict:
    per = {
        name: [system_metrics(row, name) for row in rows]
        for name in ("sft", "bc")
    }
    keys = list(per["sft"][0])
    result = {
        "n_paired": len(rows),
        "n_changed": sum(bool(row.get("outputs_changed")) for row in rows),
        "sft": {key: statistics.mean(x[key] for x in per["sft"]) for key in keys},
        "bc": {key: statistics.mean(x[key] for x in per["bc"]) for key in keys},
        "paired": {},
    }
    rng = np.random.default_rng(seed)
    for key in keys:
        diffs = [b[key] - a[key] for a, b in zip(per["sft"], per["bc"])]
        result["paired"][key] = {
            "mean_diff": statistics.mean(diffs),
            "bootstrap_95ci": bootstrap_ci(diffs, rng, n_boot),
            "bc_win_rate": statistics.mean(value > 0 for value in diffs),
            "tie_rate": statistics.mean(value == 0 for value in diffs),
        }
    changed_rows = [row for row in rows if row.get("outputs_changed")]
    if changed_rows and len(changed_rows) < len(rows):
        result["changed_subset"] = summarize(changed_rows, seed + 1, n_boot)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    rows = []
    seen = set()
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row_id = int(row["row_id"])
            if row_id not in seen:
                seen.add(row_id)
                rows.append(row)
    if not rows:
        raise RuntimeError("No judge rows")
    result = summarize(rows, args.seed, args.n_boot)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
