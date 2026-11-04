#!/usr/bin/env python3
"""Paired analysis of held-out interest-set generations.

This keeps teacher-target retention separate from future-log exact matching and
reports each output field independently.  The two prospective fields are also
reported jointly because they are the outputs used for interest exploration.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import random
import statistics

import numpy as np


FIELDS = ["兴趣标签", "推荐兴趣标签", "兴趣扩展标签", "内容向兴趣列表"]
PROSPECTIVE_FIELDS = ["兴趣扩展标签", "内容向兴趣列表"]


def norm(text: str) -> str:
    return "".join((text or "").strip().lower().split())


def load_generation(directory: str) -> dict[int, dict]:
    rows = {}
    for path in sorted(glob.glob(f"{directory}/shard-*.csv")):
        with open(path, encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") == "ok":
                    rows[int(row["row_id"])] = row
    return rows


def load_future(path: str) -> dict[str, set[str]]:
    future = collections.defaultdict(set)
    with open(path, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            future[row["user_id"]].add(norm(row["tag"]))
    return future


def parsed(row: dict, key: str) -> dict[str, list[str]]:
    value = json.loads(row[key])
    return {field: value.get(field, []) for field in FIELDS}


def field_set(data: dict[str, list[str]], fields: list[str]) -> set[str]:
    return {norm(tag) for field in fields for tag in data.get(field, []) if norm(tag)}


def row_metrics(row: dict, future: dict[str, set[str]]) -> dict[str, float]:
    pred = parsed(row, "pred_tags")
    target = parsed(row, "target_tags")
    out = {}
    for name, fields in [(field, [field]) for field in FIELDS] + [("prospective", PROSPECTIVE_FIELDS)]:
        pset, tset = field_set(pred, fields), field_set(target, fields)
        overlap = len(pset & tset)
        prefix = f"{name}/"
        out[prefix + "precision_teacher"] = overlap / len(pset) if pset else 0.0
        out[prefix + "recall_teacher"] = overlap / len(tset) if tset else 0.0
        out[prefix + "f1_teacher"] = 2 * overlap / (len(pset) + len(tset)) if pset or tset else 0.0
        out[prefix + "pred_count"] = float(len(pset))

    prospective_list = [
        norm(tag)
        for field in PROSPECTIVE_FIELDS
        for tag in pred.get(field, [])
        if norm(tag)
    ]
    prospective_set = set(prospective_list)
    future_set = future.get(row["user_id"], set())
    exact_hits = len(prospective_set & future_set)
    out["prospective/future_exact_hit"] = float(exact_hits > 0)
    out["prospective/future_exact_precision"] = exact_hits / len(prospective_set) if prospective_set else 0.0
    out["prospective/future_exact_recall"] = exact_hits / len(future_set) if future_set else 0.0
    out["prospective/exact_redundancy"] = (
        1.0 - len(prospective_set) / len(prospective_list) if prospective_list else 0.0
    )
    out["valid"] = float(bool(field_set(pred, FIELDS)))
    return out


def mean_metrics(per_row: dict[int, dict[str, float]], ids: list[int]) -> dict[str, float]:
    keys = list(per_row[ids[0]])
    return {key: statistics.mean(per_row[i][key] for i in ids) for key in keys}


def bootstrap_ci(diffs: list[float], rng: np.random.Generator, n_boot: int) -> list[float]:
    values = np.asarray(diffs, dtype=np.float64)
    # Work in bounded batches so 10k resamples stay fast without a large matrix.
    means = []
    for start in range(0, n_boot, 1000):
        batch = min(1000, n_boot - start)
        indices = rng.integers(0, len(values), size=(batch, len(values)))
        means.append(values[indices].mean(axis=1))
    boot = np.concatenate(means)
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-dir", required=True)
    parser.add_argument("--bc-dir", required=True)
    parser.add_argument("--future", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    sft_rows = load_generation(args.sft_dir)
    bc_rows = load_generation(args.bc_dir)
    future = load_future(args.future)
    ids = sorted(set(sft_rows) & set(bc_rows))
    if not ids:
        raise RuntimeError("No paired successful rows")
    sft = {i: row_metrics(sft_rows[i], future) for i in ids}
    bc = {i: row_metrics(bc_rows[i], future) for i in ids}
    result = {
        "n_paired": len(ids),
        "n_users": len({sft_rows[i]["user_id"] for i in ids}),
        "sft": mean_metrics(sft, ids),
        "bc": mean_metrics(bc, ids),
        "paired": {},
    }
    rng = np.random.default_rng(args.seed)
    for metric in sft[ids[0]]:
        diffs = [bc[i][metric] - sft[i][metric] for i in ids]
        result["paired"][metric] = {
            "mean_diff": statistics.mean(diffs),
            "bootstrap_95ci": bootstrap_ci(diffs, rng, args.n_boot),
            "bc_win_rate": statistics.mean(diff > 0 for diff in diffs),
        }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
