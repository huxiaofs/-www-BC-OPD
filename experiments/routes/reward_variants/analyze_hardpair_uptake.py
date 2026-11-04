#!/usr/bin/env python3
"""Measure whether training increases high-vs-low behavior pair margins."""

import argparse
import glob
import json
import random
import statistics

import pandas as pd


def load_scores(pattern):
    frames = [pd.read_csv(p, dtype={"user_id": str}) for p in sorted(glob.glob(pattern))]
    if not frames:
        raise FileNotFoundError(pattern)
    frame = pd.concat(frames, ignore_index=True)
    frame["user_id"] = frame["user_id"].astype(str)
    frame["rollout_id"] = frame["rollout_id"].astype(int)
    return {(r.user_id, int(r.rollout_id)): float(r.mean_logp) for r in frame.itertuples()}


def bootstrap_ci(values, seed, n_boot):
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--baseline", required=True, help="glob for baseline score CSV files")
    ap.add_argument("--model", required=True, help="glob for trained-model score CSV files")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=20261015)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    baseline = load_scores(args.baseline)
    model = load_scores(args.model)
    rows = []
    for pair in manifest["selected_pairs"]:
        uid = str(pair["user_id"])
        hi = int(pair["high_behavior_rollout"])
        lo = int(pair["low_behavior_rollout"])
        keys = [(uid, hi), (uid, lo)]
        if not all(k in baseline and k in model for k in keys):
            continue
        base_margin = baseline[(uid, hi)] - baseline[(uid, lo)]
        model_margin = model[(uid, hi)] - model[(uid, lo)]
        rows.append({
            "user_id": uid,
            "baseline_margin": base_margin,
            "model_margin": model_margin,
            "margin_uptake": model_margin - base_margin,
            "behavior_gap_z": float(pair["behavior_gap_z"]),
            "value_delta_raw": float(pair["value_delta_raw"]),
        })
    uptake = [x["margin_uptake"] for x in rows]
    out = {
        "n_pairs": len(rows),
        "baseline_margin_mean": statistics.mean(x["baseline_margin"] for x in rows),
        "model_margin_mean": statistics.mean(x["model_margin"] for x in rows),
        "margin_uptake_mean": statistics.mean(uptake),
        "margin_uptake_median": statistics.median(uptake),
        "margin_uptake_ci95": bootstrap_ci(uptake, args.seed, args.n_boot),
        "positive_uptake_rate": statistics.mean(x > 0 for x in uptake),
        "model_prefers_high_behavior_rate": statistics.mean(x["model_margin"] > 0 for x in rows),
        "baseline_prefers_high_behavior_rate": statistics.mean(x["baseline_margin"] > 0 for x in rows),
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
