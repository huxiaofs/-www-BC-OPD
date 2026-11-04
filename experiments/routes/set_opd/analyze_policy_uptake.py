#!/usr/bin/env python3
"""Analyze whether group OPD moves policy mass toward rewarded rollouts."""

import argparse
import glob
import json
import random
from collections import defaultdict

import numpy as np
import pandas as pd


def reconstruct_trained_keys(rows, seed, steps):
    rng = random.Random(seed)
    by_user = defaultdict(list)
    for row in rows:
        by_user[str(row["user_id"])].append(row)
    by_size = defaultdict(list)
    for user_rows in by_user.values():
        user_rows.sort(key=lambda item: int(item["rollout_id"]))
        by_size[len(user_rows)].append(user_rows)
    for groups in by_size.values():
        rng.shuffle(groups)
    batches = []
    while by_size[4] and by_size[2]:
        batches.append(by_size[4].pop() + by_size[2].pop())
    while len(by_size[3]) >= 2:
        batches.append(by_size[3].pop() + by_size[3].pop())
    while len(by_size[2]) >= 3:
        batches.append(by_size[2].pop() + by_size[2].pop() + by_size[2].pop())
    rng.shuffle(batches)
    chosen = batches[:steps]
    return {
        (str(row["user_id"]), int(row["rollout_id"]))
        for batch in chosen for row in batch
    }, len(batches)


def load_scores(path):
    files = sorted(glob.glob(path + "/shard-*.csv"))
    if not files:
        raise FileNotFoundError(f"No score shards under {path}")
    frame = pd.concat([pd.read_csv(item) for item in files], ignore_index=True)
    if frame.duplicated(["user_id", "rollout_id"]).any():
        raise ValueError(f"Duplicate score keys under {path}")
    frame["user_id"] = frame["user_id"].astype(str)
    frame["rollout_id"] = frame["rollout_id"].astype(int)
    return frame


def fixed_effect_slope(frame, x, y):
    centered_x = frame[x] - frame.groupby("user_id")[x].transform("mean")
    centered_y = frame[y] - frame.groupby("user_id")[y].transform("mean")
    denom = float(np.dot(centered_x, centered_x))
    if denom <= 0:
        return float("nan")
    return float(np.dot(centered_x, centered_y) / denom)


def top_bottom_gap(frame, x, y):
    gaps = []
    for _, group in frame.groupby("user_id", sort=False):
        if len(group) < 2 or group[x].max() == group[x].min():
            continue
        hi = group.loc[group[x].idxmax(), y]
        lo = group.loc[group[x].idxmin(), y]
        gaps.append(float(hi - lo))
    return float(np.mean(gaps)) if gaps else float("nan")


def pairwise_accuracy(frame, x, y):
    correct = total = ties = 0
    for _, group in frame.groupby("user_id", sort=False):
        records = list(group[[x, y]].itertuples(index=False, name=None))
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                dx = records[i][0] - records[j][0]
                dy = records[i][1] - records[j][1]
                if dx == 0 or dy == 0:
                    ties += 1
                    continue
                total += 1
                correct += int(dx * dy > 0)
    return {
        "accuracy": correct / total if total else float("nan"),
        "n_pairs": total,
        "ties_excluded": ties,
    }


def slope_components(frame, x, y):
    numerators = []
    denominators = []
    for _, group in frame.groupby("user_id", sort=False):
        centered_x = group[x].to_numpy() - group[x].mean()
        centered_y = group[y].to_numpy() - group[y].mean()
        numerators.append(float(np.dot(centered_x, centered_y)))
        denominators.append(float(np.dot(centered_x, centered_x)))
    return np.asarray(numerators), np.asarray(denominators)


def top_bottom_components(frame, x, y):
    gaps = []
    for _, group in frame.groupby("user_id", sort=False):
        if len(group) < 2 or group[x].max() == group[x].min():
            continue
        hi = group.loc[group[x].idxmax(), y]
        lo = group.loc[group[x].idxmin(), y]
        gaps.append(float(hi - lo))
    return np.asarray(gaps)


def bootstrap_ratio(numerators, denominators, n_boot, seed):
    rng = np.random.default_rng(seed)
    n_users = len(numerators)
    samples = rng.integers(0, n_users, size=(n_boot, n_users))
    boot_num = numerators[samples].sum(axis=1)
    boot_den = denominators[samples].sum(axis=1)
    values = boot_num / boot_den
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def bootstrap_mean(values, n_boot, seed):
    rng = np.random.default_rng(seed)
    n_users = len(values)
    samples = rng.integers(0, n_users, size=(n_boot, n_users))
    estimates = values[samples].mean(axis=1)
    return [
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    ]


def summarize(frame, x, y, n_boot, seed):
    slope = fixed_effect_slope(frame, x, y)
    gap = top_bottom_gap(frame, x, y)
    slope_num, slope_den = slope_components(frame, x, y)
    gaps = top_bottom_components(frame, x, y)
    return {
        "n_rows": int(len(frame)),
        "n_users": int(frame["user_id"].nunique()),
        "fixed_effect_slope": slope,
        "fixed_effect_slope_ci95": bootstrap_ratio(
            slope_num, slope_den, n_boot, seed
        ),
        "top_minus_bottom_logp_delta": gap,
        "top_minus_bottom_ci95": bootstrap_mean(
            gaps, n_boot, seed + 1
        ),
        "pairwise_rank": pairwise_accuracy(frame, x, y),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--score-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    with open(args.rollouts, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    trained_keys, possible_steps = reconstruct_trained_keys(rows, args.seed, args.steps)
    reward = pd.DataFrame([{
        "user_id": str(row["user_id"]),
        "rollout_id": int(row["rollout_id"]),
        "value_advantage": float(row["value_advantage"]),
        "ba_advantage": float(row["ba_advantage"]),
        "value_reward": float(row["value_reward"]),
        "ba_reward": float(row["ba_reward"]),
    } for row in rows])
    reward["trained"] = [
        (uid, rid) in trained_keys
        for uid, rid in zip(reward["user_id"], reward["rollout_id"])
    ]
    reward["advantage_difference"] = (
        reward["ba_advantage"] - reward["value_advantage"]
    )

    merged = reward
    for name in ("sft_only", "v_group_opd", "ba_group_opd"):
        score = load_scores(f"{args.score_root}/{name}")
        score = score[["user_id", "rollout_id", "mean_logp"]].rename(
            columns={"mean_logp": f"mean_logp_{name}"}
        )
        merged = merged.merge(score, on=["user_id", "rollout_id"], how="inner")
    if len(merged) != len(rows):
        raise ValueError(f"Score merge retained {len(merged)} of {len(rows)} rows")

    merged["delta_v_vs_sft"] = (
        merged["mean_logp_v_group_opd"] - merged["mean_logp_sft_only"]
    )
    merged["delta_ba_vs_sft"] = (
        merged["mean_logp_ba_group_opd"] - merged["mean_logp_sft_only"]
    )
    merged["delta_ba_vs_v"] = (
        merged["mean_logp_ba_group_opd"] - merged["mean_logp_v_group_opd"]
    )

    tests = {
        "v_uptake": ("value_advantage", "delta_v_vs_sft"),
        "ba_uptake": ("ba_advantage", "delta_ba_vs_sft"),
        "differential_ba_vs_v": ("advantage_difference", "delta_ba_vs_v"),
        "v_cross_ba_reward": ("ba_advantage", "delta_v_vs_sft"),
        "ba_cross_value_reward": ("value_advantage", "delta_ba_vs_sft"),
    }
    report = {
        "n_rows": len(rows),
        "possible_complete_group_steps": possible_steps,
        "trained_steps": args.steps,
        "trained_rows": int(merged["trained"].sum()),
        "trained_users": int(merged.loc[merged["trained"], "user_id"].nunique()),
        "untrained_rows": int((~merged["trained"]).sum()),
        "untrained_users": int(merged.loc[~merged["trained"], "user_id"].nunique()),
        "tests": {},
    }
    for split_name, split in {
        "trained": merged[merged["trained"]].copy(),
        "untrained": merged[~merged["trained"]].copy(),
        "all": merged.copy(),
    }.items():
        report["tests"][split_name] = {}
        for idx, (test_name, (x, y)) in enumerate(tests.items()):
            report["tests"][split_name][test_name] = summarize(
                split, x, y, args.n_boot, args.seed + idx * 10 + len(split_name)
            )

    merged.to_csv(args.output.replace(".json", ".rows.csv"), index=False)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
