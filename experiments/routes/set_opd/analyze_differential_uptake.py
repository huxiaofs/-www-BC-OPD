#!/usr/bin/env python3
"""Test whether BA OPD learns reward differences beyond vanilla value OPD."""

import argparse
import glob
import json
import random
from collections import defaultdict

import numpy as np
import pandas as pd


def full_schedule_keys(rows, seed):
    rng = random.Random(seed)
    by_user = defaultdict(list)
    for row in rows:
        by_user[str(row["user_id"])].append(row)
    by_size = defaultdict(list)
    for group in by_user.values():
        group.sort(key=lambda item: int(item["rollout_id"]))
        by_size[len(group)].append(group)
    for groups in by_size.values():
        rng.shuffle(groups)
    batches = []
    while by_size[4]:
        batches.append(by_size[4].pop())
    while len(by_size[3]) >= 2:
        batches.append(by_size[3].pop() + by_size[3].pop())
    while len(by_size[2]) >= 3:
        batches.append(by_size[2].pop() + by_size[2].pop() + by_size[2].pop())
    rng.shuffle(batches)
    keys = {
        (str(row["user_id"]), int(row["rollout_id"]))
        for batch in batches for row in batch
    }
    return keys, len(batches)


def load_scores(path, name):
    files = sorted(glob.glob(path + "/shard-*.csv"))
    if not files:
        raise FileNotFoundError(f"No score shards in {path}")
    frame = pd.concat([pd.read_csv(item) for item in files], ignore_index=True)
    frame["user_id"] = frame["user_id"].astype(str)
    frame["rollout_id"] = frame["rollout_id"].astype(int)
    if frame.duplicated(["user_id", "rollout_id"]).any():
        raise ValueError(f"Duplicate keys in {path}")
    return frame[["user_id", "rollout_id", "mean_logp"]].rename(
        columns={"mean_logp": name}
    )


def user_components(frame, x, y):
    numerators, denominators, gaps = [], [], []
    for _, group in frame.groupby("user_id", sort=False):
        cx = group[x].to_numpy() - group[x].mean()
        cy = group[y].to_numpy() - group[y].mean()
        numerators.append(float(np.dot(cx, cy)))
        denominators.append(float(np.dot(cx, cx)))
        if group[x].max() > group[x].min():
            hi = group.loc[group[x].idxmax(), y]
            lo = group.loc[group[x].idxmin(), y]
            gaps.append(float(hi - lo))
    return np.asarray(numerators), np.asarray(denominators), np.asarray(gaps)


def bootstrap_ratio(num, den, n_boot, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    values = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def bootstrap_mean(values, n_boot, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def pairwise_rank(frame, x, y):
    correct = total = ties = 0
    for _, group in frame.groupby("user_id", sort=False):
        rows = list(group[[x, y]].itertuples(index=False, name=None))
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                dx, dy = rows[i][0] - rows[j][0], rows[i][1] - rows[j][1]
                if dx == 0 or dy == 0:
                    ties += 1
                    continue
                total += 1
                correct += int(dx * dy > 0)
    return {"accuracy": correct / total, "n_pairs": total, "ties": ties}


def reversal_margins(frame):
    by_user = {}
    total_pairs = 0
    correct = 0
    for uid, group in frame.groupby("user_id", sort=False):
        margins = []
        rows = list(group[[
            "value_advantage", "ba_advantage", "score_v", "score_ba"
        ]].itertuples(index=False, name=None))
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                dv = rows[i][0] - rows[j][0]
                db = rows[i][1] - rows[j][1]
                if dv == 0 or db == 0 or dv * db >= 0:
                    continue
                model_diff = (rows[i][3] - rows[j][3]) - (rows[i][2] - rows[j][2])
                margin = float(np.sign(db) * model_diff)
                margins.append(margin)
                total_pairs += 1
                correct += int(margin > 0)
        if margins:
            by_user[uid] = float(np.mean(margins))
    values = np.asarray(list(by_user.values()))
    return values, {
        "n_users": len(values),
        "n_pairs": total_pairs,
        "mean_margin": float(values.mean()) if len(values) else float("nan"),
        "pair_accuracy": correct / total_pairs if total_pairs else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--score-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    with open(args.rollouts, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    scheduled, steps = full_schedule_keys(rows, args.seed)
    reward = pd.DataFrame([{
        "user_id": str(row["user_id"]),
        "rollout_id": int(row["rollout_id"]),
        "value_advantage": float(row["value_advantage"]),
        "ba_advantage": float(row["ba_advantage"]),
    } for row in rows])
    reward["scheduled"] = [
        (uid, rid) in scheduled
        for uid, rid in zip(reward["user_id"], reward["rollout_id"])
    ]
    reward["advantage_difference"] = (
        reward["ba_advantage"] - reward["value_advantage"]
    )
    merged = reward.merge(
        load_scores(f"{args.score_root}/v_group_opd", "score_v"),
        on=["user_id", "rollout_id"], how="inner",
    ).merge(
        load_scores(f"{args.score_root}/ba_group_opd", "score_ba"),
        on=["user_id", "rollout_id"], how="inner",
    )
    if len(merged) != len(rows):
        raise ValueError(f"Merged {len(merged)} of {len(rows)} rollouts")
    trained = merged[merged["scheduled"]].copy()
    trained["score_difference"] = trained["score_ba"] - trained["score_v"]

    num, den, gaps = user_components(
        trained, "advantage_difference", "score_difference"
    )
    slope = float(num.sum() / den.sum())
    reversal_values, reversal = reversal_margins(trained)
    reversal["mean_margin_ci95"] = bootstrap_mean(
        reversal_values, args.n_boot, args.seed + 2
    ) if len(reversal_values) else [float("nan"), float("nan")]
    report = {
        "scheduled_steps": steps,
        "scheduled_rows": int(trained.shape[0]),
        "scheduled_users": int(trained.user_id.nunique()),
        "unscheduled_rows": int((~merged["scheduled"]).sum()),
        "reward_correlations": {
            "advantage": float(trained.value_advantage.corr(trained.ba_advantage)),
        },
        "primary_differential_uptake": {
            "fixed_effect_slope": slope,
            "ci95": bootstrap_ratio(num, den, args.n_boot, args.seed),
            "top_minus_bottom_gap": float(gaps.mean()),
            "top_minus_bottom_ci95": bootstrap_mean(
                gaps, args.n_boot, args.seed + 1
            ),
            "pairwise_rank": pairwise_rank(
                trained, "advantage_difference", "score_difference"
            ),
        },
        "reward_order_reversals": reversal,
        "preregistered_gate": {
            "primary": "fixed_effect_slope_ci95_lower_gt_0",
            "secondary": "reward_reversal_mean_margin_ci95_lower_gt_0",
        },
    }
    primary = report["primary_differential_uptake"]["ci95"][0] > 0
    secondary = report["reward_order_reversals"]["mean_margin_ci95"][0] > 0
    report["preregistered_gate"]["primary_pass"] = bool(primary)
    report["preregistered_gate"]["secondary_pass"] = bool(secondary)
    report["preregistered_gate"]["decision"] = (
        "PASS_FULL_EVAL" if primary else "STOP_NO_DIFFERENTIAL_UPTAKE"
    )

    merged.to_csv(args.output.replace(".json", ".rows.csv"), index=False)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
