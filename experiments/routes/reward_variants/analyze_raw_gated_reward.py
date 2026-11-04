#!/usr/bin/env python3
"""Audit raw candidate-gated behavior rewards against independent future logs.

The script joins the fixed OPD rollout pool to candidate-level teacher
intervention scores, constructs

    G_tau(S) = |S|^-1 sum_z [B(z) - tau]_+,

and asks whether G adds within-user predictive information beyond the general
teacher value V.  Future-log matching is reported both exactly and with a
conservative containment rule; the latter is diagnostic rather than a paper
metric.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import statistics
from pathlib import Path


def norm(value: str) -> str:
    return "".join((value or "").strip().lower().split())


def zscore(values: list[float]) -> list[float]:
    mean = statistics.mean(values)
    std = statistics.pstdev(values)
    if std < 1e-12:
        return [0.0] * len(values)
    return [(value - mean) / std for value in values]


def solve_2x2(x1: list[float], x2: list[float], y: list[float]) -> tuple[float, float]:
    a = sum(v * v for v in x1)
    b = sum(v * w for v, w in zip(x1, x2))
    c = sum(v * v for v in x2)
    d = sum(v * t for v, t in zip(x1, y))
    e = sum(v * t for v, t in zip(x2, y))
    det = a * c - b * b
    if abs(det) < 1e-12:
        return float("nan"), float("nan")
    return (d * c - b * e) / det, (a * e - b * d) / det


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def bootstrap_coefficients(
    groups: dict[str, list[dict]], outcome: str, n_boot: int, seed: int
) -> dict:
    users = list(groups)

    def estimate(sampled: list[str]) -> tuple[float, float]:
        xv, xg, yy = [], [], []
        for uid in sampled:
            rows = groups[uid]
            vs = zscore([row["value"] for row in rows])
            gs = zscore([row["g"] for row in rows])
            ys = [row[outcome] for row in rows]
            ym = statistics.mean(ys)
            xv.extend(vs)
            xg.extend(gs)
            yy.extend(value - ym for value in ys)
        return solve_2x2(xv, xg, yy)

    point = estimate(users)
    rng = random.Random(seed)
    bv, bg = [], []
    for _ in range(n_boot):
        value, gated = estimate([users[rng.randrange(len(users))] for _ in users])
        if math.isfinite(value) and math.isfinite(gated):
            bv.append(value)
            bg.append(gated)
    return {
        "coef_value": point[0],
        "coef_gated": point[1],
        "coef_value_ci95": [percentile(bv, 0.025), percentile(bv, 0.975)],
        "coef_gated_ci95": [percentile(bg, 0.025), percentile(bg, 0.975)],
        "bootstrap_draws": len(bg),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", required=True)
    parser.add_argument("--set-rewards", required=True)
    parser.add_argument("--future", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tau", type=float, default=0.0)
    parser.add_argument("--lambda-bc", type=float, default=0.2)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261016)
    args = parser.parse_args()

    pool_keys = set()
    with open(args.pool, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            pool_keys.add((str(row["user_id"]), int(row["rollout_id"])))
    users = {uid for uid, _ in pool_keys}

    future: dict[str, set[str]] = collections.defaultdict(set)
    with open(args.future, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            uid = str(row["user_id"])
            if uid in users:
                tag = norm(row["tag"])
                if tag:
                    future[uid].add(tag)

    groups: dict[str, list[dict]] = collections.defaultdict(list)
    candidate_lifts = []
    with open(args.set_rewards, encoding="utf-8") as handle:
        for line in handle:
            source = json.loads(line)
            key = (str(source["user_id"]), int(source["rollout_id"]))
            if key not in pool_keys:
                continue
            interests = [norm(value) for value in source.get("interests", []) if norm(value)]
            rewards = source.get("interest_rewards", [])
            lifts = [float(item.get("lift", 0.0) or 0.0) for item in rewards]
            candidate_lifts.extend(lifts)
            denominator = max(1, int(source.get("n_interests", len(interests))))
            gated = sum(max(value - args.tau, 0.0) for value in lifts) / denominator
            future_tags = future.get(key[0], set())
            exact_hits = sum(tag in future_tags for tag in interests)
            # Conservative diagnostic: require at least two CJK/Latin characters
            # and allow containment in either direction.
            soft_hits = 0
            for tag in interests:
                soft_hits += any(
                    min(len(tag), len(future_tag)) >= 2
                    and (tag in future_tag or future_tag in tag)
                    for future_tag in future_tags
                )
            groups[key[0]].append(
                {
                    "rollout_id": key[1],
                    "value": float(source["value_set_reward"]),
                    "g": gated,
                    "n_interests": len(interests),
                    "future_exact_hits": float(exact_hits),
                    "future_exact_hit": float(exact_hits > 0),
                    "future_exact_precision": exact_hits / len(interests) if interests else 0.0,
                    "future_soft_hits": float(soft_hits),
                    "future_soft_hit": float(soft_hits > 0),
                    "future_soft_precision": soft_hits / len(interests) if interests else 0.0,
                }
            )
    groups = {
        uid: sorted(rows, key=lambda row: row["rollout_id"])
        for uid, rows in groups.items()
        if len(rows) >= 2
    }

    outcomes = [
        "future_exact_hits",
        "future_exact_hit",
        "future_exact_precision",
        "future_soft_hits",
        "future_soft_hit",
        "future_soft_precision",
    ]
    regressions = {
        outcome: bootstrap_coefficients(groups, outcome, args.n_boot, args.seed + i)
        for i, outcome in enumerate(outcomes)
    }

    choice = {outcome: [] for outcome in outcomes}
    changed = 0
    for rows in groups.values():
        zv = zscore([row["value"] for row in rows])
        zg = zscore([row["g"] for row in rows])
        combined = [v + args.lambda_bc * g for v, g in zip(zv, zg)]
        value_best = max(range(len(rows)), key=lambda i: (zv[i], -rows[i]["rollout_id"]))
        gated_best = max(range(len(rows)), key=lambda i: (combined[i], -rows[i]["rollout_id"]))
        changed += value_best != gated_best
        for outcome in outcomes:
            choice[outcome].append(rows[gated_best][outcome] - rows[value_best][outcome])

    positive_lifts = [value for value in candidate_lifts if value > 0]
    result = {
        "inputs": {
            "pool": args.pool,
            "set_rewards": args.set_rewards,
            "future": args.future,
            "tau": args.tau,
            "lambda_bc": args.lambda_bc,
        },
        "coverage": {
            "users": len(groups),
            "users_with_future": sum(uid in future for uid in groups),
            "rollouts": sum(len(rows) for rows in groups.values()),
            "rollouts_g_positive": sum(row["g"] > 0 for rows in groups.values() for row in rows),
            "users_g_nonconstant": sum(
                len({round(row["g"], 12) for row in rows}) > 1 for rows in groups.values()
            ),
            "candidate_lifts": len(candidate_lifts),
            "candidate_positive_rate": statistics.mean(value > 0 for value in candidate_lifts),
            "positive_lift_quantiles": {
                str(q): percentile(positive_lifts, q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            },
        },
        "incremental_prediction_with_user_fixed_effects": regressions,
        "best_rollout_comparison": {
            "changed_users": changed,
            "changed_rate": changed / len(groups),
            **{
                outcome: {
                    "mean_diff": statistics.mean(values),
                    "positive_rate": statistics.mean(value > 0 for value in values),
                }
                for outcome, values in choice.items()
            },
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
