#!/usr/bin/env python3
"""Aggregate interest-level teacher scores into permutation-invariant set rewards."""
from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_jsonl(paths):
    for pattern in paths:
        for path in sorted(glob.glob(pattern)):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)


def normalized(values):
    mean = statistics.mean(values)
    std = statistics.pstdev(values)
    if std < 1e-8:
        return [0.0] * len(values)
    return [(value - mean) / std for value in values]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", nargs="+", required=True)
    parser.add_argument("--scores", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    score_by_interest = {}
    for row in load_jsonl(args.scores):
        if row.get("status") == "ok":
            score_by_interest[(str(row["user_id"]), row["z"])] = row

    output_rows = []
    for row in load_jsonl(args.rollouts):
        uid = str(row["user_id"])
        interests = list(dict.fromkeys(row.get("interests", [])))
        matched = [score_by_interest[(uid, z)] for z in interests if (uid, z) in score_by_interest]
        if interests and len(matched) != len(interests):
            missing = [z for z in interests if (uid, z) not in score_by_interest]
            raise KeyError(f"missing interest scores for {uid}: {missing}")
        out = dict(row)
        out.update({
            "n_interests": len(interests),
            "parse_valid": bool(interests),
            "value_set_reward": statistics.mean(x["value_full"] for x in matched) if matched else None,
            "ba_set_reward": statistics.mean(x["ba_reward"] for x in matched) if matched else None,
            "grounded_fraction": statistics.mean(float(x.get("grounded", True)) for x in matched) if matched else 0.0,
            "interest_rewards": [{
                "z": x["z"], "value": x["value_full"], "lift": x["behavior_lift"],
                "ba_reward": x["ba_reward"], "grounded": x.get("grounded", True),
            } for x in matched],
        })
        output_rows.append(out)

    groups = defaultdict(list)
    for row in output_rows:
        if row["parse_valid"]:
            groups[row["user_id"]].append(row)
    rank_changes = 0
    for rows in groups.values():
        value_adv = normalized([x["value_set_reward"] for x in rows])
        ba_adv = normalized([x["ba_set_reward"] for x in rows])
        for row, av, ab in zip(rows, value_adv, ba_adv):
            row["value_advantage"] = av
            row["ba_advantage"] = ab
        best_v = max(rows, key=lambda x: x["value_set_reward"])
        best_ba = max(rows, key=lambda x: x["ba_set_reward"])
        for row in rows:
            row["is_value_best"] = row is best_v
            row["is_ba_best"] = row is best_ba
        rank_changes += best_v["rollout_id"] != best_ba["rollout_id"]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    valid = [x for x in output_rows if x["parse_valid"]]
    print(json.dumps({
        "rollouts": len(output_rows), "valid_rollouts": len(valid), "users": len(groups),
        "users_with_ge2_valid": sum(len(v) >= 2 for v in groups.values()),
        "value_vs_ba_best_changed": rank_changes,
        "mean_grounded_fraction": statistics.mean(x["grounded_fraction"] for x in valid),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
