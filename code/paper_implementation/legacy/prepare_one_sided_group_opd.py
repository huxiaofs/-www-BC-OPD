#!/usr/bin/env python3
"""Add a group-normalized one-sided behavior advantage to fixed OPD rollouts."""

import argparse
import collections
import hashlib
import json
import statistics


def zscore(values):
    mean = statistics.mean(values)
    std = statistics.pstdev(values)
    if std < 1e-12:
        return [0.0 for _ in values]
    return [(value - mean) / std for value in values]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--lambda-bc", type=float, required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()

    groups = collections.defaultdict(list)
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                groups[str(row["user_id"])].append(row)

    changed_best = 0
    sign_disagreements = 0
    behavior_gains = []
    value_costs = []
    output_rows = []
    for uid in sorted(groups):
        rows = sorted(groups[uid], key=lambda row: int(row["rollout_id"]))
        values = [float(row["value_reward"]) for row in rows]
        contrasts = [float(row["ba_reward"]) - float(row["value_reward"]) for row in rows]
        value_z = zscore(values)
        contrast_z = zscore(contrasts)
        combined = [
            value + args.lambda_bc * max(contrast, 0.0)
            for value, contrast in zip(value_z, contrast_z)
        ]
        advantage = zscore(combined)
        best_v = max(range(len(rows)), key=lambda i: (value_z[i], -int(rows[i]["rollout_id"])))
        best_g = max(range(len(rows)), key=lambda i: (advantage[i], -int(rows[i]["rollout_id"])))
        changed_best += best_v != best_g
        behavior_gains.append(contrasts[best_g] - contrasts[best_v])
        value_costs.append(values[best_g] - values[best_v])
        for row, vz, bz, adv in zip(rows, value_z, contrast_z, advantage):
            row["signed_ba_advantage_original"] = float(row["ba_advantage"])
            row["value_advantage_recomputed"] = vz
            row["behavior_contrast"] = float(row["ba_reward"]) - float(row["value_reward"])
            row["behavior_contrast_z"] = bz
            row[args.key] = adv
            # The existing trainer deliberately whitelists only value_advantage
            # and ba_advantage.  This dedicated dataset reuses ba_advantage while
            # retaining the former signed value above for auditability.
            row["ba_advantage"] = adv
            row["one_sided_lambda_bc"] = args.lambda_bc
            output_rows.append(row)
            sign_disagreements += (adv > 0) != (vz > 0)

    with open(args.output, "w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "format": "one_sided_group_opd_v1",
        "input": args.input,
        "output": args.output,
        "output_sha256": sha256(args.output),
        "lambda_bc": args.lambda_bc,
        "computed_advantage_key": args.key,
        "trainer_advantage_key": "ba_advantage",
        "users": len(groups),
        "rows": len(output_rows),
        "best_rollout_changed_users": changed_best,
        "best_rollout_changed_rate": changed_best / len(groups),
        "sign_disagreements_vs_value": sign_disagreements,
        "behavior_gain_vs_value_best_mean": statistics.mean(behavior_gains),
        "value_cost_vs_value_best_mean": statistics.mean(value_costs),
    }
    with open(args.manifest, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
