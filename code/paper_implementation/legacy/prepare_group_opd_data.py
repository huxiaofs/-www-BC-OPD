#!/usr/bin/env python3
"""Build the strict-user rollout table for the response-level OPD gate."""

import argparse
import collections
import hashlib
import json
import os
import statistics


def jsonl_rows(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-rewards", required=True)
    parser.add_argument("--strict-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--world-size", type=int, default=6)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=False)
    with open(args.strict_manifest, encoding="utf-8") as handle:
        strict_manifest = json.load(handle)
    excluded = set(map(str, strict_manifest["excluded_user_ids"]))

    grouped = collections.defaultdict(list)
    for row in jsonl_rows(args.set_rewards):
        uid = str(row["user_id"])
        if uid in excluded:
            continue
        if row.get("status") != "ok" or not row.get("parse_valid"):
            continue
        if row.get("value_advantage") is None or row.get("ba_advantage") is None:
            continue
        grouped[uid].append(row)

    # A singleton group has zero normalized advantage and therefore contributes
    # no policy-gradient signal.  Excluding it keeps both reward arms identical.
    grouped = {uid: rows for uid, rows in grouped.items() if len(rows) >= 2}
    output_rows = []
    for uid in sorted(grouped, key=lambda x: (len(x), x)):
        for row in sorted(grouped[uid], key=lambda x: int(x["rollout_id"])):
            output_rows.append({
                "user_id": uid,
                "rollout_id": int(row["rollout_id"]),
                "user_full": row["user_full"],
                "response": row["raw"],
                "interests": row["interests"],
                "value_reward": float(row["value_set_reward"]),
                "ba_reward": float(row["ba_set_reward"]),
                "value_advantage": float(row["value_advantage"]),
                "ba_advantage": float(row["ba_advantage"]),
                "grounded_fraction": float(row["grounded_fraction"]),
            })

    output_path = os.path.join(args.output_dir, "rollouts.jsonl")
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    v_adv = [row["value_advantage"] for row in output_rows]
    ba_adv = [row["ba_advantage"] for row in output_rows]
    group_sizes = collections.Counter(len(rows) for rows in grouped.values())
    manifest = {
        "format": "behavior_anchored_group_opd_v1",
        "source_set_rewards": os.path.realpath(args.set_rewards),
        "strict_manifest": os.path.realpath(args.strict_manifest),
        "world_size": args.world_size,
        "users": len(grouped),
        "rows": len(output_rows),
        "group_sizes": dict(sorted(group_sizes.items())),
        "reward_arms": {
            "value": "value_advantage",
            "behavior_anchored": "ba_advantage",
        },
        "value_advantage": {
            "mean": statistics.mean(v_adv),
            "pstdev": statistics.pstdev(v_adv),
            "min": min(v_adv),
            "max": max(v_adv),
        },
        "ba_advantage": {
            "mean": statistics.mean(ba_adv),
            "pstdev": statistics.pstdev(ba_adv),
            "min": min(ba_adv),
            "max": max(ba_adv),
        },
        "sign_disagreements": sum((x > 0) != (y > 0) for x, y in zip(v_adv, ba_adv)),
        "mean_abs_advantage_difference": statistics.mean(
            abs(x - y) for x, y in zip(v_adv, ba_adv)
        ),
    }
    manifest["rollouts_sha256"] = sha256(output_path)
    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
