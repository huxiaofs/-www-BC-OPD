#!/usr/bin/env python3
"""Create value-matched behavior-contrastive OPD advantages."""

import argparse
import collections
import hashlib
import itertools
import json
import statistics


def zscore(xs):
    mean = statistics.mean(xs)
    std = statistics.pstdev(xs)
    return [0.0] * len(xs) if std < 1e-12 else [(x - mean) / std for x in xs]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_pair(rows, max_value_gap, min_behavior_gap):
    candidates = []
    for i, j in itertools.combinations(range(len(rows)), 2):
        if rows[i]["behavior_z"] >= rows[j]["behavior_z"]:
            hi, lo = i, j
        else:
            hi, lo = j, i
        value_gap = abs(rows[hi]["value_z"] - rows[lo]["value_z"])
        behavior_gap = rows[hi]["behavior_z"] - rows[lo]["behavior_z"]
        if value_gap <= max_value_gap and behavior_gap >= min_behavior_gap:
            candidates.append((behavior_gap, -value_gap, hi, lo))
    if not candidates:
        return None
    _, _, hi, lo = max(candidates)
    return hi, lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pair-lambda", type=float, required=True)
    ap.add_argument("--max-value-gap-z", type=float, default=0.75)
    ap.add_argument("--min-behavior-gap-z", type=float, default=1.0)
    args = ap.parse_args()

    groups = collections.defaultdict(list)
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                groups[str(row["user_id"])].append(row)

    output_rows = []
    selected = []
    sign_flips = 0
    pair_order_before = pair_order_after = 0
    bonus_values = []
    for uid in sorted(groups):
        rows = sorted(groups[uid], key=lambda x: int(x["rollout_id"]))
        values = [float(x["value_reward"]) for x in rows]
        behavior = [float(x["ba_reward"]) - float(x["value_reward"]) for x in rows]
        vz, bz = zscore(values), zscore(behavior)
        for row, v, b in zip(rows, vz, bz):
            row["value_z"] = v
            row["behavior_z"] = b
        pair = select_pair(rows, args.max_value_gap_z, args.min_behavior_gap_z)
        bonus = [0.0] * len(rows)
        if pair is not None:
            hi, lo = pair
            bonus[hi], bonus[lo] = 1.0, -1.0
            pair_order_before += vz[hi] > vz[lo]
            selected.append({
                "user_id": uid,
                "high_behavior_rollout": int(rows[hi]["rollout_id"]),
                "low_behavior_rollout": int(rows[lo]["rollout_id"]),
                "value_gap_z": abs(vz[hi] - vz[lo]),
                "value_delta_raw": values[hi] - values[lo],
                "behavior_gap_z": bz[hi] - bz[lo],
                "behavior_delta_raw": behavior[hi] - behavior[lo],
            })
        combined = [v + args.pair_lambda * m for v, m in zip(vz, bonus)]
        if pair is not None:
            pair_order_after += combined[pair[0]] > combined[pair[1]]
        for row, v, b, m, adv in zip(rows, vz, bz, bonus, combined):
            out = dict(row)
            out["signed_ba_advantage_original"] = float(row["ba_advantage"])
            out["value_advantage_recomputed"] = v
            out["behavior_contrast"] = float(row["ba_reward"]) - float(row["value_reward"])
            out["behavior_contrast_z"] = b
            out["hardpair_bonus"] = m
            out["hardpair_bc_advantage"] = adv
            out["ba_advantage"] = adv
            output_rows.append(out)
            bonus_values.append(args.pair_lambda * m)
            sign_flips += (adv > 0) != (v > 0)

    with open(args.output, "w", encoding="utf-8") as f:
        for row in output_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "format": "value_matched_hardpair_bc_opd_v1",
        "input": args.input,
        "output": args.output,
        "output_sha256": sha256(args.output),
        "users": len(groups),
        "rows": len(output_rows),
        "pair_lambda": args.pair_lambda,
        "max_value_gap_z": args.max_value_gap_z,
        "min_behavior_gap_z": args.min_behavior_gap_z,
        "hardpair_users": len(selected),
        "hardpair_user_rate": len(selected) / len(groups),
        "pair_behavior_preferred_before": pair_order_before,
        "pair_behavior_preferred_after": pair_order_after,
        "pair_behavior_preferred_before_rate": pair_order_before / len(selected),
        "pair_behavior_preferred_after_rate": pair_order_after / len(selected),
        "sign_flips_vs_value": sign_flips,
        "bonus_rms": (statistics.mean(x * x for x in bonus_values)) ** 0.5,
        "mean_behavior_gap_raw": statistics.mean(x["behavior_delta_raw"] for x in selected),
        "mean_value_delta_raw": statistics.mean(x["value_delta_raw"] for x in selected),
        "selected_pairs": selected,
    }
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "selected_pairs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
