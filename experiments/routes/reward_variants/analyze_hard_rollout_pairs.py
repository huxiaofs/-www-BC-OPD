#!/usr/bin/env python3
"""Audit behavior-contrastive hard pairs among fixed student rollouts."""

import argparse
import collections
import itertools
import json
import statistics


def zscore(xs):
    mean = statistics.mean(xs)
    std = statistics.pstdev(xs)
    return [0.0] * len(xs) if std < 1e-12 else [(x - mean) / std for x in xs]


def pct(xs, q):
    if not xs:
        return None
    ys = sorted(xs)
    pos = (len(ys) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (ys[hi] - ys[lo]) * (pos - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    groups = collections.defaultdict(list)
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                row["value"] = float(row["value_reward"])
                row["behavior"] = float(row["ba_reward"]) - row["value"]
                groups[str(row["user_id"])].append(row)

    prepared = {}
    all_pairs = []
    for uid, rows in groups.items():
        rows.sort(key=lambda x: int(x["rollout_id"]))
        vz = zscore([x["value"] for x in rows])
        bz = zscore([x["behavior"] for x in rows])
        for row, v, b in zip(rows, vz, bz):
            row["value_z"] = v
            row["behavior_z"] = b
        prepared[uid] = rows
        for a, b in itertools.combinations(rows, 2):
            if a["behavior"] >= b["behavior"]:
                high, low = a, b
            else:
                high, low = b, a
            all_pairs.append({
                "user_id": uid,
                "high_rollout": int(high["rollout_id"]),
                "low_rollout": int(low["rollout_id"]),
                "abs_value_gap_z": abs(high["value_z"] - low["value_z"]),
                "behavior_gap_z": high["behavior_z"] - low["behavior_z"],
                "value_delta_raw": high["value"] - low["value"],
                "behavior_delta_raw": high["behavior"] - low["behavior"],
            })

    grid = []
    for vmax in (0.25, 0.5, 0.75, 1.0, 1.5):
        for bmin in (0.5, 1.0, 1.5, 2.0):
            eligible = [p for p in all_pairs if p["abs_value_gap_z"] <= vmax and p["behavior_gap_z"] >= bmin]
            users = {p["user_id"] for p in eligible}
            grid.append({
                "max_abs_value_gap_z": vmax,
                "min_behavior_gap_z": bmin,
                "pairs": len(eligible),
                "users": len(users),
                "user_rate": len(users) / len(prepared),
                "mean_behavior_gap_raw": statistics.mean([p["behavior_delta_raw"] for p in eligible]) if eligible else None,
                "mean_value_delta_raw": statistics.mean([p["value_delta_raw"] for p in eligible]) if eligible else None,
                "positive_value_delta_rate": statistics.mean([p["value_delta_raw"] > 0 for p in eligible]) if eligible else None,
            })

    # One strongest pair per user under a moderately strict value-matching rule.
    selected = []
    for uid in prepared:
        cand = [p for p in all_pairs if p["user_id"] == uid and p["abs_value_gap_z"] <= 0.75]
        if cand:
            selected.append(max(cand, key=lambda p: (p["behavior_gap_z"], -p["abs_value_gap_z"])))

    out = {
        "users": len(prepared),
        "rows": sum(len(x) for x in prepared.values()),
        "all_pairs": len(all_pairs),
        "grid": grid,
        "selected_rule": {"max_abs_value_gap_z": 0.75, "one_pair_per_user": True},
        "selected": {
            "pairs": len(selected),
            "behavior_gap_z_median": pct([p["behavior_gap_z"] for p in selected], 0.5),
            "behavior_gap_raw_mean": statistics.mean([p["behavior_delta_raw"] for p in selected]) if selected else None,
            "value_delta_raw_mean": statistics.mean([p["value_delta_raw"] for p in selected]) if selected else None,
            "value_delta_raw_median": pct([p["value_delta_raw"] for p in selected], 0.5),
            "higher_behavior_also_higher_value_rate": statistics.mean([p["value_delta_raw"] > 0 for p in selected]) if selected else None,
        },
        "selected_pairs": selected,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in out.items() if k != "selected_pairs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
