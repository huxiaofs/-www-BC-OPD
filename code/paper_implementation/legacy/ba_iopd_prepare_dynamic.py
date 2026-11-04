#!/usr/bin/env python3
"""Prepare dynamic evidence construction and all-interest teacher scoring data."""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json


def rows(patterns):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)


def build_hyp(args):
    counts = collections.defaultdict(collections.Counter)
    n_valid = collections.Counter()
    for row in rows(args.rollouts):
        if row.get("status") != "ok":
            continue
        uid = str(row["user_id"])
        n_valid[uid] += 1
        seen = set()
        for tag in row.get("interests", []):
            key = "".join(tag.lower().split())
            if key and key not in seen:
                counts[uid][tag] += 1
                seen.add(key)
    with open(args.hyp, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["user_id", "field", "tag", "count", "n_valid", "rho"])
        writer.writeheader()
        for uid, tags in counts.items():
            for tag, count in tags.items():
                writer.writerow({"user_id": uid, "field": "兴趣扩展标签", "tag": tag,
                    "count": count, "n_valid": n_valid[uid], "rho": count / n_valid[uid]})
    with open(args.uids, "w", encoding="utf-8") as handle:
        for uid in sorted(counts):
            handle.write(uid + "\n")
    print(json.dumps({"users": len(counts), "unique_interests": sum(map(len, counts.values()))}, ensure_ascii=False))


def build_inputs(args):
    edits = {(str(x["user_id"]), x["z"]): x for x in rows(args.edits)}
    unique, histories = {}, {}
    for row in rows(args.rollouts):
        if row.get("status") != "ok":
            continue
        uid = str(row["user_id"])
        histories[uid] = row.get("user_full")
        for z in row.get("interests", []):
            unique[(uid, z)] = None
    missing_history = [uid for uid, history in histories.items() if not history]
    if missing_history:
        raise ValueError(f"rollouts missing user_full for {len(missing_history)} users")
    grounded = 0
    with open(args.output, "w", encoding="utf-8") as handle:
        for uid, z in unique:
            if (uid, z) in edits:
                out = dict(edits[(uid, z)])
                out["grounded"] = True
                grounded += 1
            else:
                history = histories[uid]
                out = {"user_id": uid, "z": z, "user_full": history,
                    "user_minus": history, "user_ctl": history,
                    "grounded": False, "n_evidence": 0}
            out.update({"sample_id": uid + "::" + z, "student_interest": z,
                "mapping_method": "dynamic_all_interest"})
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(json.dumps({"total": len(unique), "grounded": grounded,
        "unanchored": len(unique) - grounded}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    hyp = sub.add_parser("hyp")
    hyp.add_argument("--rollouts", nargs="+", required=True)
    hyp.add_argument("--hyp", required=True)
    hyp.add_argument("--uids", required=True)
    hyp.set_defaults(run=build_hyp)
    inp = sub.add_parser("inputs")
    inp.add_argument("--rollouts", nargs="+", required=True)
    inp.add_argument("--edits", nargs="+", required=True)
    inp.add_argument("--output", required=True)
    inp.set_defaults(run=build_inputs)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
