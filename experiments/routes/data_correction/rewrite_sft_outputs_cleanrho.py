#!/usr/bin/env python3
"""Keep existing SFT instructions byte-for-byte and rewrite only clean-rho outputs.

This avoids mixing support-label correction with nondeterministic reconstruction of
the user-history prompt.  Rows with count > n_valid or rho outside [0, 1] are
excluded because their true marginal support cannot be recovered from aggregates.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
from pathlib import Path

FIELD_ORDER = ["兴趣标签", "推荐兴趣标签", "兴趣扩展标签", "内容向兴趣列表"]


def load_consensus(path: str, threshold: float, max_tags: int) -> tuple[dict, dict]:
    per_user = collections.defaultdict(lambda: collections.defaultdict(list))
    stats = collections.Counter()
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            count = int(row["count"])
            n_valid = int(row["n_valid"])
            rho = float(row["rho"])
            if count > n_valid or not (0.0 <= rho <= 1.0):
                stats["invalid_support_rows"] += 1
                continue
            if rho < threshold or row["field"] not in FIELD_ORDER:
                continue
            per_user[row["user_id"]][row["field"]].append((row["tag"], rho))

    consensus = {}
    for uid, fields in per_user.items():
        consensus[uid] = {}
        for field in FIELD_ORDER:
            ranked = sorted(fields.get(field, []), key=lambda x: -x[1])
            seen, tags = set(), []
            for tag, _ in ranked:
                if tag in seen:
                    continue
                seen.add(tag)
                tags.append(tag)
                if len(tags) >= max_tags:
                    break
            consensus[uid][field] = tags
    stats["users_with_consensus"] = len(consensus)
    return consensus, dict(stats)


def build_output(fields: dict) -> str:
    return "\n".join(f"{field}：{'、'.join(fields.get(field, []))}" for field in FIELD_ORDER)


def parse_output(text: str) -> dict:
    result = {}
    for line in text.splitlines():
        sep = "：" if "：" in line else ":"
        if sep not in line:
            continue
        field, values = line.split(sep, 1)
        result[field.strip()] = [x.strip() for x in values.split("、") if x.strip()]
    return result


def rewrite_one(old_path: str, new_path: str, consensus: dict) -> dict:
    output_path = Path(new_path)
    tmp_path = output_path.with_suffix(output_path.suffix + ".building")
    stats = collections.Counter()
    removed = collections.Counter()
    added = collections.Counter()
    examples = []

    with open(old_path, encoding="utf-8") as src, open(tmp_path, "w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            uid = str(row.get("user_id"))
            stats["rows"] += 1
            fields = consensus.get(uid)
            if fields is None:
                stats["missing_consensus"] += 1
                raise RuntimeError(f"missing clean consensus for user {uid}")
            old_output = row.get("output", "")
            new_output = build_output(fields)
            if old_output != new_output:
                stats["changed_users"] += 1
                old_fields = parse_output(old_output)
                example = {"user_id": uid, "removed": {}, "added": {}}
                for field in FIELD_ORDER:
                    old_tags = old_fields.get(field, [])
                    new_tags = fields.get(field, [])
                    rem = [tag for tag in old_tags if tag not in new_tags]
                    add = [tag for tag in new_tags if tag not in old_tags]
                    removed[field] += len(rem)
                    added[field] += len(add)
                    if rem:
                        example["removed"][field] = rem
                    if add:
                        example["added"][field] = add
                if len(examples) < 10:
                    examples.append(example)
            row["output"] = new_output
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")

    os.replace(tmp_path, output_path)
    return {
        "old_path": old_path,
        "new_path": new_path,
        "counts": dict(stats),
        "removed": dict(removed),
        "added": dict(added),
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyp", required=True)
    parser.add_argument("--rho-threshold", type=float, default=0.5)
    parser.add_argument("--max-tags", type=int, default=14)
    parser.add_argument("--old-train", required=True)
    parser.add_argument("--new-train", required=True)
    parser.add_argument("--old-test", required=True)
    parser.add_argument("--new-test", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    consensus, load_stats = load_consensus(args.hyp, args.rho_threshold, args.max_tags)
    report = {
        "config": {
            "hyp": args.hyp,
            "rho_threshold": args.rho_threshold,
            "max_tags": args.max_tags,
        },
        "load_stats": load_stats,
        "train": rewrite_one(args.old_train, args.new_train, consensus),
        "test": rewrite_one(args.old_test, args.new_test, consensus),
    }
    Path(args.summary).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
