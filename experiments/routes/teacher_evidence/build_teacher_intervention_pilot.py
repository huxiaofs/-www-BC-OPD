#!/usr/bin/env python3
"""Select a deterministic user-stratified pilot from strict BC interventions."""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-users", type=int, default=200)
    parser.add_argument("--max-interests-per-user", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261004)
    args = parser.parse_args()

    by_user: dict[str, list[dict]] = collections.defaultdict(list)
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            by_user[str(row["user_id"])].append(row)

    rng = random.Random(args.seed)
    eligible = sorted(by_user)
    selected_users = rng.sample(eligible, min(args.sample_users, len(eligible)))
    selected: list[dict] = []
    for uid in selected_users:
        rows = sorted(
            by_user[uid],
            key=lambda row: (
                -float(row.get("teacher_rho", 0.0)),
                -int(row.get("n_evidence", 0)),
                str(row.get("z", "")),
            ),
        )[: args.max_interests_per_user]
        for row in rows:
            selected.append(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "eligible_users": len(eligible),
                "selected_users": len(selected_users),
                "selected_interventions": len(selected),
                "max_interests_per_user": args.max_interests_per_user,
                "seed": args.seed,
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
