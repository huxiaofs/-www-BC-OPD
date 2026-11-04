#!/usr/bin/env python3
"""Construct target-deleted and matched-control-deleted histories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bcopd.editing import BehaviorEvent, build_matched_edit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Mapped history JSONL")
    parser.add_argument("--output", required=True, help="Candidate edit JSONL")
    parser.add_argument("--max-control-gap-days", type=float, default=90.0)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"candidates": 0, "valid": 0, "invalid": 0}
    with open(args.input, encoding="utf-8") as source, output.open("w", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            events = [BehaviorEvent(**event) for event in row.get("events", [])]
            for candidate in row.get("candidates", []):
                edit = build_matched_edit(
                    events,
                    str(candidate["interest"]),
                    candidate.get("evidence_event_ids", []),
                    candidate.get("related_event_ids", []),
                    args.max_control_gap_days,
                )
                record = {
                    "user_id": str(row["user_id"]),
                    "interest": edit.interest,
                    "target_event_ids": list(edit.target_event_ids),
                    "control_event_ids": list(edit.control_event_ids),
                    "valid": edit.valid,
                    "reason": edit.reason,
                }
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["candidates"] += 1
                counts["valid" if edit.valid else "invalid"] += 1
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
