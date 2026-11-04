#!/usr/bin/env python3
"""Remove stable user identifiers from small, processed CSV artifacts.

The script preserves cross-file identity consistency with deterministic,
sequential aliases. It intentionally does not emit the reverse mapping.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def raw_identity(value: str) -> str:
    parts = value.split("|")
    if len(parts) >= 4:
        return parts[1]
    return value


def replace_identity(value: str, alias: str) -> str:
    parts = value.split("|")
    if len(parts) >= 4:
        parts[1] = alias
        return "|".join(parts)
    return alias


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "user_id" not in reader.fieldnames:
            raise ValueError(f"{path} does not contain a user_id column")
        return list(reader.fieldnames), list(reader)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()

    loaded = [(path, *read_rows(path)) for path in args.inputs]
    identities = sorted(
        {
            raw_identity(row["user_id"])
            for _, _, rows in loaded
            for row in rows
        }
    )
    aliases = {
        identity: f"user_{index:06d}"
        for index, identity in enumerate(identities, start=1)
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, fieldnames, rows in loaded:
        destination = args.output_dir / path.name
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, lineterminator="\n"
            )
            writer.writeheader()
            for row in rows:
                identity = raw_identity(row["user_id"])
                row["user_id"] = replace_identity(
                    row["user_id"], aliases[identity]
                )
                writer.writerow(row)

    print(f"anonymized {len(identities)} identifiers across {len(loaded)} files")


if __name__ == "__main__":
    main()
