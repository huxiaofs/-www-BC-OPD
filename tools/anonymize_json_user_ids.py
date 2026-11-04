#!/usr/bin/env python3
"""Replace every JSON user_id value with a deterministic sequential alias."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def collect(node: Any, identities: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "user_id":
                identities.add(str(value))
            else:
                collect(value, identities)
    elif isinstance(node, list):
        for value in node:
            collect(value, identities)


def replace(node: Any, aliases: dict[str, str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "user_id":
                node[key] = aliases[str(value)]
            else:
                replace(value, aliases)
    elif isinstance(node, list):
        for value in node:
            replace(value, aliases)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.path.read_text(encoding="utf-8"))
    identities: set[str] = set()
    collect(payload, identities)
    aliases = {
        identity: f"user_{index:06d}"
        for index, identity in enumerate(sorted(identities), start=1)
    }
    replace(payload, aliases)
    args.path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"anonymized {len(identities)} identifiers in {args.path}")


if __name__ == "__main__":
    main()
