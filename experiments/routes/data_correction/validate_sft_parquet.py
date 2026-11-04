#!/usr/bin/env python3
"""逐行核对 SFT JSONL 与 OpenOneRec Parquet 转换结果。"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from jsonl_to_parquet import split_instruction


def source_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def parquet_rows(file_list):
    paths = json.loads(Path(file_list).read_text(encoding="utf-8"))
    for path in paths:
        yield from pq.read_table(path).to_pylist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--file-list", required=True)
    args = parser.parse_args()

    src = source_rows(args.jsonl)
    packed = parquet_rows(args.file_list)
    seen = set()
    count = 0
    for count, (left, right) in enumerate(zip(src, packed), 1):
        messages = json.loads(right["messages"])
        metadata = json.loads(right["metadata"])
        system, user = split_instruction(left["instruction"])
        expected = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": left["output"]},
        ]
        assert messages == expected, f"messages mismatch at row {count}"
        assert str(metadata.get("user_id", "")) == str(left.get("user_id", "")), (
            f"user_id mismatch at row {count}"
        )
        uid = str(left.get("user_id", ""))
        assert uid not in seen, f"duplicate user_id at row {count}: {uid}"
        seen.add(uid)

    try:
        next(src)
        raise AssertionError("source has more rows than parquet")
    except StopIteration:
        pass
    try:
        next(packed)
        raise AssertionError("parquet has more rows than source")
    except StopIteration:
        pass
    print(json.dumps({"status": "PASS", "rows": count, "unique_users": len(seen)}))


if __name__ == "__main__":
    main()
