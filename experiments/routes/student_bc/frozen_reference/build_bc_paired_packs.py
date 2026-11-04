#!/usr/bin/env python3
"""Build one user-balanced epoch of paired, token-budgeted BC packs.

For each user, select exactly one (user, interest) pair deterministically.  Each
pair contributes three isolated chat sequences: full history, target-evidence
deletion, and matched control deletion.  All branches use the same complete SFT
assistant response; the BC loss later masks only the tokens of ``z`` inside the
``兴趣扩展标签`` field.  This preserves the deployed four-field output context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def stable_score(seed: int, user_id: str, interest: str) -> bytes:
    payload = f"{seed}\0{user_id}\0{interest}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


def select_one_per_user(path: Path, seed: int):
    selected = {}
    candidates_per_user = Counter()
    total = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            uid = str(row["user_id"])
            score = stable_score(seed, uid, str(row["z"]))
            candidates_per_user[uid] += 1
            total += 1
            current = selected.get(uid)
            if current is None or score < current[0]:
                selected[uid] = (score, row)
    rows = [item[1] for item in selected.values()]
    return rows, candidates_per_user, total


def attach_sft_messages(rows, file_list_path: Path, drop_missing=False):
    """Attach the full user prompt and complete assistant target from SFT data."""
    needed = {str(row["user_id"]) for row in rows}
    parquet_files = json.loads(file_list_path.read_text(encoding="utf-8"))
    found = {}
    for path in parquet_files:
        table = pq.read_table(path, columns=["messages", "metadata"])
        for item in table.to_pylist():
            metadata = json.loads(item["metadata"])
            uid = str(metadata["user_id"])
            if uid not in needed or uid in found:
                continue
            messages = json.loads(item["messages"])
            users = [message["content"] for message in messages if message["role"] == "user"]
            assistants = [
                message["content"] for message in messages if message["role"] == "assistant"
            ]
            if len(users) != 1 or len(assistants) != 1:
                raise ValueError(
                    f"Expected one user and one assistant message for uid={uid}, "
                    f"got users={len(users)} assistants={len(assistants)}"
                )
            found[uid] = (users[0], assistants[0])
        if len(found) == len(needed):
            break
    missing = sorted(needed - set(found))
    if missing:
        if not drop_missing:
            raise ValueError(f"Missing full histories for {len(missing)} users; examples={missing[:10]}")
        print(
            f"[full-history] dropping {len(missing)} users absent from SFT parquet; "
            f"examples={missing[:10]}", flush=True,
        )
        rows[:] = [row for row in rows if str(row["user_id"]) not in set(missing)]
    for row in rows:
        uid = str(row["user_id"])
        if uid not in found:
            continue
        parquet_user, assistant_target = found[uid]
        # Preserve the full history from which user_minus/user_ctl were derived.
        # The clean-rho parquet may contain a separately sampled rendering of
        # the same user's logs, so replacing only user_full would break the
        # matched intervention triplet.
        if not row.get("user_full"):
            row["user_full"] = parquet_user
        row["assistant_target"] = assistant_target
        field_prefix = f'{row.get("z_field", "兴趣扩展标签")}：'
        field_lines = [
            line for line in assistant_target.splitlines() if line.startswith(field_prefix)
        ]
        if len(field_lines) != 1 or row["z"] not in field_lines[0][len(field_prefix):]:
            raise ValueError(
                f"BC target z is absent from its SFT field for uid={uid}, z={row['z']}"
            )
    print(
        f"[sft-messages] attached={len(found)} from {len(parquet_files)} SFT shards",
        flush=True,
    )
    return missing


def chat_text(tokenizer, system: str, user_text: str, assistant_target: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_target},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return text + (tokenizer.pad_token or "")


def add_lengths(rows, tokenizer, system: str, batch_size: int):
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        texts = []
        for row in batch:
            target = row["assistant_target"]
            texts.append(chat_text(tokenizer, system, row["user_full"], target))
            texts.append(chat_text(tokenizer, system, row["user_minus"], target))
            texts.append(chat_text(tokenizer, system, row["user_ctl"], target))
        enc = tokenizer(
            texts,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_length=True,
        )
        lengths = enc["length"]
        for i, row in enumerate(batch):
            row["len_full"] = int(lengths[3 * i])
            row["len_minus"] = int(lengths[3 * i + 1])
            row["len_ctl"] = int(lengths[3 * i + 2])
            row["pair_tokens"] = row["len_full"] + row["len_minus"] + row["len_ctl"]
            row["pack_tokens"] = max(row["len_full"], row["len_minus"], row["len_ctl"])
        if start == 0 or (start // batch_size) % 100 == 0:
            print(f"[tokenize] {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)


def two_sided_pack(rows, capacity: int):
    """Largest-plus-smallest packing with deterministic ordering and O(n log n)."""
    ordered = sorted(
        rows,
        key=lambda x: (x["pack_tokens"], str(x["user_id"]), str(x["z"])),
    )
    lo = 0
    hi = len(ordered) - 1
    packs = []
    while lo <= hi:
        largest = ordered[hi]
        hi -= 1
        entries = [largest]
        used = largest["pack_tokens"]
        while lo <= hi and used + ordered[lo]["pack_tokens"] <= capacity:
            entries.append(ordered[lo])
            used += ordered[lo]["pack_tokens"]
            lo += 1
        full_tokens = sum(entry["len_full"] for entry in entries)
        minus_tokens = sum(entry["len_minus"] for entry in entries)
        control_tokens = sum(entry["len_ctl"] for entry in entries)
        packs.append({
            "token_count": used,
            "capacity_tokens": used,
            "full_tokens": full_tokens,
            "minus_tokens": minus_tokens,
            "control_tokens": control_tokens,
            "entries": entries,
        })
    return packs


def distribute_packs(packs, world_size: int, packs_per_step: int, seed: int):
    rng = random.Random(seed)
    rng.shuffle(packs)
    by_rank = [[] for _ in range(world_size)]
    token_totals = [0] * world_size
    for i, pack in enumerate(packs):
        rank = i % world_size
        pack["pack_id"] = i
        pack["is_padding_repeat"] = False
        by_rank[rank].append(pack)
        token_totals[rank] += pack["token_count"]

    target = max(len(rank_packs) for rank_packs in by_rank)
    if target % packs_per_step:
        target += packs_per_step - target % packs_per_step
    repeated_packs = 0
    repeated_entries = 0
    for rank, rank_packs in enumerate(by_rank):
        originals = list(rank_packs)
        i = 0
        while len(rank_packs) < target:
            source = originals[i % len(originals)]
            duplicate = {
                "pack_id": source["pack_id"],
                "token_count": source["token_count"],
                "capacity_tokens": source["capacity_tokens"],
                "full_tokens": source["full_tokens"],
                "minus_tokens": source["minus_tokens"],
                "control_tokens": source["control_tokens"],
                "entries": source["entries"],
                "is_padding_repeat": True,
            }
            rank_packs.append(duplicate)
            token_totals[rank] += duplicate["token_count"]
            repeated_packs += 1
            repeated_entries += len(duplicate["entries"])
            i += 1
    return by_rank, token_totals, repeated_packs, repeated_entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--system-prompt", required=True)
    parser.add_argument(
        "--sft-file-list",
        default=None,
        help="SFT parquet file_list.json used to attach user_full and assistant_target",
    )
    parser.add_argument("--drop-missing-full", action="store_true",
                        help="Drop BC users absent from the final SFT parquet and report them")
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--world-size", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--packs-per-step", type=int, default=1)
    parser.add_argument("--tokenize-batch-size", type=int, default=16)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, candidate_counts, total_pairs = select_one_per_user(input_path, args.seed)
    dropped_missing_full = []
    if not args.sft_file_list:
        raise SystemExit("provide --sft-file-list to attach the complete SFT assistant target")
    dropped_missing_full = attach_sft_messages(
        rows, Path(args.sft_file_list), args.drop_missing_full
    )
    print(
        f"[select] source_pairs={total_pairs} selected_users={len(rows)} "
        f"candidate_hist={dict(sorted(Counter(candidate_counts.values()).items()))}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    system = Path(args.system_prompt).read_text(encoding="utf-8")
    add_lengths(rows, tokenizer, system, args.tokenize_batch_size)

    oversized = [row for row in rows if row["pack_tokens"] > args.max_length]
    if oversized:
        details = sorted(
            ((row["pack_tokens"], row["user_id"], row["z"]) for row in oversized),
            reverse=True,
        )[:20]
        raise SystemExit(
            f"{len(oversized)} pairs exceed max_length={args.max_length}; top={details}"
        )

    packs = two_sided_pack(rows, args.max_length)
    by_rank, token_totals, repeated_packs, repeated_entries = distribute_packs(
        packs, args.world_size, args.packs_per_step, args.seed
    )

    file_meta = []
    for rank, rank_packs in enumerate(by_rank):
        path = output_dir / f"rank-{rank:02d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for local_pack_idx, pack in enumerate(rank_packs):
                record = dict(pack)
                record["local_pack_idx"] = local_pack_idx
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        file_meta.append({
            "rank": rank,
            "path": str(path),
            "packs": len(rank_packs),
            "optimizer_steps": len(rank_packs) // args.packs_per_step,
            "tokens_including_repeats": token_totals[rank],
            "bytes": path.stat().st_size,
        })

    unique_capacity_tokens = sum(pack["capacity_tokens"] for pack in packs)
    unique_full_tokens = sum(pack["full_tokens"] for pack in packs)
    unique_minus_tokens = sum(pack["minus_tokens"] for pack in packs)
    unique_control_tokens = sum(pack["control_tokens"] for pack in packs)
    unique_pack_entries = sum(len(pack["entries"]) for pack in packs)
    metadata = {
        "format": "bc_evidence_target_user_epoch_v4",
        "target_semantics": (
            "mask only z tokens at their original position inside the complete "
            "clean-rho SFT assistant response"
        ),
        "source": str(input_path),
        "selection": "one pair per user by minimum seeded blake2b score",
        "seed": args.seed,
        "source_pairs": total_pairs,
        "unique_users": len(rows),
        "selected_pairs": len(rows),
        "dropped_missing_full_count": len(dropped_missing_full),
        "dropped_missing_full_users": dropped_missing_full,
        "candidate_count_histogram": dict(sorted(Counter(candidate_counts.values()).items())),
        "max_length": args.max_length,
        "packing_unit": "synchronized full/target-deleted/control-deleted packs; capacity uses max branch length per pair",
        "unique_packs": len(packs),
        "unique_pack_entries": unique_pack_entries,
        "unique_capacity_tokens": unique_capacity_tokens,
        "unique_full_tokens": unique_full_tokens,
        "unique_minus_tokens": unique_minus_tokens,
        "unique_control_tokens": unique_control_tokens,
        "capacity_utilization": unique_capacity_tokens / (len(packs) * args.max_length),
        "three_branch_token_utilization": (
            (unique_full_tokens + unique_minus_tokens + unique_control_tokens)
            / (len(packs) * 3 * args.max_length)
        ),
        "world_size": args.world_size,
        "packs_per_step": args.packs_per_step,
        "padding_repeat_packs": repeated_packs,
        "padding_repeat_entries": repeated_entries,
        "rank_files": file_meta,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
