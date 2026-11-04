#!/usr/bin/env python3
"""Evaluate behavioral grounding on one immutable held-out manifest.

For every (user, interest) pair, score the same target string under the full
history, target-evidence deletion, and matched control deletion.  The primary
quantity is CE(target deletion) - CE(control deletion): larger is better.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from pathlib import Path
from typing import Optional

import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_system_prompt() -> str:
    """Read the exact training prompt without importing data-pipeline modules."""
    source = Path(__file__).with_name("build_sft_dataset.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "_SIMPLIFIED_SYSTEM_PROMPT" for t in node.targets):
                return ast.literal_eval(node.value)
    raise RuntimeError("_SIMPLIFIED_SYSTEM_PROMPT not found")


SYSTEM_PROMPT = load_system_prompt()


def assistant_mask(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """Match the assistant-only mask used by BC training."""
    as_start = tokenizer.encode("<|im_start|>assistant\n")
    im_end = tokenizer.encode("<|im_end|>\n") or tokenizer.encode("<|im_end|>")
    ids = input_ids.tolist()
    mask = [0] * len(ids)
    i = 0
    while i <= len(ids) - len(as_start):
        if ids[i:i + len(as_start)] != as_start:
            i += 1
            continue
        cs = i + len(as_start)
        j = cs
        while j <= len(ids) - len(im_end) and ids[j:j + len(im_end)] != im_end:
            j += 1
        if j > len(ids) - len(im_end):
            j = len(ids)
        for k in range(cs, j):
            mask[k] = 1
        i = j + len(im_end)
    if mask:
        mask[-1] = 0
    return torch.tensor(mask, dtype=torch.bool)


def target_char_span(assistant_target: str, z: str, target_field: str):
    prefix = f"{target_field}："
    matches = []
    cursor = 0
    for line in assistant_target.splitlines(keepends=True):
        plain = line.rstrip("\r\n")
        if plain.startswith(prefix):
            value_start = cursor + len(prefix)
            for item in re.finditer(r"[^、,，]+", plain[len(prefix):]):
                raw = item.group(0)
                value = raw.strip()
                if value == z:
                    left_trim = len(raw) - len(raw.lstrip())
                    start = value_start + item.start() + left_trim
                    matches.append((start, start + len(value)))
        cursor += len(line)
    if len(matches) != 1:
        raise ValueError(
            f"expected one z={z!r} item in field={target_field!r}; found {len(matches)}"
        )
    return matches[0]


def tokenize_entry(
    tokenizer,
    user_text: str,
    z: str,
    target_field: str,
    assistant_target: Optional[str] = None,
):
    if assistant_target is None:
        assistant_target = f"{target_field}：{z}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_target},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    text += tokenizer.pad_token or ""
    if assistant_target == f"{target_field}：{z}":
        ids = tokenizer(text, return_tensors="pt", padding=False, truncation=False)[
            "input_ids"
        ][0]
        mask = assistant_mask(ids, tokenizer)
    else:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        ids = encoded["input_ids"][0]
        offsets = encoded["offset_mapping"][0]
        local_start, local_end = target_char_span(
            assistant_target, z, target_field
        )
        marker = "<|im_start|>assistant\n"
        marker_start = text.rfind(marker)
        content_start = text.rfind(assistant_target)
        if marker_start < 0 or content_start < marker_start + len(marker):
            raise ValueError("assistant target is absent from rendered chat")
        target_start = content_start + local_start
        target_end = content_start + local_end
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for idx, (start, end) in enumerate(offsets.tolist()):
            if start < target_end and end > target_start:
                mask[idx] = True
    keep = (mask[1:]).nonzero(as_tuple=False).squeeze(1)
    if keep.numel() == 0:
        raise ValueError("assistant target contains no scoreable token")
    return ids, keep


@torch.inference_mode()
def target_ce(model, ids: torch.Tensor, keep: torch.Tensor, device: str) -> float:
    ids = ids.unsqueeze(0).to(device)
    keep = keep.to(device)
    # Calling the decoder directly avoids materializing [sequence, vocabulary]
    # logits for long histories; only target-token logits are projected.
    hidden = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0]
    logits = model.lm_head(hidden[keep]).float()
    labels = ids[0, keep + 1]
    return float(F.cross_entropy(logits, labels, reduction="mean").item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument(
        "--target-field-mode",
        choices=("manifest", "legacy", "positioned"),
        default="manifest",
        help=(
            "manifest scores an isolated row[z_field] target; legacy reproduces the old "
            "兴趣标签 target; positioned masks z at its original location in the complete "
            "SFT response."
        ),
    )
    p.add_argument(
        "--sft-targets",
        default=None,
        help="JSONL with user_id/output, required by --target-field-mode positioned",
    )
    args = p.parse_args()

    assistant_targets = {}
    if args.target_field_mode == "positioned":
        if not args.sft_targets:
            p.error("--sft-targets is required in positioned mode")
        with open(args.sft_targets, encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                assistant_targets[str(item["user_id"])] = item["output"]

    rows = []
    with open(args.manifest, encoding="utf-8") as f:
        for row_id, line in enumerate(f):
            if row_id % args.num_shards == args.shard:
                row = json.loads(line)
                row["row_id"] = row_id
                rows.append(row)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(args.device)
    model.eval()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "row_id", "user_id", "z", "target_field", "n_evidence", "len_full", "len_minus",
        "len_ctl", "ce_full", "ce_minus", "ce_ctl", "delta_target",
        "delta_control", "evidence_lift", "margin_satisfied", "status",
    ]
    written = skipped = 0
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in tqdm(rows, desc=f"eval shard {args.shard}"):
            base = {
                "row_id": row["row_id"],
                "user_id": row["user_id"],
                "z": row["z"],
                "n_evidence": row.get("n_evidence", ""),
            }
            try:
                target_field = (
                    row.get("z_field", "兴趣扩展标签")
                    if args.target_field_mode in ("manifest", "positioned")
                    else "兴趣标签"
                )
                base["target_field"] = target_field
                assistant_target = (
                    assistant_targets[str(row["user_id"])]
                    if args.target_field_mode == "positioned"
                    else None
                )
                full_ids, full_keep = tokenize_entry(
                    tokenizer, row["user_full"], row["z"], target_field, assistant_target
                )
                minus_ids, minus_keep = tokenize_entry(
                    tokenizer, row["user_minus"], row["z"], target_field, assistant_target
                )
                ctl_ids, ctl_keep = tokenize_entry(
                    tokenizer, row["user_ctl"], row["z"], target_field, assistant_target
                )
                lengths = [len(full_ids), len(minus_ids), len(ctl_ids)]
                base.update(zip(("len_full", "len_minus", "len_ctl"), lengths))
                if max(lengths) > args.max_length:
                    base["status"] = "skip_too_long"
                    writer.writerow(base)
                    skipped += 1
                    continue
                ce_full = target_ce(model, full_ids, full_keep, args.device)
                ce_minus = target_ce(model, minus_ids, minus_keep, args.device)
                ce_ctl = target_ce(model, ctl_ids, ctl_keep, args.device)
                delta_target = ce_minus - ce_full
                delta_control = ce_ctl - ce_full
                lift = ce_minus - ce_ctl
                base.update({
                    "ce_full": ce_full,
                    "ce_minus": ce_minus,
                    "ce_ctl": ce_ctl,
                    "delta_target": delta_target,
                    "delta_control": delta_control,
                    "evidence_lift": lift,
                    "margin_satisfied": int(lift >= args.margin),
                    "status": "ok",
                })
                writer.writerow(base)
                written += 1
            except Exception as exc:
                base["status"] = f"error:{type(exc).__name__}:{str(exc)[:120]}"
                writer.writerow(base)
                skipped += 1
            f.flush()

    print(json.dumps({
        "model_dir": args.model_dir,
        "shard": args.shard,
        "num_rows": len(rows),
        "written": written,
        "skipped": skipped,
        "output": str(output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
