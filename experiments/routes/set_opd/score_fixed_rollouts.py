#!/usr/bin/env python3
"""Score fixed student rollouts under one policy checkpoint.

The response-level mean log-probability matches the token aggregation used by
the group-OPD objective.  Keeping the rollout text fixed lets us test whether
training moved probability mass toward higher-reward interest sets.
"""

import argparse
import csv
import json

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def assistant_mask(input_ids, tokenizer):
    start = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    if not end:
        end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    ids = input_ids.tolist()
    mask = [0] * len(ids)
    cursor = 0
    while cursor <= len(ids) - len(start):
        if ids[cursor:cursor + len(start)] != start:
            cursor += 1
            continue
        content_start = cursor + len(start)
        stop = content_start
        while stop <= len(ids) - len(end) and ids[stop:stop + len(end)] != end:
            stop += 1
        if stop > len(ids) - len(end):
            stop = len(ids)
        for idx in range(content_start, stop):
            mask[idx] = 1
        cursor = stop + len(end)
    if mask:
        mask[-1] = 0
    return torch.tensor(mask, dtype=torch.bool)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--system-prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-length", type=int, default=30000)
    args = parser.parse_args()

    with open(args.system_prompt, encoding="utf-8") as handle:
        system_prompt = handle.read()
    with open(args.rollouts, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    local_rows = [
        (idx, row) for idx, row in enumerate(rows)
        if idx % args.num_shards == args.shard
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(args.device)
    model.eval()

    fields = [
        "global_index", "user_id", "rollout_id", "token_count",
        "sequence_length", "mean_logp", "sum_logp",
    ]
    with open(args.output, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for local_idx, (global_idx, row) in enumerate(local_rows):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": row["user_full"]},
                {"role": "assistant", "content": row["response"]},
            ]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            ) + (tokenizer.pad_token or "")
            ids = tokenizer(
                text, return_tensors="pt", add_special_tokens=False
            )["input_ids"][0]
            if ids.numel() > args.max_length:
                raise ValueError(
                    f"row {row['user_id']}/{row['rollout_id']} has "
                    f"{ids.numel()} tokens"
                )
            mask = assistant_mask(ids, tokenizer)
            keep = (mask[1:] == 1).nonzero(as_tuple=False).squeeze(1)
            if keep.numel() == 0:
                raise ValueError(
                    f"no assistant tokens for {row['user_id']}/{row['rollout_id']}"
                )
            labels = ids[keep + 1].to(args.device)
            with torch.inference_mode():
                result = model(
                    input_ids=ids.unsqueeze(0).to(args.device),
                    use_cache=False,
                    logits_to_keep=keep.to(args.device),
                )
                logits = result.logits[0].float()
                logps = F.log_softmax(logits, dim=-1).gather(
                    1, labels.unsqueeze(1)
                ).squeeze(1)
            writer.writerow({
                "global_index": global_idx,
                "user_id": row["user_id"],
                "rollout_id": row["rollout_id"],
                "token_count": int(logps.numel()),
                "sequence_length": int(ids.numel()),
                "mean_logp": float(logps.mean().item()),
                "sum_logp": float(logps.sum().item()),
            })
            output.flush()
            if local_idx % 20 == 0:
                print(
                    f"shard={args.shard} row={local_idx + 1}/{len(local_rows)} "
                    f"seq={ids.numel()} target={logps.numel()}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
