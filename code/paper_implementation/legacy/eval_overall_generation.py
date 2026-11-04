#!/usr/bin/env python3
"""Greedy held-out generation for SFT-retention and downstream quality checks."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import random
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


FIELDS = ["兴趣标签", "推荐兴趣标签", "兴趣扩展标签", "内容向兴趣列表"]


def load_system_prompt() -> str:
    source = Path(__file__).with_name("build_sft_dataset.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_SIMPLIFIED_SYSTEM_PROMPT"
            for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError("_SIMPLIFIED_SYSTEM_PROMPT not found")


SYSTEM_PROMPT = load_system_prompt()


def parse_tags(text: str) -> dict[str, list[str]]:
    result = {field: [] for field in FIELDS}
    for line in text.splitlines():
        line = line.strip()
        for field in FIELDS:
            if line.startswith(field + "：") or line.startswith(field + ":"):
                sep = "：" if "：" in line else ":"
                content = line.partition(sep)[2].strip()
                tags = [t.strip() for t in content.replace(",", "、").split("、")]
                result[field] = [t for t in tags if t and not t.startswith(("（", "("))]
                break
    return result


def norm(text: str) -> str:
    return "".join((text or "").strip().lower().split())


def split_instruction(instruction: str):
    if instruction.startswith(SYSTEM_PROMPT):
        return SYSTEM_PROMPT, instruction[len(SYSTEM_PROMPT):].strip()
    return SYSTEM_PROMPT, instruction


@torch.inference_mode()
def generate(model, tokenizer, instruction: str, device: str,
             max_new_tokens: int, max_length: int):
    system, user = split_instruction(instruction)
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt", padding=False, truncation=False)
    input_len = int(inputs["input_ids"].shape[1])
    if input_len + max_new_tokens > max_length:
        raise OverflowError(f"{input_len}+{max_new_tokens}>{max_length}")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(output[0, input_len:], skip_special_tokens=True)
    return text, parse_tags(text), input_len


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260929)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-length", type=int, default=32768)
    args = p.parse_args()

    with open(args.data, encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f if line.strip()]
    rng = random.Random(args.seed)
    chosen = rng.sample(all_rows, min(args.sample_size, len(all_rows)))
    rows = [(row_id, row) for row_id, row in enumerate(chosen)
            if row_id % args.num_shards == args.shard]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(args.device)
    model.eval()

    fields = [
        "row_id", "user_id", "input_len", "pred_tags", "target_tags",
        "pred_count", "target_count", "overlap_count", "valid", "status",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row_id, row in tqdm(rows, desc=f"overall shard {args.shard}"):
            base = {"row_id": row_id, "user_id": row["user_id"]}
            try:
                _, pred, input_len = generate(
                    model, tokenizer, row["instruction"], args.device,
                    args.max_new_tokens, args.max_length,
                )
                target = parse_tags(row["output"])
                pred_set = {norm(t) for values in pred.values() for t in values if norm(t)}
                target_set = {norm(t) for values in target.values() for t in values if norm(t)}
                base.update({
                    "input_len": input_len,
                    "pred_tags": json.dumps(pred, ensure_ascii=False),
                    "target_tags": json.dumps(target, ensure_ascii=False),
                    "pred_count": len(pred_set),
                    "target_count": len(target_set),
                    "overlap_count": len(pred_set & target_set),
                    "valid": int(bool(pred_set)),
                    "status": "ok",
                })
                writer.writerow(base)
                written += 1
            except Exception as exc:
                prefix = "skip_too_long" if isinstance(exc, OverflowError) else f"error:{type(exc).__name__}"
                base["status"] = f"{prefix}:{str(exc)[:120]}"
                writer.writerow(base)
                skipped += 1
            f.flush()
    print(json.dumps({"rows": len(rows), "written": written, "skipped": skipped,
                      "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
