#!/usr/bin/env python3
"""Sample multiple prospective-interest sets from the clean-rho SFT policy."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


FIELDS = ("兴趣扩展标签",)


def parse_interests(text: str) -> list[str]:
    result, seen = [], set()
    for line in text.splitlines():
        line = line.strip()
        for field in FIELDS:
            if line.startswith(field + "：") or line.startswith(field + ":"):
                value = line.split("：", 1)[-1] if "：" in line else line.split(":", 1)[-1]
                for tag in value.replace(",", "、").split("、"):
                    tag = tag.strip()
                    key = "".join(tag.lower().split())
                    if key and key not in seen and not key.startswith(("(", "（")):
                        seen.add(key)
                        result.append(tag)
    return result


def load_users(path: str, num_users: int, seed: int, shard: int, num_shards: int):
    grouped = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                grouped[str(row["user_id"])].append(row)
    # Prefer users with multiple precomputed interventions, so that the pilot
    # can test whether separate rollout sets receive different rewards.
    candidates = [uid for uid, rows in grouped.items() if len(rows) >= 2]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen = candidates[:num_users]
    return [(uid, grouped[uid]) for i, uid in enumerate(chosen) if i % num_shards == shard]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--system-prompt", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-users", type=int, default=24)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.9)
    args = parser.parse_args()

    selected = load_users(args.input, args.num_users, args.seed, args.shard, args.num_shards)
    system = Path(args.system_prompt).read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True
    ).to(args.device)
    model.eval()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            try:
                row = json.loads(line)
                done.add((str(row["user_id"]), int(row["rollout_id"])))
            except Exception:
                pass

    with out.open("a", encoding="utf-8") as handle:
        for user_idx, (uid, rows) in enumerate(selected, 1):
            history = rows[0]["user_full"]
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": history}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
            input_ids = encoded["input_ids"].to(args.device)
            attention_mask = encoded["attention_mask"].to(args.device)
            if input_ids.shape[1] + args.max_new_tokens > args.max_length:
                print(json.dumps({"user": uid, "status": "skip_too_long"}, ensure_ascii=False), flush=True)
                continue
            candidate_interventions = [{
                "z": row["z"], "teacher_rho": row.get("teacher_rho"),
                "user_minus": row["user_minus"], "user_ctl": row["user_ctl"],
            } for row in rows]
            for rollout_id in range(args.rollouts):
                if (uid, rollout_id) in done:
                    continue
                torch.manual_seed(args.seed + user_idx * 1009 + rollout_id)
                try:
                    with torch.inference_mode():
                        generated = model.generate(
                            input_ids=input_ids, attention_mask=attention_mask,
                            max_new_tokens=args.max_new_tokens, do_sample=True,
                            temperature=args.temperature, top_p=0.95, top_k=50,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                        )
                    raw = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True)
                    record = {
                        "user_id": uid, "rollout_id": rollout_id, "raw": raw,
                        "interests": parse_interests(raw),
                        "user_full": history,
                        "candidate_interventions": candidate_interventions,
                        "status": "ok",
                    }
                except Exception as exc:
                    record = {"user_id": uid, "rollout_id": rollout_id, "status": f"error:{type(exc).__name__}:{exc}"}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            print(json.dumps({"users_done": user_idx, "users_total": len(selected), "user_id": uid}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
