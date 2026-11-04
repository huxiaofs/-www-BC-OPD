#!/usr/bin/env python3
"""Canonicalize student interests against user-specific grounded directions.

The teacher only maps an expression to a candidate when it denotes the same
platform interest direction (allowing clear granularity differences).  Related
but distinct concepts receive ``0`` and will not get a behavior-anchored score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM = """你负责将推荐兴趣短语归一到平台的规范兴趣方向。只有当输入兴趣与某个候选表示同一兴趣方向，或存在明确的上位/下位粒度关系时，才可映射；仅仅相关、可共同出现或能相互推荐都不算同一方向。严格只输出候选编号，若都不满足则输出0。"""


def prompt_ids(tokenizer, interest, candidates):
    catalog = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(candidates))
    user = f"输入兴趣：{interest}\n\n候选规范方向：\n{catalog}\n\n输出编号："
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


@torch.inference_mode()
def score_options(model, tokenizer, examples, device):
    sequences, metas = [], []
    for ex_idx, (_, prompt, n_options) in enumerate(examples):
        for option in range(n_options + 1):
            label = tokenizer(str(option), add_special_tokens=False)["input_ids"]
            sequences.append(prompt + label)
            metas.append((ex_idx, option, len(prompt), len(label)))
    max_len = max(map(len, sequences))
    x = torch.full((len(sequences), max_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
    a = torch.zeros_like(x)
    for i, ids in enumerate(sequences):
        x[i, :len(ids)] = torch.tensor(ids, device=device)
        a[i, :len(ids)] = 1
    h = model.model(input_ids=x, attention_mask=a, use_cache=False, return_dict=True).last_hidden_state
    results = [[] for _ in examples]
    for i, (ex_idx, option, plen, llen) in enumerate(metas):
        pos = torch.arange(plen - 1, plen - 1 + llen, device=device)
        logits = model.lm_head(h[i, pos]).float()
        labels = x[i, plen:plen + llen]
        results[ex_idx].append((option, F.log_softmax(logits, dim=-1).gather(1, labels[:, None]).sum().item()))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--margin", type=float, default=0.8)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    tasks = []
    for ri, row in enumerate(rows):
        candidates = [item["z"] for item in row.get("candidate_interventions", [])]
        for ii, interest in enumerate(row.get("interests", [])):
            if candidates:
                tasks.append((ri, ii, prompt_ids_placeholder := (interest, candidates)))

    tokenizer = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16,
        trust_remote_code=True, low_cpu_mem_usage=True, attn_implementation="flash_attention_2").to(args.device).eval()
    device = torch.device(args.device)
    decisions = {}
    prepared = [(ri, ii, prompt_ids(tokenizer, interest, candidates), len(candidates)) for ri, ii, (interest, candidates) in tasks]
    for start in range(0, len(prepared), args.batch_size):
        block = prepared[start:start + args.batch_size]
        scored = score_options(model, tokenizer, [(None, p, n) for _, _, p, n in block], device)
        for (ri, ii, _, n), scores in zip(block, scored):
            scores = dict(scores)
            best = max(scores, key=scores.get)
            best_nonzero = max(range(1, n + 1), key=lambda j: scores[j])
            # A nonzero mapping must beat rejection by a clear likelihood margin.
            chosen = best_nonzero if scores[best_nonzero] - scores[0] >= args.margin else 0
            decisions[(ri, ii)] = (chosen, scores[best_nonzero] - scores[0])
        print(json.dumps({"done": min(start + len(block), len(prepared)), "total": len(prepared)}), flush=True)

    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as out:
        for ri, row in enumerate(rows):
            candidates = row.get("candidate_interventions", [])
            mapped = []
            for ii, interest in enumerate(row.get("interests", [])):
                chosen, margin = decisions.get((ri, ii), (0, float("nan")))
                mapped.append({"student_interest": interest,
                    "mapped_interest": candidates[chosen - 1]["z"] if chosen else None,
                    "semantic_margin": margin, "method": "teacher_canonicalization"})
            row["mapped"] = mapped
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
