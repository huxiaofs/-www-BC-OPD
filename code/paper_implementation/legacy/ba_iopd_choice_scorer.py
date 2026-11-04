#!/usr/bin/env python3
"""Continuous behavior-anchored teacher scoring for prospective interests.

For each (user, interest) intervention triple, the frozen teacher gives a
binary exploration judgement under full, target-deleted, and matched-control
histories.  We use the teacher's log-odds for ``值得`` versus ``不值得`` as a
continuous value instead of asking it to generate a coarse integer score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM = """你是一位推荐系统中的前瞻兴趣评估专家。你的任务是判断给定兴趣是否值得作为该用户下一轮探索方向。一个值得探索的兴趣应当是历史中尚未被明确表达、在平台上可承接，并且有足够的用户特定行为依据；仅凭常识或群体共现能联想到、却没有该用户行为依据的方向，不应判为值得。请严格只输出“值得”或“不值得”。"""


def make_prompt(tokenizer, history: str, interest: str) -> list[int]:
    user = (
        f"用户行为历史如下：\n{history}\n\n"
        f"待评估的候选前瞻兴趣：{interest}\n\n"
        "这个兴趣是否值得作为该用户的下一轮探索方向？"
    )
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def answer_ids(tokenizer, answer: str) -> list[int]:
    # A leading space is intentionally avoided: Qwen chat answers usually begin
    # directly after the assistant marker.
    ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"empty tokenization for answer: {answer}")
    return ids


@torch.inference_mode()
def score_batch(model, tokenizer, examples, device: torch.device):
    """Return log p(值得)-log p(不值得) for prompt examples."""
    worth = answer_ids(tokenizer, "值得")
    not_worth = answer_ids(tokenizer, "不值得")
    sequences, metas = [], []
    for ex_idx, (_, prompt) in enumerate(examples):
        for sign, label in ((1, worth), (-1, not_worth)):
            ids = prompt + label
            sequences.append(ids)
            metas.append((ex_idx, sign, len(prompt), len(label)))
    max_len = max(map(len, sequences))
    pad = tokenizer.pad_token_id
    input_ids = torch.full((len(sequences), max_len), pad, dtype=torch.long, device=device)
    attention = torch.zeros_like(input_ids)
    for i, ids in enumerate(sequences):
        input_ids[i, : len(ids)] = torch.tensor(ids, device=device)
        attention[i, : len(ids)] = 1

    hidden = model.model(
        input_ids=input_ids, attention_mask=attention, use_cache=False, return_dict=True
    ).last_hidden_state
    result = [0.0 for _ in examples]
    for i, (ex_idx, sign, prompt_len, label_len) in enumerate(metas):
        # Hidden state at t predicts token t+1.
        positions = torch.arange(prompt_len - 1, prompt_len - 1 + label_len, device=device)
        logits = model.lm_head(hidden[i, positions]).float()
        labels = input_ids[i, prompt_len : prompt_len + label_len]
        logp = F.log_softmax(logits, dim=-1).gather(1, labels[:, None]).sum().item()
        result[ex_idx] += sign * logp
    return result


def iter_rows(path: str, limit: int):
    count = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            yield json.loads(line)
            count += 1
            if limit and count >= limit:
                break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation="flash_attention_2",
    ).to(args.device)
    model.eval()
    device = torch.device(args.device)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        for line in output.open(encoding="utf-8"):
            try:
                old = json.loads(line)
                if old.get("status") == "ok":
                    done.add(str(old.get("sample_id", f"{old['user_id']}::{old['z']}")))
            except Exception:
                pass

    pending = []
    for row in iter_rows(args.input, args.limit):
        sample_id = str(row.get("sample_id", f"{row['user_id']}::{row['z']}"))
        key = (str(row["user_id"]), str(row["z"]))
        if sample_id in done:
            continue
        try:
            branches = []
            for name, field in (("full", "user_full"), ("minus", "user_minus"), ("control", "user_ctl")):
                prompt = make_prompt(tokenizer, row[field], str(row["z"]))
                if len(prompt) > args.max_length:
                    raise OverflowError(f"{name} prompt length {len(prompt)} > {args.max_length}")
                branches.append((name, prompt))
            pending.append((row, branches))
        except Exception as exc:
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"sample_id": sample_id, "user_id": key[0], "z": key[1], "status": f"error:{type(exc).__name__}:{exc}"}, ensure_ascii=False) + "\n")

    written = errors = 0
    with output.open("a", encoding="utf-8") as handle:
        for start in range(0, len(pending), args.batch_size):
            block = pending[start : start + args.batch_size]
            flat = []
            for row_idx, (_, branches) in enumerate(block):
                for name, prompt in branches:
                    flat.append(((row_idx, name), prompt))
            try:
                values = score_batch(model, tokenizer, flat, device)
                by_row = [dict() for _ in block]
                for ((row_idx, name), _), value in zip(flat, values):
                    by_row[row_idx][name] = value
                for (row, _), value in zip(block, by_row):
                    full, minus, control = value["full"], value["minus"], value["control"]
                    record = {
                        "sample_id": str(row.get("sample_id", f"{row['user_id']}::{row['z']}")),
                        "user_id": str(row["user_id"]), "z": row["z"],
                        "value_full": full, "value_minus": minus, "value_control": control,
                        "target_drop": full - minus,
                        "control_drop": full - control,
                        "behavior_lift": control - minus,
                        "ba_reward": full + args.beta * (control - minus),
                        "teacher_rho": row.get("teacher_rho"),
                        "n_evidence": row.get("n_evidence"),
                        "rollout_id": row.get("rollout_id"),
                        "student_interest": row.get("student_interest"),
                        "mapping_similarity": row.get("mapping_similarity"),
                        "mapping_method": row.get("mapping_method"),
                        "grounded": bool(row.get("grounded", True)),
                        "status": "ok",
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
            except Exception as exc:
                errors += len(block)
                for row, _ in block:
                    handle.write(json.dumps({"sample_id": str(row.get("sample_id", f"{row['user_id']}::{row['z']}")), "user_id": str(row["user_id"]), "z": row["z"], "status": f"error:{type(exc).__name__}:{exc}"}, ensure_ascii=False) + "\n")
            handle.flush()
            print(json.dumps({"done": min(start + len(block), len(pending)), "total": len(pending), "written": written, "errors": errors}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
