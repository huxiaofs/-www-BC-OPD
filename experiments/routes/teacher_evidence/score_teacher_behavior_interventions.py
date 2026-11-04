#!/usr/bin/env python3
"""Score full/target-deleted/control-deleted histories with a frozen teacher.

The score follows the existing student-side BC implementation: mean token CE
for the assistant target ``兴趣标签：{z}``. The script uses the base model and
projects only assistant target positions through the LM head, avoiding a dense
[sequence_length, vocabulary_size] logits tensor for long user histories.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def assistant_targets(input_ids: torch.Tensor, tokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    start = tokenizer.encode("<|im_start|>assistant\n")
    end = tokenizer.encode("<|im_end|>\n") or tokenizer.encode("<|im_end|>")
    ids = input_ids.tolist()
    mask = [0] * len(ids)
    i = 0
    while i <= len(ids) - len(start):
        if ids[i : i + len(start)] != start:
            i += 1
            continue
        content_start = i + len(start)
        j = content_start
        while j <= len(ids) - len(end) and ids[j : j + len(end)] != end:
            j += 1
        content_end = j if j <= len(ids) - len(end) else len(ids)
        for k in range(content_start, content_end):
            mask[k] = 1
        i = content_end + len(end)
    mask_tensor = torch.tensor(mask, dtype=torch.bool)
    positions = mask_tensor[1:].nonzero(as_tuple=False).squeeze(1)
    if positions.numel() == 0:
        raise ValueError("assistant target is empty")
    return positions, input_ids[positions + 1]


def tokenize(tokenizer, system: str, history: str, interest: str, target_field: str):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": history},
        {"role": "assistant", "content": f"{target_field}：{interest}"},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    text += tokenizer.pad_token or ""
    ids = tokenizer(text, return_tensors="pt", truncation=False)["input_ids"][0]
    positions, labels = assistant_targets(ids, tokenizer)
    return ids, positions, labels


def input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


@torch.inference_mode()
def target_ce(
    model,
    tokenizer,
    system: str,
    history: str,
    interest: str,
    target_field: str,
    max_length: int,
):
    ids, positions, labels = tokenize(
        tokenizer, system, history, interest, target_field
    )
    if ids.numel() > max_length:
        raise OverflowError(f"sequence length {ids.numel()} exceeds {max_length}")
    ids = ids.unsqueeze(0).to(input_device(model))
    outputs = model.model(input_ids=ids, use_cache=False, return_dict=True)
    hidden = outputs.last_hidden_state[0, positions.to(outputs.last_hidden_state.device)]
    logits = model.lm_head(hidden)
    labels = labels.to(logits.device)
    token_losses = F.cross_entropy(logits.float(), labels, reduction="none")
    selected = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    log_norm = torch.logsumexp(logits.float(), dim=-1)
    return {
        "ce": float(token_losses.mean().cpu()),
        "sum_ce": float(token_losses.sum().cpu()),
        "n_target_tokens": int(token_losses.numel()),
        "mean_target_logprob": float((selected.float() - log_norm).mean().cpu()),
        "sequence_length": int(ids.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--system-prompt", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument(
        "--target-field-mode",
        choices=("manifest", "legacy"),
        default="manifest",
    )
    args = parser.parse_args()

    system = Path(args.system_prompt).read_text(encoding="utf-8")
    rows = []
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if args.limit > 0:
        rows = rows[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
        attn_implementation=args.attn_implementation,
    )
    model.eval()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if output.exists():
        with output.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    existing.add((str(row["user_id"]), row["z"]))
                except Exception:
                    pass

    written = errors = 0
    with output.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            key = (str(row["user_id"]), row["z"])
            if key in existing:
                continue
            result = {
                "user_id": str(row["user_id"]),
                "z": row["z"],
                "teacher_rho": row.get("teacher_rho"),
                "n_evidence": row.get("n_evidence"),
            }
            try:
                target_field = (
                    row.get("z_field", "兴趣扩展标签")
                    if args.target_field_mode == "manifest"
                    else "兴趣标签"
                )
                result["target_field"] = target_field
                for name, history_key in (
                    ("full", "user_full"),
                    ("minus", "user_minus"),
                    ("control", "user_ctl"),
                ):
                    result[name] = target_ce(
                        model,
                        tokenizer,
                        system,
                        row[history_key],
                        row["z"],
                        target_field,
                        args.max_length,
                    )
                result["delta_target"] = result["minus"]["ce"] - result["full"]["ce"]
                result["delta_control"] = result["control"]["ce"] - result["full"]["ce"]
                result["evidence_lift"] = result["minus"]["ce"] - result["control"]["ce"]
                result["status"] = "ok"
                written += 1
            except Exception as exc:
                result["status"] = f"error:{type(exc).__name__}:{str(exc)[:300]}"
                errors += 1
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                json.dumps(
                    {
                        "done": index + 1,
                        "total": len(rows),
                        "written": written,
                        "errors": errors,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
