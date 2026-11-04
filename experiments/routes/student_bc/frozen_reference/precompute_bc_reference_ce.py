#!/usr/bin/env python3
"""Precompute frozen-SFT full-history target CE for positioned BC packs.

Each process owns one existing pack rank and writes one small aligned JSONL
sidecar.  The original multi-GB pack files are never rewritten.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from onerec_llm.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from onerec_llm.training.bc_loss import BCPackedLoader


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pack-dir", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--system-prompt", required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world-size", type=int, default=6)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--limit-packs", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    return p.parse_args()


@torch.inference_mode()
def score_branch(model, branch):
    outputs = model.model(
        input_ids=branch["input_ids"],
        attention_mask=None,
        position_ids=branch["position_ids"],
        cu_seqlens=branch["cu_seqlens"],
        use_cache=False,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state[0]
    logits = model.lm_head(hidden[branch["target_positions"]]).float()
    token_losses = F.cross_entropy(
        logits, branch["target_labels"], reduction="none"
    )
    sums = torch.zeros(
        branch["num_entries"], device=token_losses.device, dtype=token_losses.dtype
    )
    counts = torch.zeros_like(sums)
    sums.scatter_add_(0, branch["target_groups"], token_losses)
    counts.scatter_add_(0, branch["target_groups"], torch.ones_like(token_losses))
    return (sums / counts.clamp_min(1.0)).cpu().tolist()


def main():
    args = parse_args()
    torch.cuda.set_device(0 if args.device == "cuda" else args.device)
    system = Path(args.system_prompt).read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = Qwen3ForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(args.device)
    model.eval()

    loader = BCPackedLoader(
        args.pack_dir,
        tokenizer,
        system,
        device=args.device,
        rank=args.rank,
        world_size=args.world_size,
        max_length=args.max_length,
        include_full=True,
    )
    total = min(len(loader.packs), args.limit_packs or len(loader.packs))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"rank-{args.rank:02d}.reference.jsonl"
    tmp = output.with_suffix(output.suffix + ".tmp")
    start = time.time()
    n_entries = 0
    with tmp.open("w", encoding="utf-8") as f:
        for idx, pack in enumerate(loader.packs[:total]):
            branch = loader._pack_branch(pack["entries"], "user_full")
            values = score_branch(model, branch)
            keys = [[str(row["user_id"]), row["z"]] for row in pack["entries"]]
            if len(values) != len(keys):
                raise RuntimeError("reference CE count does not match pack entries")
            record = {
                "pack_id": pack["pack_id"],
                "local_pack_idx": pack["local_pack_idx"],
                "is_padding_repeat": bool(pack.get("is_padding_repeat", False)),
                "keys": keys,
                "ce_full_ref": values,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            n_entries += len(values)
            if (idx + 1) % args.log_every == 0 or idx + 1 == total:
                elapsed = time.time() - start
                rate = (idx + 1) / max(elapsed, 1e-6)
                eta = (total - idx - 1) / max(rate, 1e-6)
                print(
                    f"rank={args.rank} packs={idx + 1}/{total} entries={n_entries} "
                    f"sec_per_pack={1.0 / max(rate, 1e-6):.3f} eta_sec={eta:.1f}",
                    flush=True,
                )
    os.replace(tmp, output)
    summary = {
        "rank": args.rank,
        "world_size": args.world_size,
        "packs": total,
        "entries": n_entries,
        "model_dir": args.model_dir,
        "pack_dir": args.pack_dir,
        "output": str(output),
        "elapsed_sec": time.time() - start,
        "status": "COMPLETE",
    }
    (out_dir / f"rank-{args.rank:02d}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
