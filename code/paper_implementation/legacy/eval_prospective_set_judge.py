#!/usr/bin/env python3
"""Blind paired LLM-judge evaluation for prospective-interest sets.

Candidates from both systems are merged, shuffled, and judged in one prompt.
This prevents model-source labels and prompt-to-prompt drift from favoring either
system.  The judge measures semantic support in future logs and assigns a
semantic cluster to expose within-set redundancy.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

DEFAULT_FIELDS = ["兴趣扩展标签", "内容向兴趣列表"]
GEMINI_BASE_URL = os.environ.get(
    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
)
SYSTEM = """你是推荐系统的独立评估专家。你只根据用户在预测时点之后真实发生的行为，评估候选前瞻兴趣是否在未来得到支持。不根据常识替用户补齐偏好，也不假设候选来自哪个模型。"""


def norm(text: str) -> str:
    return "".join((text or "").strip().lower().split())


def load_generations(directory: str) -> dict[int, dict]:
    rows = {}
    for path in sorted(glob.glob(f"{directory}/shard-*.csv")):
        with open(path, encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") == "ok":
                    rows[int(row["row_id"])] = row
    return rows


def prospective_tags(row: dict, fields: list[str]) -> list[str]:
    value = json.loads(row["pred_tags"])
    seen, tags = set(), []
    for field in fields:
        for tag in value.get(field, []):
            key = norm(tag)
            if key and key not in seen:
                seen.add(key)
                tags.append(tag.strip())
    return tags


def load_future(path: str, max_events: int) -> dict[str, list[dict]]:
    rows = collections.defaultdict(list)
    with open(path, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                ts = float(row.get("ts") or 0)
            except ValueError:
                ts = 0.0
            rows[row["user_id"]].append({"tag": row["tag"].strip(), "src": row.get("src", ""), "ts": ts})
    result = {}
    for uid, events in rows.items():
        events.sort(key=lambda item: item["ts"], reverse=True)
        seen, selected = set(), []
        for event in events:
            key = norm(event["tag"])
            if not key or key in seen:
                continue
            seen.add(key)
            selected.append(event)
            if len(selected) >= max_events:
                break
        result[uid] = selected
    return result


def build_prompt(candidates: list[tuple[str, str]], events: list[dict]) -> str:
    event_lines = "\n".join(
        f"- [{event['src']}] {event['tag']}" for event in events
    )
    candidate_lines = "\n".join(f"- {cid}: {tag}" for cid, tag in candidates)
    return f"""
【未来行为】
{event_lines}

【候选前瞻兴趣】
{candidate_lines}

请逐个评估候选兴趣：
1. support=2：未来行为中有直接、清晰的语义证据；
2. support=1：未来行中有合理但较弱或较间接的证据；
3. support=0：未来行中没有证据。

另外为语义上高度重叠、可在同一次召回中互相替代的候选分配相同 cluster。
例如“露营攻略”与“户外露营”可同簇；“露营”与“户外摄影”不应仅因为都属户外而同簇。

严格输出 JSON 对象，每个候选 ID 都必须出现，不要输出其他文字：
{{"C01": {{"support": 0, "cluster": "G01"}}, "C02": {{"support": 2, "cluster": "G02"}}}}
""".strip()


def parse_json(text: str) -> dict:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        text = match.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end >= start:
            text = text[start:end + 1]
    value = json.loads(text)
    return value if isinstance(value, dict) else {}


def call_judge(prompt: str, model: str) -> tuple[dict, str]:
    endpoint = f"{GEMINI_BASE_URL}/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": os.environ["GEMINI_API_KEY"],
    }
    body = {
        "contents": [{"role": "user", "parts": [{"text": SYSTEM + "\n\n" + prompt}]}],
        # Gemini 2.5 Pro counts hidden reasoning against this budget.  The
        # project's existing judge uses 12k to avoid truncating short JSON.
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 12000},
    }
    delay = 1.5
    for attempt in range(5):
        try:
            response = requests.post(endpoint, headers=headers, json=body, timeout=300)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError("Gemini returned no candidates")
            parts = (candidates[0].get("content") or {}).get("parts") or []
            raw = "".join(part.get("text", "") for part in parts if "text" in part)
            if not raw.strip():
                raise RuntimeError("Gemini returned an empty response")
            return parse_json(raw), raw
        except Exception:
            if attempt == 4:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def evaluate_one(
    row_id: int,
    sft_row: dict,
    bc_row: dict,
    events: list[dict],
    model: str,
    seed: int,
    fields: list[str],
) -> dict:
    sft_tags, bc_tags = prospective_tags(sft_row, fields), prospective_tags(bc_row, fields)
    by_norm = {}
    for tag in sft_tags + bc_tags:
        by_norm.setdefault(norm(tag), tag)
    tags = list(by_norm.values())
    random.Random(seed + row_id).shuffle(tags)
    candidates = [(f"C{i + 1:02d}", tag) for i, tag in enumerate(tags)]
    id_by_norm = {norm(tag): cid for cid, tag in candidates}
    prompt = build_prompt(candidates, events)
    judged, raw = call_judge(prompt, model)
    clean = {}
    for cid, _ in candidates:
        item = judged.get(cid, {})
        try:
            support = max(0, min(2, int(item.get("support", 0))))
        except (TypeError, ValueError):
            support = 0
        cluster = str(item.get("cluster") or cid).strip()
        clean[cid] = {"support": support, "cluster": cluster}
    return {
        "row_id": row_id,
        "user_id": sft_row["user_id"],
        "fields": fields,
        "n_future_total": len(events),
        "future": events,
        "candidates": {cid: tag for cid, tag in candidates},
        "sft_ids": [id_by_norm[norm(tag)] for tag in sft_tags],
        "bc_ids": [id_by_norm[norm(tag)] for tag in bc_tags],
        "judge": clean,
        "raw": raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-dir", required=True)
    parser.add_argument("--bc-dir", required=True)
    parser.add_argument("--future", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-size", type=int, default=300)
    parser.add_argument("--max-future-events", type=int, default=160)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--model", default="gemini-2.5-pro")
    parser.add_argument(
        "--fields",
        nargs="+",
        default=DEFAULT_FIELDS,
        help="Output fields included in the prospective-interest set.",
    )
    args = parser.parse_args()

    sft, bc = load_generations(args.sft_dir), load_generations(args.bc_dir)
    future = load_future(args.future, args.max_future_events)
    ids = [i for i in sorted(set(sft) & set(bc)) if future.get(sft[i]["user_id"])]
    ids = random.Random(args.seed).sample(ids, min(args.sample_size, len(ids)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if output.exists():
        with output.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    existing.add(json.loads(line)["row_id"])
                except Exception:
                    pass
    pending = [i for i in ids if i not in existing]
    lock = threading.Lock()
    done = errors = 0
    with output.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(
                evaluate_one,
                i,
                sft[i],
                bc[i],
                future[sft[i]["user_id"]],
                args.model,
                args.seed,
                args.fields,
            ): i
            for i in pending
        }
        for job in as_completed(jobs):
            try:
                result = job.result()
                with lock:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    handle.flush()
                done += 1
            except Exception as exc:
                errors += 1
                print(f"ERROR row={jobs[job]} {type(exc).__name__}: {exc}", flush=True)
            if (done + errors) % 10 == 0:
                print(json.dumps({"done": done, "errors": errors, "pending": len(pending)}, ensure_ascii=False), flush=True)
    print(json.dumps({"selected": len(ids), "already": len(existing & set(ids)), "written": done, "errors": errors}, ensure_ascii=False))


if __name__ == "__main__":
    main()
