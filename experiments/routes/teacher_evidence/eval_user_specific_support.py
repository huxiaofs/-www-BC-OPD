#!/usr/bin/env python3
"""Blind LLM-judge evaluation of user-specific behavioral grounding.

Candidates from both systems are merged and shuffled. The judge only sees
behavior before the prediction point and must cite concrete behavioral evidence.
This evaluates personalized grounding rather than future realization.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

import load_config  # noqa: F401 -- loads AI_KEY on the experiment server


GEMINI_BASE_URL = "https://openai.shizhuang-inc.com/google/v1"
SYSTEM = """你是推荐系统的独立评估专家。你的任务是判断候选前瞻兴趣是否受到当前用户具体历史行为的支持，而不是判断该兴趣在一般人群中是否语义合理。

请遵守以下原则：
1. 只能使用给出的用户历史，不得利用常识替用户补齐偏好；
2. 前瞻兴趣允许尚未在历史中直接出现，但必须能从用户的具体行为形成有区分度的推断；
3. 节日礼物、单次采购和工具性消费不能轻易当作用户本人的稳定兴趣；
4. 如果一个候选主要来自普遍共现或世界知识、却找不到当前用户的具体依据，应降低 behavioral_support；
5. evidence 必须引用用户历史中实际出现的简短词组，不得编造；
6. 仅属于同一宽泛大类不等于有特异证据。例如，跑鞋/球鞋本身不足以强支持“运动营养品”、“运动恢复器械”或“运动手表”，除非历史还有训练、恢复、营养或智能运动设备等更具体的信号；
7. 如果候选兴趣本身或高度近义词已经直接出现在历史中，必须标记 historical_overlap=true。它可以有高行为支持，但不能被视为成功的“历史未见”前瞻推断；
8. 候选已被随机打乱，不要猜测它来自哪个模型。"""


def norm(text: str) -> str:
    return "".join((text or "").strip().lower().split())


def parse_json(text: str) -> dict:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        text = match.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end >= start:
            text = text[start : end + 1]
    value = json.loads(text)
    return value if isinstance(value, dict) else {}


def build_prompt(history: str, candidates: list[tuple[str, str]]) -> str:
    lines = "\n".join(f"- {cid}: {tag}" for cid, tag in candidates)
    return f"""
【用户历史】
{history}

【候选前瞻兴趣】
{lines}

请逐个评估：
- behavioral_support=0：没有当前用户的具体行为依据，主要是通用语义联想；
- behavioral_support=1：存在较弱或间接的个体依据；
- behavioral_support=2：存在明确、可辨认的个体行为依据；
- behavioral_support=3：有多个时间点或多种高可信行为共同支持。

同时给出：
- specificity=0：引用的行为可以同样支持许多无关兴趣；
- specificity=1：行为与候选有一定区分性；
- specificity=2：行为对该候选有较强的特异性。
- prior_only：若主要由通用知识/群体共现得出而非当前用户行为，则为 true。
- historical_overlap：若候选或高度近义兴趣已在历史中直接出现，则为 true。
- evidence：最多 3 个来自用户历史的原文短语；无依据时为空列表。

严格输出 JSON 对象，每个候选 ID 都必须出现，不要输出其他文字：
{{"C01": {{"behavioral_support": 2, "specificity": 2, "prior_only": false, "historical_overlap": false, "evidence": ["帐篷", "户外炉具"]}}}}
""".strip()


def call_judge(prompt: str, model: str) -> tuple[dict, str]:
    endpoint = f"{GEMINI_BASE_URL}/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['AI_KEY']}",
    }
    body = {
        "contents": [
            {"role": "user", "parts": [{"text": SYSTEM + "\n\n" + prompt}]}
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 12000},
    }
    delay = 1.5
    for attempt in range(5):
        try:
            response = requests.post(
                endpoint, headers=headers, json=body, timeout=300
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.text[:500]}"
                )
            data = response.json()
            api_candidates = data.get("candidates") or []
            if not api_candidates:
                raise RuntimeError("Gemini returned no candidates")
            parts = (api_candidates[0].get("content") or {}).get("parts") or []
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


def validate_evidence(evidence: object, history: str) -> list[str]:
    if not isinstance(evidence, list):
        return []
    accepted: list[str] = []
    compact_history = norm(history)
    for value in evidence[:3]:
        text = str(value).strip()
        if text and norm(text) in compact_history:
            accepted.append(text)
    return accepted


def evaluate_one(row: dict, model: str, seed: int) -> dict:
    by_norm: dict[str, str] = {}
    for tag in row["sft_tags"] + row["bc_tags"]:
        by_norm.setdefault(norm(tag), tag)
    merged = list(by_norm.values())
    random.Random(seed + int(row["row_id"])).shuffle(merged)
    candidates = [(f"C{i + 1:02d}", tag) for i, tag in enumerate(merged)]
    id_by_norm = {norm(tag): cid for cid, tag in candidates}
    judged, raw = call_judge(build_prompt(row["history"], candidates), model)

    clean = {}
    for cid, _ in candidates:
        item = judged.get(cid, {})
        try:
            support = max(0, min(3, int(item.get("behavioral_support", 0))))
        except (TypeError, ValueError):
            support = 0
        try:
            specificity = max(0, min(2, int(item.get("specificity", 0))))
        except (TypeError, ValueError):
            specificity = 0
        clean[cid] = {
            "behavioral_support": support,
            "specificity": specificity,
            "prior_only": bool(item.get("prior_only", False)),
            "historical_overlap": bool(item.get("historical_overlap", False)),
            "evidence": validate_evidence(item.get("evidence"), row["history"]),
        }
    return {
        "row_id": row["row_id"],
        "user_id": row["user_id"],
        "candidates": {cid: tag for cid, tag in candidates},
        "sft_ids": [id_by_norm[norm(tag)] for tag in row["sft_tags"]],
        "bc_ids": [id_by_norm[norm(tag)] for tag in row["bc_tags"]],
        "outputs_changed": row["outputs_changed"],
        "judge": clean,
        "raw": raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--model", default="gemini-2.5-pro")
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rows = rows[: args.sample_size]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing: set[int] = set()
    if output.exists():
        with output.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    existing.add(int(json.loads(line)["row_id"]))
                except Exception:
                    pass
    pending = [row for row in rows if int(row["row_id"]) not in existing]
    lock = threading.Lock()
    done = errors = 0
    with output.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:
        jobs = {
            pool.submit(evaluate_one, row, args.model, args.seed): row["row_id"]
            for row in pending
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
                print(
                    f"ERROR row={jobs[job]} {type(exc).__name__}: {exc}",
                    flush=True,
                )
            if (done + errors) % 10 == 0:
                print(
                    json.dumps(
                        {"done": done, "errors": errors, "pending": len(pending)},
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    print(
        json.dumps(
            {
                "selected": len(rows),
                "already": len(existing & {int(r["row_id"]) for r in rows}),
                "written": done,
                "errors": errors,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
