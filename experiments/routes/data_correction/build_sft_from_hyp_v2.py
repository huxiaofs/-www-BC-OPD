#!/usr/bin/env python3
"""从校正后的 M-hypothesis 聚合结果构建 SFT 训练集（Alpaca JSONL）。

已有聚合文件中少量行因单次回答内重复计数而出现 count > n_valid / rho > 1。
聚合文件无法还原这些标签真实出现于多少次独立采样，因此本脚本直接排除异常行。

SFT baseline：学生学「历史行为 → 共识兴趣标签」。共识 = 每字段 ρ̂ >= 阈值的标签（按 ρ̂ 降序）。
  instruction = 简化 system prompt + 用户历史（复用 teacher 的 build_user_prompt，截掉输出格式指令）
  output      = 简洁行格式的 4 字段共识标签（兴趣标签：… \n 推荐兴趣标签：… \n …）

与 build_sft_dataset.py 的差别：标签来源是「M 次采样共识（ρ̂）」而非「单次 teacher 输出」，
且按 ρ̂ 阈值去噪。产出直接喂 prepare_sft_dataset.py / LLaMA-Factory。

用法：
    python build_sft_from_hyp.py --hyp hypothesis_results/scale_500/hypotheses_*.csv \
        --split-before 2026-05-01 --rho-threshold 0.5 --out sft_data.jsonl
"""
from __future__ import annotations

import csv
import json
import argparse
import collections
from datetime import date
from pathlib import Path

# Keep urllib3's default TLS backend when the server runtime does not provide
# the optional pyOpenSSL package required by the shared analysis module.
try:
    import OpenSSL  # noqa: F401
except ImportError:
    import sys
    import types
    import urllib3.contrib
    _pyopenssl_stub = types.ModuleType("urllib3.contrib.pyopenssl")
    _pyopenssl_stub.inject_into_urllib3 = lambda: None
    sys.modules.setdefault("urllib3.contrib.pyopenssl", _pyopenssl_stub)
    urllib3.contrib.pyopenssl = _pyopenssl_stub

import analyze_search_interest_0617_ok as A
from temporal_split import date_to_sec, split_before
from multi_hypothesis_teacher import _preload_filtered, FIELD_ORDER, DEFAULT_CSV, DEFAULT_TRADE_CSV, DEFAULT_TAGS_CSV
from build_sft_dataset import _SIMPLIFIED_SYSTEM_PROMPT


def load_hyp(path: str, wanted_uids: set | None = None,
             rho_threshold: float = 0.0) -> dict:
    """返回 {uid: {field: {tag: rho}}}。"""
    per_user = collections.defaultdict(lambda: collections.defaultdict(dict))
    invalid_support_rows = 0
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if wanted_uids is not None and r["user_id"] not in wanted_uids:
                continue
            count = int(r["count"])
            n_valid = int(r["n_valid"])
            rho = float(r["rho"])
            if count > n_valid or not (0.0 <= rho <= 1.0):
                invalid_support_rows += 1
                continue
            if rho < rho_threshold:
                continue
            per_user[r["user_id"]][r["field"]][r["tag"]] = rho
    print(f"排除不可能支持度行：{invalid_support_rows}")
    return {uid: dict(fields) for uid, fields in per_user.items()}


def consensus_tags(fields: dict, threshold: float, max_tags: int) -> dict:
    """返回 {field: [tags]}，ρ̂>=threshold 按 ρ̂ 降序、截断 max_tags。"""
    out = {}
    for f in FIELD_ORDER:
        tags = sorted(
            ((t, rho) for t, rho in fields.get(f, {}).items() if rho >= threshold),
            key=lambda x: -x[1],
        )
        out[f] = [t for t, _ in tags[:max_tags]]
    return out


def build_instruction(comm, trans, pay, collect, effclk, split_date, holidays, age, gender):
    up = A.build_user_prompt(
        comm, trans, pay_records=pay or None, collect_records=collect or None,
        effclk_tags=effclk or None, ref_date=split_date, upcoming_holidays=holidays,
        user_age=age, user_gender=gender, content_vocab=None)
    idx = up.find("请按以下格式输出")
    if idx != -1:
        up = up[:idx].rstrip()
    return _SIMPLIFIED_SYSTEM_PROMPT + "\n\n" + up


def build_output(consensus: dict) -> str:
    lines = []
    for f in FIELD_ORDER:
        lines.append(f"{f}：{'、'.join(consensus.get(f, []))}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="M-hypothesis → SFT 数据")
    p.add_argument("--hyp", required=True)
    p.add_argument("--split-before", required=True)
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--trade-csv", default=str(DEFAULT_TRADE_CSV))
    p.add_argument("--tags-csv", default=str(DEFAULT_TAGS_CSV))
    p.add_argument("--rho-threshold", type=float, default=0.5)
    p.add_argument("--max-tags", type=int, default=14)
    p.add_argument("--out", default="sft_data.jsonl")
    p.add_argument("--uids-file", default=None, help="只用文件里的 uid（train/test 过滤）")
    args = p.parse_args()

    wanted_uids = None
    if args.uids_file:
        wanted_uids = set(Path(args.uids_file).read_text(encoding="utf-8").splitlines())
    hyp = load_hyp(args.hyp, wanted_uids, args.rho_threshold)
    uids = list(hyp.keys())
    print(f"hyp 里 {len(uids)} 个用户，ρ̂ 阈值 {args.rho_threshold}")

    split_date = date.fromisoformat(args.split_before)
    split_sec = date_to_sec(split_date)
    holidays = A.get_upcoming_gift_holidays(split_date, days_ahead=10)

    print("预加载输入 CSV（重建历史）...")
    target = set(uids)
    search_cache = _preload_filtered(Path(args.csv), target, "search")
    trade_cache = _preload_filtered(Path(args.trade_csv), target, "trade")
    tags_cache = _preload_filtered(Path(args.tags_csv), target, "tags")

    out_path = Path(args.out)
    n_written = 0
    n_skipped = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for uid in uids:
            consensus = consensus_tags(hyp[uid], args.rho_threshold, args.max_tags)
            if not any(consensus[f] for f in FIELD_ORDER):
                n_skipped += 1
                continue

            comm, trans = search_cache.get(uid, ([], []))
            pay = collect = age = gender = None
            if uid in trade_cache:
                pay, collect, age, gender = trade_cache[uid]
            effclk = tags_cache.get(uid) or []

            comm = A.dedup_same_day(split_before(comm, split_sec))
            trans = A.dedup_same_day(split_before(trans, split_sec))
            pay = split_before(pay, split_sec) if pay else []
            collect = split_before(collect, split_sec) if collect else []
            effclk = A.dedup_same_day(split_before(effclk, split_sec)) if effclk else []

            instruction = build_instruction(comm, trans, pay, collect, effclk,
                                            split_date, holidays, age, gender)
            output = build_output(consensus)

            f.write(json.dumps({"user_id": uid, "instruction": instruction, "output": output}, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"\n写入 {n_written} 条（跳过 {n_skipped} 个无共识标签的用户）→ {out_path}")


if __name__ == "__main__":
    main()
