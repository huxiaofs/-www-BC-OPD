#!/usr/bin/env python3
"""生成口径校正后的前瞻兴趣 BC 数据。

候选只来自「兴趣扩展标签」。复用 bc_prospective_v3 的证据认定和严格匹配 control，
输出每个 (u, z) 的 full / target-deleted / matched-control 三条历史文本，
供 BC 训练算 s(z|H⁻) 与 s(z|H⁺ctl)（BC loss = [m - CE(H⁻,z) + CE(H⁺ctl,z)]_+）。

输出 JSONL 每行：{user_id, z, user_minus, user_ctl}
  user_minus = 删 z 语义证据后的历史文本（作 chat 的 user 内容）
  user_ctl   = 删等量无关记录的文本

用法：
    INTEREST_MAX_CONCURRENT=48 lf310/bin/python build_bc_data_v3.py \
        --hyp scale_full/hypotheses_*.csv --uids-file train_uids.txt \
        --split-before 2026-05-01 --out bc_data_train.jsonl
"""
from __future__ import annotations

import json
import argparse
import collections
import random
from datetime import date
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

import bc_prospective_v3 as V3
import analyze_search_interest_0617_ok as A
from temporal_split import date_to_sec, split_before
from multi_hypothesis_teacher import _preload_filtered, DEFAULT_CSV, DEFAULT_TRADE_CSV, DEFAULT_TAGS_CSV
from bc_motivation_student import build_student_messages


def process_user(uid, z_items, args, split_sec, split_date, holidays,
                 search_cache, trade_cache, tags_cache):
    stats = collections.Counter(users_seen=1, candidates=len(z_items))
    audit = []
    comm, trans = search_cache.get(uid, ([], []))
    pay = collect = age = gender = None
    if trade_cache is not None and uid in trade_cache:
        pay, collect, age, gender = trade_cache[uid]
    effclk = (tags_cache.get(uid) or []) if tags_cache is not None else []

    comm = A.dedup_same_day(split_before(comm, split_sec))
    trans = A.dedup_same_day(split_before(trans, split_sec))
    pay = split_before(pay, split_sec) if pay else []
    collect = split_before(collect, split_sec) if collect else []
    effclk = A.dedup_same_day(split_before(effclk, split_sec)) if effclk else []
    if not (comm or trans or pay or collect or effclk):
        stats["users_without_history"] += 1
        return [], stats, audit

    flat = V3.flatten_history(comm, trans, pay, collect, effclk)
    z_list = [item["tag"] for item in z_items]
    meta_by_z = {item["tag"]: item for item in z_items}
    classified, judged_indices = V3.classify_and_evidence(flat, z_list, args.model)
    _, user_full = build_student_messages(comm, trans, pay, collect, effclk,
                                          split_date, holidays, age, gender)

    out = []
    for z in z_list:
        parsed = z in classified
        cls, ev_idx = classified.get(z, ("invalid", []))
        audit_row = {
            "user_id": uid,
            "z": z,
            "teacher_count": meta_by_z[z]["count"],
            "teacher_rho": meta_by_z[z]["rho"],
            "teacher_n_valid": meta_by_z[z]["n_valid"],
            "judge_status": cls if parsed else "unparsed",
            "n_evidence": len(ev_idx),
        }
        if cls != "valid":
            stats["invalid_or_unparsed"] += 1
            audit.append(audit_row)
            continue
        ev = set(ev_idx)
        if not ev:
            stats["valid_without_evidence"] += 1
            audit_row["pair_status"] = "no_evidence"
            audit.append(audit_row)
            continue
        ctl, gaps_days = V3.matched_control_indices(
            flat, ev, judged_indices, f"{args.seed}|{uid}|{z}"
        )
        if ctl is None:
            stats["strict_control_failure"] += 1
            audit_row["pair_status"] = "strict_control_failure"
            audit_row["evidence_sources"] = [flat[i][0] for i in sorted(ev)]
            audit.append(audit_row)
            continue
        if args.max_control_gap_days > 0 and max(gaps_days) > args.max_control_gap_days:
            stats["temporal_gap_failure"] += 1
            audit_row.update({
                "pair_status": "temporal_gap_failure",
                "evidence_sources": [flat[i][0] for i in sorted(ev)],
                "control_sources": [flat[i][0] for i in sorted(ctl)],
                "control_mean_gap_days": sum(gaps_days) / len(gaps_days),
                "control_max_gap_days": max(gaps_days),
            })
            audit.append(audit_row)
            continue

        t_comm, t_trans, t_pay, t_coll, t_eff = V3.del_records(comm, trans, pay, collect, effclk, ev)
        _, user_minus = build_student_messages(t_comm, t_trans, t_pay, t_coll, t_eff,
                                               split_date, holidays, age, gender)
        c_comm, c_trans, c_pay, c_coll, c_eff = V3.del_records(comm, trans, pay, collect, effclk, ctl)
        _, user_ctl = build_student_messages(c_comm, c_trans, c_pay, c_coll, c_eff,
                                             split_date, holidays, age, gender)

        out.append({
            "user_id": uid,
            "z": z,
            "z_field": "兴趣扩展标签",
            "teacher_count": meta_by_z[z]["count"],
            "teacher_rho": meta_by_z[z]["rho"],
            "teacher_n_valid": meta_by_z[z]["n_valid"],
            "n_evidence": len(ev),
            "evidence_sources": [flat[i][0] for i in sorted(ev)],
            "control_sources": [flat[i][0] for i in sorted(ctl)],
            "control_mean_gap_days": sum(gaps_days) / len(gaps_days),
            "control_max_gap_days": max(gaps_days),
            "user_full": user_full,
            "user_minus": user_minus,
            "user_ctl": user_ctl,
        })
        audit_row.update({
            "pair_status": "written",
            "evidence_sources": [flat[i][0] for i in sorted(ev)],
            "control_sources": [flat[i][0] for i in sorted(ctl)],
            "control_mean_gap_days": sum(gaps_days) / len(gaps_days),
            "control_max_gap_days": max(gaps_days),
        })
        audit.append(audit_row)
        stats["written"] += 1
        for src in (flat[i][0] for i in ev):
            stats[f"evidence_source/{src}"] += 1
    return out, stats, audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hyp", required=True)
    p.add_argument("--uids-file", required=True)
    p.add_argument("--split-before", required=True)
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--trade-csv", default=str(DEFAULT_TRADE_CSV))
    p.add_argument("--tags-csv", default=str(DEFAULT_TAGS_CSV))
    p.add_argument("--model", default="gemini-2.5-flash-lite")
    p.add_argument("--n-z", type=int, default=4)
    p.add_argument("--rho-threshold", type=float, default=0.0)
    p.add_argument("--max-control-gap-days", type=float, default=0.0,
                   help="任一 target-control 时间差上限；0 表示只审计、不按时间过滤")
    p.add_argument("--limit", type=int, default=0,
                   help="最多处理多少个 uid；0 表示全部")
    p.add_argument("--random-limit", action="store_true",
                   help="在截断到 --limit 前按 seed 确定性打乱用户")
    p.add_argument("--seed", type=int, default=20260929,
                   help="为每个 (uid,z) 固定 control deletion")
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true",
                   help="从 .progress.jsonl 记录的最后提交位置继续，避免重复写入")
    args = p.parse_args()

    z_by_user = V3.select_z(args.hyp, args.n_z, args.rho_threshold)
    want = set(Path(args.uids_file).read_text(encoding="utf-8").splitlines())
    uids = [u for u in z_by_user if u in want]
    eligible_before_limit = len(uids)
    if args.random_limit:
        random.Random(args.seed).shuffle(uids)
    if args.limit > 0:
        uids = uids[:args.limit]
    print(f"目标用户 {len(uids)}（截断前合格 {eligible_before_limit}，全量 z 对齐 {len(z_by_user)}，seed={args.seed}）")

    split_date = date.fromisoformat(args.split_before)
    split_sec = date_to_sec(split_date)
    holidays = A.get_upcoming_gift_holidays(split_date, days_ahead=10)

    target = set(uids)
    print("预加载输入 CSV...")
    search_cache = _preload_filtered(Path(args.csv), target, "search")
    trade_cache = _preload_filtered(Path(args.trade_csv), target, "trade")
    tags_cache = _preload_filtered(Path(args.tags_csv), target, "tags")

    out_path = Path(args.out)
    audit_path = out_path.with_suffix(out_path.suffix + ".audit.jsonl")
    progress_path = out_path.with_suffix(out_path.suffix + ".progress.jsonl")

    completed = set()
    if args.resume and progress_path.exists():
        last = None
        with open(progress_path, encoding="utf-8") as pf:
            for line in pf:
                if line.strip():
                    row = json.loads(line)
                    completed.add(row["user_id"])
                    last = row
        if last is not None:
            # 每个用户的写入以 progress 行为提交点。若进程恰好在数据写入后、
            # progress 写入前退出，恢复时先截回最后一个完整提交，避免重复样本。
            for path, key in ((out_path, "out_offset"), (audit_path, "audit_offset")):
                if path.exists():
                    with open(path, "r+b") as f:
                        f.truncate(last[key])
        print(f"断点恢复：已完成 {len(completed)} 个用户，剩余 {len(uids) - len(completed)} 个")
    elif not args.resume:
        for path in (out_path, audit_path, progress_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")

    uids = [uid for uid in uids if uid not in completed]

    def _run(uid):
        try:
            entries, stats, audit_rows = process_user(
                uid, z_by_user[uid], args, split_sec, split_date, holidays,
                search_cache, trade_cache, tags_cache
            )
            return uid, True, entries, stats, audit_rows
        except Exception as e:
            tqdm.write(f"[ERROR] uid={uid}: {e}")
            return uid, False, [], collections.Counter(errors=1), []

    mode = "a" if args.resume else "a"
    with open(out_path, mode, encoding="utf-8") as f, \
            open(audit_path, mode, encoding="utf-8") as audit_f, \
            open(progress_path, mode, encoding="utf-8") as progress_f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run, uid) for uid in uids]
            for fut in tqdm(as_completed(futs), total=len(uids), desc="BC 证据"):
                uid, ok, entries, stats, audit_rows = fut.result()
                if not ok:
                    continue
                for row in audit_rows:
                    audit_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                for e in entries:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
                f.flush()
                audit_f.flush()
                progress_f.write(json.dumps({
                    "user_id": uid,
                    "stats": dict(stats),
                    "out_offset": f.tell(),
                    "audit_offset": audit_f.tell(),
                }, ensure_ascii=False) + "\n")
                progress_f.flush()

    aggregate = collections.Counter()
    completed_total = 0
    with open(progress_path, encoding="utf-8") as pf:
        for line in pf:
            if not line.strip():
                continue
            row = json.loads(line)
            aggregate.update(row["stats"])
            completed_total += 1
    n_entries = aggregate.get("written", 0)
    print(f"\n累计写入 {n_entries} 条 BC 样本 → {out_path}")
    summary = {
        "config": {
            "hyp": args.hyp,
            "uids_file": args.uids_file,
            "split_before": args.split_before,
            "model": args.model,
            "n_z": args.n_z,
            "rho_threshold": args.rho_threshold,
            "limit": args.limit,
            "random_limit": args.random_limit,
            "seed": args.seed,
            "max_control_gap_days": args.max_control_gap_days,
        },
        "completed_users": completed_total,
        "eligible_users": eligible_before_limit if args.limit <= 0 else min(args.limit, eligible_before_limit),
        "counts": dict(sorted(aggregate.items())),
    }
    summary_path = out_path.with_suffix(out_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"审计汇总 → {summary_path}")
    print(f"逐候选审计 → {audit_path}")


if __name__ == "__main__":
    main()
