#!/usr/bin/env python3
"""前瞻兴趣 Behavior Contrast 数据构造与动机实验 v3。

v3 统一论文与实现口径：
  1. z 只来自「兴趣扩展标签」，即历史未明确出现的商品/消费方向；
  2. 保留多次 teacher 推理得到的 count/rho/n_valid；
  3. judge 输入按行为来源分层并优先保留近期记录，避免前 100 条被单一来源占满；
  4. control 与 target deletion 严格匹配删除数量、行为来源，并在来源内匹配最近时间位置。

判别仍为：删除 z 的支持证据比删除匹配的无关行为引起更大预测变化，说明模型对
当前用户的个体证据具有选择性响应。

用法：
    python bc_prospective_v3.py --hyp <hyp.csv> --split-before 2026-05-01 --M 8 --limit 100
"""
from __future__ import annotations

import csv
import re
import argparse
import collections
import random
import hashlib
import threading
from datetime import date
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

# The server's current lightweight Python runtime has requests/urllib3 but no
# optional pyOpenSSL package.  The shared analysis module only uses this import
# to enable an alternative TLS backend, so keep urllib3's default backend when
# pyOpenSSL is unavailable.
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
from temporal_split import date_to_sec, split_before, to_sec
from multi_hypothesis_teacher import (
    _call, _preload_filtered, FIELD_ORDER,
    DEFAULT_CSV, DEFAULT_TRADE_CSV, DEFAULT_TAGS_CSV,
)

_Z_FIELDS = ("兴趣扩展标签",)
_MAX_RECS_IN_JUDGE = 160
_MIN_PER_SOURCE_IN_JUDGE = 12
_MAX_EVIDENCE_PER_Z = 8


def has_english(tag: str) -> bool:
    return bool(re.search(r"[A-Za-z]", tag))


def is_item_id(tag: str) -> bool:
    return bool(re.fullmatch(r"[0-9\-\.]+", tag))


def select_z(hyp_path: str, n_z: int, rho_threshold: float = 0.0) -> dict:
    """每用户取 top-n 前瞻兴趣，返回 {uid: [{tag,count,rho,n_valid}, ...]}。"""
    per_user = collections.defaultdict(list)
    with open(hyp_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["field"] not in _Z_FIELDS:
                continue
            tag = r["tag"].strip()
            count = int(r["count"])
            n_valid = int(r["n_valid"])
            rho = float(r["rho"])
            # Historical aggregate files may contain within-response duplicate
            # counting.  Such rows have impossible support and cannot be
            # repaired from aggregates alone, so exclude them instead of cap.
            if count > n_valid or not (0.0 <= rho <= 1.0):
                continue
            if not tag or is_item_id(tag) or rho < rho_threshold:
                continue
            per_user[r["user_id"]].append({
                "tag": tag,
                "count": count,
                "rho": rho,
                "n_valid": n_valid,
            })
    z_by_user = {}
    for uid, candidates in per_user.items():
        candidates.sort(key=lambda x: (-x["count"], -x["rho"], x["tag"]))
        zs, seen = [], set()
        for item in candidates:
            if item["tag"] in seen:
                continue
            seen.add(item["tag"])
            zs.append(item)
            if len(zs) >= n_z:
                break
        if zs:
            z_by_user[uid] = zs
    return z_by_user


def flatten_history(comm, trans, pay, collect, effclk):
    """扁平化历史记录为 [(source, record, text), ...]，text 供 judge 阅读。"""
    recs = []
    for r in comm:
        recs.append(("comm", r, r.get("kw", "")))
    for r in trans:
        recs.append(("trans", r, r.get("kw", "")))
    for r in (pay or []):
        recs.append(("pay", r, r.get("title", "")))
    for r in (collect or []):
        recs.append(("collect", r, r.get("title", "")))
    for r in (effclk or []):
        recs.append(("effclk", r, r.get("tag", "")))
    return recs


def select_judge_indices(recs, max_records=_MAX_RECS_IN_JUDGE,
                         min_per_source=_MIN_PER_SOURCE_IN_JUDGE):
    """按来源分层抽取 judge 可见记录，并用最近记录填充剩余预算。"""
    by_source = collections.defaultdict(list)
    for idx, (src, rec, _) in enumerate(recs):
        by_source[src].append(idx)
    for src in by_source:
        by_source[src].sort(
            key=lambda i: (-to_sec(recs[i][1].get("ts") or recs[i][1].get("date")), i)
        )
    selected = set()
    for src in ("comm", "trans", "pay", "collect", "effclk"):
        selected.update(by_source.get(src, [])[:min_per_source])
    remaining = [i for i in range(len(recs)) if i not in selected]
    remaining.sort(
        key=lambda i: (-to_sec(recs[i][1].get("ts") or recs[i][1].get("date")), i)
    )
    for idx in remaining:
        if len(selected) >= max_records:
            break
        selected.add(idx)
    return sorted(selected, key=lambda i: (
        -to_sec(recs[i][1].get("ts") or recs[i][1].get("date")), i
    ))


def classify_and_evidence(recs, z_list, model):
    """判定候选有效性与个体证据，返回 (结果, judge 可见原始索引)。"""
    if not recs or not z_list:
        return {}, []
    shown_indices = select_judge_indices(recs)
    shown = [recs[i] for i in shown_indices]
    lines = "\n".join(
        f"{i}. [{src}] {text}" for i, (src, _, text) in enumerate(shown, 1)
    )
    prompt = (
        "你是推荐系统兴趣建模专家。\n\n"
        "用户的历史行为记录（编号）如下：\n" + lines + "\n\n"
        "待判定兴趣标签：\n" + "、".join(z_list) + "\n\n"
        "这些标签来自模型生成的『兴趣扩展标签』。请对每个标签做两件事：\n"
        "① 只判断标签粒度：品类、消费场景或配套需求写『方向』；单一品牌、具体 SKU/货号、"
        "无明确含义的词写『具体』。这一步只判断标签本身，不考虑当前用户是否有相关行为。"
        "例如『运动营养品』『男士护肤品』『户外背包』始终属于『方向』。\n"
        "② 对『方向』标签，找出历史中【支持模型针对该用户提出这一扩展方向】的行为编号。"
        "允许间接证据，例如『马拉松补给』可支持『运动恢复装备』；但仅凭一般常识即可联想到、"
        "在该用户历史中找不到对应依据的，不要标号。最多返回 8 条最强证据，优先选择直接、"
        "近期且行为强度高的记录。\n\n"
        "输出每标签一行『标签:方向,编号1,编号2,...』或『标签:具体』；"
        "属于方向但无个体证据时写『标签:方向,无』。不要输出解释。"
    )
    r = _call(prompt, model, temperature=0.0, max_output_tokens=4000)
    result = {}
    for line in r.get("reply", "").splitlines():
        line = line.strip()
        sep = "：" if "：" in line else ":"
        if sep not in line:
            continue
        z, _, rest = line.partition(sep)
        z = z.strip()
        if z not in z_list:
            continue
        parts = [x.strip() for x in rest.replace("，", ",").split(",")]
        cls = parts[0] if parts else ""
        if any(x in cls for x in ("具体", "品牌", "SKU", "货号", "无效")):
            result[z] = ("invalid", [])
            continue
        idxs = []
        for tok in parts[1:]:
            if tok.isdigit():
                idxs.append(int(tok) - 1)
        original = []
        for i in idxs:
            if 0 <= i < len(shown_indices) and shown_indices[i] not in original:
                original.append(shown_indices[i])
            if len(original) >= _MAX_EVIDENCE_PER_Z:
                break
        result[z] = ("valid", original)
    return result, shown_indices


def matched_control_indices(recs, evidence_indices, judged_indices, seed_key):
    """同来源、最近时间、无放回地为每条 target evidence 匹配一条 control。"""
    evidence = set(evidence_indices)
    available = set(judged_indices) - evidence
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    controls, gaps_days = [], []

    # 先匹配同来源候选最少的 evidence，避免贪心顺序造成可行匹配失败。
    ordered = sorted(evidence, key=lambda e: (
        sum(1 for i in available if recs[i][0] == recs[e][0]), e
    ))
    for ev in ordered:
        src = recs[ev][0]
        candidates = [i for i in available if recs[i][0] == src]
        if not candidates:
            return None, None
        ev_ts = to_sec(recs[ev][1].get("ts") or recs[ev][1].get("date"))
        rng.shuffle(candidates)
        ctl = min(candidates, key=lambda i: abs(
            to_sec(recs[i][1].get("ts") or recs[i][1].get("date")) - ev_ts
        ))
        ctl_ts = to_sec(recs[ctl][1].get("ts") or recs[ctl][1].get("date"))
        controls.append(ctl)
        gaps_days.append(abs(ctl_ts - ev_ts) / 86400.0)
        available.remove(ctl)
    return set(controls), gaps_days


def build_prompt(comm, trans, pay, collect, effclk, split_date, holidays, age, gender, vocab):
    return A.SYSTEM_PROMPT + "\n\n" + A.build_user_prompt(
        comm, trans, pay_records=pay or None, collect_records=collect or None,
        effclk_tags=effclk or None, ref_date=split_date, upcoming_holidays=holidays,
        user_age=age, user_gender=gender, content_vocab=vocab)


def sample_z_support(prompt, model, M, z):
    hit = 0
    n = 0
    for _ in range(M):
        r = _call(prompt, model, 1.0)
        parsed = A._parse_sim_reply(r.get("reply", ""))
        if not A._is_sim_reply_valid(parsed):
            r = _call(prompt, model, 1.0)
            parsed = A._parse_sim_reply(r.get("reply", ""))
            if not A._is_sim_reply_valid(parsed):
                continue
        n += 1
        if any(z in (parsed.get(f) or []) for f in FIELD_ORDER):
            hit += 1
    return (hit / n if n else 0.0), n


def del_records(comm, trans, pay, collect, effclk, del_idxs):
    """del_idxs: 0-based 扁平索引集合，删除对应记录。"""
    flat = flatten_history(comm, trans, pay, collect, effclk)
    keep = [r for i, r in enumerate(flat) if i not in del_idxs]
    # 重新按 source 分组
    g = {"comm": [], "trans": [], "pay": [], "collect": [], "effclk": []}
    for src, rec, _ in keep:
        g[src].append(rec)
    return g["comm"], g["trans"], g["pay"], g["collect"], g["effclk"]


def process_user(uid, z_items, args, split_sec, split_date, holidays, content_vocab,
                 search_cache, trade_cache, tags_cache):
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
        return None

    flat = flatten_history(comm, trans, pay, collect, effclk)
    z_list = [item["tag"] for item in z_items]
    classified, judged_indices = classify_and_evidence(flat, z_list, args.model)

    full_prompt = build_prompt(comm, trans, pay, collect, effclk, split_date, holidays, age, gender, content_vocab)

    out = []
    meta_by_z = {item["tag"]: item for item in z_items}
    for z in z_list:
        cls, ev_idx = classified.get(z, ("invalid", []))
        if cls != "valid":
            continue
        ev = set(ev_idx)
        if not ev:
            continue
        n_ev = len(ev)
        ctl, gaps_days = matched_control_indices(
            flat, ev, judged_indices, f"{args.seed}|{uid}|{z}"
        )
        if ctl is None:
            continue

        rho_full, _ = sample_z_support(full_prompt, args.model, args.M, z)

        t_comm, t_trans, t_pay, t_coll, t_eff = del_records(comm, trans, pay, collect, effclk, ev)
        t_prompt = build_prompt(t_comm, t_trans, t_pay, t_coll, t_eff, split_date, holidays, age, gender, content_vocab)
        rho_tgt, _ = sample_z_support(t_prompt, args.model, args.M, z)

        c_comm, c_trans, c_pay, c_coll, c_eff = del_records(comm, trans, pay, collect, effclk, ctl)
        c_prompt = build_prompt(c_comm, c_trans, c_pay, c_coll, c_eff, split_date, holidays, age, gender, content_vocab)
        rho_ctl, _ = sample_z_support(c_prompt, args.model, args.M, z)

        out.append({
            "uid": uid, "z": z, "n_evidence": n_ev,
            "teacher_count": meta_by_z[z]["count"],
            "teacher_rho": meta_by_z[z]["rho"],
            "teacher_n_valid": meta_by_z[z]["n_valid"],
            "control_mean_gap_days": sum(gaps_days) / len(gaps_days),
            "control_max_gap_days": max(gaps_days),
            "rho_full": rho_full, "rho_tgt": rho_tgt, "rho_ctl": rho_ctl,
            "delta_tgt": rho_full - rho_tgt, "delta_ctl": rho_full - rho_ctl,
        })
    return out


def main():
    p = argparse.ArgumentParser(description="前瞻兴趣 Behavior Contrast v3")
    p.add_argument("--hyp", required=True)
    p.add_argument("--split-before", required=True)
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--trade-csv", default=str(DEFAULT_TRADE_CSV))
    p.add_argument("--tags-csv", default=str(DEFAULT_TAGS_CSV))
    p.add_argument("--model", default="gemini-2.5-flash-lite")
    p.add_argument("--M", type=int, default=8)
    p.add_argument("--n-z", type=int, default=4)
    p.add_argument("--rho-threshold", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=20261001)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--random-limit", action="store_true")
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "hypothesis_results" / "bc_prospective_v3"))
    args = p.parse_args()

    z_by_user = select_z(args.hyp, args.n_z, args.rho_threshold)
    uids = list(z_by_user.keys())
    if args.random_limit and len(uids) > args.limit:
        uids = random.sample(uids, args.limit)
    else:
        uids = uids[:args.limit]
    print(f"选取 {len(uids)} 用户 × {args.n_z} 前瞻兴趣 z，M={args.M}")

    split_sec = date_to_sec(date.fromisoformat(args.split_before))
    split_date = date.fromisoformat(args.split_before)
    holidays = A.get_upcoming_gift_holidays(split_date, days_ahead=10)
    content_vocab = A.load_content_interest_vocab(A.DEFAULT_CONTENT_INTEREST_CSV)

    target = set(uids)
    print("预加载（仅目标 uid）...")
    search_cache = _preload_filtered(Path(args.csv), target, "search")
    trade_cache = _preload_filtered(Path(args.trade_csv), target, "trade")
    tags_cache = _preload_filtered(Path(args.tags_csv), target, "tags")

    results = []
    lock = threading.Lock()

    def _run(uid):
        try:
            out = process_user(uid, z_by_user[uid], args, split_sec, split_date, holidays,
                               content_vocab, search_cache, trade_cache, tags_cache)
            with lock:
                if out:
                    results.extend(out)
        except Exception as e:
            tqdm.write(f"[ERROR] uid={uid}: {e}")

    workers = min(args.workers, len(uids))
    with tqdm(total=len(uids), desc="BC prospective v3", unit="uid") as pbar:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run, uid) for uid in uids]
            for fut in as_completed(futs):
                fut.result()
                pbar.update(1)

    if not results:
        print("无有效结果")
        return

    d_tgt = [r["delta_tgt"] for r in results]
    d_ctl = [r["delta_ctl"] for r in results]
    n = len(results)
    mean_tgt = sum(d_tgt) / n
    mean_ctl = sum(d_ctl) / n
    # 脱钩 = Δ_tgt 与 Δ_ctl 接近（差 < ε），且都不大；扎根 = Δ_tgt ≫ Δ_ctl
    eps = 0.15
    decoupled = sum(1 for t, c in zip(d_tgt, d_ctl) if abs(t - c) < eps)
    rooted = sum(1 for t, c in zip(d_tgt, d_ctl) if t > c + eps)

    print(f"\n有效 (u,z) 对：{n}")
    print(f"{'指标':<28} {'值':>10}")
    print(f"{'mean(Δ_tgt)':<28} {mean_tgt:>10.3f}")
    print(f"{'mean(Δ_ctl)':<28} {mean_ctl:>10.3f}")
    print(f"{'mean(Δ_tgt - Δ_ctl)':<28} {mean_tgt - mean_ctl:>10.3f}")
    print(f"{'扎根比例(Δ_tgt>Δ_ctl+ε)':<28} {rooted/n:>10.1%}")
    print(f"{'脱钩比例(|Δ_tgt-Δ_ctl|<ε)':<28} {decoupled/n:>10.1%}")

    print(f"\n按 ρ̂(z|H_u) 分层：")
    for lo, hi in [(0.0, 0.4), (0.4, 0.7), (0.7, 1.01)]:
        sub = [r for r in results if lo <= r["rho_full"] < hi]
        if sub:
            mt = sum(r["delta_tgt"] for r in sub) / len(sub)
            mc = sum(r["delta_ctl"] for r in sub) / len(sub)
            dec = sum(1 for r in sub if abs(r["delta_tgt"] - r["delta_ctl"]) < eps)
            print(f"  ρ̂∈[{lo:.1f},{hi:.1f}): {len(sub):4d} 对 | Δ_tgt={mt:.3f} Δ_ctl={mc:.3f} | 脱钩{dec/len(sub):.0%}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    import datetime as dt
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"bc_prospective_v3_{ts}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\n  CSV → {path}")


if __name__ == "__main__":
    main()
