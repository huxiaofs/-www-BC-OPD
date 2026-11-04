#!/usr/bin/env python3
"""多假设 teacher 采样 + 边际支持度 ρ̂ 聚合（WWW 前瞻兴趣论文 · 实验①②）。

对每个用户：
  1. 按 --split-before 把行为记录切成「历史」(ts<T) 和「未来」(ts>=T)；
  2. 只把历史喂给 teacher，跑 M 次独立采样（带 temperature 增强多样性）；
  3. 对每个标签字段聚合边际支持度 ρ̂(z) = z 在 M 次中出现的比例；
  4. 从「未来」窗口抽取规范兴趣标签，作为 ground-truth 候选 Y_u^+。

产出（long 格式，直接喂给实验①ρ̂ 分桶 / 实验②M sweep 的统计脚本）：
  <out_dir>/hypotheses_<ts>.csv         user_id, field, tag, count, rho, n_valid
  <out_dir>/future_interests_<ts>.csv   user_id, tag, src, ts

复用 analyze_search_interest_0617_ok 的 build_user_prompt / SYSTEM_PROMPT / _parse_sim_reply，
保证 ρ̂ 与既有 teacher 完全一致（第一轮输出，不含 RAG 修正——M 次采样比较的是原始假设）。

用法：
    python multi_hypothesis_teacher.py --split-before 2026-05-01 --M 8 --limit 100
    python multi_hypothesis_teacher.py --split-before 2026-05-01 --uid 46096214 --print-prompt
    python multi_hypothesis_teacher.py --split-before 2026-05-01 --M 8 --dry-run --limit 3
"""
from __future__ import annotations

import csv
import json
import os
import sys
import argparse
import random
import threading
from datetime import datetime, date, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

import analyze_search_interest_0617_ok as A          # noqa: E402  复用 prompt/解析/预加载
from temporal_split import (                          # noqa: E402  时间轴切分 + 未来兴趣抽取
    date_to_sec,
    split_before,
    future_after,
    extract_future_interests,
)

# ── 默认配置 ──────────────────────────────────────────────────────────────────
DEFAULT_CSV       = Path(__file__).parent / "du_algo_5_dev.yq_user_interest_uid_20260618_fs_community_base_user_feature.csv"
DEFAULT_TRADE_CSV = Path(__file__).parent / "du_algo_5_dev.yq_user_interest_uid_20260619_trade_user_feature.csv"
DEFAULT_TAGS_CSV  = Path(__file__).parent / "du_algo_5_dev.yq_user_interest_uid_20260618_user_tags_feature.csv"

FIELD_ORDER = ["兴趣标签", "推荐兴趣标签", "兴趣扩展标签", "内容向兴趣列表"]

_write_lock = threading.Lock()

# ── Teacher：Gemini 2.5 Pro（Vertex 兼容网关，见 doc/gemini-api.md）────────────
GEMINI_BASE_URL = "https://openai.shizhuang-inc.com/google/v1"
DEFAULT_MODEL = "gemini-2.5-pro"
MAX_OUTPUT_TOKENS = 4000    # 兴趣标签输出仅 ~300 token；缩帽可减少 flash-lite 偶发乱重复的开销
MAX_TAGS_PER_FIELD = 14     # prompt 的硬约束；超限通常是模型重复退化

# 网关并发上限：thinking 模型完整 prompt 并发 8 安全、12 开始 500；flash-lite（无 thinking）48 都没事。
# 用全局信号量把「实际 API 并发」硬性卡住，--workers 只管用户级并行。默认 8，可用 INTEREST_MAX_CONCURRENT 覆盖。
_API_SEM = threading.Semaphore(int(os.environ.get("INTEREST_MAX_CONCURRENT", "8")))


# ── 带 temperature 的模型调用（Gemini generateContent 格式）───────────────────
def _call(prompt: str, model: str, temperature: float, max_retries: int = 5, delay: float = 1.5,
          max_output_tokens: int = None) -> dict:
    """调用 Gemini 网关，返回 {'reply': str, 'think': str}。失败/截断返回空串。
    max_output_tokens 缺省用 MAX_OUTPUT_TOKENS（teacher 短输出）；judge 长输出需显式传大值。"""
    import time
    if getattr(A, "ret_empty", False):          # --dry-run：跳过实际 API
        return {"reply": "", "think": ""}
    endpoint = f"{GEMINI_BASE_URL}/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['AI_KEY']}",
    }
    mo = max_output_tokens if max_output_tokens is not None else MAX_OUTPUT_TOKENS
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": mo},
    }
    for attempt in range(max_retries):
        try:
            with _API_SEM:
                resp = A._http_session.post(endpoint, headers=headers, json=body, timeout=300)
            if resp.status_code != 200:
                resp.raise_for_status()
            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                raise ValueError("no candidates")
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if "text" in p)
            finish = cands[0].get("finishReason")
            if finish == "MAX_TOKENS" and text.strip():
                # 输出被截断但已有文本 → 返回交给解析层判断有效性，避免 retry 退避拖慢吞吐
                return {"reply": text, "think": ""}
            if finish not in (None, "STOP"):    # SAFETY 等 → 视为失败重试
                raise ValueError(f"finishReason={finish}")
            return {"reply": text, "think": ""}
        except Exception as e:
            print(f"  [_call] attempt={attempt} failed: {e}")
            if attempt < max_retries - 1:
                is_dns = "NameResolutionError" in str(e) or "nodename nor servname" in str(e)
                time.sleep(10 if is_dns else delay)
                delay *= 2
    return {"reply": "", "think": ""}


def _sample_hypotheses(prompt: str, model: str, temperature: float, M: int) -> tuple[dict, int]:
    """跑 M 次采样，返回 (field->tag->count 直方图, 有效采样数 n_valid)。"""
    hist = {f: {} for f in FIELD_ORDER}
    n_valid = 0
    for _ in range(M):
        r = _call(prompt, model, temperature)
        parsed = A._parse_sim_reply(r.get("reply", ""))
        if (not A._is_sim_reply_valid(parsed)
                or any(len(parsed.get(f, []) or []) > MAX_TAGS_PER_FIELD for f in FIELD_ORDER)):
            r = _call(prompt, model, temperature)   # 无效则重试一次（镜像原脚本）
            parsed = A._parse_sim_reply(r.get("reply", ""))
            if (not A._is_sim_reply_valid(parsed)
                    or any(len(parsed.get(f, []) or []) > MAX_TAGS_PER_FIELD for f in FIELD_ORDER)):
                continue
        n_valid += 1
        for f in FIELD_ORDER:
            # rho is the fraction of generations containing a tag, so the
            # same tag can contribute at most once within one generation.
            seen_in_sample = set()
            for tag in parsed.get(f, []) or []:
                tag = (tag or "").strip()
                if tag and tag not in seen_in_sample:
                    seen_in_sample.add(tag)
                    hist[f][tag] = hist[f].get(tag, 0) + 1
    return hist, n_valid


# ── 只预加载目标 uid 的流式 preload（避免 --limit 小样本时仍读全量 4.7GB）───
def _parse_trade_list(raw: str) -> list:
    """复刻 preload_trade_csv 里对 pay_list/collect_list 的解析（含 title 过滤）。"""
    raw = (raw or "").strip()
    if not raw or raw in ("", "[]", "null", r"\N"):
        return []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        try:
            items = json.loads(raw.replace('\\"', '"'))
        except json.JSONDecodeError:
            return []
    return [it for it in items if isinstance(it, dict) and it.get("title", "").strip()]


def _parse_effclk(raw: str) -> list:
    """复刻 preload_tags_csv 的 effclk 解析：每个 item 取第 1 个 lv5 tag。"""
    raw = (raw or "").strip()
    if not raw or raw in ("", "[]", "null", r"\N"):
        return []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        try:
            items = json.loads(raw.replace('\\"', '"'))
        except json.JSONDecodeError:
            return []
    tags = []
    for item in items[:100]:
        ts = item.get("ts", "0")
        for tag in item.get("lv5_tags", [])[:1]:
            tag = tag.strip()
            if tag:
                tags.append({"tag": tag, "ts": str(ts)})
    return tags


def _preload_filtered(csv_path: Path, target_uids: set, kind: str) -> dict:
    """单次流式扫描 CSV，只解析 target_uids 中用户的记录。kind: search|trade|tags。"""
    csv.field_size_limit(10_000_000)
    result = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            uid = (row.get(A.UID_COL, "") or "").strip()
            if uid not in target_uids:
                continue
            if kind == "search":
                result[uid] = (
                    A._parse_search_col(row.get(A.KW_COL, "")),
                    A._parse_search_col(row.get(A.TRANS_KW_COL, "")),
                )
            elif kind == "trade":
                result[uid] = (
                    A._filter_pay_records(_parse_trade_list(row.get("pay_list", ""))),
                    A._filter_collect_records(_parse_trade_list(row.get("collect_list", ""))),
                    (row.get("age") or "").strip() or None,
                    (row.get("gender") or "").strip() or None,
                )
            elif kind == "tags":
                raw = (row.get("effclk_items_v3_5") or (row.get("effclk_items") or "")).strip()
                result[uid] = _parse_effclk(raw)
    return result


# ── 单用户处理 ─────────────────────────────────────────────────────────────────
def process_uid(uid, args, split_sec, split_date, holidays, content_vocab,
                search_cache, trade_cache, tags_cache, do_sample: bool = True):
    """读数据→切分→建 prompt→M 采样→抽未来兴趣，返回 dict 或 None（跳过）。"""
    comm, trans = search_cache.get(uid, ([], []))
    pay = collect = age = gender = None
    if trade_cache is not None and uid in trade_cache:
        pay, collect, age, gender = trade_cache[uid]
    effclk = (tags_cache.get(uid) or []) if tags_cache is not None else []

    # ── 历史：只留 ts < T，再按天去重（镜像原脚本，pay/collect 不去重）────────
    hist_comm = A.dedup_same_day(split_before(comm, split_sec))
    hist_trans = A.dedup_same_day(split_before(trans, split_sec))
    hist_pay = split_before(pay, split_sec) if pay else []
    hist_collect = split_before(collect, split_sec) if collect else []
    hist_effclk = A.dedup_same_day(split_before(effclk, split_sec)) if effclk else []

    if not (hist_comm or hist_trans or hist_pay or hist_collect or hist_effclk):
        return None    # 历史为空，无法推理

    # ── 未来：ts >= T（< future_end） ──────────────────────────────────────────
    fut_end = date_to_sec(split_date + timedelta(days=args.future_days)) if args.future_days else None
    future_tags = extract_future_interests(
        future_after(comm, split_sec, fut_end),
        future_after(trans, split_sec, fut_end),
        future_after(pay, split_sec, fut_end) if pay else [],
        future_after(collect, split_sec, fut_end) if collect else [],
        future_after(effclk, split_sec, fut_end) if effclk else [],
    )

    # ── 建 prompt（ref_date = split 当天，只含历史） ───────────────────────────
    prompt = A.SYSTEM_PROMPT + "\n\n" + A.build_user_prompt(
        hist_comm, hist_trans,
        pay_records=hist_pay or None,
        collect_records=hist_collect or None,
        effclk_tags=hist_effclk or None,
        ref_date=split_date,
        upcoming_holidays=holidays,
        user_age=age,
        user_gender=gender,
        content_vocab=content_vocab,
    )

    hist, n_valid = ({f: {} for f in FIELD_ORDER}, 0)
    if do_sample:
        hist, n_valid = _sample_hypotheses(prompt, args.model, args.temperature, args.M)

    return {
        "user_id": uid,
        "hist": hist,
        "n_valid": n_valid,
        "future_tags": future_tags,
        "prompt": prompt,
    }


# ── 入口 ───────────────────────────────────────────────────────────────────────
def main():
    TS = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = argparse.ArgumentParser(description="多假设 teacher 采样 + ρ̂ 聚合")
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--trade-csv", default=str(DEFAULT_TRADE_CSV))
    p.add_argument("--tags-csv", default=str(DEFAULT_TAGS_CSV))
    p.add_argument("--split-before", required=True, metavar="YYYY-MM-DD",
                   help="时间轴切分点：ts < 该日期进历史，>= 进未来")
    p.add_argument("--future-days", type=int, default=None,
                   help="未来窗口长度（天）；缺省=切分点之后全部")
    p.add_argument("--M", dest="M", type=int, default=8, help="每个用户的采样次数")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=200)
    p.add_argument("--uid", default=None, help="只跑单个 uid（调试）")
    p.add_argument("--uids-file", default=None, help="指定 uid 列表文件（每行一个），用于复现同一批用户")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 个用户（0=全部）")
    p.add_argument("--random-limit", action="store_true", help="配合 --limit 随机抽取")
    p.add_argument("--no-pay", action="store_true")
    p.add_argument("--no-collect", action="store_true")
    p.add_argument("--no-effclk", action="store_true")
    p.add_argument("--no-vocab", action="store_true")
    p.add_argument("--content-vocab", default=str(A.DEFAULT_CONTENT_INTEREST_CSV))
    p.add_argument("--print-prompt", action="store_true", help="打印单个用户 prompt 后退出（不调模型）")
    p.add_argument("--dry-run", action="store_true", help="跳过实际 API 调用（ret_empty）")
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "hypothesis_results"))
    args = p.parse_args()

    split_date = date.fromisoformat(args.split_before)
    split_sec = date_to_sec(split_date)
    holidays = A.get_upcoming_gift_holidays(split_date, days_ahead=10)
    print(f"split-before: {split_date}（ts < {split_sec:.0f}s 进历史）")

    if args.dry_run:
        A.ret_empty = True
        print("[dry-run] 跳过实际 API 调用")

    content_vocab = None
    if not args.no_vocab:
        content_vocab = A.load_content_interest_vocab(Path(args.content_vocab))
        print(f"内容向兴趣词库：{len(content_vocab) if content_vocab else 0} 个三级类目")

    # ── uid 列表 ───────────────────────────────────────────────────────────────
    csv_path = Path(args.csv)
    if args.uid:
        uids = [args.uid]
    elif args.uids_file:
        uids = [ln.strip() for ln in Path(args.uids_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"--uids-file：读入 {len(uids)} 个用户")
    else:
        uids = A._get_all_uids(csv_path)
        print(f"文件中共 {len(uids)} 个用户")
        if args.limit > 0:
            if args.random_limit and len(uids) > args.limit:
                uids = random.sample(uids, args.limit)
            else:
                uids = uids[:args.limit]
            print(f"--limit {args.limit}：保留 {len(uids)} 个用户")

    if not uids:
        print("无可用用户，退出。")
        sys.exit(0)

    # ── 数据源：单用户逐行读（快），多用户预加载全量 ─────────────────────────
    if args.uid:
        # 单用户快速路径：read_from_csv / read_trade_records / read_effclk_tags 逐行定位
        comm, trans = A.read_from_csv(csv_path, args.uid)
        search_cache = {args.uid: (comm, trans)}
        trade_cache = None
        if not args.no_pay and Path(args.trade_csv).exists():
            try:
                pay, collect, age, gender = A.read_trade_records(Path(args.trade_csv), args.uid)
                trade_cache = {args.uid: (pay, collect, age, gender)}
            except ValueError:
                trade_cache = {}
        tags_cache = None
        if not args.no_effclk and Path(args.tags_csv).exists():
            try:
                tags_cache = {args.uid: A.read_effclk_tags(Path(args.tags_csv), args.uid)}
            except ValueError:
                tags_cache = {}
    else:
        # 流式预加载：只解析目标 uid（--limit 小样本时远快于全量 preload）
        print(f"预加载 CSV 到内存（仅 {len(uids)} 个目标 uid）...")
        target = set(uids)
        search_cache = _preload_filtered(csv_path, target, "search")
        trade_cache = None
        if not args.no_pay and Path(args.trade_csv).exists():
            trade_cache = _preload_filtered(Path(args.trade_csv), target, "trade")
        tags_cache = None
        if not args.no_effclk and Path(args.tags_csv).exists():
            tags_cache = _preload_filtered(Path(args.tags_csv), target, "tags")

    # ── 打印 prompt（单用户）后退出 ────────────────────────────────────────────
    if args.print_prompt:
        out = process_uid(uids[0], args, split_sec, split_date, holidays, content_vocab,
                          search_cache, trade_cache, tags_cache, do_sample=False)
        if out is None:
            print(f"[{uids[0]}] 历史为空，跳过。")
        else:
            print("=" * 60 + " PROMPT START " + "=" * 60)
            print(out["prompt"])
            print("=" * 60 + " PROMPT END " + "=" * 60)
        return

    # ── 并行跑 + 增量写盘（90k 用户 15 小时，边跑边写，避免内存堆积/一崩全没）────
    workers = min(args.workers, len(uids))
    print(f"并发 {len(uids)} 个用户，workers={workers}，M={args.M}，temperature={args.temperature}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hyp_path = out_dir / f"hypotheses_{TS}.csv"
    fut_path = out_dir / f"future_interests_{TS}.csv"

    lock = threading.Lock()
    n_ok = [0]

    fh = open(hyp_path, "w", newline="", encoding="utf-8-sig")
    ff = open(fut_path, "w", newline="", encoding="utf-8-sig")
    hw = csv.writer(fh)
    fw = csv.writer(ff)
    hw.writerow(["user_id", "field", "tag", "count", "rho", "n_valid"])
    fw.writerow(["user_id", "tag", "src", "ts"])
    fh.flush()
    ff.flush()

    def _run(uid):
        try:
            out = process_uid(uid, args, split_sec, split_date, holidays, content_vocab,
                              search_cache, trade_cache, tags_cache)
            with lock:
                if out is not None and out["n_valid"] > 0:
                    n_valid = out["n_valid"]
                    for f in FIELD_ORDER:
                        for tag, cnt in out["hist"][f].items():
                            hw.writerow([uid, f, tag, cnt, round(cnt / n_valid, 4), n_valid])
                    for ft in out["future_tags"]:
                        fw.writerow([uid, ft["tag"], ft["src"], ft["ts"]])
                    n_ok[0] += 1
                fh.flush()
                ff.flush()
        except Exception as e:
            tqdm.write(f"[ERROR] uid={uid}: {e}")

    try:
        with tqdm(total=len(uids), desc="sampling", unit="uid") as pbar:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(_run, uid): uid for uid in uids}
                for fut in as_completed(futures):
                    fut.result()
                    pbar.update(1)
    finally:
        fh.close()
        ff.close()

    print(f"\n完成：{n_ok[0]}/{len(uids)} 个用户有效（n_valid>0）")
    print(f"  hypotheses → {hyp_path}")
    print(f"  future_interests → {fut_path}")


if __name__ == "__main__":
    main()
