#!/usr/bin/env bash
set -euo pipefail

EXP=/training-data/www_du_interest/exp/packing_sft
ROOT=/root/workspace/chaoyong/interest
PY=/training-data/miniconda3/envs/onerec/bin/python
EVAL=$EXP/eval_group_opd_full152r2_20261012
V=$EVAL/generation/v_group_opd
BA=$EVAL/generation/ba_group_opd
FUTURE=$ROOT/hypothesis_results/scale_full/future_interests_20260925_162713.csv
OUTPUT=$EVAL/judge_ba_vs_v_gemini_pro1000.jsonl
LOG=$EVAL/judge_ba_vs_v_gemini_pro1000.log
SUMMARY=$EVAL/judge_ba_vs_v_gemini_pro1000_summary.json
STATE=$EVAL/judge_ba_vs_v_gemini_pro1000.state

record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
on_error() { local rc=$?; record "FAILED rc=$rc line=$1"; exit "$rc"; }
trap 'on_error $LINENO' ERR

test -f "$EVAL/analysis/generation_ba_vs_v.json"
test -f "$EVAL/analysis/evidence_ba_vs_v.json"
: > "$STATE"
cd "$ROOT"
record "PHASE3_GEMINI_START model=gemini-2.5-pro sample_size=1000 comparison=ba_vs_v"
"$PY" eval_prospective_set_judge.py \
  --sft-dir "$V" --bc-dir "$BA" --future "$FUTURE" --output "$OUTPUT" \
  --sample-size 1000 --max-future-events 160 --workers 12 --seed 20261003 \
  --model gemini-2.5-pro --fields 兴趣扩展标签 > "$LOG" 2>&1
record "PHASE3_GEMINI_RETRY"
"$PY" eval_prospective_set_judge.py \
  --sft-dir "$V" --bc-dir "$BA" --future "$FUTURE" --output "$OUTPUT" \
  --sample-size 1000 --max-future-events 160 --workers 12 --seed 20261003 \
  --model gemini-2.5-pro --fields 兴趣扩展标签 >> "$LOG" 2>&1
"$PY" analyze_prospective_set_judge.py \
  --input "$OUTPUT" --output "$SUMMARY" --seed 20261012 --n-boot 10000 \
  > "$EVAL/judge_ba_vs_v_gemini_pro1000_analysis.log" 2>&1
record "COMPLETE summary=$SUMMARY"
