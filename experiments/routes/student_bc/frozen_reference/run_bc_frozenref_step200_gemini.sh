#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/workspace/chaoyong/interest
PY=/training-data/miniconda3/envs/onerec/bin/python
EXP=/training-data/www_du_interest/exp/packing_sft
BASE=$EXP/eval_cleanrho_20261003
EVAL=$EXP/eval_frozenref_pareto_20261006/step200
SFT=$BASE/overall_sft_cont_matched_1293
BC=$EVAL/generation
FUTURE=$ROOT/hypothesis_results/scale_full/future_interests_20260925_162713.csv
OUTPUT=$EVAL/judge_interest_extension_gemini_pro1000.jsonl
LOG=$EVAL/judge_interest_extension_gemini_pro1000.log
SUMMARY=$EVAL/judge_interest_extension_gemini_pro1000_summary.json
STATE=$EVAL/judge_interest_extension_gemini_pro1000.state

test -f "$EVAL/paired_generation_vs_sft.json"
printf '%s START_FIRST_PASS\n' "$(date '+%F %T %Z')" > "$STATE"
cd "$ROOT"
"$PY" eval_prospective_set_judge.py \
  --sft-dir "$SFT" --bc-dir "$BC" --future "$FUTURE" --output "$OUTPUT" \
  --sample-size 1000 --max-future-events 160 --workers 12 --seed 20261003 \
  --model gemini-2.5-pro --fields 兴趣扩展标签 > "$LOG" 2>&1

printf '%s RETRY_PASS\n' "$(date '+%F %T %Z')" >> "$STATE"
"$PY" eval_prospective_set_judge.py \
  --sft-dir "$SFT" --bc-dir "$BC" --future "$FUTURE" --output "$OUTPUT" \
  --sample-size 1000 --max-future-events 160 --workers 12 --seed 20261003 \
  --model gemini-2.5-pro --fields 兴趣扩展标签 >> "$LOG" 2>&1

"$PY" analyze_prospective_set_judge.py \
  --input "$OUTPUT" --output "$SUMMARY" --seed 20261006 --n-boot 10000 \
  > "$EVAL/judge_interest_extension_gemini_pro1000_analysis.log" 2>&1
printf '%s COMPLETE\n' "$(date '+%F %T %Z')" >> "$STATE"
