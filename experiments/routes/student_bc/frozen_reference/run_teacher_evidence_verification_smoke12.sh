#!/usr/bin/env bash
set -uo pipefail

HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
PY=/training-data/miniconda3/envs/onerec/bin/python
ROOT=/root/workspace/chaoyong/interest
OUT=/training-data/www_du_interest/exp/packing_sft/opd_pilot_20261004/teacher_evidence_verification_smoke12
STATE=$OUT.state

restore_holder() {
  bash "$HOLD" start >> "$STATE" 2>&1 || true
}
trap restore_holder EXIT

printf '%s START\n' "$(date -u '+%F %T UTC')" > "$STATE"
bash "$HOLD" stop >> "$STATE" 2>&1
rm -f "$OUT.jsonl"

"$PY" "$ROOT/score_teacher_evidence_verification.py" \
  --input /training-data/www_du_interest/exp/packing_sft/opd_pilot_20261004/teacher_intervention_pilot200x3.jsonl \
  --output "$OUT.jsonl" \
  --teacher /training-data/models-aaai27/Qwen3-30B-A3B \
  --limit 12 --max-input-tokens 32000 --max-new-tokens 192 \
  > "$OUT.log" 2>&1
code=$?

if [ "$code" -eq 0 ]; then
  printf '%s COMPLETE\n' "$(date -u '+%F %T UTC')" >> "$STATE"
else
  printf '%s FAILED exit_code=%s\n' "$(date -u '+%F %T UTC')" "$code" >> "$STATE"
fi
exit "$code"
