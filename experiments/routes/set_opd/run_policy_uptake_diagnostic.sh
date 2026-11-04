#!/usr/bin/env bash
set -euo pipefail

EXP=/training-data/www_du_interest/exp/packing_sft
ROOT=$EXP/policy_uptake_group_opd_gate40_20261011
PY=/training-data/miniconda3/envs/onerec/bin/python
HOLDER=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
DATA=$EXP/group_opd_gate200_20261011/rollouts.jsonl
SYSTEM=$EXP/system_prompt.txt
STATE=$ROOT/diagnostic.state

names=(sft_only v_group_opd ba_group_opd)
models=(
  "$EXP/output_baiopd_sftonly_gate200_20261011/step40/global_step40/converted"
  "$EXP/output_groupopd_v_gate40_20261011/step40/global_step40/converted"
  "$EXP/output_groupopd_ba_gate40_20261011/step40/global_step40/converted"
)

record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
restore_holder() { bash "$HOLDER" start >/dev/null 2>&1 || true; }
trap restore_holder EXIT

mkdir -p "$ROOT"
: > "$STATE"
for model in "${models[@]}"; do
  test -f "$model/model.safetensors.index.json"
done
test -f "$DATA"
test -f "$SYSTEM"

bash "$HOLDER" stop || true
sleep 2
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  record "FAILED reason=gpu_busy_after_holder_stop"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | tee -a "$STATE"
  exit 4
fi

record "START_SCORING rows=$(wc -l < "$DATA") models=3 shards_per_model=2"
pids=(); labels=()
for i in 0 1 2; do
  out="$ROOT/${names[$i]}"
  mkdir -p "$out"
  for shard in 0 1; do
    gpu=$((i * 2 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$EXP/score_fixed_rollouts.py" \
      --model "${models[$i]}" --rollouts "$DATA" --system-prompt "$SYSTEM" \
      --output "$out/shard-$shard.csv" --shard "$shard" --num-shards 2 \
      --device cuda:0 --max-length 30000 \
      > "$out/shard-$shard.log" 2>&1 &
    pids+=("$!"); labels+=("${names[$i]}:$shard")
  done
done
failed=0
for idx in "${!pids[@]}"; do
  if ! wait "${pids[$idx]}"; then
    record "PROCESS_FAILED label=${labels[$idx]}"
    failed=1
  fi
done
if [ "$failed" -ne 0 ]; then
  record "FAILED stage=scoring"
  exit 20
fi
record "SCORING_DONE"

"$PY" "$EXP/analyze_policy_uptake.py" \
  --rollouts "$DATA" --score-root "$ROOT" \
  --output "$ROOT/policy_uptake.json" \
  --seed 20261012 --steps 40 --n-boot 10000 \
  > "$ROOT/analysis.log" 2>&1
record "COMPLETE output=$ROOT/policy_uptake.json"
