#!/usr/bin/env bash
set -euo pipefail

EXP=/training-data/www_du_interest/exp/packing_sft
ROOT=/root/workspace/chaoyong/interest
PY=/training-data/miniconda3/envs/onerec/bin/python
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
DATA=$EXP/test_sft_cleanrho_v2.jsonl
MANIFEST=$EXP/bc_eval_manifest_test1000_cleanrho_gap90_seed20261003.strict.jsonl
FUTURE=$ROOT/hypothesis_results/scale_full/future_interests_20260925_162713.csv
OUT=$EXP/eval_group_opd_full152r2_20261012
STATE=$OUT/eval.state

names=(v_group_opd ba_group_opd)
models=(
  "$EXP/output_groupopd_v_lam01_full152r2_20261012/step152/global_step152/converted"
  "$EXP/output_groupopd_ba_lam01_full152r2_20261012/step152/global_step152/converted"
)

record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
restore_holder() { bash "$HOLD" start >/dev/null 2>&1 || true; }
on_error() { local rc=$?; record "FAILED rc=$rc line=$1"; exit "$rc"; }
trap 'on_error $LINENO' ERR
trap restore_holder EXIT

mkdir -p "$OUT/analysis"
: > "$STATE"
for model in "${models[@]}"; do test -f "$model/model.safetensors.index.json"; done
test -f "$DATA"; test -f "$MANIFEST"; test -f "$FUTURE"

bash "$HOLD" stop || true
sleep 2
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  record "FAILED reason=gpu_busy_after_holder_stop"
  exit 4
fi

record "PHASE1_GENERATION_START users=1000 models=2 shards_per_model=3"
pids=(); labels=()
for i in 0 1; do
  out="$OUT/generation/${names[$i]}"; mkdir -p "$out"
  for shard in 0 1 2; do
    gpu=$((i * 3 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/eval_overall_generation.py" \
      --data "$DATA" --model-dir "${models[$i]}" \
      --output "$out/shard-$shard.csv" \
      --sample-size 1000 --seed 20261003 --shard "$shard" --num-shards 3 \
      --device cuda:0 --max-new-tokens 256 --max-length 32768 \
      > "$out/shard-$shard.log" 2>&1 &
    pids+=("$!"); labels+=("generation:${names[$i]}:$shard")
  done
done
failed=0
for idx in "${!pids[@]}"; do
  if ! wait "${pids[$idx]}"; then record "PROCESS_FAILED label=${labels[$idx]}"; failed=1; fi
done
if [ "$failed" -ne 0 ]; then record "FAILED stage=generation"; exit 20; fi

"$PY" "$ROOT/analyze_overall_generation_extended.py" \
  --sft-dir "$OUT/generation/v_group_opd" \
  --bc-dir "$OUT/generation/ba_group_opd" --future "$FUTURE" \
  --output "$OUT/analysis/generation_ba_vs_v.json" \
  --seed 20261012 --n-boot 10000 \
  > "$OUT/analysis/generation_ba_vs_v.log" 2>&1
record "PHASE1_GENERATION_DONE analysis=$OUT/analysis/generation_ba_vs_v.json"

record "PHASE2_EVIDENCE_START rows=$(wc -l < "$MANIFEST") models=2 shards_per_model=3"
pids=(); labels=()
for i in 0 1; do
  out="$OUT/evidence/${names[$i]}"; mkdir -p "$out"
  for shard in 0 1 2; do
    gpu=$((i * 3 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/eval_bc_fixed_manifest_fieldaware.py" \
      --manifest "$MANIFEST" --model-dir "${models[$i]}" \
      --output "$out/shard-$shard.csv" \
      --shard "$shard" --num-shards 3 --device cuda:0 --max-length 32768 \
      --margin 0.3 --target-field-mode positioned --sft-targets "$DATA" \
      > "$out/shard-$shard.log" 2>&1 &
    pids+=("$!"); labels+=("evidence:${names[$i]}:$shard")
  done
done
failed=0
for idx in "${!pids[@]}"; do
  if ! wait "${pids[$idx]}"; then record "PROCESS_FAILED label=${labels[$idx]}"; failed=1; fi
done
if [ "$failed" -ne 0 ]; then record "FAILED stage=evidence"; exit 21; fi

"$PY" "$ROOT/analyze_bc_final_pair.py" \
  --sft-dir "$OUT/evidence/v_group_opd" \
  --bc-dir "$OUT/evidence/ba_group_opd" \
  --output "$OUT/analysis/evidence_ba_vs_v.json" \
  --seed 20261012 --n-boot 10000 \
  > "$OUT/analysis/evidence_ba_vs_v.log" 2>&1
record "PHASE2_EVIDENCE_DONE analysis=$OUT/analysis/evidence_ba_vs_v.json"
record "COMPLETE"
