#!/usr/bin/env bash
set -euo pipefail

EXP=/training-data/www_du_interest/exp/packing_sft
ROOT=/root/workspace/chaoyong/interest
PRETRAIN=/training-data/DuRec/OpenOneRec/pretrain
PY=/training-data/miniconda3/envs/onerec/bin/python
BASE=/root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B
HOLDER=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
DATA=$EXP/test_sft_cleanrho_v2.jsonl
MANIFEST=$EXP/bc_eval_manifest_test1000_cleanrho_gap90_seed20261003.strict.jsonl
FUTURE=$ROOT/hypothesis_results/scale_full/future_interests_20260925_162713.csv
OUT=$EXP/eval_group_opd_gate40_20261011
STATE=$OUT/eval.state

names=(sft_only v_group_opd ba_group_opd)
dcps=(
  "$EXP/output_baiopd_sftonly_gate200_20261011/step40/global_step40"
  "$EXP/output_groupopd_v_gate40_20261011/step40/global_step40"
  "$EXP/output_groupopd_ba_gate40_20261011/step40/global_step40"
)

record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
restore_holder() { bash "$HOLDER" start >/dev/null 2>&1 || true; }
trap restore_holder EXIT

mkdir -p "$OUT"
: > "$STATE"
record "START_CONVERSION"
for i in 0 1 2; do
  model="${dcps[$i]}/converted"
  if [ ! -f "$model/model.safetensors.index.json" ]; then
    record "CONVERT_START model=${names[$i]}"
    "$PY" "$PRETRAIN/tools/model_converter/convert_checkpoint_to_hf.py" \
      --checkpoint_dir "${dcps[$i]}" --output_dir "$model" \
      --source_hf_model_path "$BASE" --dtype bf16 \
      > "$OUT/convert_${names[$i]}.log" 2>&1
    record "CONVERT_DONE model=${names[$i]}"
  fi
  test -f "$model/model.safetensors.index.json"
done

bash "$HOLDER" stop || true
sleep 2
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  record "FAILED reason=gpu_busy_after_holder_stop"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | tee -a "$STATE"
  exit 4
fi

record "START_GENERATION sample_size=1000"
pids=(); labels=()
for i in 0 1 2; do
  model="${dcps[$i]}/converted"; gen="$OUT/generation/${names[$i]}"; mkdir -p "$gen"
  for shard in 0 1; do
    gpu=$((i * 2 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/eval_overall_generation.py" \
      --data "$DATA" --model-dir "$model" --output "$gen/shard-$shard.csv" \
      --sample-size 1000 --seed 20261003 --shard "$shard" --num-shards 2 \
      --device cuda:0 --max-new-tokens 256 --max-length 32768 \
      > "$gen/shard-$shard.log" 2>&1 &
    pids+=("$!"); labels+=("generation:${names[$i]}:$shard")
  done
done
failed=0
for idx in "${!pids[@]}"; do
  if ! wait "${pids[$idx]}"; then record "PROCESS_FAILED label=${labels[$idx]}"; failed=1; fi
done
if [ "$failed" -ne 0 ]; then record "FAILED stage=generation"; exit 20; fi
record "GENERATION_DONE"

record "START_EVIDENCE mode=positioned rows=$(wc -l < "$MANIFEST")"
pids=(); labels=()
for i in 0 1 2; do
  model="${dcps[$i]}/converted"; evidence="$OUT/evidence/${names[$i]}"; mkdir -p "$evidence"
  for shard in 0 1; do
    gpu=$((i * 2 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/eval_bc_fixed_manifest_fieldaware.py" \
      --manifest "$MANIFEST" --model-dir "$model" --output "$evidence/shard-$shard.csv" \
      --shard "$shard" --num-shards 2 --device cuda:0 --max-length 32768 \
      --margin 0.3 --target-field-mode positioned --sft-targets "$DATA" \
      > "$evidence/shard-$shard.log" 2>&1 &
    pids+=("$!"); labels+=("evidence:${names[$i]}:$shard")
  done
done
failed=0
for idx in "${!pids[@]}"; do
  if ! wait "${pids[$idx]}"; then record "PROCESS_FAILED label=${labels[$idx]}"; failed=1; fi
done
if [ "$failed" -ne 0 ]; then record "FAILED stage=evidence"; exit 21; fi
record "EVIDENCE_DONE"

mkdir -p "$OUT/analysis"
compare_generation() {
  "$PY" "$ROOT/analyze_overall_generation_extended.py" \
    --sft-dir "$OUT/generation/$1" --bc-dir "$OUT/generation/$2" --future "$FUTURE" \
    --output "$OUT/analysis/generation_${2}_vs_${1}.json" --seed 20261011 --n-boot 10000 \
    > "$OUT/analysis/generation_${2}_vs_${1}.log" 2>&1
}
compare_evidence() {
  "$PY" "$ROOT/analyze_bc_final_pair.py" \
    --sft-dir "$OUT/evidence/$1" --bc-dir "$OUT/evidence/$2" \
    --output "$OUT/analysis/evidence_${2}_vs_${1}.json" --seed 20261011 --n-boot 10000 \
    > "$OUT/analysis/evidence_${2}_vs_${1}.log" 2>&1
}
for pair in "sft_only v_group_opd" "sft_only ba_group_opd" "v_group_opd ba_group_opd"; do
  read -r base_name comp_name <<< "$pair"
  compare_generation "$base_name" "$comp_name"
  compare_evidence "$base_name" "$comp_name"
done
record "COMPLETE analysis=$OUT/analysis"
