#!/usr/bin/env bash
set -euo pipefail

EXP=/training-data/www_du_interest/exp/packing_sft
ROOT=/root/workspace/chaoyong/interest
PRETRAIN=/training-data/DuRec/OpenOneRec/pretrain
PY=/training-data/miniconda3/envs/onerec/bin/python
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh

TRAIN_ROOT=$EXP/output_bc_evidence_target_v4_frozenref_1293_20261005
DATA=$EXP/test_sft_cleanrho_v2.jsonl
MANIFEST=$EXP/bc_eval_manifest_test1000_cleanrho_gap90_seed20261003.strict.jsonl
TARGETS=$EXP/test_sft_cleanrho_v2.jsonl
FUTURE=$ROOT/hypothesis_results/scale_full/future_interests_20260925_162713.csv
SFT_GEN=$EXP/eval_cleanrho_20261003/overall_sft_cont_matched_1293
SFT_EVIDENCE=$EXP/opd_pilot_20261004/evidence_positioned_gate20/anchor
BASE_MODEL=/root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B
OUT_ROOT=$EXP/eval_frozenref_pareto_20261006
STATE=$OUT_ROOT/audit.state
STEPS=(200 600 1000)

restore_holder() {
  bash "$HOLD" start || true
}
trap restore_holder EXIT

test -f "$DATA"
test -f "$MANIFEST"
test -f "$TARGETS"
mkdir -p "$OUT_ROOT"
printf '%s START checkpoints=%s\n' "$(date '+%F %T %Z')" "${STEPS[*]}" > "$STATE"

# Conversion is CPU/I/O only, so keep the holder active until all models are ready.
for step in "${STEPS[@]}"; do
  dcp=$TRAIN_ROOT/step${step}/global_step${step}
  model=$dcp/converted
  test -d "$dcp"
  if [ ! -f "$model/model.safetensors.index.json" ]; then
    printf '%s CONVERT step=%s\n' "$(date '+%F %T %Z')" "$step" >> "$STATE"
    "$PY" "$PRETRAIN/tools/model_converter/convert_checkpoint_to_hf.py" \
      --checkpoint_dir "$dcp" \
      --output_dir "$model" \
      --source_hf_model_path "$BASE_MODEL" \
      --dtype bf16
  fi
done

bash "$HOLD" stop

for step in "${STEPS[@]}"; do
  model=$TRAIN_ROOT/step${step}/global_step${step}/converted
  gen_out=$OUT_ROOT/step${step}/generation
  evidence_out=$OUT_ROOT/step${step}/evidence
  mkdir -p "$gen_out" "$evidence_out"

  printf '%s START_GENERATION step=%s\n' "$(date '+%F %T %Z')" "$step" >> "$STATE"
  pids=()
  failed=0
  for shard in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$shard "$PY" "$ROOT/eval_overall_generation.py" \
      --data "$DATA" --model-dir "$model" \
      --output "$gen_out/shard-$shard.csv" \
      --sample-size 1000 --seed 20261003 --shard "$shard" --num-shards 6 \
      --device cuda:0 --max-new-tokens 256 --max-length 32768 \
      > "$gen_out/shard-$shard.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
  done
  if [ "$failed" -ne 0 ]; then
    printf '%s FAILED_GENERATION step=%s\n' "$(date '+%F %T %Z')" "$step" >> "$STATE"
    exit 20
  fi

  "$PY" "$ROOT/analyze_overall_generation_extended.py" \
    --sft-dir "$SFT_GEN" --bc-dir "$gen_out" --future "$FUTURE" \
    --output "$OUT_ROOT/step${step}/paired_generation_vs_sft.json" \
    --seed 20261003 --n-boot 10000 \
    > "$OUT_ROOT/step${step}/generation_analysis.log" 2>&1

  printf '%s DONE_GENERATION START_EVIDENCE step=%s\n' "$(date '+%F %T %Z')" "$step" >> "$STATE"
  pids=()
  failed=0
  for shard in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$shard "$PY" "$ROOT/eval_bc_fixed_manifest_fieldaware.py" \
      --manifest "$MANIFEST" --model-dir "$model" \
      --output "$evidence_out/shard-$shard.csv" \
      --shard "$shard" --num-shards 6 --device cuda:0 \
      --max-length 32768 --margin 0.3 \
      --target-field-mode positioned --sft-targets "$TARGETS" \
      > "$evidence_out/shard-$shard.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
  done
  if [ "$failed" -ne 0 ]; then
    printf '%s FAILED_EVIDENCE step=%s\n' "$(date '+%F %T %Z')" "$step" >> "$STATE"
    exit 21
  fi

  "$PY" "$ROOT/analyze_bc_final_pair.py" \
    --sft-dir "$SFT_EVIDENCE" --bc-dir "$evidence_out" \
    --output "$OUT_ROOT/step${step}/paired_evidence_vs_sft.json" \
    --seed 20261006 --n-boot 10000 \
    > "$OUT_ROOT/step${step}/evidence_analysis.log" 2>&1
  printf '%s COMPLETE_CHECKPOINT step=%s\n' "$(date '+%F %T %Z')" "$step" >> "$STATE"
done

printf '%s COMPLETE\n' "$(date '+%F %T %Z')" >> "$STATE"
