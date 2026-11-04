#!/usr/bin/env bash
set -euo pipefail

EXP=/training-data/www_du_interest/exp/packing_sft
ROOT=/root/workspace/chaoyong/interest
PRETRAIN=/training-data/DuRec/OpenOneRec/pretrain
PY=/training-data/miniconda3/envs/onerec/bin/python
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh

DATA=$EXP/test_sft_cleanrho_v2.jsonl
MANIFEST=$EXP/bc_eval_manifest_test1000_cleanrho_gap90_seed20261003.strict.jsonl
TARGETS=$EXP/test_sft_cleanrho_v2.jsonl
FUTURE=$ROOT/hypothesis_results/scale_full/future_interests_20260925_162713.csv
SFT_GEN=$EXP/eval_cleanrho_20261003/overall_sft_cont_matched_1293
SFT_EVIDENCE=$EXP/opd_pilot_20261004/evidence_positioned_gate20/anchor
MODEL_DCP=$EXP/output_bc_evidence_target_v4_frozenref_1293_20261005/step1293/global_step1293
MODEL=$MODEL_DCP/converted
BASE_MODEL=/root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B
OUT_ROOT=$EXP/eval_frozenref_20261006
GEN_OUT=$OUT_ROOT/overall_bc_frozenref_1293
EVIDENCE_OUT=$OUT_ROOT/evidence_response/bc_frozenref_1293
STATE=$OUT_ROOT/eval.state

restore_holder() {
  bash "$HOLD" start || true
}
trap restore_holder EXIT

test -d "$MODEL_DCP"
test -f "$DATA"
test -f "$MANIFEST"
test -f "$TARGETS"
mkdir -p "$GEN_OUT" "$EVIDENCE_OUT"
printf '%s START_CONVERSION\n' "$(date '+%F %T %Z')" > "$STATE"

if [ ! -f "$MODEL/model.safetensors.index.json" ]; then
  "$PY" "$PRETRAIN/tools/model_converter/convert_checkpoint_to_hf.py" \
    --checkpoint_dir "$MODEL_DCP" \
    --output_dir "$MODEL" \
    --source_hf_model_path "$BASE_MODEL" \
    --dtype bf16
fi

bash "$HOLD" stop
mkdir -p "$GEN_OUT" "$EVIDENCE_OUT"
printf '%s START_GENERATION\n' "$(date '+%F %T %Z')" >> "$STATE"

pids=()
failed=0
for shard in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$shard "$PY" "$ROOT/eval_overall_generation.py" \
    --data "$DATA" --model-dir "$MODEL" \
    --output "$GEN_OUT/shard-$shard.csv" \
    --sample-size 1000 --seed 20261003 --shard "$shard" --num-shards 6 \
    --device cuda:0 --max-new-tokens 256 --max-length 32768 \
    > "$GEN_OUT/shard-$shard.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
if [ "$failed" -ne 0 ]; then
  printf '%s FAILED_GENERATION\n' "$(date '+%F %T %Z')" >> "$STATE"
  exit 20
fi

"$PY" "$ROOT/analyze_overall_generation_extended.py" \
  --sft-dir "$SFT_GEN" --bc-dir "$GEN_OUT" --future "$FUTURE" \
  --output "$OUT_ROOT/paired_generation_vs_sft.json" \
  --seed 20261003 --n-boot 10000 \
  > "$OUT_ROOT/generation_analysis.log" 2>&1
printf '%s DONE_GENERATION START_EVIDENCE\n' "$(date '+%F %T %Z')" >> "$STATE"

pids=()
failed=0
for shard in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$shard "$PY" "$ROOT/eval_bc_fixed_manifest_fieldaware.py" \
    --manifest "$MANIFEST" --model-dir "$MODEL" \
    --output "$EVIDENCE_OUT/shard-$shard.csv" \
    --shard "$shard" --num-shards 6 --device cuda:0 \
    --max-length 32768 --margin 0.3 \
    --target-field-mode positioned --sft-targets "$TARGETS" \
    > "$EVIDENCE_OUT/shard-$shard.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
if [ "$failed" -ne 0 ]; then
  printf '%s FAILED_EVIDENCE\n' "$(date '+%F %T %Z')" >> "$STATE"
  exit 21
fi

"$PY" "$ROOT/analyze_bc_final_pair.py" \
  --sft-dir "$SFT_EVIDENCE" --bc-dir "$EVIDENCE_OUT" \
  --output "$OUT_ROOT/evidence_response/paired_evidence_vs_sft.json" \
  --seed 20261006 --n-boot 10000 \
  > "$OUT_ROOT/evidence_analysis.log" 2>&1
printf '%s COMPLETE\n' "$(date '+%F %T %Z')" >> "$STATE"
