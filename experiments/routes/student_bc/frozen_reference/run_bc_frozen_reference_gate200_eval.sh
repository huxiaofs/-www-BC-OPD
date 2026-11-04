#!/usr/bin/env bash
set -euo pipefail

EXP=/training-data/www_du_interest/exp/packing_sft
PRETRAIN=/training-data/DuRec/OpenOneRec/pretrain
PY=/training-data/miniconda3/envs/onerec/bin/python
BASE=/root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B
GATE_DCP=$EXP/output_bc_evidence_target_v4_frozenref_gate200_20261005/step200/global_step200
GATE_HF=$GATE_DCP/converted
MANIFEST=$EXP/bc_eval_manifest_test1000_cleanrho_gap90_seed20261003.strict.jsonl
TARGETS=$EXP/test_sft_cleanrho_v2.jsonl
ANCHOR_RESULTS=$EXP/opd_pilot_20261004/evidence_positioned_gate20/anchor
OUT=$EXP/opd_pilot_20261004/evidence_positioned_frozenref_gate200
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
STATE=$OUT/eval.state

restore_holder() {
  bash "$HOLD" start || true
}
trap restore_holder EXIT

test -d "$GATE_DCP"
test -f "$ANCHOR_RESULTS/shard-0.csv"
mkdir -p "$OUT/gate"
printf '%s START_CONVERSION\n' "$(date '+%F %T %Z')" > "$STATE"

if [ ! -f "$GATE_HF/model.safetensors.index.json" ]; then
  "$PY" "$PRETRAIN/tools/model_converter/convert_checkpoint_to_hf.py" \
    --checkpoint_dir "$GATE_DCP" \
    --output_dir "$GATE_HF" \
    --source_hf_model_path "$BASE" \
    --dtype bf16
fi

bash "$HOLD" stop
printf '%s START_EVAL gate\n' "$(date '+%F %T %Z')" >> "$STATE"
pids=()
failed=0
for shard in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$shard "$PY" /root/workspace/chaoyong/interest/eval_bc_fixed_manifest_fieldaware.py \
    --manifest "$MANIFEST" --model-dir "$GATE_HF" \
    --output "$OUT/gate/shard-$shard.csv" --shard "$shard" --num-shards 6 \
    --device cuda:0 --max-length 32768 --margin 0.3 \
    --target-field-mode positioned --sft-targets "$TARGETS" \
    > "$OUT/gate/shard-$shard.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
if [ "$failed" -ne 0 ]; then
  printf '%s FAILED_EVAL\n' "$(date '+%F %T %Z')" >> "$STATE"
  exit 1
fi

"$PY" /root/workspace/chaoyong/interest/analyze_bc_final_pair.py \
  --sft-dir "$ANCHOR_RESULTS" --bc-dir "$OUT/gate" \
  --output "$OUT/paired_positioned_gate200_vs_anchor.json" \
  --seed 20261005 --n-boot 10000 \
  > "$OUT/analyze.log" 2>&1
printf '%s COMPLETE\n' "$(date '+%F %T %Z')" >> "$STATE"
