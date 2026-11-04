#!/usr/bin/env bash
set -euo pipefail

PRE=/training-data/DuRec/OpenOneRec/pretrain
EXP=/training-data/www_du_interest/exp/packing_sft
ROOT=/root/workspace/chaoyong/interest
PYBIN=/training-data/miniconda3/envs/onerec/bin
PY=$PYBIN/python
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
STATE=$EXP/group_opd_cleanrho_final_pair_20261012.state
DATA=$EXP/group_opd_gate200_20261011/rollouts.jsonl
REF=$EXP/group_opd_gate200_20261011/reference_step1534
SFT_DATA=$EXP/interest_sft_cleanrho_v2.json
ANCHOR=$EXP/output_sft_cleanrho_v2_20261003/step1534
BASE=/root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B
TEST=$EXP/test_sft_cleanrho_v2.jsonl
MANIFEST=$EXP/bc_eval_manifest_test1000_cleanrho_gap90_seed20261003.strict.jsonl
FUTURE=$ROOT/hypothesis_results/scale_full/future_interests_20260925_162713.csv
UPTAKE=$EXP/policy_uptake_group_opd_cleanrho_final_20261012
EVAL=$EXP/eval_group_opd_cleanrho_final_20261012

record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
restore_holder() { bash "$HOLD" start >/dev/null 2>&1 || true; }
on_error() { local rc=$?; record "FAILED rc=$rc line=$1"; exit "$rc"; }
trap 'on_error $LINENO' ERR
trap restore_holder EXIT

test -f "$DATA"; test -f "$REF/COMPLETE"; test -f "$SFT_DATA"
test -d "$ANCHOR/global_step1534"; test -f "$TEST"; test -f "$MANIFEST"
: > "$STATE"

bash "$HOLD" stop || true
sleep 2
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  record "FAILED reason=gpu_busy_after_holder_stop"
  exit 4
fi

run_arm() {
  local arm=$1 advantage=$2 port=$3
  local out=$EXP/output_groupopd_${arm}_cleanrho_final152_20261012
  local log=$EXP/group_opd_${arm}_cleanrho_final152_20261012.log
  local existing_latest
  existing_latest=$(cat "$out/latest" 2>/dev/null || true)
  if [ "$existing_latest" = step152 ] && [ -d "$out/step152/global_step152" ]; then
    record "PHASE4_TRAIN_REUSE arm=$arm latest=step152"
    return 0
  fi
  if [ -d "$out" ]; then
    local archived=${out}.incomplete.$(date '+%Y%m%d_%H%M%S')
    mv "$out" "$archived"
    record "REPAIR_ARCHIVE_INCOMPLETE arm=$arm from=$out to=$archived"
  fi
  mkdir -p "$out"
  record "PHASE4_TRAIN_START arm=$arm advantage=$advantage sft=full_cleanrho steps=152"
  cd "$PRE"
  export PYTHONPATH="$PRE:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  unset LD_PRELOAD
  export NCCL_IB_DISABLE=1
  export NCCL_DEBUG=WARN
  "$PYBIN/torchrun" \
    --nnodes=1 --nproc_per_node=6 --master_port="$port" \
    torchrun_entry.py \
    --output_dir "$out" --model_dir "$BASE" \
    --resume_from "$ANCHOR" --resume_from_tag global_step1534 \
    --dataset_config "$SFT_DATA" --model_class Qwen3ForCausalLM --use_tie_weights \
    --learning_rate 2e-6 --min_lr 2e-7 --weight_decay 0.1 \
    --lr_scheduler_type cosine --num_warmup_steps 4 --num_training_steps 152 \
    --save_checkpoint_per_step 152 --keep_last_checkpoints 2 \
    --minibatch_size 16384 --logging_per_step 10 --max_length 32768 \
    --use_chunked_loss_computer --enable_gradient_checkpointing --seed 20261012 \
    --opd_data "$DATA" --opd_reference_dir "$REF" \
    --opd_system_prompt "$EXP/system_prompt.txt" \
    --opd_advantage_key "$advantage" --opd_lambda 0.1 \
    --opd_clip_epsilon 0.2 --opd_kl_beta 0.02 --opd_seed 20261012 \
    --opd_schedule_mode full_padded > "$log" 2>&1
  local actual
  actual=$(cat "$out/latest" 2>/dev/null || true)
  if [ "$actual" != step152 ] || [ ! -d "$out/step152/global_step152" ]; then
    record "FAILED stage=train arm=$arm expected=step152 actual=${actual:-NONE}"
    return 12
  fi
  record "PHASE4_TRAIN_DONE arm=$arm latest=$actual"
}

run_arm v value_advantage 8610
run_arm ba ba_advantage 8611

for arm in v ba; do
  dcp=$EXP/output_groupopd_${arm}_cleanrho_final152_20261012/step152/global_step152
  if [ -f "$dcp/converted/model.safetensors.index.json" ]; then
    record "PHASE4_CONVERT_REUSE arm=$arm"
    continue
  fi
  record "PHASE4_CONVERT_START arm=$arm"
  "$PY" "$PRE/tools/model_converter/convert_checkpoint_to_hf.py" \
    --checkpoint_dir "$dcp" --output_dir "$dcp/converted" \
    --source_hf_model_path "$BASE" --dtype bf16 \
    > "$EXP/convert_groupopd_${arm}_cleanrho_final152_20261012.log" 2>&1
  test -f "$dcp/converted/model.safetensors.index.json"
  record "PHASE4_CONVERT_DONE arm=$arm"
done

names=(v_group_opd ba_group_opd)
models=(
  "$EXP/output_groupopd_v_cleanrho_final152_20261012/step152/global_step152/converted"
  "$EXP/output_groupopd_ba_cleanrho_final152_20261012/step152/global_step152/converted"
)

mkdir -p "$UPTAKE"
record "PHASE4_UPTAKE_START rows=$(wc -l < "$DATA") models=2"
pids=(); labels=()
for i in 0 1; do
  out="$UPTAKE/${names[$i]}"; mkdir -p "$out"
  for shard in 0 1 2; do
    gpu=$((i * 3 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$EXP/score_fixed_rollouts.py" \
      --model "${models[$i]}" --rollouts "$DATA" \
      --system-prompt "$EXP/system_prompt.txt" \
      --output "$out/shard-$shard.csv" --shard "$shard" --num-shards 3 \
      --device cuda:0 --max-length 30000 > "$out/shard-$shard.log" 2>&1 &
    pids+=("$!"); labels+=("uptake:${names[$i]}:$shard")
  done
done
failed=0
for idx in "${!pids[@]}"; do
  if ! wait "${pids[$idx]}"; then record "PROCESS_FAILED label=${labels[$idx]}"; failed=1; fi
done
if [ "$failed" -ne 0 ]; then record "FAILED stage=uptake"; exit 20; fi
"$PY" "$EXP/analyze_differential_uptake.py" \
  --rollouts "$DATA" --score-root "$UPTAKE" \
  --output "$UPTAKE/differential_uptake.json" \
  --seed 20261012 --n-boot 10000 > "$UPTAKE/analysis.log" 2>&1
record "PHASE4_UPTAKE_DONE analysis=$UPTAKE/differential_uptake.json"

mkdir -p "$EVAL/analysis"
record "PHASE4_GENERATION_START users=1000 models=2"
pids=(); labels=()
for i in 0 1; do
  out="$EVAL/generation/${names[$i]}"; mkdir -p "$out"
  for shard in 0 1 2; do
    gpu=$((i * 3 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/eval_overall_generation.py" \
      --data "$TEST" --model-dir "${models[$i]}" --output "$out/shard-$shard.csv" \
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
if [ "$failed" -ne 0 ]; then record "FAILED stage=generation"; exit 21; fi
"$PY" "$ROOT/analyze_overall_generation_extended.py" \
  --sft-dir "$EVAL/generation/v_group_opd" \
  --bc-dir "$EVAL/generation/ba_group_opd" --future "$FUTURE" \
  --output "$EVAL/analysis/generation_ba_vs_v.json" \
  --seed 20261012 --n-boot 10000 > "$EVAL/analysis/generation_ba_vs_v.log" 2>&1
record "PHASE4_GENERATION_DONE"

record "PHASE4_EVIDENCE_START rows=$(wc -l < "$MANIFEST") models=2"
pids=(); labels=()
for i in 0 1; do
  out="$EVAL/evidence/${names[$i]}"; mkdir -p "$out"
  for shard in 0 1 2; do
    gpu=$((i * 3 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/eval_bc_fixed_manifest_fieldaware.py" \
      --manifest "$MANIFEST" --model-dir "${models[$i]}" --output "$out/shard-$shard.csv" \
      --shard "$shard" --num-shards 3 --device cuda:0 --max-length 32768 \
      --margin 0.3 --target-field-mode positioned --sft-targets "$TEST" \
      > "$out/shard-$shard.log" 2>&1 &
    pids+=("$!"); labels+=("evidence:${names[$i]}:$shard")
  done
done
failed=0
for idx in "${!pids[@]}"; do
  if ! wait "${pids[$idx]}"; then record "PROCESS_FAILED label=${labels[$idx]}"; failed=1; fi
done
if [ "$failed" -ne 0 ]; then record "FAILED stage=evidence"; exit 22; fi
"$PY" "$ROOT/analyze_bc_final_pair.py" \
  --sft-dir "$EVAL/evidence/v_group_opd" \
  --bc-dir "$EVAL/evidence/ba_group_opd" \
  --output "$EVAL/analysis/evidence_ba_vs_v.json" \
  --seed 20261012 --n-boot 10000 > "$EVAL/analysis/evidence_ba_vs_v.log" 2>&1
record "PHASE4_EVIDENCE_DONE"

bash "$HOLD" start >/dev/null 2>&1 || true
record "PHASE4_GEMINI_START model=gemini-2.5-pro"
cd "$ROOT"
"$PY" eval_prospective_set_judge.py \
  --sft-dir "$EVAL/generation/v_group_opd" \
  --bc-dir "$EVAL/generation/ba_group_opd" --future "$FUTURE" \
  --output "$EVAL/judge_ba_vs_v_gemini_pro1000.jsonl" \
  --sample-size 1000 --max-future-events 160 --workers 12 --seed 20261003 \
  --model gemini-2.5-pro --fields 兴趣扩展标签 \
  > "$EVAL/judge_ba_vs_v_gemini_pro1000.log" 2>&1
record "PHASE4_GEMINI_RETRY"
"$PY" eval_prospective_set_judge.py \
  --sft-dir "$EVAL/generation/v_group_opd" \
  --bc-dir "$EVAL/generation/ba_group_opd" --future "$FUTURE" \
  --output "$EVAL/judge_ba_vs_v_gemini_pro1000.jsonl" \
  --sample-size 1000 --max-future-events 160 --workers 12 --seed 20261003 \
  --model gemini-2.5-pro --fields 兴趣扩展标签 \
  >> "$EVAL/judge_ba_vs_v_gemini_pro1000.log" 2>&1
"$PY" analyze_prospective_set_judge.py \
  --input "$EVAL/judge_ba_vs_v_gemini_pro1000.jsonl" \
  --output "$EVAL/judge_ba_vs_v_gemini_pro1000_summary.json" \
  --seed 20261012 --n-boot 10000 \
  > "$EVAL/judge_ba_vs_v_gemini_pro1000_analysis.log" 2>&1
record "COMPLETE uptake=$UPTAKE/differential_uptake.json eval=$EVAL/analysis gemini=$EVAL/judge_ba_vs_v_gemini_pro1000_summary.json"
