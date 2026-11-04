#!/usr/bin/env bash
set -euo pipefail

PRE=/training-data/DuRec/OpenOneRec/pretrain
EXP=/training-data/www_du_interest/exp/packing_sft
PYBIN=/training-data/miniconda3/envs/onerec/bin
PY=$PYBIN/python
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
STATE=$EXP/group_opd_lam01_full152r2_20261012.state
DATA=$EXP/group_opd_gate200_20261011/rollouts.jsonl
REF=$EXP/group_opd_gate200_20261011/reference_step1534
SFT_DATA=$EXP/sft_only_full152.dataset.json
ANCHOR=$EXP/output_sft_cleanrho_v2_20261003/step1534
BASE=/root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B
UPTAKE=$EXP/policy_uptake_group_opd_lam01_full152r2_20261012

record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
restore_holder() { bash "$HOLD" start >/dev/null 2>&1 || true; }
trap restore_holder EXIT

test -f "$DATA"
test -f "$REF/COMPLETE"
test -d "$ANCHOR/global_step1534"
: > "$STATE"

bash "$HOLD" stop || true
sleep 2
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  record "FAILED reason=gpu_busy_after_holder_stop"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | tee -a "$STATE"
  exit 4
fi

run_arm() {
  local arm=$1
  local advantage=$2
  local port=$3
  local out=$EXP/output_groupopd_${arm}_lam01_full152r2_20261012
  local log=$EXP/group_opd_${arm}_lam01_full152r2_20261012.log
  if [ -e "$out/latest" ]; then
    echo "Refusing to overwrite completed run: $out" >&2
    return 3
  fi
  mkdir -p "$out"
  record "TRAIN_START arm=$arm advantage=$advantage lambda=0.1 steps=152 schedule=full_padded output=$out"
  cd "$PRE"
  export PYTHONPATH="$PRE:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  unset LD_PRELOAD
  export NCCL_IB_DISABLE=1
  export NCCL_DEBUG=WARN
  "$PYBIN/torchrun" \
    --nnodes=1 --nproc_per_node=6 --master_port="$port" \
    torchrun_entry.py \
    --output_dir "$out" \
    --model_dir "$BASE" \
    --resume_from "$ANCHOR" \
    --resume_from_tag global_step1534 \
    --dataset_config "$SFT_DATA" \
    --model_class Qwen3ForCausalLM \
    --use_tie_weights \
    --learning_rate 2e-6 \
    --min_lr 2e-7 \
    --weight_decay 0.1 \
    --lr_scheduler_type cosine \
    --num_warmup_steps 4 \
    --num_training_steps 152 \
    --save_checkpoint_per_step 152 \
    --keep_last_checkpoints 2 \
    --minibatch_size 16384 \
    --logging_per_step 10 \
    --max_length 32768 \
    --use_chunked_loss_computer \
    --enable_gradient_checkpointing \
    --seed 20261012 \
    --opd_data "$DATA" \
    --opd_reference_dir "$REF" \
    --opd_system_prompt "$EXP/system_prompt.txt" \
    --opd_advantage_key "$advantage" \
    --opd_lambda 0.1 \
    --opd_clip_epsilon 0.2 \
    --opd_kl_beta 0.02 \
    --opd_seed 20261012 \
    --opd_schedule_mode full_padded \
    > "$log" 2>&1
  local actual_latest
  actual_latest=$(cat "$out/latest" 2>/dev/null || true)
  if [ "$actual_latest" != "step152" ] || [ ! -d "$out/step152/global_step152" ]; then
    record "FAILED stage=train arm=$arm expected=step152 actual=${actual_latest:-NONE}"
    return 12
  fi
  record "TRAIN_DONE arm=$arm latest=$actual_latest"
}

run_arm v value_advantage 8598
run_arm ba ba_advantage 8599

for arm in v ba; do
  dcp=$EXP/output_groupopd_${arm}_lam01_full152r2_20261012/step152/global_step152
  record "CONVERT_START arm=$arm"
  "$PY" "$PRE/tools/model_converter/convert_checkpoint_to_hf.py" \
    --checkpoint_dir "$dcp" --output_dir "$dcp/converted" \
    --source_hf_model_path "$BASE" --dtype bf16 \
    > "$EXP/convert_groupopd_${arm}_lam01_full152r2_20261012.log" 2>&1
  record "CONVERT_DONE arm=$arm"
done

mkdir -p "$UPTAKE"
names=(v_group_opd ba_group_opd)
models=(
  "$EXP/output_groupopd_v_lam01_full152r2_20261012/step152/global_step152/converted"
  "$EXP/output_groupopd_ba_lam01_full152r2_20261012/step152/global_step152/converted"
)
record "UPTAKE_SCORING_START rows=$(wc -l < "$DATA") models=2 shards_per_model=3"
pids=(); labels=()
for i in 0 1; do
  out="$UPTAKE/${names[$i]}"
  mkdir -p "$out"
  for shard in 0 1 2; do
    gpu=$((i * 3 + shard))
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$EXP/score_fixed_rollouts.py" \
      --model "${models[$i]}" --rollouts "$DATA" \
      --system-prompt "$EXP/system_prompt.txt" \
      --output "$out/shard-$shard.csv" --shard "$shard" --num-shards 3 \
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
  record "FAILED stage=uptake_scoring"
  exit 20
fi
record "UPTAKE_SCORING_DONE"

"$PY" "$EXP/analyze_differential_uptake.py" \
  --rollouts "$DATA" --score-root "$UPTAKE" \
  --output "$UPTAKE/differential_uptake.json" \
  --seed 20261012 --n-boot 10000 \
  > "$UPTAKE/analysis.log" 2>&1
decision=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["preregistered_gate"]["decision"])' "$UPTAKE/differential_uptake.json")
record "COMPLETE decision=$decision uptake=$UPTAKE/differential_uptake.json"
