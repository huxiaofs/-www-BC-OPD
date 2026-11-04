#!/usr/bin/env bash
set -euo pipefail

PRE=/training-data/DuRec/OpenOneRec/pretrain
EXP=/training-data/www_du_interest/exp/packing_sft
PYBIN=/training-data/miniconda3/envs/onerec/bin
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
STATE=$EXP/group_opd_gate40_20261011.state
DATA=$EXP/group_opd_gate200_20261011/rollouts.jsonl
REF=$EXP/group_opd_gate200_20261011/reference_step1534
SFT_DATA=$EXP/ba_iopd_train_gate256_20261011/sft_only.dataset.json
ANCHOR=$EXP/output_sft_cleanrho_v2_20261003/step1534

restore_holder() {
  bash "$HOLD" start || true
}
trap restore_holder EXIT

test -f "$DATA"
test -f "$REF/COMPLETE"
test -d "$ANCHOR/global_step1534"
bash "$HOLD" stop

run_arm() {
  local arm=$1
  local advantage=$2
  local port=$3
  local out=$EXP/output_groupopd_${arm}_gate40_20261011
  local log=$EXP/group_opd_${arm}_gate40_20261011.log
  if [ -e "$out/latest" ]; then
    echo "Refusing to overwrite completed run: $out" >&2
    return 3
  fi
  mkdir -p "$out"
  printf '%s START arm=%s advantage=%s output=%s\n' \
    "$(date '+%F %T %Z')" "$arm" "$advantage" "$out" >> "$STATE"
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
    --model_dir /root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B \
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
    --num_training_steps 40 \
    --save_checkpoint_per_step 40 \
    --keep_last_checkpoints 2 \
    --minibatch_size 16384 \
    --logging_per_step 5 \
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
    > "$log" 2>&1
  printf '%s COMPLETE arm=%s latest=%s\n' \
    "$(date '+%F %T %Z')" "$arm" "$(cat "$out/latest")" >> "$STATE"
}

: > "$STATE"
run_arm v value_advantage 8594
run_arm ba ba_advantage 8595
printf '%s COMPLETE_ALL\n' "$(date '+%F %T %Z')" >> "$STATE"
