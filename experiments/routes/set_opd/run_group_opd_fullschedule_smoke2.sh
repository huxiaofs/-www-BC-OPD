#!/usr/bin/env bash
set -euo pipefail

PRE=/training-data/DuRec/OpenOneRec/pretrain
EXP=/training-data/www_du_interest/exp/packing_sft
PYBIN=/training-data/miniconda3/envs/onerec/bin
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
OUT=$EXP/output_groupopd_fullschedule_smoke2_20261011
LOG=$EXP/group_opd_fullschedule_smoke2_20261011.log

restore_holder() { bash "$HOLD" start >/dev/null 2>&1 || true; }
trap restore_holder EXIT
test ! -e "$OUT/latest"
bash "$HOLD" stop || true
sleep 2
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  echo "GPU busy after holder stop" >&2
  exit 4
fi
cd "$PRE"
export PYTHONPATH="$PRE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
unset LD_PRELOAD
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
"$PYBIN/torchrun" \
  --nnodes=1 --nproc_per_node=6 --master_port=8600 \
  torchrun_entry.py \
  --output_dir "$OUT" \
  --model_dir /root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B \
  --resume_from "$EXP/output_sft_cleanrho_v2_20261003/step1534" \
  --resume_from_tag global_step1534 \
  --dataset_config "$EXP/ba_iopd_train_gate256_20261011/sft_only.dataset.json" \
  --model_class Qwen3ForCausalLM --use_tie_weights \
  --learning_rate 2e-6 --min_lr 2e-7 --weight_decay 0.1 \
  --lr_scheduler_type cosine --num_warmup_steps 1 \
  --num_training_steps 2 --save_checkpoint_per_step 2 --keep_last_checkpoints 1 \
  --minibatch_size 16384 --logging_per_step 1 --max_length 32768 \
  --use_chunked_loss_computer --enable_gradient_checkpointing \
  --seed 20261012 \
  --opd_data "$EXP/group_opd_gate200_20261011/rollouts.jsonl" \
  --opd_reference_dir "$EXP/group_opd_gate200_20261011/reference_step1534" \
  --opd_system_prompt "$EXP/system_prompt.txt" \
  --opd_advantage_key ba_advantage --opd_lambda 0.1 \
  --opd_clip_epsilon 0.2 --opd_kl_beta 0.02 --opd_seed 20261012 \
  --opd_schedule_mode full_padded \
  > "$LOG" 2>&1
