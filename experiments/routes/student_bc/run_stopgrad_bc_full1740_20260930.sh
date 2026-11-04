#!/usr/bin/env bash
set -euo pipefail

PRETRAIN=/training-data/DuRec/OpenOneRec/pretrain
EXP=/training-data/www_du_interest/exp/packing_sft
PYBIN=/training-data/miniconda3/envs/onerec/bin
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
OUT=$EXP/output_stopgrad_bc_full1740_20260930

restore_holder() {
  cd /root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR
  bash "$HOLD" start || true
}
trap restore_holder EXIT

cd "$PRETRAIN"
export PYTHONPATH="$PRETRAIN:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
unset LD_PRELOAD
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN

mkdir -p "$OUT"
"$PYBIN/torchrun" \
  --nnodes=1 --nproc_per_node=6 --master_port=8541 \
  torchrun_entry.py \
  --output_dir "$OUT" \
  --model_dir /root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B \
  --resume_from "$EXP/output_sft_train/step1532" \
  --resume_from_tag global_step1532 \
  --dataset_config "$EXP/interest_sft_bc.json" \
  --model_class Qwen3ForCausalLM \
  --use_tie_weights \
  --learning_rate 2e-6 \
  --min_lr 2e-7 \
  --weight_decay 0.1 \
  --lr_scheduler_type cosine \
  --num_warmup_steps 10 \
  --num_training_steps 1740 \
  --save_checkpoint_per_step 200 \
  --keep_last_checkpoints 3 \
  --minibatch_size 16384 \
  --logging_per_step 10 \
  --max_length 32768 \
  --use_chunked_loss_computer \
  --enable_gradient_checkpointing \
  --seed 20260926 \
  --bc_data "$EXP/bc_stable_user_epoch_seed20260926" \
  --bc_system_prompt "$EXP/system_prompt.txt" \
  --bc_lambda 0.05 \
  --bc_margin 0.3 \
  --bc_batch_size 4 \
  --bc_invariance_weight 0.2 \
  --bc_control_epsilon 0.05
