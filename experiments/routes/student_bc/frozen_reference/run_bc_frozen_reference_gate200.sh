#!/usr/bin/env bash
set -euo pipefail

PRETRAIN=/training-data/DuRec/OpenOneRec/pretrain
EXP=/training-data/www_du_interest/exp/packing_sft
PYBIN=/training-data/miniconda3/envs/onerec/bin
OUT=$EXP/output_bc_evidence_target_v4_frozenref_gate200_20261005
RESUME_DIR=$EXP/output_sft_cleanrho_v2_20261003/step1534
RESUME_TAG=global_step1534
BC_PACK=$EXP/bc_evidence_target_cleanrho_gap90_user_epoch_v4_seed20261001
BC_REF=$EXP/bc_reference_cleanrho_step1534_v1_20261005
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
STATE=$EXP/bc_evidence_target_v4_frozenref_gate200_20261005.state

restore_holder() {
  bash "$HOLD" start || true
}
trap restore_holder EXIT

test -d "$RESUME_DIR/$RESUME_TAG"
test -f "$BC_PACK/metadata.json"
test -f "$BC_REF/COMPLETE"
test -f "$BC_REF/metadata.json"
if [ -e "$OUT/latest" ]; then
  echo "refusing to overwrite existing run: $OUT" >&2
  exit 3
fi

bash "$HOLD" stop
printf '%s START anchor=step1534 steps=200 objective=frozen-reference-directional bc_lambda=0.1 full_anchor_weight=1.0 control_anchor_weight=1.0\n' \
  "$(date '+%F %T %Z')" > "$STATE"

cd "$PRETRAIN"
export PYTHONPATH="$PRETRAIN:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
unset LD_PRELOAD
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
mkdir -p "$OUT"

if "$PYBIN/torchrun" \
  --nnodes=1 --nproc_per_node=6 --master_port=8567 \
  torchrun_entry.py \
  --output_dir "$OUT" \
  --model_dir /root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B \
  --resume_from "$RESUME_DIR" \
  --resume_from_tag "$RESUME_TAG" \
  --dataset_config "$EXP/interest_sft_bc_cleanrho_v2.json" \
  --model_class Qwen3ForCausalLM \
  --use_tie_weights \
  --learning_rate 2e-6 \
  --min_lr 2e-7 \
  --weight_decay 0.1 \
  --lr_scheduler_type cosine \
  --num_warmup_steps 10 \
  --num_training_steps 1293 \
  --experiment_stop_after_steps 200 \
  --save_checkpoint_per_step 100 \
  --keep_last_checkpoints 2 \
  --minibatch_size 16384 \
  --logging_per_step 10 \
  --max_length 32768 \
  --use_chunked_loss_computer \
  --enable_gradient_checkpointing \
  --seed 20260926 \
  --bc_data "$BC_PACK" \
  --bc_reference_dir "$BC_REF" \
  --bc_system_prompt "$EXP/system_prompt.txt" \
  --bc_lambda 0.1 \
  --bc_margin 0.3 \
  --bc_batch_size 4 \
  --bc_invariance_weight 1.0 \
  --bc_full_anchor_weight 1.0 \
  --bc_control_epsilon 0.05; then
  printf '%s COMPLETE latest=%s\n' "$(date '+%F %T %Z')" "$(cat "$OUT/latest")" >> "$STATE"
else
  code=$?
  printf '%s FAILED exit_code=%s\n' "$(date '+%F %T %Z')" "$code" >> "$STATE"
  exit "$code"
fi
