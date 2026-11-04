#!/usr/bin/env bash
set -euo pipefail

PRE=/training-data/DuRec/OpenOneRec/pretrain
EXP=/training-data/www_du_interest/exp/packing_sft
PYBIN=/training-data/miniconda3/envs/onerec/bin
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh
STATE=$EXP/group_opd_rawgated_tau1_lam075_full152_20261017.state
DATA=$EXP/group_opd_rawgated_tau1_lam0.75_20261017/rollouts.jsonl
REF=$EXP/group_opd_gate200_20261011/reference_step1534
SFT_DATA=$EXP/interest_sft_cleanrho_v2.json
ANCHOR=$EXP/output_sft_cleanrho_v2_20261003/step1534
OUT=$EXP/output_groupopd_rawgated_tau1_lam075_full152_20261017
LOG=$EXP/group_opd_rawgated_tau1_lam075_full152_20261017.log

record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
restore_holder() { bash "$HOLD" start >/dev/null 2>&1 || true; }
on_error() { local rc=$?; record "FAILED rc=$rc line=$1"; exit "$rc"; }
trap 'on_error $LINENO' ERR
trap restore_holder EXIT

test -f "$DATA"; test -f "$REF/COMPLETE"; test -f "$SFT_DATA"
test -d "$ANCHOR/global_step1534"; test ! -e "$OUT/latest"
: > "$STATE"

if pgrep -f '/UNISGR/training/align.py' >/dev/null 2>&1; then
  record "FAILED reason=other_align_training_running"
  exit 4
fi

bash "$HOLD" stop || true
sleep 2
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  record "FAILED reason=gpu_busy_after_holder_stop"
  exit 4
fi

mkdir -p "$OUT"
record "START arm=raw_gated tau=1 lambda_bc=0.75 schedule=full_padded steps=152"
cd "$PRE"
export PYTHONPATH="$PRE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
unset LD_PRELOAD
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
"$PYBIN/torchrun" \
  --nnodes=1 --nproc_per_node=6 --master_port=8625 \
  torchrun_entry.py \
  --output_dir "$OUT" \
  --model_dir /root/workspace/chaoyong/llm/models/Qwen/Qwen3-1.7B \
  --resume_from "$ANCHOR" --resume_from_tag global_step1534 \
  --dataset_config "$SFT_DATA" \
  --model_class Qwen3ForCausalLM --use_tie_weights \
  --learning_rate 2e-6 --min_lr 2e-7 --weight_decay 0.1 \
  --lr_scheduler_type cosine --num_warmup_steps 4 --num_training_steps 152 \
  --save_checkpoint_per_step 152 --keep_last_checkpoints 2 \
  --minibatch_size 16384 --logging_per_step 10 --max_length 32768 \
  --use_chunked_loss_computer --enable_gradient_checkpointing --seed 20261012 \
  --opd_data "$DATA" --opd_reference_dir "$REF" \
  --opd_system_prompt "$EXP/system_prompt.txt" \
  --opd_advantage_key ba_advantage --opd_lambda 0.1 \
  --opd_clip_epsilon 0.2 --opd_kl_beta 0.02 --opd_seed 20261012 \
  --opd_schedule_mode full_padded \
  > "$LOG" 2>&1

latest=$(cat "$OUT/latest" 2>/dev/null || true)
if [ "$latest" != step152 ] || [ ! -d "$OUT/step152/global_step152" ]; then
  record "FAILED expected=step152 actual=${latest:-NONE}"
  exit 12
fi
record "COMPLETE latest=$latest"
