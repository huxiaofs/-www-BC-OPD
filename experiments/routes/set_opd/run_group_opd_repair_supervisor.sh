#!/usr/bin/env bash
set -u

EXP=/training-data/www_du_interest/exp/packing_sft
WATCH_PID=${1:-0}
STATE=$EXP/group_opd_repair_supervisor_20261012.state
MASTER_STATE=$EXP/group_opd_ninehour_chain_20261012.state
R2_EVAL_STATE=$EXP/eval_group_opd_full152r2_20261012/eval.state
R2_GEMINI_STATE=$EXP/eval_group_opd_full152r2_20261012/judge_ba_vs_v_gemini_pro1000.state
FINAL_STATE=$EXP/group_opd_cleanrho_final_pair_20261012.state
DEADLINE=$(( $(date +%s) + 9 * 3600 ))

record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
has_complete() { [ -f "$1" ] && grep -q ' COMPLETE' "$1"; }

: > "$STATE"
record "START watch_pid=$WATCH_PID deadline_epoch=$DEADLINE"

# The original master owns the active stage.  Do not compete with it.
while [ "$WATCH_PID" -gt 0 ] && kill -0 "$WATCH_PID" 2>/dev/null; do
  sleep 60
done
record "MASTER_EXITED watch_pid=$WATCH_PID"

attempt_stage() {
  local name=$1 script=$2 state_file=$3
  local attempt rc
  if has_complete "$state_file"; then
    record "REUSE_COMPLETE stage=$name"
    return 0
  fi
  for attempt in 1 2 3; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      record "FAILED reason=deadline stage=$name"
      return 124
    fi
    record "REPAIR_ATTEMPT stage=$name attempt=$attempt"
    bash "$script"
    rc=$?
    if [ "$rc" -eq 0 ] && has_complete "$state_file"; then
      record "REPAIR_SUCCESS stage=$name attempt=$attempt"
      return 0
    fi
    record "REPAIR_RETRY stage=$name attempt=$attempt rc=$rc"
    sleep 60
  done
  record "FAILED reason=retry_exhausted stage=$name"
  return 125
}

attempt_stage r2_eval "$EXP/run_group_opd_r2_full_eval.sh" "$R2_EVAL_STATE" || exit $?
attempt_stage r2_gemini "$EXP/run_group_opd_r2_gemini.sh" "$R2_GEMINI_STATE" || exit $?
attempt_stage cleanrho_final "$EXP/run_group_opd_cleanrho_final_pair.sh" "$FINAL_STATE" || exit $?

if has_complete "$R2_EVAL_STATE" && has_complete "$R2_GEMINI_STATE" && has_complete "$FINAL_STATE"; then
  record "COMPLETE all_stages=true"
  exit 0
fi
record "FAILED reason=incomplete_after_repairs"
exit 126
