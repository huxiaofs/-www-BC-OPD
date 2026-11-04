#!/usr/bin/env bash
set -euo pipefail

EXP=/training-data/www_du_interest/exp/packing_sft
STATE=$EXP/group_opd_ninehour_chain_20261012.state
record() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$STATE"; }
on_error() { local rc=$?; record "FAILED rc=$rc line=$1"; exit "$rc"; }
trap 'on_error $LINENO' ERR

: > "$STATE"
record "START plan=r2_generation,r2_evidence,r2_gemini,cleanrho_final_pair_and_full_eval"
record "STAGE1_2_START"
bash "$EXP/run_group_opd_r2_full_eval.sh"
record "STAGE1_2_DONE"
record "STAGE3_START"
bash "$EXP/run_group_opd_r2_gemini.sh"
record "STAGE3_DONE"
record "STAGE4_START"
bash "$EXP/run_group_opd_cleanrho_final_pair.sh"
record "COMPLETE"
