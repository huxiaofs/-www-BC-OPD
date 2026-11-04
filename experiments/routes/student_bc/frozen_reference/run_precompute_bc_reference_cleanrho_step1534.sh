#!/usr/bin/env bash
set -euo pipefail

PRETRAIN=/training-data/DuRec/OpenOneRec/pretrain
EXP=/training-data/www_du_interest/exp/packing_sft
PYBIN=/training-data/miniconda3/envs/onerec/bin
SCRIPT=/root/workspace/chaoyong/interest/precompute_bc_reference_ce.py
PACK=$EXP/bc_evidence_target_cleanrho_gap90_user_epoch_v4_seed20261001
MODEL=$EXP/output_sft_cleanrho_v2_20261003/step1534/global_step1534/converted
OUT=$EXP/bc_reference_cleanrho_step1534_v1_20261005
STATE=$EXP/bc_reference_cleanrho_step1534_v1_20261005.state
HOLD=/root/workspace/data/haodongdong/OneRec-Think/train_q2/UNISGR/increment/scripts/gpu_hold_manage.sh

restore_holder() {
  bash "$HOLD" start || true
}
trap restore_holder EXIT

test -f "$PACK/metadata.json"
test -f "$MODEL/config.json"
test -f "$SCRIPT"
if [ -e "$OUT/COMPLETE" ]; then
  echo "reference sidecar already complete: $OUT" >&2
  exit 3
fi

bash "$HOLD" stop
mkdir -p "$OUT"
printf '%s START model=%s pack=%s\n' "$(date '+%F %T %Z')" "$MODEL" "$PACK" > "$STATE"

cd "$PRETRAIN"
export PYTHONPATH="$PRETRAIN:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

pids=()
for rank in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$rank "$PYBIN/python" "$SCRIPT" \
    --pack-dir "$PACK" \
    --model-dir "$MODEL" \
    --output-dir "$OUT" \
    --system-prompt "$EXP/system_prompt.txt" \
    --rank "$rank" \
    --world-size 6 \
    --log-every 20 \
    > "$OUT/rank-$(printf '%02d' "$rank").log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if [ "$failed" -ne 0 ]; then
  printf '%s FAILED one_or_more_ranks\n' "$(date '+%F %T %Z')" >> "$STATE"
  exit 1
fi

"$PYBIN/python" - "$PACK" "$OUT" <<'PY'
import json
import sys
from pathlib import Path

pack_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
packs = entries = 0
for rank in range(6):
    sidecar = out_dir / f"rank-{rank:02d}.reference.jsonl"
    pack_file = pack_dir / f"rank-{rank:02d}.jsonl"
    refs = [json.loads(line) for line in sidecar.open(encoding="utf-8") if line.strip()]
    originals = [json.loads(line) for line in pack_file.open(encoding="utf-8") if line.strip()]
    if len(refs) != len(originals):
        raise RuntimeError(f"rank {rank}: sidecar/pack line mismatch")
    for ref, original in zip(refs, originals):
        if ref["pack_id"] != original["pack_id"]:
            raise RuntimeError(f"rank {rank}: pack_id mismatch")
        keys = [[str(row["user_id"]), row["z"]] for row in original["entries"]]
        if ref["keys"] != keys or len(ref["ce_full_ref"]) != len(keys):
            raise RuntimeError(f"rank {rank}: entry alignment mismatch")
        if not all(0 <= float(x) < 100 for x in ref["ce_full_ref"]):
            raise RuntimeError(f"rank {rank}: invalid reference CE")
        entries += len(keys)
    packs += len(refs)

metadata = {
    "format": "bc_frozen_full_ce_reference_v1",
    "source_model": "/training-data/www_du_interest/exp/packing_sft/output_sft_cleanrho_v2_20261003/step1534/global_step1534/converted",
    "source_pack": str(pack_dir),
    "world_size": 6,
    "packs": packs,
    "entries_including_padding_repeats": entries,
    "target_field": "兴趣扩展标签",
    "target_position": "original_four_field_assistant_target",
    "validation": "PASS",
}
(out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
(out_dir / "COMPLETE").write_text("PASS\n", encoding="utf-8")
print(json.dumps(metadata, ensure_ascii=False))
PY

printf '%s COMPLETE\n' "$(date '+%F %T %Z')" >> "$STATE"
