#!/usr/bin/env python3
"""Evaluate the pre-registered health criteria for frozen-reference BC gate."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


STEP_RE = re.compile(r"\[Step\s+(\d+)\]\s+loss=([0-9.eE+-]+)")
BC_RE = re.compile(r"\[BC Step\s+(\d+)\]\s+(.*)")
KV_RE = re.compile(r"([a-zA-Z_]+)=([0-9.eE+-]+)")


def parse_log(path):
    sft = {}
    bc = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = STEP_RE.search(line)
        if match:
            sft[int(match.group(1))] = float(match.group(2))
        match = BC_RE.search(line)
        if match:
            bc[int(match.group(1))] = {
                key: float(value) for key, value in KV_RE.findall(match.group(2))
            }
    return sft, bc


def mean(values):
    return float(np.mean(values)) if values else None


def slope(points):
    if len(points) < 2:
        return None
    x = np.asarray([p[0] for p in points], dtype=float)
    y = np.asarray([p[1] for p in points], dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matched-log", required=True)
    p.add_argument("--gate-log", required=True)
    p.add_argument("--paired-json", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--window-start", type=int, default=100)
    p.add_argument("--window-end", type=int, default=200)
    args = p.parse_args()

    matched_sft, _ = parse_log(args.matched_log)
    gate_sft, gate_bc = parse_log(args.gate_log)
    steps = sorted(
        step for step in gate_sft
        if args.window_start <= step <= args.window_end and step in matched_sft
    )
    bc_steps = sorted(
        step for step in gate_bc if args.window_start <= step <= args.window_end
    )
    if not steps or not bc_steps:
        raise RuntimeError("Missing synchronized gate observations in requested window")

    matched_loss = mean([matched_sft[s] for s in steps])
    gate_loss = mean([gate_sft[s] for s in steps])
    full_minus_ref = [
        gate_bc[s]["ce_full"] - gate_bc[s]["ce_reference"] for s in bc_steps
    ]
    full_ref_slope = slope(list(zip(bc_steps, full_minus_ref)))
    projected_full_ref_rise = full_ref_slope * max(bc_steps[-1] - bc_steps[0], 1)
    target_delta = mean([gate_bc[s]["delta_target"] for s in bc_steps])
    control_delta = mean([gate_bc[s]["delta_control"] for s in bc_steps])
    paired = json.loads(Path(args.paired_json).read_text(encoding="utf-8"))
    metrics = paired["metrics"]

    checks = {
        "sft_loss_diff_le_0.03": gate_loss - matched_loss <= 0.03,
        "abs_full_minus_ref_le_0.20": abs(mean(full_minus_ref)) <= 0.20,
        "full_minus_ref_no_sustained_rise_gt_0.05": projected_full_ref_rise <= 0.05,
        "train_target_delta_positive": target_delta > 0,
        "abs_train_control_delta_le_0.05": abs(control_delta) <= 0.05,
        "heldout_target_response_nonnegative": (
            metrics["delta_target"]["bc_minus_sft"] >= 0
        ),
        "heldout_evidence_lift_nonnegative": (
            metrics["evidence_lift"]["bc_minus_sft"] >= 0
        ),
    }
    hard = [
        checks["sft_loss_diff_le_0.03"],
        checks["abs_full_minus_ref_le_0.20"],
        checks["full_minus_ref_no_sustained_rise_gt_0.05"],
    ]
    result = {
        "window": [args.window_start, args.window_end],
        "n_synchronized_logs": len(steps),
        "matched_sft_loss_mean": matched_loss,
        "gate_sft_loss_mean": gate_loss,
        "gate_minus_matched_sft_loss": gate_loss - matched_loss,
        "full_minus_reference_mean": mean(full_minus_ref),
        "full_minus_reference_slope_per_step": full_ref_slope,
        "projected_full_minus_reference_rise": projected_full_ref_rise,
        "target_delta_mean": target_delta,
        "control_delta_mean": control_delta,
        "heldout_delta_target_diff": metrics["delta_target"]["bc_minus_sft"],
        "heldout_evidence_lift_diff": metrics["evidence_lift"]["bc_minus_sft"],
        "checks": checks,
        "hard_health_gate": "PASS" if all(hard) else "FAIL",
        "all_pre_registered_checks": "PASS" if all(checks.values()) else "FAIL",
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
