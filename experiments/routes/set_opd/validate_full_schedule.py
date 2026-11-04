#!/usr/bin/env python3
"""Mechanical validation for the six-rank full-padded OPD schedule."""

import argparse

from onerec_llm.training.group_opd_loss import GroupOPDLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--reference-dir", required=True)
    args = parser.parse_args()

    loaders = [
        GroupOPDLoader(
            args.rollouts, args.reference_dir, tokenizer=None, system="",
            advantage_key="ba_advantage", device="cpu", rank=rank,
            world_size=6, seed=20261012, schedule_mode="full_padded",
        )
        for rank in range(6)
    ]
    lengths = {len(loader.rows) for loader in loaders}
    if lengths != {152}:
        raise AssertionError(f"unexpected rank lengths: {lengths}")

    active_keys = []
    dummy_slots = 0
    for step in range(152):
        batch = [loader.rows[step] for loader in loaders]
        weights = [float(row.get("_opd_sample_weight", 1.0)) for row in batch]
        if abs(sum(weights) - 6.0) > 1e-8:
            raise AssertionError(f"step {step}: weight sum {sum(weights)}")
        for key in ("value_advantage", "ba_advantage"):
            weighted_adv = sum(
                weight * (0.0 if row.get("_opd_dummy") else float(row[key]))
                for row, weight in zip(batch, weights)
            )
            if abs(weighted_adv) > 1e-6:
                raise AssertionError(
                    f"step {step}: weighted {key} sum {weighted_adv}"
                )
        for row, weight in zip(batch, weights):
            if weight > 0:
                active_keys.append((str(row["user_id"]), int(row["rollout_id"])))
            else:
                dummy_slots += 1

    if len(active_keys) != 678 or len(set(active_keys)) != 678:
        raise AssertionError(
            f"active rollout coverage mismatch: {len(active_keys)}/{len(set(active_keys))}"
        )
    users = {uid for uid, _ in active_keys}
    if len(users) != 194:
        raise AssertionError(f"active user coverage mismatch: {len(users)}")
    if dummy_slots != 234:
        raise AssertionError(f"dummy slot mismatch: {dummy_slots}")

    print({
        "status": "PASS",
        "steps": 152,
        "active_rows": len(active_keys),
        "active_users": len(users),
        "dummy_slots": dummy_slots,
        "first_five_weight_patterns": [
            [float(loaders[rank].rows[step].get("_opd_sample_weight", 1.0))
             for rank in range(6)]
            for step in range(5)
        ],
    })


if __name__ == "__main__":
    main()
