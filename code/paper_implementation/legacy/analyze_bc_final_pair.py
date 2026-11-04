#!/usr/bin/env python3
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

METRICS = [
    "ce_full", "ce_minus", "ce_ctl", "delta_target", "delta_control",
    "abs_delta_control", "evidence_lift", "margin_satisfied",
]


def load(path):
    frames = [pd.read_csv(p, encoding="utf-8-sig") for p in sorted(path.glob("shard-*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df = df[df.status.eq("ok")].copy()
    df["abs_delta_control"] = df.delta_control.abs()
    return df.sort_values("row_id").reset_index(drop=True)


def cluster_bootstrap(diff, users, n_boot=10000, seed=20261001):
    tmp = pd.DataFrame({"user_id": users, "diff": diff}).groupby("user_id", sort=False).agg(
        total=("diff", "sum"), count=("diff", "size")
    )
    totals = tmp.total.to_numpy()
    counts = tmp["count"].to_numpy()
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    n = len(tmp)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[i] = totals[idx].sum() / counts[idx].sum()
    lo, hi = np.quantile(vals, [0.025, 0.975])
    p_two_sided = min(1.0, 2.0 * min(np.mean(vals <= 0), np.mean(vals >= 0)))
    return [float(lo), float(hi)], float(p_two_sided)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-dir", required=True, type=Path)
    parser.add_argument("--bc-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    base = load(args.sft_dir)
    bc = load(args.bc_dir)
    m = base.merge(bc, on=["row_id", "user_id", "z"], suffixes=("_sft", "_bc"), validate="one_to_one")
    out = {
        "n_rows": int(len(m)),
        "n_users": int(m.user_id.nunique()),
        "models": {"sft": str(args.sft_dir), "bc": str(args.bc_dir)},
        "metrics": {},
    }
    for metric in METRICS:
        a = m[f"{metric}_sft"].astype(float).to_numpy()
        b = m[f"{metric}_bc"].astype(float).to_numpy()
        d = b - a
        ci, p = cluster_bootstrap(d, m.user_id.to_numpy(), args.n_boot, args.seed)
        out["metrics"][metric] = {
            "sft_mean": float(a.mean()),
            "bc_mean": float(b.mean()),
            "bc_minus_sft": float(d.mean()),
            "relative_change_pct": float(100.0 * d.mean() / abs(a.mean())) if a.mean() != 0 else None,
            "cluster_bootstrap_ci95": ci,
            "cluster_bootstrap_p_two_sided": p,
            "pair_win_rate": float(np.mean(d > 0)),
            "pair_tie_rate": float(np.mean(d == 0)),
        }

    user_lift = (
        m.assign(diff=m.evidence_lift_bc - m.evidence_lift_sft)
        .groupby("user_id")["diff"]
        .mean()
    )
    out["evidence_lift_user_win_rate"] = float(np.mean(user_lift > 0))
    out["evidence_lift_user_tie_rate"] = float(np.mean(user_lift == 0))
    rendered = json.dumps(out, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
