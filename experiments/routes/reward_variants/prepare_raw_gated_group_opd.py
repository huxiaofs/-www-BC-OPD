#!/usr/bin/env python3
"""Prepare raw-evidence-gated group OPD advantages on fixed rollouts."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path


def zscore(values):
    mean, std = statistics.mean(values), statistics.pstdev(values)
    return [0.0] * len(values) if std < 1e-12 else [(x - mean) / std for x in values]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--set-rewards", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--lambda-bc", type=float, required=True)
    args = ap.parse_args()

    source = {}
    with open(args.set_rewards, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            source[(str(row["user_id"]), int(row["rollout_id"]))] = row
    groups = collections.defaultdict(list)
    with open(args.rollouts, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (str(row["user_id"]), int(row["rollout_id"]))
            if key not in source:
                raise KeyError(f"Missing candidate rewards for {key}")
            detail = source[key]
            lifts = [float(x.get("lift", 0.0) or 0.0) for x in detail.get("interest_rewards", [])]
            denominator = max(1, int(detail.get("n_interests", len(lifts))))
            row["raw_gated_score"] = sum(max(value - args.tau, 0.0) for value in lifts) / denominator
            row["raw_gated_positive_candidates"] = sum(value > args.tau for value in lifts)
            row["raw_gated_tau"] = args.tau
            row["raw_gated_lambda_bc"] = args.lambda_bc
            groups[key[0]].append(row)

    output_rows=[]; changed=sign=0; absdiff=[]; ggain=[]; vcost=[]; nonconstant=0
    for uid in sorted(groups):
        rows=sorted(groups[uid],key=lambda x:int(x["rollout_id"])); values=[float(x["value_reward"]) for x in rows]; gated=[float(x["raw_gated_score"]) for x in rows]
        vz=zscore(values); gz=zscore(gated); nonconstant += statistics.pstdev(gated) > 1e-12
        combined=[v+args.lambda_bc*g for v,g in zip(vz,gz)]; adv=zscore(combined)
        iv=max(range(len(rows)),key=lambda i:(vz[i],-int(rows[i]["rollout_id"]))); ig=max(range(len(rows)),key=lambda i:(adv[i],-int(rows[i]["rollout_id"])))
        changed+=iv!=ig;ggain.append(gated[ig]-gated[iv]);vcost.append(values[ig]-values[iv])
        for row,v,g,a in zip(rows,vz,gz,adv):
            row["value_advantage_recomputed"]=v;row["raw_gated_score_z"]=g;row["raw_gated_advantage"]=a;row["signed_ba_advantage_original"]=float(row["ba_advantage"]);row["ba_advantage"]=a
            output_rows.append(row);sign+=(a>0)!=(v>0);absdiff.append(abs(a-v))
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8") as handle:
        for row in output_rows:handle.write(json.dumps(row,ensure_ascii=False)+"\n")
    report={"format":"raw_candidate_gated_group_opd_v1","rollouts":args.rollouts,"set_rewards":args.set_rewards,"output":args.output,"output_sha256":sha256(args.output),"tau":args.tau,"lambda_bc":args.lambda_bc,"users":len(groups),"rows":len(output_rows),"users_g_nonconstant":nonconstant,"best_rollout_changed_users":changed,"best_rollout_changed_rate":changed/len(groups),"sign_disagreements_vs_value":sign,"mean_abs_advantage_difference_vs_value":statistics.mean(absdiff),"gated_gain_vs_value_best_mean":statistics.mean(ggain),"value_cost_vs_value_best_mean":statistics.mean(vcost),"trainer_advantage_key":"ba_advantage"}
    Path(args.manifest).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":main()
