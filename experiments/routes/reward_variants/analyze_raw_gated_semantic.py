#!/usr/bin/env python3
"""Test whether raw-gated behavior reward predicts blind future support beyond V."""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np


def zscore(values):
    mean, std = statistics.mean(values), statistics.pstdev(values)
    return [0.0] * len(values) if std < 1e-12 else [(x - mean) / std for x in values]


def solve(x1, x2, y):
    a = sum(x * x for x in x1); b = sum(x * z for x, z in zip(x1, x2)); c = sum(z * z for z in x2)
    d = sum(x * q for x, q in zip(x1, y)); e = sum(z * q for z, q in zip(x2, y)); det = a * c - b * b
    return (float("nan"), float("nan")) if abs(det) < 1e-12 else ((d * c - b * e) / det, (a * e - b * d) / det)


def pct(values, q):
    values = sorted(values); p = q * (len(values) - 1); lo, hi = math.floor(p), math.ceil(p)
    return values[lo] if lo == hi else values[lo] * (hi - p) + values[hi] * (p - lo)


def estimate(groups, outcome, sampled=None):
    xv, xg, yy = [], [], []
    for uid in sampled or list(groups):
        rows = groups[uid]; vs = zscore([r["value"] for r in rows]); gs = zscore([r["g"] for r in rows]); ys = [r[outcome] for r in rows]; ym = statistics.mean(ys)
        xv.extend(vs); xg.extend(gs); yy.extend(y - ym for y in ys)
    return solve(xv, xg, yy)


def bootstrap_fast(groups, outcome, n_boot, seed):
    """Cluster bootstrap from per-user cross-product sufficient statistics."""
    stats = []
    for rows in groups.values():
        xv = zscore([r["value"] for r in rows]); xg = zscore([r["g"] for r in rows]); ys = [r[outcome] for r in rows]; ym = statistics.mean(ys); yy = [y - ym for y in ys]
        stats.append([sum(x*x for x in xv), sum(x*z for x,z in zip(xv,xg)), sum(z*z for z in xg), sum(x*y for x,y in zip(xv,yy)), sum(z*y for z,y in zip(xg,yy))])
    arr = np.asarray(stats, dtype=np.float64); total = arr.sum(axis=0); point = solve_from_stats(total)
    rng = np.random.default_rng(seed); bv=[]; bg=[]; n=len(arr)
    for start in range(0,n_boot,1000):
        batch=min(1000,n_boot-start); idx=rng.integers(0,n,size=(batch,n)); sums=arr[idx].sum(axis=1)
        det=sums[:,0]*sums[:,2]-sums[:,1]**2; ok=np.abs(det)>1e-12
        bv.extend(((sums[ok,3]*sums[ok,2]-sums[ok,1]*sums[ok,4])/det[ok]).tolist())
        bg.extend(((sums[ok,0]*sums[ok,4]-sums[ok,1]*sums[ok,3])/det[ok]).tolist())
    return point, bv, bg


def solve_from_stats(s):
    a,b,c,d,e=s; det=a*c-b*b
    return (float("nan"),float("nan")) if abs(det)<1e-12 else ((d*c-b*e)/det,(a*e-b*d)/det)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--set-rewards", required=True); ap.add_argument("--judge", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--tau", type=float, default=0.0); ap.add_argument("--lambda-bc", type=float, default=0.2); ap.add_argument("--n-boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=20261016)
    args = ap.parse_args()
    keys={(str(x["user_id"]),int(x["rollout_id"])) for x in map(json.loads,open(args.pool,encoding="utf-8"))}
    judged={str(x["user_id"]):x for x in map(json.loads,open(args.judge,encoding="utf-8"))}
    groups=collections.defaultdict(list)
    for x in map(json.loads,open(args.set_rewards,encoding="utf-8")):
        key=(str(x["user_id"]),int(x["rollout_id"])); uid,rid=key
        if key not in keys or uid not in judged or str(rid) not in judged[uid]["rollouts"]: continue
        ids=judged[uid]["rollouts"][str(rid)]; scores=[judged[uid]["judge"][cid]["support"] for cid in ids]; clusters=[judged[uid]["judge"][cid]["cluster"] for cid in ids]
        lifts=[float(q.get("lift",0) or 0) for q in x.get("interest_rewards",[])]; n=max(1,int(x.get("n_interests",len(lifts)))); g=sum(max(b-args.tau,0) for b in lifts)/n
        groups[uid].append({"rid":rid,"value":float(x["value_set_reward"]),"g":g,"mean_support":statistics.mean(scores) if scores else 0.0,"weak_precision":statistics.mean(s>=1 for s in scores) if scores else 0.0,"strong_precision":statistics.mean(s>=2 for s in scores) if scores else 0.0,"any_weak":float(any(s>=1 for s in scores)),"any_strong":float(any(s>=2 for s in scores)),"supported_clusters":float(len({c for c,s in zip(clusters,scores) if s>=1}))})
    groups={u:sorted(v,key=lambda r:r["rid"]) for u,v in groups.items() if len(v)>=2}
    outcomes=["mean_support","weak_precision","strong_precision","any_weak","any_strong","supported_clusters"]
    users=list(groups); result={"users":len(users),"rollouts":sum(map(len,groups.values())),"tau":args.tau,"lambda_bc":args.lambda_bc,"outcomes":{},"best_rollout":{}}
    for oi,outcome in enumerate(outcomes):
        point,bv,bg=bootstrap_fast(groups,outcome,args.n_boot,args.seed+oi)
        result["outcomes"][outcome]={"coef_value":point[0],"coef_gated":point[1],"coef_value_ci95":[pct(bv,.025),pct(bv,.975)],"coef_gated_ci95":[pct(bg,.025),pct(bg,.975)]}
        diffs=[]
        for rows in groups.values():
            zv=zscore([r["value"] for r in rows]); zg=zscore([r["g"] for r in rows]); comb=[v+args.lambda_bc*g for v,g in zip(zv,zg)]; iv=max(range(len(rows)),key=lambda i:zv[i]);ig=max(range(len(rows)),key=lambda i:comb[i]);diffs.append(rows[ig][outcome]-rows[iv][outcome])
        result["best_rollout"][outcome]={"mean_diff":statistics.mean(diffs),"positive_rate":statistics.mean(x>0 for x in diffs)}
    changed=0
    for rows in groups.values():
        zv=zscore([r["value"] for r in rows]);zg=zscore([r["g"] for r in rows]);changed+=max(range(len(rows)),key=lambda i:zv[i])!=max(range(len(rows)),key=lambda i:zv[i]+args.lambda_bc*zg[i])
    result["best_rollout"]["changed_users"]=changed
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
