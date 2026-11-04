#!/usr/bin/env python3
"""Validate the committed full/audit/progress artifacts produced by build_bc_data_v3.py."""
import argparse
import collections
import json
from pathlib import Path


def rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                yield line_no, json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--expected-users", type=int, required=True)
    parser.add_argument("--max-gap-days", type=float, required=True)
    parser.add_argument("--max-evidence", type=int, default=8)
    args = parser.parse_args()

    data = Path(args.data)
    audit = data.with_suffix(data.suffix + ".audit.jsonl")
    progress = data.with_suffix(data.suffix + ".progress.jsonl")

    output_pairs = set()
    output_users = set()
    evidence_hist = collections.Counter()
    max_gap = 0.0
    for line_no, row in rows(data):
        pair = (str(row["user_id"]), str(row["z"]))
        assert pair not in output_pairs, f"duplicate output pair at line {line_no}: {pair}"
        output_pairs.add(pair)
        output_users.add(pair[0])
        assert row["z_field"] == "兴趣扩展标签"
        assert 0.5 <= float(row["teacher_rho"]) <= 1.0
        assert int(row["teacher_count"]) <= int(row["teacher_n_valid"])
        assert 1 <= int(row["n_evidence"]) <= args.max_evidence
        assert collections.Counter(row["evidence_sources"]) == collections.Counter(row["control_sources"])
        assert len(row["evidence_sources"]) == int(row["n_evidence"])
        gap = float(row["control_max_gap_days"])
        assert gap <= args.max_gap_days, f"gap violation at line {line_no}: {gap}"
        assert float(row["control_mean_gap_days"]) <= gap
        assert row["user_full"] != row["user_minus"]
        assert row["user_full"] != row["user_ctl"]
        evidence_hist[int(row["n_evidence"])] += 1
        max_gap = max(max_gap, gap)

    audit_pairs = set()
    written_pairs = set()
    audit_status = collections.Counter()
    for line_no, row in rows(audit):
        pair = (str(row["user_id"]), str(row["z"]))
        assert pair not in audit_pairs, f"duplicate audit pair at line {line_no}: {pair}"
        audit_pairs.add(pair)
        status = row.get("pair_status") or row.get("judge_status")
        audit_status[status] += 1
        if row.get("pair_status") == "written":
            written_pairs.add(pair)
    assert written_pairs == output_pairs, (
        f"written/output mismatch: audit_only={len(written_pairs-output_pairs)} "
        f"output_only={len(output_pairs-written_pairs)}"
    )

    progress_users = set()
    aggregate = collections.Counter()
    final_offsets = None
    for line_no, row in rows(progress):
        uid = str(row["user_id"])
        assert uid not in progress_users, f"duplicate completed user at line {line_no}: {uid}"
        progress_users.add(uid)
        aggregate.update(row["stats"])
        final_offsets = (int(row["out_offset"]), int(row["audit_offset"]))
    assert len(progress_users) == args.expected_users
    assert aggregate["candidates"] == len(audit_pairs)
    assert aggregate["written"] == len(output_pairs)
    assert final_offsets == (data.stat().st_size, audit.stat().st_size), (
        f"commit offsets {final_offsets} != file sizes {(data.stat().st_size, audit.stat().st_size)}"
    )

    report = {
        "status": "PASS",
        "completed_users": len(progress_users),
        "users_with_written_pairs": len(output_users),
        "candidate_pairs": len(audit_pairs),
        "written_pairs": len(output_pairs),
        "audit_status": dict(sorted(audit_status.items())),
        "evidence_count_histogram": dict(sorted(evidence_hist.items())),
        "observed_max_control_gap_days": max_gap,
        "committed_file_sizes": {
            "data": data.stat().st_size,
            "audit": audit.stat().st_size,
            "progress": progress.stat().st_size,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
