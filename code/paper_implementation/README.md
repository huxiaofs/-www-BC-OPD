# BC-OPD: paper-aligned core implementation

This directory contains the compact implementation of **Behavior-Contrastive
On-Policy Distillation (BC-OPD)** used in the final manuscript.  It is organized
around the method rather than the chronology of the experiments.

## What is included

```text
bcopd/                       Paper-facing, framework-independent core
  editing.py                 Target/control history edits (Sec. 4.2)
  rewards.py                 Candidate contrast, set aggregation, Eq. 9--12
  opd.py                     Sequence-level clipped OPD objective, Eq. 4--6
  metrics.py                 Exact-match and evidence-response metrics
scripts/
  build_matched_edits.py     Build valid target/control edit pairs
  build_bcopd_rewards.py     Turn teacher scores into rollout advantages
training/
  group_opd_loss.py          OpenOneRec-compatible loader and OPD loss
  integration.py             Minimal hooks for an existing SFT trainer
evaluation/
  evaluate_exact_match.py    Ref-R/Ref-P/Future Exact Hit
  evaluate_evidence.py       Selective Evidence Lift + paired bootstrap
configs/paper.yaml           Hyperparameters reported in the manuscript
tests/                       CPU unit tests for the central invariants
legacy/                      Audited source snapshots from the experiment server
docs/paper_code_map.md       Equation-to-code map and end-to-end data flow
```

The package intentionally excludes raw user logs, checkpoints, generated
rollouts, API credentials, internal endpoints, and historical experiment
branches.  `legacy/` is retained only for provenance; new runs should use the
paper-facing modules and configuration.

## Expected data interfaces

The code uses JSONL files with anonymized user identifiers.

### 1. Mapped histories (`build_matched_edits.py`)

Each row contains one history and its generated candidates.  Candidate--event
links must be produced by the fixed canonical map or the high-confidence
semantic matcher described in the paper.

```json
{
  "user_id": "u1",
  "events": [
    {"event_id": "e1", "timestamp": 1710000000, "source": "search", "action": "query", "text": "..."}
  ],
  "candidates": [
    {"interest": "sports watch", "evidence_event_ids": ["e1"], "related_event_ids": ["e1"]}
  ]
}
```

`related_event_ids` may be broader than `evidence_event_ids`; neither set can
be used as a matched control.  Failed evidence extraction or incomplete
matching is recorded as an invalid pair and receives zero calibration weight.

### 2. Teacher-scored rollout groups (`build_bcopd_rewards.py`)

Each row represents one student rollout and contains a teacher value for the
complete set plus candidate-level teacher values under the two edited histories.

```json
{
  "user_id": "u1",
  "rollout_id": 0,
  "response": "...",
  "interests": ["sports watch", "running nutrition"],
  "teacher_set_value": 1.7,
  "candidate_scores": [
    {"interest": "sports watch", "valid": true, "target_value": 0.2, "control_value": 1.1},
    {"interest": "running nutrition", "valid": false}
  ]
}
```

The scorer itself can be an API teacher or a local model.  The same frozen
teacher and fixed rubric must be used for all methods.  The server snapshot of
the local verbalizer scorer is available in `legacy/ba_iopd_choice_scorer.py`.

## Minimal pipeline

```bash
python scripts/build_matched_edits.py \
  --input mapped_histories.jsonl \
  --output edit_pairs.jsonl \
  --max-control-gap-days 90

python scripts/build_bcopd_rewards.py \
  --input teacher_scored_rollouts.jsonl \
  --output bcopd_rollouts.jsonl \
  --lambda-bc 0.1

torchrun --nproc_per_node=6 legacy/precompute_old_logprobs.py \
  --model /path/to/frozen_rollout_policy \
  --rollouts bcopd_rollouts.jsonl \
  --system-prompt system_prompt.txt \
  --output-dir old_policy_logprobs

torchrun --nproc_per_node=6 legacy/precompute_old_logprobs.py \
  --model /path/to/frozen_sft_reference \
  --rollouts bcopd_rollouts.jsonl \
  --system-prompt system_prompt.txt \
  --output-dir sft_reference_logprobs
```

The first sidecar supplies the on-policy likelihood ratio; the second supplies
the frozen-SFT KL anchor.  They are identical only in the first collect--update
round when the SFT checkpoint is also the rollout policy.

Integrate `training/group_opd_loss.py` into the supervised trainer as shown in
`training/integration.py`.  Pass the two directories through
`--opd-reference-dir` and `--opd-kl-reference-dir`.  The total objective is

```text
L = L_SFT + lambda_OPD * L_OPD + beta_KL * KL(policy || SFT reference).
```

The reference configuration uses four rollouts per user, at most eight
interests per set, `lambda_OPD=0.1`, `lambda_BC=0.1`, clipping radius `0.2`, and
KL coefficient `0.02`.

## Validation

Run the CPU checks before connecting the package to a training stack:

```bash
python -m unittest discover -s tests -v
```

These tests verify permutation invariance, zero contribution for unmatched
candidates, one-sided calibration, deterministic matched controls, exact-match
metrics, and the sequence-level likelihood ratio.

## Notes on `legacy/`

The legacy files are intentionally not a second public API.  They preserve the
server-side experiment logic and may import platform-specific data utilities
that are not distributed here.  Internal paths and the judge endpoint were
removed.  The standalone modules above are the canonical implementation of the
final manuscript.

