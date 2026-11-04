# Paper-to-code map

| Manuscript component | Core implementation | Source snapshot |
|---|---|---|
| Student rollout groups, Sec. 4.1 Eq. (2) | host generator; JSONL interface in `README.md` | `legacy/ba_iopd_sample_rollouts.py` |
| Canonicalization and deduplication | upstream fixed mapper | `legacy/ba_iopd_teacher_canonicalize.py` |
| Target/control edits, Sec. 4.2 Eq. (7) | `bcopd/editing.py` | `legacy/bc_prospective_v3.py`, `legacy/build_bc_data_v3.py` |
| Candidate contrast, Eq. (8) | `bcopd.rewards.behavior_contrast` | `legacy/ba_iopd_choice_scorer.py` |
| Permutation-invariant set score, Eq. (9) | `bcopd.rewards.set_behavior_score` | `legacy/ba_iopd_aggregate_set_rewards.py` |
| Separate within-user normalization, Eq. (10) | `bcopd.rewards.standardize` | `legacy/prepare_one_sided_group_opd.py` |
| One-sided calibrated reward, Eq. (11) | `bcopd.rewards.build_group_rewards` | `legacy/prepare_one_sided_group_opd.py` |
| Group-relative advantage, Eq. (12) | `bcopd.rewards.build_group_rewards` | `legacy/prepare_group_opd_data.py` |
| Old-policy log probabilities | `legacy/precompute_old_logprobs.py` | same |
| Sequence-level clipped OPD, Eq. (4)--(6) | `bcopd/opd.py`, `training/group_opd_loss.py` | OpenOneRec integration snapshot |
| Interleaved SFT + OPD | `training/integration.py` | OpenOneRec trainer hook |
| Exact-match evaluation | `evaluation/evaluate_exact_match.py` | `legacy/analyze_overall_generation_extended.py` |
| Selective Evidence Lift | `evaluation/evaluate_evidence.py` | `legacy/eval_bc_fixed_manifest_fieldaware.py`, `legacy/analyze_bc_final_pair.py` |
| Independent semantic judge | provider-specific adapter | `legacy/eval_prospective_set_judge.py`, `legacy/analyze_prospective_set_judge.py` |

## End-to-end flow

1. Warm-start the student with the paper's SFT mixture.
2. Freeze the current student and sample `G` complete interest-set rollouts per user.
3. Canonicalize and deduplicate interests; score each complete set with the frozen teacher.
4. Map each candidate to high-confidence supporting events and build matched target/control edits.
5. Score each candidate under target- and control-deleted histories with the same teacher.
6. Build `B(S,H)`, normalize `V` and `B` separately inside each user group, apply the one-sided bonus, and normalize the combined reward into the OPD advantage.
7. Cache rollout-policy log probabilities and interleave one BC-OPD backward pass with the ordinary SFT step.
8. Refresh rollouts from the updated student in the next collect--update round.

`legacy/` records the experiment-server source as it existed during development.
The paper-facing modules resolve two presentation differences in that snapshot:
they retain invalid candidates in the set denominator and implement the final
length-normalized sequence likelihood ratio explicitly.

