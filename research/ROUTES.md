# Research Routes and Conclusions

This document records the major routes explored during the project. A route is
retained when it changed the task definition, exposed a failure mode, or supplied
an implementation used by a later route. Status reflects the evidence available
when this archive was assembled.

## 1. Multi-hypothesis supervision and clean-rho correction

**Question.** Can repeated teacher generations supplement the partially observed
future-interest labels?

**Conclusion.** Repeated generations were useful as candidate proposals, but the
first aggregation counted duplicate labels within one response and could produce
impossible support values above one. The corrected pipeline deduplicates within
each generation, filters degenerate responses, restricts the primary target to
`兴趣扩展标签`, and builds source/time-matched controls. These corrections were
retained as data construction, while multi-hypothesis support was removed as a
standalone contribution in the final paper.

**Artifacts.** `research/experiment_plans/关键口径校正_20261001.md` and
`experiments/routes/data_correction/`.

## 2. Student-side Behavior Contrast

**Question.** Does directly adding a behavior-contrastive loss make generated
interests depend more selectively on supporting behaviors?

**Conclusion.** Stable BC, trained from the same SFT checkpoint and with a matched
SFT-only continuation, produced a small but statistically supported increase in
Selective Evidence Lift. It established that the signal is learnable. Larger or
more constrained variants did not consistently improve prospective-interest
quality; stronger variants could reduce semantic support or increase historical
overlap. Student-side BC is therefore retained as a diagnostic route rather than
the final standalone training objective.

**Artifacts.** `research/experiment_plans/实验进展总账_20261001.md`,
`research/experiment_plans/RQ3_BC独立评测_20260929.md`, and
`experiments/routes/student_bc/`.

## 3. Directional and frozen-reference BC

**Question.** Can anchoring eliminate the relative-hinge freedom to raise both
edited losses and thereby stabilize BC?

**Conclusion.** Directional and frozen-reference objectives addressed a real
optimization ambiguity and passed basic training-health checks. The pre-registered
frozen-reference gate did not pass all directional/control checks, and its full
semantic evaluation showed a clear quality decline. This route clarified the
need to combine behavioral grounding with a separate interest-value signal.

**Artifacts.** `experiments/routes/student_bc/frozen_reference/`,
`results/mechanism/server/pre_registered_gate_result.json`, and
`results/semantic_judge/server/frozenref_gemini_pro1000.json`.

## 4. Evidence-aware teacher verification

**Question.** Should behavior editing calibrate a teacher's judgment rather than
directly optimize the student generator?

**Conclusion.** The route supplied the key conceptual shift: evidence should
validate or down-weight otherwise valuable candidates, not promote a weak
candidate merely because it has a large deletion response. The teacher-side
pilot showed modest grounding trends but also more historical overlap and no
decisive prospective-quality gain. It informed BC-OPD's reward calibration but
was not retained as a separate teacher module.

**Artifacts.** `research/experiment_plans/Evidence-aware_Teacher_OPD_设计_v1.md`,
`experiments/routes/teacher_evidence/`, and
`results/mechanism/server/user_specific_support_gemini_pro200_summary.json`.

## 5. Set-level / group on-policy distillation

**Question.** How should teacher knowledge be transferred when the target is an
unordered set of interests rather than a uniquely ordered token sequence?

**Conclusion.** Student rollouts evaluated at the complete-set level provide the
appropriate carrier for the task. The experiments validated the engineering
pipeline and teacher-value baseline, but the archived differential-uptake gates
did not establish a significant reward-conditioned policy shift. This failure is
preserved because it motivated tighter group-relative optimization and the final
BC-OPD formulation.

**Artifacts.** `experiments/routes/set_opd/`,
`results/mechanism/server/group_opd_cleanrho_differential_uptake.json`, and
`results/semantic_judge/server/group_opd_cleanrho_gemini_pro1000.json`.

## 6. Hard-pair, one-sided, and raw-gated rewards

**Question.** Can reward shaping expose stronger within-user learning signals and
avoid rewarding negative behavioral contrast?

**Conclusion.** Hard-pair and raw-gated variants produced valid training runs but
failed the pre-registered differential-uptake criterion in the archived 152-step
experiments. They remain useful negative evidence: greater reward separation
alone did not guarantee that the policy followed the desired ordering.

**Artifacts.** `experiments/routes/reward_variants/` and the corresponding files
under `results/mechanism/server/`.

## 7. Final BC-OPD formulation

**Scientific idea.** Let the student generate complete prospective-interest sets;
score their general exploration value with a teacher; use matched behavior edits
to calibrate that value toward interests grounded in the current user's evidence;
then optimize the student on its own rollout distribution.

**Archive status.** This is the manuscript's final conceptual method and the basis
of the public implementation. Some paper tables remain layout-target values, as
documented in `research/revision_records/BCOPD_稿件修订记录_20261016.md`; the
archived summaries should be used when interpreting completed experiments.

**Artifacts.** `paper/current/`, `code/paper_implementation/`, and the public
release recorded in `code/public_release/README.md`.
