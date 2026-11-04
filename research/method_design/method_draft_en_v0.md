# Method Draft v0 (English Backup)

> Drafting status: first English draft derived from `paper_design_spec_v1.md`  
> Provisional method label: **Behavior-Contrastive Coverage–Fidelity Distillation (BCFD)**  
> Terminology decision: use *multiple prospective-interest hypotheses* or *teacher-supported interests* rather than *multi-mode*, unless later experiments identify distinct modes of a full-set distribution.  
> Text in square brackets is an implementation placeholder and must be resolved before submission.

## 4 Method

### 4.1 Task Formulation and Framework

Let \(H_u=(b_1,\ldots,b_n)\) denote the behavior history of user \(u\) before a prediction cutoff. Our goal is to generate an unordered set \(S_u\) of previously unobserved but catalog-grounded interests that may be activated under future exploration. Each predicted interest initiates an independent recall channel. We therefore model the prediction target as a budget-constrained set,

\[
S_u\sim p_\theta(S\mid H_u),
\qquad S_u\subseteq\mathcal Z,\quad |S_u|\le K,
\]

where \(\mathcal Z\) is the canonical in-platform interest space and \(K\) is the serving budget. The target is predictive: the model does not estimate an individual treatment effect for exposing interest \(z\). Instead, it learns which grounded interests are prospectively plausible for a user, which behavioral evidence makes each prediction personalized, and how to preserve several supported interests in one deployable output set.

BCFD contains a training-only teacher pipeline and a deployable student. The teacher samples grounded candidate interests from the user history and platform catalog. A validation and aggregation step converts these samples into weighted interest-level support. In parallel, controlled edits of the input history identify whether the student assigns a localized score contribution to the behaviors supporting a target interest. Finally, coverage–fidelity distillation trains each student-generated set to cover high-confidence teacher-supported interests while discouraging unsupported or redundant outputs. Only the student is retained at inference time.

#### Canonical interest representation

Each \(z\in\mathcal Z\) is represented by a canonical interest ID and a human-readable gloss. The ID is the prediction identity; the gloss is used for prompting, inspection, and content retrieval. This separation avoids treating paraphrases as distinct outputs and enables exact matching for the primary training and evaluation metrics. The student serializes a set as a sequence of canonical IDs followed by a stop token. Output order is randomized during warm-start training [or replaced by the final deterministic order rule] so that positional regularities do not define the target. All set-level objectives below are permutation invariant.

Behavior-contrastive training also requires a history-conditioned score for an individual candidate. With dedicated interest-ID tokens, we use the log probability of \(z\) under a fixed candidate-scoring prompt:

\[
s_\theta(z\mid H_u)=
\log p_\theta(\langle z\rangle\mid \operatorname{ScorePrompt}(H_u)).
\]

If the deployed vocabulary cannot allocate one token to each canonical interest, we use the length-normalized forced-decoding score of its deterministic serialization \(c(z)\):

\[
s_\theta(z\mid H_u)=
\frac{1}{|c(z)|}\sum_{t=1}^{|c(z)|}
\log p_\theta(c_t(z)\mid H_u,c_{<t}(z)).
\]

This score is evaluated only for sampled target and control interests during training, rather than over the full catalog.

### 4.2 Grounded Teacher-Supported Interests

The teacher receives \(H_u\) and grounding context \(\mathcal C_u\), which contains retrieved in-platform content and/or a curated interest hierarchy. The context constrains every proposed interest to a canonical cluster with sufficient content inventory. Given the same history and grounding context, we sample \(M\) teacher sets,

\[
T_u^{(1)},\ldots,T_u^{(M)}
\sim q_\phi(T\mid H_u,\mathcal C_u).
\]

These samples are candidate observations, not \(M\) automatically valid modes. We map free-text phrases to canonical IDs, merge paraphrases and granularity duplicates, and reject candidates that fail grounding, content-availability, or evidence-validity checks. Evidence validity requires an identifiable behavioral path from one or more history events to the proposed interest; it does not require that the user has previously interacted with the target cluster itself.

For each retained interest, we aggregate its cross-sample support as

\[
\widetilde q_T(z\mid H_u)
=\sum_{m=1}^{M}
\mathbf 1[z\in T_u^{(m)}]\,w_{u,z}^{(m)},
\qquad
q_T(z\mid H_u)=
\frac{\widetilde q_T(z\mid H_u)}
{\sum_{z'\in\mathcal Z_u^T}\widetilde q_T(z'\mid H_u)},
\]

where \(\mathcal Z_u^T\) is the retained support and \(w_{u,z}^{(m)}\in[0,1]\) combines [cross-sample agreement], grounding confidence, content availability, and evidence-validation confidence. We keep minority interests when they pass the validation threshold, rather than using majority vote, because a less frequent sample may encode a valid alternative direction. Conversely, repeated wording without a distinct canonical ID does not increase the number of supervised interests. Future interactions can raise the weight of an observed activation, but an unobserved interest is never labeled negative solely because the incumbent policy did not expose it.

### 4.3 Controlled Behavioral Interventions

For a teacher-supported target \(z\), let \(E_{u,z}\subseteq H_u\) be a high-confidence evidence group. The group may contain several related behaviors because removing one event can leave redundant support in the history. We construct a target-removal history \(H_{u,z}^{-}=H_u\setminus E_{u,z}\). To estimate score changes caused by generic sequence editing, we also remove a placebo group \(E_{u,p}\) that is matched on group size, recency, behavior type, and [item popularity], but is unrelated to \(z\):

\[
H_{u,p}^{-}=H_u\setminus E_{u,p}.
\]

Insertion pairs complement removal pairs. A target-insertion history \(H_{u,z}^{+}\) adds a small set of high-confidence supporting behaviors, while \(H_{u,p}^{+}\) adds a matched placebo group. Training may additionally use evidence attenuation and context-matched substitution. The primary structural evaluation uses deterministic item/query-to-interest mappings only. Retrieval-assisted and LLM-proposed edits are admitted for training only after rule-based validity checks. This separation prevents the teacher from defining both the intervention and the benchmark used to validate it.

The edit operators preserve sequence length and context when possible. We discard pairs that alter the user's dominant historical interests, cross the prediction cutoff, introduce unavailable content, or leave strong unmodeled redundant evidence for the target. For every retained pair, we record the edit operator, target interest, evidence group, placebo group, and deterministic validation source.

### 4.4 Behavior-Contrastive Attribution

A prospective interest can remain broadly plausible after its behavioral anchor is removed because world knowledge and catalog relations still provide a prior. We therefore supervise the personalized contribution of the evidence rather than forcing the absolute target score to zero. Define the target-removal and placebo-removal lifts as

\[
\Delta_{u,z}^{-}
=s_\theta(z\mid H_u)-s_\theta(z\mid H_{u,z}^{-}),
\qquad
\Delta_{u,p\rightarrow z}^{-}
=s_\theta(z\mid H_u)-s_\theta(z\mid H_{u,p}^{-}).
\]

The removal loss requires the target edit to have a larger effect than its matched placebo:

\[
\mathcal L_{\mathrm{rem}}
=\big[m_{\mathrm{rem}}-
(\Delta_{u,z}^{-}-\Delta_{u,p\rightarrow z}^{-})\big]_+.
\]

For insertion, let

\[
\Delta_{u,z}^{+}
=s_\theta(z\mid H_{u,z}^{+})-s_\theta(z\mid H_u),
\qquad
\Delta_{u,p\rightarrow z}^{+}
=s_\theta(z\mid H_{u,p}^{+})-s_\theta(z\mid H_u),
\]

and impose the analogous monotonicity loss

\[
\mathcal L_{\mathrm{ins}}
=\big[m_{\mathrm{ins}}-
(\Delta_{u,z}^{+}-\Delta_{u,p\rightarrow z}^{+})\big]_+.
\]

Targeted sensitivity should not destabilize unrelated predictions. Let \(\mathcal N_{u,z}\) contain teacher-supported control interests whose evidence groups do not overlap with \(E_{u,z}\). We penalize placebo-adjusted non-target drift:

\[
\mathcal L_{\mathrm{loc}}
=\frac{1}{|\mathcal N_{u,z}|}
\sum_{z_0\in\mathcal N_{u,z}}
\left|
[s_\theta(z_0\mid H_u)-s_\theta(z_0\mid H_{u,z}^{-})]
-[s_\theta(z_0\mid H_u)-s_\theta(z_0\mid H_{u,p}^{-})]
\right|.
\]

The behavior-contrastive objective is

\[
\mathcal L_{\mathrm{BC}}
=\mathcal L_{\mathrm{rem}}
+\lambda_{\mathrm{ins}}\mathcal L_{\mathrm{ins}}
+\lambda_{\mathrm{loc}}\mathcal L_{\mathrm{loc}}.
\]

This objective distinguishes personalized attribution from behavioral imitation. It asks whether the target prediction responds more strongly to its supporting evidence than to a matched irrelevant edit, while allowing catalog-grounded exploratory interests to retain nonzero prior probability.

### 4.5 Coverage–Fidelity Set Distillation

Standard response-level distillation can overfit one sampled teacher list, while a match-any reward can repeatedly select the easiest teacher answer. Our deployment target is different: one student rollout should contain several useful interests, and every output consumes recall capacity. We therefore optimize the generated set directly against the aggregated teacher-supported interest distribution \(q_T\).

Let \(d(z,\hat z)\in[0,1]\) denote the distance between canonical interests. Exact ID matches have distance zero. A bounded hierarchy distance [specified in the implementation] provides partial credit only for parent/child or closely related catalog nodes. For a student set \(S\), teacher-to-student coverage is

\[
\mathcal L_{\mathrm{cov}}(S,H_u)
=\sum_{z\in\operatorname{supp}(q_T)}
q_T(z\mid H_u)
\min_{\hat z\in S}d(z,\hat z).
\]

This term penalizes omission of supported interests in proportion to their teacher weight. Coverage alone can be reduced by generating many weakly related outputs, so we add student-to-teacher fidelity:

\[
\mathcal L_{\mathrm{fid}}(S,H_u)
=\frac{1}{|S|}\sum_{\hat z\in S}
-\tau\log\sum_{z\in\operatorname{supp}(q_T)}
q_T(z\mid H_u)\exp[-d(\hat z,z)/\tau].
\]

Every student output must therefore remain close to non-negligible teacher support. The two directional terms serve different failure cases: coverage discourages repeatedly selecting only the highest-probability interest, whereas fidelity discourages unsupported diversity.

We further regularize within-set redundancy,

\[
\mathcal R_{\mathrm{red}}(S)
=\frac{2}{|S|(|S|-1)}
\sum_{i<j}\big[1-d(\hat z_i,\hat z_j)\big],
\]

with \(\mathcal R_{\mathrm{red}}(S)=0\) for \(|S|<2\), and use \(\mathcal R_{\mathrm{size}}(S)=|S|\) when output cardinality is variable. Fixed-\(K\) comparisons omit the size term and constrain all methods to the same recall budget. The complete set loss is

\[
\mathcal L_{\mathrm{set}}
=\mathcal L_{\mathrm{cov}}
+\lambda_{\mathrm{fid}}\mathcal L_{\mathrm{fid}}
+\lambda_{\mathrm{red}}\mathcal R_{\mathrm{red}}
+\lambda_{\mathrm{size}}\mathcal R_{\mathrm{size}}.
\]

The formulation concerns multiple interests within one deployable set, not multiple mutually exclusive full-set modes. A distribution-level sets-to-sets transport objective would become necessary only if teacher audits reveal stable correlations or mutually exclusive full-set hypotheses that cannot be represented by weighted atomic-interest support.

### 4.6 Optimization and Serving

Training uses three stages. First, answer-first supervised fine-tuning warm-starts the student with canonical interest IDs, optionally followed by a teacher-generated evidence trace. Placing the answer before the trace ensures that decision tokens depend on the user context rather than on rationale tokens unavailable to the scoring interface. Second, behavior-contrastive training applies \(\mathcal L_{\mathrm{BC}}\) to deterministic and validated intervention pairs. Third, on-policy set distillation samples student sets and assigns the reward

\[
R(S,H_u)
=-\mathcal L_{\mathrm{set}}(S,H_u)
+\alpha R_{\mathrm{future}}^{+}(S,H_u)
+\beta R_{\mathrm{ground}}(S,H_u),
\]

where \(R_{\mathrm{future}}^{+}\) uses observed future activations as positive-only auxiliary evidence and \(R_{\mathrm{ground}}\) checks content availability. With a group or moving-average baseline \(b(H_u)\), the generic on-policy objective is

\[
\mathcal L_{\mathrm{OP}}
=-\mathbb E_{S\sim p_\theta(\cdot\mid H_u)}
\left[(R(S,H_u)-b(H_u))
\sum_t\log p_\theta(y_t\mid H_u,y_{<t})\right].
\]

The final training objective is

\[
\mathcal L
=\mathcal L_{\mathrm{SFT}}
+\lambda_{\mathrm{BC}}\mathcal L_{\mathrm{BC}}
+\lambda_{\mathrm{OP}}\mathcal L_{\mathrm{OP}}
+\lambda_{\mathrm{KL}}\mathcal L_{\mathrm{KL}},
\]

where the optional KL term limits drift from the warm-start policy. The optimizer can be implemented with group-relative policy optimization, another policy-gradient estimator, or reward-weighted on-policy distillation. BCFD is defined by the behavior-contrastive attribution and coverage–fidelity reward, not by a specific optimizer acronym.

At inference, the teacher, counterfactual constructor, and scoring calls are removed. The student generates at most \(K\) canonical interest IDs from the observed history. After deterministic deduplication and inventory checking, each retained ID launches an independent recall channel. The retrieved items then enter the platform's existing ranking and blending stages.

---

## Drafting Notes (Not for Submission)

1. **Naming:** “Multi-Mode” has been removed from the paper text because the current objective operates on multiple atomic interests within one set. Recommended working label: BCFD. An alternative, more task-explicit label is *Behavior-Contrastive Multi-Interest Set Distillation*, but its acronym and wording are less clean.
2. **Architecture decision:** dedicated canonical interest-ID tokens are preferred. Forced decoding remains a fallback and should not be presented as equally desirable if the ID vocabulary is feasible.
3. **Teacher weights:** the exact form of \(w_{u,z}^{(m)}\), validation thresholds, and whether future positives affect training weights must be frozen after the teacher-sample audit.
4. **Counterfactual pairs:** the removal loss is explicitly placebo-adjusted. This is stronger and more interpretable than merely requiring \(s(z\mid H)>s(z\mid H^-)\).
5. **Set semantics:** the current coverage–fidelity objective is intentionally atomic-interest based. Do not claim distributional full-set mode preservation unless a teacher audit validates such structure.
6. **Unresolved implementation fields:** \(K\), \(M\), hierarchy distance, evidence-group construction, matching variables for placebo edits, margins, and all loss weights remain [TBD].
