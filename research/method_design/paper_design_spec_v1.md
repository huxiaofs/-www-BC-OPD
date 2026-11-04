# Paper Design Specification v1

> Status: Phase 2 methodology revision after argument stress test  
> Working date: 2026-09-01  
> Working name: **BCFD — Behavior-Contrastive Coverage–Fidelity Distillation**  
> Target style: WWW 2027 Research Track first, with an Industry Track-compatible deployment layer; eight-page main-paper constraint.

## 0. Working Paper Configuration

| Field | Working decision | Status |
|---|---|---|
| Paper type | Empirical conference paper with an industrial deployment | Frozen |
| Domain | Generative recommendation, user interest modeling, LLM distillation | Frozen |
| Central task | Prospective interest discovery from policy-shaped partial behavior | Frozen |
| Application | Multiple generated interests enter independent recall channels | Frozen |
| Main language | English | Working assumption |
| Drafting workflow | Chinese-first for author review; translate to English after claims, notation, and implementation choices are frozen | Frozen workflow |
| Citation/template | ACM author-year or venue-required ACM format | Provisional |
| Main-text budget | Eight main-content pages; target at most 5,000 words before layout compression | Working constraint |
| Online evidence | One ordinary user-level A/B test of the complete policy | Frozen constraint |
| Causal claim | Policy-level ATE only; no per-interest treatment-effect claim | Frozen |
| Existing assets | ICME multi-role LLM pipeline, SFT/DPO/GRPO assets, in-site retrieval and online serving | Available |

## 1. Frozen Positioning

### 1.1 Motivating question

> If a user were exposed to a previously unexplored interest direction, would the user accept it?

This is the motivation, not a claim that the model identifies an individual treatment effect for every generated interest.

### 1.2 Scientific problem

Observed histories are incomplete records shaped jointly by user preference and the deployed exposure policy. A recommender must therefore infer several plausible interests that may be activated under future exploration, although only a partial subset will ever be observed in logged future behavior.

The paper focuses on two general challenges:

1. **Selective behavioral attribution:** the personalized lift of a generated interest should change when its supporting behavior is minimally intervened on, while the catalog/world prior and unrelated interests should remain stable.
2. **Multi-valid supervision:** one history can admit several plausible future interests, whereas standard SFT or single-trajectory distillation may treat one teacher sample as the unique answer.

The first challenge must not collapse exploration back into behavioral imitation. World knowledge and catalog context may make an unseen interest broadly plausible; behavioral evidence determines why that interest is personalized to this user. Counterfactual training therefore constrains the **user-specific evidence contribution**, not the absolute plausibility of the interest.

### 1.3 Central research question

> How can a generative recommender discover multiple prospective interests from policy-shaped partial histories, attribute their personalization selectively to behavioral evidence, and preserve high-confidence alternative interests during efficient distillation?

### 1.4 Central thesis

A small generative model can preserve grounded and multi-hypothesis prospective interests by separating catalog/world plausibility from user-specific behavioral evidence, learning localized evidence lift from minimally intervened histories, and optimizing each student-generated set for both coverage of high-confidence teacher-supported interests and fidelity to teacher support.

### 1.5 Canonical terminology

| Use | Avoid or restrict | Reason |
|---|---|---|
| prospective interest | true latent preference | The latter is unobservable |
| interest activation/adoption | interest formation, unless qualified | Ordinary logs cannot distinguish formation from revelation |
| behavior counterfactual / behavior intervention | identified causal effect | Synthetic history edits are not randomized treatments |
| personalized evidence lift | absolute interest suppression | Removing one behavioral anchor need not erase catalog/world plausibility or redundant evidence |
| policy-level causal effect | per-interest causal effect | Only the complete system is randomized in the available A/B test |
| unordered multi-hypothesis set | slate, unless actual slate interaction is modeled | Recall channels execute independently |
| teacher-supported interests | all stochastic teacher samples are valid interests | Sampling variation may be paraphrase, granularity noise, or hallucination |
| observed future consistency | complete prospective-interest validity | Future interactions are positive-only, policy-censored observations |
| in-site grounding | scientific problem itself | Grounding is an enabling constraint rather than the main field-level gap |

## 2. Claim Boundary

### 2.1 Predictive target

For user \(u\), let

\[
H_u = (b_1,\ldots,b_n)
\]

be the observed behavior history before cutoff time \(t\). Let \(\mathcal Z\) be the catalog-grounded interest space and let

\[
Z_u^{\mathrm{future}} \subseteq \mathcal Z
\]

denote historically unseen interest clusters activated in a future window. The model learns

\[
p_\theta(S_u\mid H_u), \qquad S_u\subseteq\mathcal Z,
\]

where \(S_u\) is unordered and several sets may be valid for the same history.

Each canonical interest \(z\) has a deterministic serialization \(c(z)\), preferably a dedicated canonical/semantic ID when the interest taxonomy is stable. The human-readable interest phrase is a gloss rather than the prediction identity. For a text-serialized implementation, define an order-independent candidate score by normalized forced decoding:

\[
s_\theta(z\mid H_u)
=\frac{1}{|c(z)|}
\sum_{t=1}^{|c(z)|}
\log p_\theta(c_t(z)\mid H_u,c_{<t}(z)).
\]

If \(c(z)\) is represented by one dedicated ID token or an explicit interest-scoring head, \(s_\theta\) is its corresponding logit or log-probability. The forced-decoding definition is the schedule-compatible fallback and only needs to be evaluated for sampled target/control interests during counterfactual training.

The model does **not** claim to identify

\[
\tau_u(z)=\mathbb E[Y_u(do(E_z=1))-Y_u(do(E_z=0))\mid H_u].
\]

### 2.2 Online causal estimand

If users are randomly assigned to the new and baseline policies, the online experiment estimates

\[
\mathrm{ATE}_{\mathrm{policy}}
=\mathbb E[Y_u(\pi_{\mathrm{BCFD}})-Y_u(\pi_{\mathrm{base}})].
\]

This supports a causal statement about deploying the complete exploration policy, not about the individual causal value of each generated interest.

## 3. Proposed Method at a Glance

### 3.1 Stage A: grounded multi-sample teacher

The teacher receives the observed behavior history and in-site grounding context. Grounding can use retrieved content or a curated hierarchy of interest clusters and expansion terms. Each generated free-text interest must map to a canonical in-site interest cluster with sufficient retrievable content.

For each history, sample multiple teacher sets:

\[
T_u^{(1)},T_u^{(2)},\ldots,T_u^{(M)} \sim q_\phi(T\mid H_u,\mathcal C_u),
\]

where \(\mathcal C_u\) is the grounding context. The samples are candidate observations, not automatically valid future modes. After canonicalization and semantic deduplication, aggregate teacher support into a weighted atomic-interest distribution:

\[
q_T(z\mid H_u)
=\frac{1}{Z_u}
\sum_{m=1}^{M}
\mathbf 1[z\in T_u^{(m)}]\,
w_{u,z}^{(m)},
\]

where \(w_{u,z}^{(m)}\) can combine cross-sample support, in-site grounding confidence, behavioral-evidence confidence, and filtering validity, and \(Z_u\) normalizes the retained mass. Observed future behavior may be used as positive-only auxiliary evidence but must not define unobserved interests as negatives. Multi-sampling is retained to expose alternative grounded hypotheses; stochastic paraphrases, unsupported clusters, and granularity duplicates are removed rather than treated as modes to preserve.

### 3.2 Stage B: counterfactual behavior-pair construction

Construct minimally different histories \((H_u,H'_u)\):

- remove the complete high-confidence evidence group supporting a target interest, or explicitly model remaining redundant evidence;
- replace a behavior with a context-matched behavior from another interest cluster;
- attenuate repeated evidence while preserving the remaining sequence;
- insert high-confidence supporting evidence to test monotonicity;
- remove or alter a matched interest-irrelevant behavior to create a placebo/invariance control.

The preferred construction hierarchy is:

1. deterministic edits using known item/query-to-cluster mappings;
2. retrieval-assisted edits constrained to matched contexts;
3. LLM-proposed edits only after rule-based validity checks.

This hierarchy reduces circularity from using one LLM to generate the counterfactual, label its effect, and evaluate the result. Training may use all validated tiers, but the primary RQ2 benchmark must use deterministic catalog mappings and matched placebo edits only.

### 3.3 Stage C: behavior-contrastive learning

Let \(H_u^-\) denote a history in which the high-confidence evidence group for interest \(z\) is removed. Define the personalized behavioral-evidence lift as

\[
a_\theta(z;H_u,H_u^-)
=s_\theta(z\mid H_u)-s_\theta(z\mid H_u^-).
\]

The target loss requires a positive evidence lift without requiring the absolute interest score under \(H_u^-\) to vanish:

\[
\mathcal L_{\mathrm{attr}}
=\max\{0,m-a_\theta(z;H_u,H_u^-)\}.
\]

For an interest \(z_0\) unrelated to the edited evidence, impose local invariance:

\[
\mathcal L_{\mathrm{inv}}
=|s_\theta(z_0\mid H_u)-s_\theta(z_0\mid H_u^-)|.
\]

Insertion pairs provide a symmetric monotonicity constraint, while matched placebo removals estimate the score drift caused by generic sequence editing. The counterfactual component is judged by **localized personalized change**: the target evidence lift should exceed placebo-induced drift and non-target interest drift. This preserves exploration because catalog/world plausibility may remain high after an anchor is removed.

### 3.4 Stage D: set-wise on-policy distillation

The student samples one budget-controlled unordered interest set that is directly used by serving:

\[
S\sim p_\theta(S\mid H_u), \qquad |S|\le K.
\]

Canonical interest IDs permit exact primary matching. Let \(d(z,\hat z)\) be zero for an exact ID match and otherwise use a bounded taxonomy/hierarchy distance or a verified semantic distance for partial credit. A teacher-to-student coverage loss is

\[
\mathcal L_{\mathrm{cov}}(S,H_u)
=\sum_{z\in\operatorname{supp}(q_T)}
q_T(z\mid H_u)
\min_{\hat z\in S}d(z,\hat z).
\]

It prevents the student from ignoring all but the easiest teacher-supported interest. A student-to-teacher fidelity loss is

\[
\mathcal L_{\mathrm{fid}}(S,H_u)
=\frac{1}{|S|}
\sum_{\hat z\in S}
-\tau\log
\sum_{z\in\operatorname{supp}(q_T)}
q_T(z\mid H_u)
\exp[-d(\hat z,z)/\tau].
\]

It prevents unsupported diversity: every student interest must remain close to teacher-supported mass. The set objective is

\[
\mathcal L_{\mathrm{set}}
=\mathcal L_{\mathrm{cov}}
+\lambda_{\mathrm{fid}}\mathcal L_{\mathrm{fid}}
+\lambda_{\mathrm{red}}\mathcal R_{\mathrm{redundancy}}
+\lambda_{\mathrm{size}}\mathcal R_{\mathrm{size}}.
\]

Student-generated sets are evaluated on-policy with the negative set loss plus auxiliary signals:

\[
R(S,H_u)
=-\mathcal L_{\mathrm{set}}
+\alpha R_{\mathrm{future}}^{+}
+\beta R_{\mathrm{ground}}
+\gamma R_{\mathrm{attr}}.
\]

Here \(R_{\mathrm{future}}^{+}\) uses observed future activations only as positive auxiliary evidence. The exact optimizer may be policy gradient, preference optimization, or reward-weighted on-policy distillation. The contribution is the **coverage–fidelity supervision of a single deployable student set**, not a particular optimizer acronym. A sets-of-sets optimal-transport objective is reserved for a later extension only if full teacher sets exhibit meaningful mutually exclusive structure; it is not the default because the deployed interests launch independent recall channels.

### 3.5 Stage E: deployment

At inference time, only the small model is used. Its canonical interest outputs launch independent recall channels. Downstream retrieval, deduplication, and ordinary ranking remain compatible with the current serving system.

## 4. Research Questions and Falsifiable Hypotheses

| RQ | Question | Falsifiable hypothesis | Required evidence |
|---|---|---|---|
| RQ1 | Does BCFD improve consistency with observed future interest activations? | BCFD outperforms SFT, preference optimization, and ordinary token-level OPD under a temporal split without treating unobserved interests as negatives. | Positive-only future-behavior labels; main offline table |
| RQ2 | Is personalization selectively attributable to supporting behaviors? | Removing a deterministic target-evidence group reduces its personalized evidence lift more than matched placebo edits and non-target drift; insertion produces the reverse monotonic change. | Deterministic counterfactual-pair benchmark |
| RQ3 | Does coverage–fidelity distillation preserve more high-confidence alternative interests than single-trajectory distillation? | It improves teacher-supported interest coverage and observed-future recall without increasing unsupported outputs, redundancy, or set size. | Size-controlled coverage/fidelity metrics and ordinary-OPD baseline |
| RQ4 | Which components account for the gain? | Grounding, teacher-mode validation, behavioral attribution, coverage, and fidelity have distinguishable incremental effects. | Factorial ablation |
| RQ5 | Does the complete policy create user value in production? | Random assignment to BCFD increases prospective-interest adoption and/or sustained adoption without violating guardrails. | Overall online A/B |

## 5. Detailed Paper Outline

### Structure pattern

Concise engineering conference paper: Problem → Method → Offline validation → Online deployment.

### Abstract (~180 words; write last)

**Purpose:** Summarize the problem, the two method components, offline evidence, deployment scale, and policy-level A/B result.  
**Do not write yet:** numerical gains, “first” claims, or causal language about individual interests.

### 1. Introduction (~620 words)

**Purpose:** Establish prospective interest discovery as distinct from summarizing observed preferences, identify the evidence-sensitivity and multi-valid-supervision gaps, and state the contribution without causal overclaim.

#### Paragraph 1 — Industrial territory

- Existing recommender systems are strong at exploiting observed preferences.
- Interest exploration requires recall channels beyond the user’s repeatedly consumed topics.
- LLM world knowledge makes open-ended interest reasoning plausible, but plausibility alone is insufficient.

#### Paragraph 2 — Policy-shaped partial feedback

- Logged behavior reflects both preference and what the previous system exposed.
- Unobserved interests cannot be treated as negatives.
- Future behavior observes only some of the interests that could plausibly be activated.

#### Paragraph 3 — Two technical failures

- Evidence insensitivity: semantically plausible interests may not depend on the behaviors offered as evidence.
- Hypothesis collapse: one teacher answer or one future trajectory is treated as the unique target.

#### Paragraph 4 — Proposed approach

- Generate controlled behavior-counterfactual pairs.
- Sample multiple grounded teacher interest sets.
- Aggregate validated teacher modes into weighted interest support and distill one deployable student set using complementary coverage and fidelity objectives.

#### Paragraph 5 — Contributions

Use three contributions only:

1. prospective-interest discovery under partial behavioral evidence, with selective attribution rather than semantic plausibility alone;
2. behavior-contrastive coverage–fidelity distillation that combines personalized evidence lift with multi-interest set learning;
3. structural, temporal, efficiency, and policy-level online validation.

**Transition:** The problem statement requires positioning against LLM interest exploration, generative reasoning, and distillation.

### 2. Related Work (~450 words)

#### 2.1 LLM-based interest exploration

- Cluster-constrained interest discovery and future-behavior supervision.
- Serendipity-oriented interest expansion.
- Industrial search/recommendation interest reasoning.
- Gap to establish: existing systems ground or align generated interests, but behavior-local counterfactual sensitivity is not their main training and evaluation target.

#### 2.2 Reasoning-based generative recommendation

- Explicit reasoning, multi-validity rewards, and diverse latent reasoning paths.
- Gap to establish: most work generates items or rankings; our prediction object is an explicit, unordered set of prospective recall intents.

#### 2.3 Reasoning and on-policy distillation

- SFT, preference optimization, reasoning distillation, and OPD.
- Nearest competitor: interest-query list generation with GRPO and OPD.
- Gap to establish: single ordered teacher trajectories do not directly encode paired behavioral attribution, while soft-OR matching to any teacher response does not guarantee coverage of alternative teacher-supported interests.

**Transition:** The identified gap motivates a multi-valid set target rather than a unique textual answer.

### 3. Problem Formulation (~400 words)

#### 3.1 Temporal prospective-interest task

- Define history window, prediction cutoff, and future activation window.
- Define “historically unseen” relative to canonical interest clusters.
- Define activation using more than a single accidental click where possible.

#### 3.2 Partial and multi-valid labels

- Future clicks are observed positives, not an exhaustive list of potential interests.
- An unordered set is the prediction unit; output length must be controlled during comparison.

#### 3.3 Personalized evidence lift

- Separate broad catalog/world plausibility from the incremental contribution of user behavior.
- Define canonical interest serialization and \(s_\theta(z\mid H)\).
- Require localized attribution rather than absolute suppression after removal.

#### 3.4 Causal boundary

- Model target is predictive.
- Behavior counterfactuals are controlled input perturbations.
- Only randomized policy assignment supports a causal deployment claim.

**Transition:** These definitions determine the teacher, contrastive pairs, and set objective.

### 4. Method (~1,250 words)

#### 4.1 Framework overview

- Training-only teacher and grounding layer.
- Counterfactual-pair construction.
- Personalized evidence-lift objective.
- Coverage–fidelity on-policy distillation.
- Student-only serving.

#### 4.2 Grounded multi-hypothesis teacher

- User-history representation.
- In-site catalog retrieval or interest-cluster context.
- Multiple teacher samples, canonicalization, deduplication, and support weighting.
- Filter sampling noise and unsupported modes without majority-vote homogenization.

#### 4.3 Counterfactual behavior construction

- Evidence-group removal, substitution, insertion, attenuation, and matched-placebo operators.
- Edit validity and minimality constraints.
- Target-interest attribution.
- Deterministic-only primary benchmark; broader validated tiers for training.
- Quality-control rules and retained-pair statistics.

#### 4.4 Behavior-contrastive objective

- Canonical-ID or normalized forced-decoding score.
- Personalized evidence-lift margin rather than absolute target suppression.
- Irrelevant-edit invariance loss.
- Placebo-adjusted locality and insertion/removal monotonicity constraints.
- Combination with ordinary answer or rationale supervision.

#### 4.5 Set-wise on-policy distillation

- Student rollout and canonicalization.
- Weighted atomic-interest support from validated teacher samples.
- Teacher-to-student coverage and student-to-teacher fidelity.
- Exact ID matching with bounded hierarchy/semantic partial credit.
- Positive-only future activation as auxiliary evidence.
- Redundancy and output-size control.
- Optimizer implementation, with the optimizer presented as an implementation choice.

#### 4.6 Online serving

- Student generates interests nearline or online.
- Independent recall channels retrieve content.
- Cost, latency, fallback, and update cadence.

**Transition:** The method creates separate testable expectations for future prediction, behavior sensitivity, set diversity, and serving efficiency.

### 5. Experimental Setup (~650 words)

#### 5.1 Dataset and temporal protocol

- Population, time range, anonymization, and filtering.
- Input/future windows and canonical interest construction.
- Definition of new-interest activation and sustained activation.
- Leakage prevention.

#### 5.2 Baselines

- Popular/co-occurrence or graph-based expansion.
- Prompted grounded LLM teacher.
- Student SFT: answer-only and rationale variants.
- DPO/GRPO-style alignment currently available internally.
- Ordinary token-level OPD.
- Set distillation without counterfactual pairs.
- Counterfactual learning without set-wise OPD.

#### 5.3 Metrics

- Observed Future Interest Recall/Precision/NDCG at a size-controlled \(K\), explicitly interpreted as agreement under the incumbent exposure policy.
- Exposure-Conditioned Adoption metrics if reliable opportunity logs are available.
- Teacher-Supported Interest Coverage and Unsupported Output Rate.
- Coverage–Fidelity and coverage–redundancy frontiers.
- Personalized Evidence Lift under deterministic target removal/insertion.
- Matched Placebo Stability.
- Locality Ratio: placebo-adjusted targeted lift divided by non-target drift.
- Grounding/retrieval success.
- Latency, throughput, and serving cost.
- LLM-as-Judge only as a secondary diagnostic.

#### 5.4 Implementation and significance

- Teacher/student sizes, sampling counts, decoding, and hyperparameters.
- User-level bootstrap confidence intervals or suitable significance tests.
- Repeated training seeds where feasible.

**Transition:** Results follow the RQ order rather than the chronology of implementation.

### 6. Offline Results and Analysis (~800 words)

#### 6.1 Future-interest prediction (RQ1)

- Main table.
- Compare at identical output size or recall quota.
- Report both all users and cold/sparse/long-history segments.

#### 6.2 Behavior sensitivity (RQ2)

- Personalized evidence lift, matched-placebo stability, monotonicity, and locality.
- Include counterexamples where interventions fail.

#### 6.3 Multi-hypothesis preservation (RQ3)

- Coverage–fidelity and coverage–redundancy frontiers rather than diversity alone.
- Compare one teacher sample versus multiple samples.
- Compare soft-OR, token-level OPD, and the proposed coverage–fidelity set objective.

#### 6.4 Ablation and sensitivity (RQ4)

- Remove teacher-mode validation, grounding, attribution loss, coverage loss, fidelity loss, hierarchy-aware matching, and redundancy control.
- Sweep teacher sample count, future window, and set size.

#### 6.5 Efficiency and qualitative analysis

- Teacher versus student latency/throughput/cost.
- Cases showing targeted change and stable unaffected interests.
- Failure cases: sparse evidence, ambiguous clusters, catalog gaps.

**Transition:** Offline evidence establishes model behavior; the randomized experiment evaluates user value of the deployed policy.

### 7. Online Experiment (~300 words)

#### 7.1 Experimental design

- Random assignment unit, duration, traffic, and policy difference.
- Make clear that the treatment is the complete BCFD exploration policy.

#### 7.2 Outcomes

- Primary: new-interest activation or adoption.
- Stronger secondary: sustained adoption across multiple interactions/days.
- Business outcomes and guardrails.
- Confidence intervals and significance.

#### 7.3 Interpretation boundary

- The A/B test establishes a policy-level effect.
- It does not identify a treatment effect for each generated interest.

**Transition:** Discuss implications, limitations, and what remains unidentifiable.

### 8. Discussion and Limitations (~250 words)

- Why broad world/catalog plausibility and user-specific behavioral evidence are complementary rather than interchangeable.
- How independent recall channels coexist with joint set supervision.
- Offline future behavior remains policy-censored and is a partial label.
- Synthetic behavior interventions test structural sensitivity, not real-world per-interest causality.
- Formation versus revelation is intentionally summarized as activation/adoption.
- Catalog clustering and retrieval quality bound the model’s reachable interest space.

### 9. Conclusion (~100 words)

- Restate the problem and two mechanisms.
- Summarize evidence only after results exist.
- End with efficient prospective-interest exploration, not generic claims about LLM reasoning.

## 6. Word and Page Budget

| Section | Target words |
|---|---:|
| Abstract | 180 |
| 1. Introduction | 620 |
| 2. Related Work | 450 |
| 3. Problem Formulation | 400 |
| 4. Method | 1,250 |
| 5. Experimental Setup | 650 |
| 6. Offline Results and Analysis | 800 |
| 7. Online Experiment | 300 |
| 8. Discussion and Limitations | 250 |
| 9. Conclusion | 100 |
| **Total excluding references** | **5,000** |

This budget treats the eight-page WWW limit as a hard design constraint. Layout with figures and tables may still require reducing prose below 5,000 words.

## 7. Evidence Map

| Planned claim/section | Evidence source | Evidence role | Status |
|---|---|---|---|
| Histories are shaped by exposure | *Modeling User Exposure in Recommendation* (arXiv:1510.07025) and causal recommendation literature | Supports problem premise | External source identified; citation metadata to verify |
| LLMs can explore grounded novel interests at scale | *LLMs for User Interest Exploration in Large-scale Recommendation Systems* (arXiv:2405.16363) | Nearest prior industrial system | External source identified |
| Aligned LLMs can improve serendipitous recommendations | *Bursting Filter Bubble* (local reference PDF) | Adjacent application | Local source available |
| LLM reasoning can bridge user evidence to new interest/item candidates | AIR and related cross-domain reasoning work | Adjacent method family | Local source available |
| Interest-list generation already uses GRPO and OPD | *Learning User Interests via Reasoning and Distillation for Cross-Domain News Recommendation* (arXiv:2602.15005) | Closest novelty threat | External source identified; full comparison required |
| Generative recommendation increasingly models multiple valid reasoning paths | OneRec-Think (arXiv:2510.11639), LaRec (arXiv:2607.24617), RecRec (arXiv:2607.12945) | Supports multi-validity context | External sources identified |
| OPD gains require compatible teacher capabilities, not merely longer traces | *Rethinking On-Policy Distillation* (arXiv:2604.13016) | Supports method motivation | External source identified |
| Existing internal pipeline generates, fuses, evaluates, and aligns interests | ICME working draft and `/root/workspace/lumy` | Establishes reusable assets, not external evidence | Internally inspected |
| One history admits several future interests | Internal temporal behavior statistics | Supports central empirical premise | **Must be measured** |
| Teacher sampling reveals distinct valid grounded interests rather than only stochastic wording noise | Teacher-sample audit plus grounding/behavior validation | Supports the multi-interest target | **Must be measured** |
| Current SFT/OPD undercovers high-confidence alternative interests | Internal output diagnostics | Supports method necessity | **Must be measured** |
| Current personalization is insensitive or non-local under key behavior removal | Deterministic counterfactual diagnostic set | Supports method necessity | **Must be measured** |
| BCFD improves observed-future consistency, attribution, and supported-interest coverage | Offline experiments | Supports RQ1–RQ4 | Pending |
| BCFD improves user value | Randomized A/B | Supports RQ5 and policy ATE | Pending |

## 8. Nearest-Work Differentiation Matrix

| Work family | What it already covers | BCFD must demonstrate beyond it |
|---|---|---|
| Grounded LLM interest exploration | Novel interest descriptions constrained by predefined clusters; future behavior supervision | Selective personalized attribution and validated multi-interest coverage–fidelity distillation |
| Serendipity-aligned LLM recommendation | Long profiles, LLM alignment, production gains | Deterministic behavior-intervention tests and efficient evidence-sensitive student learning |
| Interest-query reasoning + GRPO + OPD | Interest lists, multi-reward optimization, on-policy teacher distillation, deployment | Paired behavioral attribution, teacher-mode validation, and explicit coverage rather than match-any soft-OR supervision |
| Reasoning-based generative recommendation | Explicit reasoning and multi-valid outputs for item generation/ranking | Explicit prospective-interest recall intents and evidence attribution |
| Standard counterfactual recommendation | Treatment/exposure effects under causal assumptions | BCFD does not compete on effect identification; it uses behavior interventions for structural robustness |

## 9. Planned Figures and Tables

| ID | Artifact | Purpose |
|---|---|---|
| Fig. 1 | Problem and framework overview | Contrast observed-interest exploitation with prospective-interest discovery; show teacher-only training and student-only serving |
| Fig. 2 | Two-panel method mechanism | Panel A: personalized evidence lift under target/placebo edits; Panel B: coverage–fidelity distillation into one deployable set |
| Table 1 | Offline main results | RQ1; closest-work comparison moves to prose or appendix |
| Table 2 | Deterministic attribution benchmark | RQ2 |
| Table 3 | Supported-interest coverage, fidelity, and ablation | RQ3–RQ4 |
| Table 4 | Efficiency and online A/B | RQ5 |

## 10. Pre-Drafting Empirical Gates

The Introduction and Method may be drafted now, but strong contribution wording is conditional on these gates.

| Gate | Pass signal | If it fails |
|---|---|---|
| G0: Teacher-supported interests are valid | After canonicalization, retained cross-sample diversity is grounded, behaviorally defensible, and not mostly paraphrase/granularity noise | Do not claim multi-interest supervision; retain only calibrated candidate aggregation |
| G1: Multi-future ambiguity exists | Future newly activated clusters have meaningful entropy/variety conditional on similar histories | Reframe from multi-hypothesis learning to calibrated candidate expansion |
| G2: Baseline attribution failure exists | Target-evidence edits cause insufficient target lift or excessive non-target drift relative to matched placebo edits | Keep attribution only as a diagnostic unless it also improves future consistency |
| G3: Ordinary distillation undercovers interests | Token-level SFT/OPD undercovers validated teacher-supported and future-observed interests at matched output size | Coverage–fidelity distillation loses its main motivation |
| G4: Coverage–fidelity adds value | Better supported-interest coverage and observed-future recall without higher unsupported-output rate, redundancy, or set size | Reduce it to an implementation detail rather than a claimed contribution |
| G5: Exploration is preserved | Attribution training improves locality without collapsing novelty or cross-category reach | Decompose or weaken the attribution constraint; avoid behavioral echo |
| G6: Components are complementary | Full model beats either module alone | Make the stronger component the paper center |
| G7: Online value is durable | New-interest activation is accompanied by repeat interaction or stable downstream value | Report one-off exploration clicks cautiously |

## 11. Claims We Must Not Write Before Evidence

- “We are the first to use LLMs for potential-interest generation.”
- “BCFD estimates whether a user would accept each interest under exposure.”
- “The model discovers true latent preferences.”
- “Counterfactual training removes exposure bias.”
- “Every teacher sample is a valid prospective-interest mode.”
- “Removing behavioral evidence proves that the behavior causally created the interest.”
- “Set-wise OPD is superior” without an ordinary OPD baseline at matched output size and compute.
- “Interest formation” when the data only show post-exposure behavior.
- “LLM-as-Judge confirms user value.”

## 12. Working Title Candidates

1. **Beyond Observed Preferences: Evidence-Sensitive Prospective Interest Discovery for Web Recommendation**
2. **Prospective Interest Discovery via Behavior-Contrastive Coverage–Fidelity Distillation**
3. **Beyond Behavioral Echoes: Prospective Interest Discovery from Policy-Shaped User Histories**
4. **Behavior-Sensitive Generative Interest Exploration in Large-Scale Recommendation**

Candidate 1 best centers the scientific question and avoids competing on the crowded distillation label. Candidate 2 is preferable if the coverage–fidelity objective becomes the strongest empirical contribution. Do not use “causal” in the title under the present design.

## 13. Architecture Gate

This document freezes the paper’s research object, terminology, causal boundary, section structure, and intended evidence. It does not yet freeze:

- the exact counterfactual construction algorithm;
- whether canonical interests use dedicated ID tokens or normalized forced decoding in the final implementation;
- the exact teacher-support weighting function and on-policy optimizer;
- whether full-set correlations justify a later sets-of-sets extension;
- the definition threshold for activation/adoption;
- the final venue/page limit;
- any numerical or novelty claim.

The next phase, after author approval of this architecture, is the **Argument Blueprint**: paragraph-level claim–evidence–reasoning chains, strongest reviewer objections, baseline matrix, and an implementation-ready experimental protocol.
