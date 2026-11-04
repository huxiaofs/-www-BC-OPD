# Archive Index

## Paper

- `paper/current/`: current eight-page WWW-style manuscript, bibliography,
  template files, and compiled PDF.
- `paper/figures/final/`: figures used by or considered for the current paper.
- `paper/figures/source/`: available plotting scripts.
- `paper/milestones/`: a small number of meaningful manuscript snapshots. Routine
  compilation artifacts and near-duplicate PDFs are excluded.

## Research record

- `research/ROUTES.md`: route-level conclusions and status.
- `research/problem_formulation/`: evolution of the task definition.
- `research/method_design/`: method and introduction drafts that materially
  changed the scientific framing.
- `research/experiment_plans/`: experiment ledger, calibration audits, and OPD/BC
  decision documents.
- `research/revision_records/`: manuscript revision and metric-definition notes.
- `research/figure_design/`: motivation-case construction and residual-evidence
  audit.

## Experiments

- `experiments/configs/`: local training configurations and compact metadata from
  representative server runs.
- `experiments/routes/data_correction/`: prospective-only labels, clean-rho, and
  matched-control data construction.
- `experiments/routes/student_bc/`: stable, directional, and frozen-reference
  student-side behavior contrast.
- `experiments/routes/teacher_evidence/`: teacher-side evidence verification.
- `experiments/routes/set_opd/`: group/set-level on-policy optimization and uptake
  diagnostics.
- `experiments/routes/reward_variants/`: hard-pair, one-sided, and raw-gated
  reward experiments.

## Data and results

- `data/processed/evidence_response/`: anonymized, processed evidence-response
  shards used by the mechanism visualization.
- `data/processed/motivation_cases/`: compact, anonymized candidate-level output
  comparison used during the motivation-case audit.
- `results/offline/`: compact data-construction and offline summaries.
- `results/mechanism/`: evidence-response, policy-uptake, and gate summaries.
- `results/semantic_judge/`: selected Gemini evaluation summaries.
- `results/online_ab/`: aggregated A/B notes and deployment mechanism summary.

## Code

- `code/paper_implementation/`: curated internal paper implementation snapshot.
- `code/public_release/`: public repository reference and frozen commit id.
- `tools/anonymize_processed_data.py`: transformation used for committed CSVs.

## Explicit exclusions

- Raw user histories and recommendation logs.
- Model checkpoints and optimizer states.
- Large user-level training/evaluation manifests.
- API keys, credentials, environment files, and private keys.
- Temporary PDF renderings, LaTeX build files, caches, and duplicated snapshots.
- Copyrighted reference-paper PDFs; bibliographic metadata remains in the BibTeX
  file.
