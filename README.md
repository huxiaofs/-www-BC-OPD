# BC-OPD Private Research Archive

This private repository archives the research process behind
**Behavior-Contrastive On-Policy Distillation (BC-OPD)**. It complements the
anonymized public code release and preserves the manuscript, figure assets,
research branches, representative experiment code, compact processed data, and
selected result summaries.

The archive is curated rather than a byte-for-byte dump of the working
directories. Each substantial research route is represented by its conclusion,
key implementation, and representative outputs. Temporary renderings, model
checkpoints, raw behavior logs, user-level manifests, credentials, and caches
are intentionally excluded.

## Start here

- [`ARCHIVE_INDEX.md`](ARCHIVE_INDEX.md): map of the repository.
- [`research/ROUTES.md`](research/ROUTES.md): conclusions from the major
  research routes, including routes that were not retained in the final method.
- [`paper/current/`](paper/current/): current manuscript source and compiled PDF.
- [`paper/figures/`](paper/figures/): final figures and their available source
  scripts.
- [`experiments/README.md`](experiments/README.md): experiment code and compact
  run metadata.
- [`data/README.md`](data/README.md): processed data included in Git and the
  anonymization policy.
- [`results/README.md`](results/README.md): selected offline, mechanism,
  semantic-judge, and online A/B summaries.

## Relationship to the public repository

The anonymous/public implementation is maintained separately at
[huxiaofs/Behavior-Contrastive-On-Policy-Distillation](https://github.com/huxiaofs/Behavior-Contrastive-On-Policy-Distillation).
The archived release commit is documented in
[`code/public_release/README.md`](code/public_release/README.md).

## Version status

`paper/current/` preserves the final 11-page manuscript snapshot. Dated files
under `research/revision_records/` retain the state of the project when each note
was written and should be read as historical records rather than descriptions of
the final manuscript.

## Data boundary

Processed data may be committed when it is compact and contains no direct user
identifier, raw user history, credential, or proprietary model weight. Numeric
user identifiers in the included CSV artifacts were replaced with deterministic
sequential aliases, and no reverse mapping is stored.
