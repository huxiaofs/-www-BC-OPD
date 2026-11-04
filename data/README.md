# Processed Data Included in Git

This directory contains compact processed artifacts that are useful for checking
the paper figures and mechanism analysis.

## `processed/evidence_response/`

Six CSV shards compare Set-OPD and BC-OPD candidate responses under full,
target-deleted, and matched-control histories. They contain model losses and
derived evidence-lift quantities, not raw histories. Original numeric user ids
were replaced with aliases such as `user_000371`, consistently across all six
files.

## `processed/motivation_cases/`

The compact candidate table used in the final motivation-case audit. It preserves
model output tags and candidate status but omits the corresponding raw behavior
history. The embedded user id component is replaced by a sequential alias.

## Transformation

The committed files were generated with
`tools/anonymize_processed_data.py`; compact JSON summaries containing example
identifiers are handled by `tools/anonymize_json_user_ids.py`. The reverse
identity mapping is not written to disk. Raw manifests and prompt-level histories
are deliberately excluded even when technically small enough for Git.
