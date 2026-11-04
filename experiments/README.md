# Experiments

The experiment archive keeps representative code and lightweight run metadata,
not every launch script or training output.

`configs/server_runs/` contains the JSON arguments, dataset configuration,
checkpoint step marker, and day-boundary metadata emitted by selected runs. It
does not contain model parameters. These JSON files intentionally preserve the
original internal paths because this is the private research archive; they do not
contain credentials.

The `routes/` directories correspond to the scientific branches summarized in
`research/ROUTES.md`. Older code may depend on the original internal training
stack and is preserved for historical interpretation rather than promised as a
standalone package. The runnable, cleaned implementation is in
`code/paper_implementation/` and in the separate public repository.
