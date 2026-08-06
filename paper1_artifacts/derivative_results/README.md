# Paper I accuracy artifacts

This directory is intentionally compact. The submission builder never copies
the Adam/L-BFGS baseline checkpoints, logs, or caches.

The authoritative comparison models are the 120 native Paper I checkpoints in
`../nestynet_models/`. They were produced as one declared run by
`examples/derivatives/run_aifeyn_suite.py`; Paper I does not depend on the
Paper III symbolic-regression codebase. The exact AI Feynman samples are
installed from Zenodo with:

```bash
python data/fetch_aif_data.py
```

To accept the bundled NestyNet suite and retrain only the unbundled baselines:

```bash
python scripts/regenerate_paper1_accuracy.py --stage baselines --jobs 8
python scripts/regenerate_paper1_accuracy.py --stage finalize
```

For a complete independent reproduction, pass new `--nestynet-dir`,
`--checkpoint-root`, and `--output-dir` paths so that the immutable bundled
checkpoints are not overwritten; see `PAPER1_REPRODUCIBILITY.md`.

To preserve existing expensive model runs and regenerate only the compact
tables, figures, summary, and manifest:

```bash
python scripts/regenerate_paper1_accuracy.py --stage finalize
```

The finalization stage never launches a trainer. It enforces the
`paper1_self_contained_nestynet_suite` policy and fails if an equation is
missing, a metric table selects an override, or a declared NestyNet fit fails
the reconstructed comparison acceptance check.

After a completed run, this directory contains the compact metric CSVs,
figures, `paper1_accuracy_summary.json`, and
`paper1_accuracy_manifest.json`. The summary gives the panel medians, win
rates, and derivative-gap statistics needed to reconcile numerical claims in
the manuscript. The manifest records the data DOI and checksum, the native
NestyNet suite and model hashes, baseline-family hashes, accepted equation
count, output hashes, and software versions.
It also records the portable executable training-source digest carried by the
suite and all native NestyNet checkpoints. Validation recomputes that digest
from `paper1_artifacts/training_source/`. The separate
`paper1_artifacts/paper1_release_manifest.json` binds this immutable training
snapshot to the evolving library source shipped at the repository root.
