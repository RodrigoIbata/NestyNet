# Provenance of the Paper I NestyNet fits

The raw AI Feynman CSVs and fitted neural surrogates are distinct
reproducibility artifacts. Zenodo DOI `10.5281/zenodo.21390410` supplies the
exact samples. The models evaluated in Paper I were trained directly by the
native NestyNet derivative-suite runner; Paper III and NestyNet-SR are not
inputs to these results.

## Declared 120-model suite

`examples/derivatives/run_aifeyn_suite.py` selected exactly one canonical data
file for each problem ID 000--119 and wrote native format-version-3 `.pth`
checkpoints. Every fit used float64, 15,000 contiguous training rows followed by
5,000 validation rows, seed 1234, a dual-layer 20-segment model, canonical
initialization, and predictive LM with `direct_solve`. The run allowed up to
10,000 iterations with validation patience 1,000 and recorded the
validation-best physical model.

Newly sealed Paper I checkpoints use format version 3. Each checkpoint and the
format-version-2 suite summary contain the same portable executable
training-source identity. It is a SHA-256 over sorted repository-relative
filenames and file contents selected by `scripts/paper1_source_identity.py`; it
is not a private or public Git commit ID. During training, a resumed checkpoint
is accepted only when that identity matches the current executable training
tree. The published checkpoints are instead validated against the immutable
source snapshot under `paper1_artifacts/training_source/`, allowing the library
at the repository root to continue developing without rewriting their history.

The automatic output-link policy uses only the declared training slice to
decide whether to probe a scaled asinh fitting coordinate after identity. The
largest 1% of training targets must contribute at least 50% of squared-target
energy, and identity must not already be target-good (it reached its stringent
MAD-scaled target without an `awful_fit` halt). An eligible asinh branch has a
configured 300-step probe, but cannot be rejected before the declared
1000-step minimum or the end of temporary-prior decay. It continues only after
beating the saved identity model on the same asinh-coordinate validation MSE;
final selection also requires the original-target-space sanity check. The
selected coordinate is recorded in every checkpoint, and the corresponding
Adam and L-BFGS baselines use the matching transformed coordinate. All
published metrics are evaluated back in physical target space.

The reviewer bundle contains all 120 checkpoints and
`aifeyn_suite_summary.json` under `paper1_artifacts/nestynet_models/`. It does
not contain training logs, caches, or alternative equation-specific fits.

## Enforced publication policy

`scripts/regenerate_paper1_accuracy.py` requires a complete, unique set of
problem IDs and a 120/120-success suite summary. It validates the checkpoint
schema, discovers each stored fit link, rebuilds the matching baseline and
metric families, disables every legacy reference-override directory, and
writes canonical `nestynet_models/<name>.pth` provenance into NestyNet metric
rows. A successful finalization seals model, suite-summary, baseline, table,
figure, data, environment, and training-source identities in
`paper1_accuracy_manifest.json`. The submission builder independently
recomputes the artifact training identity from the frozen source capsule and
the release identity from the filtered current source. Both are recorded in
`paper1_artifacts/paper1_release_manifest.json`; an arbitrary mismatch is not
accepted.

## Reproduction boundary

Plotting the bundled final tables requires no retraining. Regenerating the
tables requires the Zenodo CSVs and Adam/L-BFGS baseline checkpoints; these
baselines are resumable only when their recorded contiguous split matches the
declared 15,000+5,000 policy, and they are not shipped. A complete independent
reproduction can retrain the NestyNet suite as well. The much cheaper `--stage
finalize` path deliberately never launches any trainer and is used to seal an
already completed run.

The public release commit and annotated tag bind the complete reviewer tree
after the artifacts are copied. They are external Git metadata rather than a
self-referential field inside the committed manifest.

PyTorch checkpoint files should be loaded only from this trusted repository,
because their serialization format can execute code while deserializing.
