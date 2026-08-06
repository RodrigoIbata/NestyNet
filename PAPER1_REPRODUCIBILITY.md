# NestyNet Paper I reproducibility guide

This repository accompanies *NestyNet. I. Physics Functions Are Hard
to Fit with Neural Networks: A Framework for Accurate Surrogates and
Analytic Derivatives*.

## 1. Environment

The library declares portable minimum versions in `pyproject.toml` and
`requirements.txt`. For the environment used to validate this submission, use
the direct pins in `requirements-paper1.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-paper1.txt
python -m pip install -e . --no-deps
```

The validated interpreter was Python 3.10.9. This direct-pin requirements file
intentionally does not lock transitive, platform-specific packages.

## 2. Exact benchmark data

Paper I uses the 120 noiseless (`noise_0.000`) CSVs from
`AIF_data_zenodo.tgz`. The archive is 2,060,232,099 bytes with SHA-256
`8c692d6db840df3ba2c3276cfc445dcfd33d6581ac00b926369533df4d1cd3a2`.
See `data/README.md` for the full manifest and provenance.

The published, open dataset record is
[Zenodo DOI 10.5281/zenodo.21390410](https://doi.org/10.5281/zenodo.21390410),
created by Wassim Tenachi and released under CC BY 4.0. Use the
version-specific DOI for exact reproduction.

```bash
# Download, verify, and install the exact 120 Paper I CSVs into data/.
python data/fetch_aif_data.py

# Audit a local archive without extracting it.
python data/fetch_aif_data.py --archive /path/to/AIF_data_zenodo.tgz --verify-only

# Verify and install a local copy.
python data/fetch_aif_data.py --archive /path/to/AIF_data_zenodo.tgz
```

`data/regenerate_feynman_data.py` is useful for demonstrations but does not
reproduce the exact random samples.

## 3. Self-contained reviewer artifact bundle

The maintainer-only `make_nestynet_submission.sh` workflow adds the following
compact, intentional bundle to the GitHub submission:

- `paper1_artifacts/nestynet_models/`: the 120 native NestyNet `.pth`
  checkpoints produced by the Paper I derivative-suite run, its suite summary,
  and a provenance README;
- `paper1_artifacts/derivative_results/`: a workflow README and, after a
  successful final regeneration, the three compact metric CSVs, publication
  figures, and their provenance manifest; and
- `paper1_artifacts/training_source/`: the immutable filtered source snapshot
  that produced the 120 fitted NestyNet checkpoints and their publication
  metrics, accompanied by its checksum-sealed source archive; and
- `paper1_artifacts/fitting/`: compact JSON/CSV inputs for the optimizer and
  analytic-vs-autograd figures.

The reviewer bundle is self-contained for inspecting and replotting the frozen
Paper I results. Full retraining additionally requires the external DOI dataset
and regenerated Adam/L-BFGS baselines. The native derivative-suite runner
trains one declared 120-model NestyNet suite using the same canonical
initialization and fit-link contract documented in the paper, but it does not
call or depend on the Paper III symbolic-regression pipeline. All NestyNet rows
in the three accuracy tables must come from this single suite.
Equation-specific substitute fits are forbidden.

Automatic fit-link selection uses only the declared training slice to decide
whether to test scaled asinh. The largest 1% of training targets must
contribute at least 50% of the identity-MSE target energy, and identity must
not already be target-good: it must either have missed its stringent
MAD-scaled target or have halted as `awful_fit`. Eligible asinh branches have
a configured 300-step probe, but the rejection decision is deferred until the
branch has completed the declared 1000-step minimum (and temporary-prior decay
when evidence is enabled). The branch continues only after beating the saved
identity model on the same asinh-coordinate validation MSE. Final selection
also requires the original-\(y\) sanity check.

Adam and L-BFGS baseline checkpoints are intentionally not shipped. Neither
are any model logs or caches. Recorded developer paths are canonicalized before
the provenance manifest is sealed; fitted tensors and numerical values are
unchanged. Checkpoint files should be loaded only from this trusted repository
because PyTorch formats can execute code while deserializing.

### Frozen training identity and evolving release identity

Paper I artifacts do not use a Git HEAD as their executable-source identity.
The private development repository and filtered public repository intentionally
have different histories, and a committed file cannot contain the SHA of its
own commit. Instead, `scripts/paper1_source_identity.py` hashes the sorted
repository-relative paths and contents of the NestyNet package, native Paper I
fit and suite launchers, and environment pins. The digest is independent of the
checkout's absolute location. Plotting, finalization, tests, and documentation
are excluded so that changing them cannot needlessly invalidate 120 trained
models; the final public release commit binds those files to the artifacts.

The suite records this training-source identity in every checkpoint and in
`aifeyn_suite_summary.json`. Finalization copies it into
`paper1_accuracy_manifest.json`. The published bundle validates those records
against `paper1_artifacts/training_source/`, whose source identity is
`ff99820fbcb84e54108a63ed0ccb5a774f83e0efcae00ed7f5d0d108849d7aa2`.
This frozen source capsule includes the exact training, evaluation, plotting,
documentation, and focused test source that accompanied the models.

At this release the training source and the release source are the same tree:
the published checkpoints were fitted with the library source shipped alongside
them, so both identities are
`ff99820fbcb84e54108a63ed0ccb5a774f83e0efcae00ed7f5d0d108849d7aa2` and the
repository root reproduces that digest directly. The capsule is nevertheless
retained. The identity is computed over a fixed subset of the tree (the
`nestynet` package plus the declared fit and suite launchers and environment
pins), so it moves as soon as the released library develops further, and the
capsule is what keeps the artifacts' training identity checkable once it does.

The library at the repository root is allowed to continue developing after a
paper run. `paper1_artifacts/paper1_release_manifest.json` therefore records
two separate identities: the immutable source that produced the Paper I
artifacts and the current release source. Validation checks both; it does not
silently accept an arbitrary source mismatch. From-scratch training still
binds new checkpoints to the current checkout, while validation of the frozen
Paper I bundle binds the historical checkpoints to the bundled capsule.

The final public Git commit identifies the complete reviewer bundle, including
artifacts. It is intentionally external to the artifact manifest: the
training-source digest identifies the code that fitted the models, the
release-source digest identifies the library shipped alongside them, and the
public commit identifies the complete code-and-artifact snapshot. The public
repository is published as a single parentless commit, so that commit is the
snapshot and no separate release tag is required.

## 4. One-command accuracy regeneration

To accept the bundled NestyNet suite but independently retrain the unbundled
Adam/L-BFGS baselines and rebuild all compact artifacts, run:

```bash
python scripts/regenerate_paper1_accuracy.py --stage baselines --jobs 8
python scripts/regenerate_paper1_accuracy.py --stage finalize
```

After installing the DOI dataset, validate the frozen reviewer bundle and its
training-source identity without retraining:

```bash
python scripts/regenerate_paper1_accuracy.py \
  --stage validate \
  --require-artifacts \
  --require-release-manifest \
  --training-source-root paper1_artifacts/training_source \
  --data-dir data \
  --output-dir paper1_artifacts/derivative_results
```

For a complete independent reproduction, place every new checkpoint outside
the immutable bundled artifact:

```bash
python scripts/regenerate_paper1_accuracy.py \
  --nestynet-dir recreation/nestynet_models \
  --checkpoint-root recreation/results \
  --output-dir recreation/results \
  --jobs 8
```

That command trains the NestyNet suite and Adam/L-BFGS baselines, then
regenerates the tables, figures, summary, and provenance manifest. It can take
many hours and use substantial CPU resources.

To reuse completed checkpoints and regenerate only the compact publication
artifacts, run:

```bash
python scripts/regenerate_paper1_accuracy.py \
  --stage finalize \
  --paper-figures-dir recreation/figures_paper1
```

`--stage finalize` never launches `run_aifeyn_suite.py`, `run_mlp_suite.py`, or
`train_mlp_lbfgs.py`. It validates the existing 120 NestyNet checkpoints and
baseline families, rebuilds the three metric tables, canonicalizes paths, and
seals the figures and manifest.

All three metric tables evaluate the same held-out rows used during fitting:
the contiguous 5000-row validation slice immediately following the 15,000
training rows (CSV rows 15000--19999 with zero-based indexing). The source
CSVs are already shuffled, so finalization does not draw a separate random
20,000-point probe. Each metric row records this policy, start index, and
evaluation-point count.

The complete author sequence for an independent from-scratch reproduction is:

```bash
# 1. Download, checksum, and install the exact Paper I samples.
cd NestyNet
python data/fetch_aif_data.py

# 2. Retrain all Paper I models under the current training-source identity and build
#    the compact artifacts. Remove --force-nestynet only when resuming
#    checkpoints already carrying that exact identity.
python scripts/regenerate_paper1_accuracy.py \
  --force-nestynet \
  --jobs 8 \
  --paper-figures-dir recreation/figures_paper1

# 3. Compare the independently regenerated results with the immutable bundled
#    artifacts. Do not replace the published Paper I capsule merely because the
#    library has continued to evolve.
#
# 4. In the maintainer workspace, rebuild the slim reviewer repository from
#    the frozen Paper I capsule and the current library release. Both roots
#    must be given explicitly: they default to examples/derivatives/results,
#    so omitting them silently republishes whatever artifacts happen to be
#    there rather than the suite just trained.
cd ..
NESTYNET_MODEL_ROOT="$PWD/NestyNet/recreation/nestynet_models" \
PAPER1_RESULTS_ROOT="$PWD/NestyNet/recreation/results" \
  ./make_nestynet_submission.sh

# 5. Publish the snapshot as a single parentless commit.
git -C Code_submissions/NestyNet checkout --orphan paper1-snapshot
git -C Code_submissions/NestyNet add -A
git -C Code_submissions/NestyNet commit -m "NestyNet Paper I reproducibility release"
git -C Code_submissions/NestyNet branch -M main
```

The regeneration driver:

- requires exactly 120 native Paper I `.pth` checkpoints and a successful
  120-entry suite summary;
- discovers the `fit_y_link` stored in each NestyNet checkpoint and trains the
  corresponding identity or centered-asinh baseline family;
- resumes existing Adam and L-BFGS checkpoints only when their recorded
  contiguous split is the declared 15,000+5,000 policy;
- explicitly disables reference-override directories in all three metric
  builders;
- requires all 120 equations and all three model families in every table;
- fails if a declared NestyNet fit does not pass the reconstructed comparison
  acceptance check;
- canonicalizes all published checkpoint and table paths; and
- writes `paper1_accuracy_manifest.json` with the training-source identity,
  model-family hashes, and output hashes.

It also writes `paper1_accuracy_summary.json`, which contains the exact panel
median improvements, win rates, and derivative-gap statistics used to audit
the numerical statements in the manuscript after a final rerun.

Use `--dry-run` to print every command. For a cheap downstream end-to-end test
from an already complete NestyNet suite, combine `--limit 2` with separate
`--checkpoint-root` and `--output-dir` locations. `--limit` never truncates or
rewrites the declared native suite. A full publication run must not use it;
the submission builder rejects a partial manifest.

If final tables are bundled, they can be plotted without retraining:

```bash
python examples/derivatives/plot_adam_nestynet_scatter_2x2.py \
  --input_csv paper1_artifacts/derivative_results/adam_vs_nestynet_paper_metrics.csv \
  --output_png /tmp/adam_vs_nestynet_scatter_2x2.pdf

python examples/derivatives/plot_adam_nestynet_operator_scatter_2x2.py \
  --input_csv paper1_artifacts/derivative_results/adam_vs_nestynet_operator_metrics.csv \
  --output_png /tmp/adam_vs_nestynet_operator_scatter_2x2.pdf

python examples/derivatives/plot_derivative_gap_collapse.py \
  --input_csv paper1_artifacts/derivative_results/derivative_gap_metrics.csv \
  --output_pdf /tmp/derivative_gap_collapse.pdf \
  --output_png /tmp/derivative_gap_collapse.png \
  --filter_failed_reference_stagea

python examples/fitting/LM_Adam_LBFGS_compared.py --plot-only \
  --results paper1_artifacts/fitting/LM_Adam_LBFGS_compared.json \
  --output /tmp/LM_Adam_LBFGS_compared.pdf
```

## 5. Paper-to-code map

| Paper result | Primary code | Preserved result input |
|---|---|---|
| LM vs Adam vs L-BFGS | `examples/fitting/LM_Adam_LBFGS_compared.py` | `paper1_artifacts/fitting/LM_Adam_LBFGS_compared.json` |
| Value/gradient/Hessian/integral comparison | `examples/derivatives/build_adam_nestynet_paper_metrics.py` and `plot_adam_nestynet_scatter_2x2.py` | `paper1_artifacts/derivative_results/adam_vs_nestynet_paper_metrics.csv` after final regeneration |
| Differential-operator comparison | `build_adam_nestynet_operator_metrics.py` and `plot_adam_nestynet_operator_scatter_2x2.py` | `paper1_artifacts/derivative_results/adam_vs_nestynet_operator_metrics.csv` after final regeneration |
| Derivative-gap collapse | `build_derivative_gap_metrics.py` and `plot_derivative_gap_collapse.py` | `paper1_artifacts/derivative_results/derivative_gap_metrics.csv` after final regeneration |
| Analytic vs autograd timing | `examples/fitting/benchmark_segmented_vs_autograd.py` and `examples/derivatives/benchmark_derivative_kernels.py` | `paper1_artifacts/fitting/segmented_dual_vs_autograd_speedup*.csv` |
| PINN Laplacian scaling | `examples/derivatives/benchmark_pinn_laplacian_scaling.py` | regenerated timing output |
| Direct vs matrix-free LM | `examples/fitting/benchmark_direct_vs_matfree.py` | `paper1_artifacts/fitting/direct_vs_matfree_speedup*.csv` |
| Galactic vertical-acceleration application | `examples/Gaia/mock_vertical_cbe.py` | deterministically generated synthetic catalogue |

Wall-clock measurements depend on processor, BLAS threading, and PyTorch
build. The scripts preserve the numerical setup, but a reviewer should expect
timings—not accuracy conclusions—to vary across hardware.

## 6. Focused verification

Start with small analytic-vs-autograd and optimizer checks:

```bash
./scripts/run_local_pytest.sh \
  tests/model_tests/G_Model/test_g_model_analytic_derivatives.py -q
./scripts/run_local_pytest.sh \
  tests/optimizer_tests/test_optimizer_regressions.py -q
```

Run the full suite with `./scripts/run_local_pytest.sh -q`. A few integration
tests and examples require the external AI Feynman data or other explicitly
documented optional datasets.
