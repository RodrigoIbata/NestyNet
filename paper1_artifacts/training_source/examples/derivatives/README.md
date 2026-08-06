# Derivatives Example

This folder contains the current workflow for comparing:
- Adam-trained MLP baselines
- Adam checkpoints continued with full-batch L-BFGS
- native dual-layer NestyNet `.pth` checkpoints made by the self-contained
  Paper I derivative suite

The comparison includes:
- function value
- first derivatives
- second derivatives
- integral profile metric (per input axis)

## Files

- `train_mlp.py`: MLP model definition, training, loading helpers.
- `run_mlp_suite.py`: batch-train Adam MLP baselines on AI Feynman CSV data.
- `fit_aifeyn.py`: fit one AI Feynman equation with the Paper-I dual-layer
  NestyNet model and save the validation-best native checkpoint.
- `run_aifeyn_suite.py`: resumable, configurable parallel launcher for those
  native NestyNet fits.
- `train_mlp_lbfgs.py`: continue Adam MLP checkpoints with full-batch L-BFGS.
- `evaluate_derivatives.py`: load and evaluate saved checkpoints (`.pth`, `.mod`, `.state.pkl`).
- `build_adam_nestynet_paper_metrics.py`: build a CSV of comparison metrics for paper plots.
- `plot_adam_nestynet_scatter_2x2.py`: make 2x2 Adam-vs-NestyNet scatter plots.
- `build_adam_nestynet_input_derivative_metrics.py`: build derivative-only metrics (`f'`, `f''`, Laplacian).
- `plot_adam_nestynet_input_derivatives.py`: make a separate derivative-only figure.
- `build_adam_nestynet_operator_metrics.py`: build operator-focused metrics (`v·∇f`, mixed partials, `vᵀHv`, Laplacian).
- `plot_adam_nestynet_operator_scatter_2x2.py`: make a separate operator-focused 2x2 figure.

## Analytic-vs-autograd derivative timing (Paper I)

Two standalone timing benchmarks (no trained checkpoints required) reproduce
the derivative-speed results of NestyNet Paper I, comparing the analytic
segmented derivatives against PyTorch autograd on the two fitted models of the
speed figure (one-layer 48 segments, two-layer dual 24 segments):

- `benchmark_derivative_kernels.py`: parameter-space Gauss–Newton kernels
  (`J·v`, `Jᵀ·w`, `JᵀJ·v`) and the input-space (PINN) Laplacian at `Nx=3`, each
  checked for correctness against autograd. Reproduces the paper's Laplacian
  table.

  ```bash
  python examples/derivatives/benchmark_derivative_kernels.py
  ```

- `benchmark_pinn_laplacian_scaling.py`: sweeps the input dimension `Nx` and
  plots the analytic-vs-autograd Laplacian speedup, which grows with dimension
  (autograd needs one backward pass per input dimension; the analytic cached
  trace is O(1) in passes). Writes `pinn_laplacian_scaling.pdf` + `.csv`.

  ```bash
  python examples/derivatives/benchmark_pinn_laplacian_scaling.py
  ```

The two-layer Laplacian uses the cached composite Hessian-trace route in
`nestynet/adaptors/stacking_adaptors.py` (`grad_grad_trace_from_cache`), which
avoids materializing the dense child Hessians.

## Expected Inputs

- Data CSV + metadata in `data/`:
  - `data/pb*_data.csv`
  - `data/pb*_metadata.txt`
- Adam models in `examples/derivatives/results/mlp_models/`:
  - `*_adam.pt`
- Optional Adam+L-BFGS models in `examples/derivatives/results/mlp_models_lbfgs/`:
  - `*_adam_lbfgs.pt`
- NestyNet models:
  - `examples/derivatives/results/nestynet_models/*.pth` in an author run
  - `paper1_artifacts/nestynet_models/*.pth` in the reviewer repository

The reviewer repository also contains the exact published metric tables and
publication figures under `paper1_artifacts/derivative_results/`. See
`PAPER1_REPRODUCIBILITY.md` for commands whose paths are already wired to this
bundle.

## Typical Workflow

1. Fit the native dual-layer NestyNet suite (skip if already trained):

For one equation:

```bash
python examples/derivatives/fit_aifeyn.py \
  --data data/pb088_III_8_54_data.csv
```

The physical model uses the dual-stage architecture demonstrated by
`examples/fitting/fit_dual.py`, with 20 segments per stage for the declared
Paper I run and predictive Levenberg--Marquardt optimization. NestyNet's native
transformed-target adaptor supplies the identity or scaled-asinh fitting
coordinate; no NestyNet-SR installation is required. The declared Paper I run
uses contiguous, disjoint splits containing 15000 training and 5000 validation
points. The same policy fits every problem without special-case model forms.
Training stops when validation loss has not improved for 1000 LM steps, while
the checkpoint always stores the state at the best validation loss. Set
`--val-patience 0` to disable this stop.

The default `--fit-link auto` policy applies the declared Paper I conditioning
decision without reading an archived link or scale. It first
fits the identity residual. It considers scaled asinh only when the largest 1%
of squared training targets carry at least 50% of the identity-MSE target
energy and identity is not target-good: it must either miss its stringent
MAD-scaled target or halt as `awful_fit`. An eligible asinh branch receives a
300-step probe and continues only if it beats the saved identity model on the
same asinh-coordinate validation MSE. Final selection also requires the
original-`y` sanity check. All scale and concentration statistics use the
training split only. Acceptance thresholds are expressed in units of the
training-split `MAD(phi(y))^2`, exactly as in Stage A. The network itself and
the saved derivatives remain in physical `y` units. Use `--fit-link identity`
or `--fit-link asinh` for a diagnostic forced branch.

The optional segment prior decays from iteration 800 to 900; both values remain
overridable with `EVIDENCE_DECAY_START` and `EVIDENCE_DECAY_END` (or their
command-line equivalents). The declared Paper I suite has this prior disabled.

For the complete suite, set the number of simultaneous fits with either
`--jobs` or `JOBS`:

```bash
JOBS=8 python examples/derivatives/run_aifeyn_suite.py
python examples/derivatives/run_aifeyn_suite.py --jobs 8
```

The suite runner also understands the `run_allstages_all.sh`-style environment
variables `START_ID`, `END_ID`, `IDS`, `SKIP_IDS`, `NDATA_TRAIN`, `NDATA_VAL`,
`BATCH_SIZE`, `VAL_PATIENCE`, `FIT_LINK`, `DYNAMIC_RANGE_THRESHOLD`,
`THREADS_PER_JOB`, and `RESULTS_DIR`. Existing checkpoints are skipped only
when they carry the same training-source identity; a mismatch stops the run and
requires an explicit `--force`. Each fit has a separate log under
`results/nestynet_models/logs/`, and the suite writes a JSON summary carrying
the same training-source identity.
Duplicate filename aliases for the same `pbNNN` ID are collapsed only when
their CSV and metadata contents are identical; conflicting duplicates stop the
launcher with an error.

Useful focused runs:

```bash
IDS="pb088 pb093" JOBS=2 python examples/derivatives/run_aifeyn_suite.py
python examples/derivatives/run_aifeyn_suite.py --only pb088,pb093 --dry-run
```

2. Train Adam MLP baselines (skip if already trained):

```bash
python examples/derivatives/run_mlp_suite.py
```

Adam MLP checkpoints use the same split as the NestyNet derivative-reference
models: 15000 leading training rows and the next 5000 validation rows. The
default run also matches the reference policy's 10,000-step budget, 5000-row
batch size, seed 1234, 100-step validation interval, and 1000-step validation
patience. Existing checkpoints are reused only when their recorded split and
target coordinate match the requested run. New checkpoints include both
`final_model_state_dict` and `best_model_state_dict`; the backward-compatible
`model_state_dict` points to the validation-best state.

Useful options:

```bash
python examples/derivatives/run_mlp_suite.py --limit 5 --verbose
python examples/derivatives/run_mlp_suite.py --only pb000_I_6_2a,pb001_I_6_2
python examples/derivatives/run_mlp_suite.py --force
JOBS=4 python examples/derivatives/run_mlp_suite.py --force
python examples/derivatives/run_mlp_suite.py --jobs 4 --force
```

Optionally continue those Adam checkpoints with full-batch L-BFGS:

```bash
python examples/derivatives/train_mlp_lbfgs.py
JOBS=4 python examples/derivatives/train_mlp_lbfgs.py
python examples/derivatives/train_mlp_lbfgs.py --jobs 4
```

By default this gives PyTorch L-BFGS a 10,000-iteration budget for each problem,
validates every 100 iterations, and stops after 1000 iterations without
validation improvement. These defaults match the corresponding NestyNet
reference-fit controls:

```bash
python examples/derivatives/train_mlp_lbfgs.py
```

Default output:
- `examples/derivatives/results/mlp_models_lbfgs/*_adam_lbfgs.pt`

3. Build comparison metrics CSV:

```bash
python examples/derivatives/build_adam_nestynet_paper_metrics.py \
  --reference_dir examples/derivatives/results/nestynet_models
```

The publication driver pins the metric builders to the native Paper I `.pth`
directory and disables every legacy override path. Direct metric-builder use
defaults to the same local suite. All publication metric builders use the
exact contiguous 5000-row validation slice (rows 15000--19999), not a fresh
random probe from the full CSV.

When L-BFGS checkpoints are present, metric builders add `model_type=adam_lbfgs`
rows alongside `adam` and `nestynet`.

Default output:
- `examples/derivatives/results/adam_vs_nestynet_paper_metrics.csv`

Useful options:

```bash
python examples/derivatives/build_adam_nestynet_paper_metrics.py --max_equations 10 --max_samples 5000
python examples/derivatives/build_adam_nestynet_paper_metrics.py --fractional_eps 1e-10
```

4. Plot 2x2 scatter panels:

Relative L2 (default):

```bash
python examples/derivatives/plot_adam_nestynet_scatter_2x2.py
```

Plot markers distinguish the MLP baselines: Adam uses circles and Adam+L-BFGS
uses triangles. Both are plotted on the MLP-error x-axis against NestyNet error
on the y-axis.

Absolute error (MAE):

```bash
python examples/derivatives/plot_adam_nestynet_scatter_2x2.py \
  --metric error \
  --output_png examples/derivatives/results/plots/adam_vs_nestynet_scatter_2x2_error.png
```

Fractional median error:

```bash
python examples/derivatives/plot_adam_nestynet_scatter_2x2.py \
  --metric fractional_median \
  --output_png examples/derivatives/results/plots/adam_vs_nestynet_scatter_2x2_fractional.png
```

5. Build the separate input-derivatives figure:

```bash
python examples/derivatives/build_adam_nestynet_input_derivative_metrics.py
python examples/derivatives/plot_adam_nestynet_input_derivatives.py
```

Useful options:

```bash
python examples/derivatives/build_adam_nestynet_input_derivative_metrics.py --max_equations 10 --max_samples 5000
python examples/derivatives/plot_adam_nestynet_input_derivatives.py --metric relative_l2 --curvature_metric mae
```

6. Build the operator-focused 2x2 figure:

```bash
python examples/derivatives/build_adam_nestynet_operator_metrics.py
python examples/derivatives/plot_adam_nestynet_operator_scatter_2x2.py
```

Useful options:

```bash
python examples/derivatives/build_adam_nestynet_operator_metrics.py --max_equations 10 --max_samples 2000
python examples/derivatives/plot_adam_nestynet_operator_scatter_2x2.py --metric relative_l2 --curvature_metric mae
python examples/derivatives/plot_adam_nestynet_operator_scatter_2x2.py --max_dim 4
```

## Notes

- `function` panel has one point per equation.
- In the main 2x2 paper figure, `derivative1`, `derivative2`, and `integral` also use one point per equation: for each model, the plotter takes the median error over all axes (`x0`, `x1`, ...). This prevents higher-dimensional equations from dominating the panel statistics.
- Integral metric is computed per axis as a cumulative trapezoid profile on samples sorted by that axis.
- The separate input-derivatives figure adds a Laplacian panel, using `Δf = Σ_i d²f/dx_i²`.
- The operator-focused figure uses scalar probes that are closer to PDE usage: directional derivative `v·∇f`, mixed partials, directional curvature `vᵀHv`, and Laplacian `Δf`.
- In the operator figure, the mixed-partial panel uses one point per equation: for each model, it takes the median error over all off-diagonal Hessian entries `∂²f/∂x_i∂x_j` with `i<j`. This prevents high-dimensional equations from dominating the panel statistics.
- The operator-metrics CSV stores the input dimension as `ndim`, and the operator plotter can restrict the view to low-dimensional cases with `--min_dim` / `--max_dim`.
- Fractional metrics can explode when true values are near zero, especially for some second-derivative rows. For a more stable view, use `--metric error` (MAE) or `--metric relative_l2`.
